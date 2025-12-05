"""
main.py
FastAPI 메인 서버 - 외부 카메라 API
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import asyncio
import uuid
import os
from pathlib import Path

from backend.outside.video_processor import VideoProcessor
from backend.outside.job_manager import JobManager

import cv2 
from backend.inside.main_inside import generate_inside_frames, INSIDE_STATE, request_recalibration


# FastAPI 앱 생성
app = FastAPI(
    title="SafeDriveAI API",
    description="음주운전 감지 시스템 - 외부 카메라 API",
    version="1.0.0"
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 현재 디렉토리 및 루트 디렉토리 설정
CURRENT_DIR = Path(__file__).resolve().parent      # backend/outside
BACKEND_DIR = CURRENT_DIR.parent                   # backend
ROOT_DIR = BACKEND_DIR.parent                      # DRUNK-DRIVING-DETECTION (프로젝트 루트)

# 폴더 생성 (backend 안에)
UPLOAD_DIR = CURRENT_DIR / "uploads"
OUTPUT_DIR = CURRENT_DIR / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# 정적 파일 서빙 (outputs 폴더)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


# Job Manager 인스턴스
job_manager = JobManager()


@app.get("/", response_class=HTMLResponse)
def root():
    """루트 엔드포인트 - HTML 파일 서빙"""
    html_path = ROOT_DIR / "SafeDriveAI.html"  # 상위 폴더에서 찾기
    if html_path.exists():
        return html_path.read_text(encoding='utf-8')
    return """
    <html>
        <body>
            <h1>SafeDriveAI API Server</h1>
            <p>❌ SafeDriveAI.html 파일을 찾을 수 없습니다.</p>
            <p>현재 경로: {}</p>
        </body>
    </html>
    """.format(html_path)


@app.get("/SafeDriveAI.html", response_class=HTMLResponse)
def get_html():
    """HTML 파일 반환"""
    html_path = ROOT_DIR / "SafeDriveAI.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail=f"HTML 파일을 찾을 수 없습니다: {html_path}")
    return html_path.read_text(encoding='utf-8')


@app.get("/SafeDriveAI.css")
def get_css():
    """CSS 파일 반환"""
    css_path = ROOT_DIR / "SafeDriveAI.css"
    if not css_path.exists():
        raise HTTPException(status_code=404, detail=f"CSS 파일을 찾을 수 없습니다: {css_path}")
    return FileResponse(css_path, media_type="text/css")


@app.get("/SafeDriveAI.js")
def get_js():
    """JS 파일 반환"""
    js_path = ROOT_DIR / "SafeDriveAI.js"
    if not js_path.exists():
        raise HTTPException(status_code=404, detail=f"JS 파일을 찾을 수 없습니다: {js_path}")
    return FileResponse(js_path, media_type="application/javascript")


@app.get("/health")
def health_check():
    """헬스 체크"""
    return {"status": "healthy"}


@app.post("/api/external/upload")
async def upload_video(video: UploadFile = File(...)):
    """
    외부 카메라 영상 업로드
    
    Args:
        video: 업로드할 영상 파일 (.mp4)
        
    Returns:
        job_id: 작업 ID
    """
    # 파일 검증
    if not video.filename.endswith(('.mp4', '.avi', '.mov')):
        raise HTTPException(
            status_code=400,
            detail="지원하지 않는 파일 형식입니다. (.mp4, .avi, .mov만 가능)"
        )
    
    # Job ID 생성
    job_id = str(uuid.uuid4())
    
    # 파일 저장
    upload_path = UPLOAD_DIR / f"{job_id}_{video.filename}"
    output_filename = f"{job_id}_processed.mp4"
    output_path = OUTPUT_DIR / output_filename
    
    # 파일 쓰기
    with open(upload_path, "wb") as f:
        content = await video.read()
        f.write(content)
    
    # Job 등록
    job_manager.create_job(job_id, str(output_path))
    
    # 백그라운드 처리 시작
    asyncio.create_task(
        process_video_background(job_id, str(upload_path), str(output_path))
    )
    
    return {
        "job_id": job_id,
        "status": "processing",
        "message": "영상 처리가 시작되었습니다."
    }

@app.get("/api/inside/stream")
def inside_stream():
    """
    내부 카메라(운전자 모니터링) 웹캠 스트림 (MJPEG)
    """
    def frame_generator():
        for frame in generate_inside_frames(camera_index=0):
            ret, buf = cv2.imencode(".jpg", frame)
            if not ret:
                continue
            jpg_bytes = buf.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg_bytes + b"\r\n"
            )

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/inside/status")
def inside_status():
    """
    내부 카메라 상태(피치, 눈 감김 시간, 홍조, 위험도) 조회
    JS에서 폴링해서 카드에 표시하는 용도
    """
    return INSIDE_STATE

@app.post("/api/inside/recalibrate")
def inside_recalibrate():
    """
    내부 카메라 영점 재조절 (키보드 C 누르면 호출)
    """
    request_recalibration()
    return {"status": "ok"}


async def process_video_background(job_id: str, input_path: str, output_path: str):
    """
    백그라운드 영상 처리
    
    Args:
        job_id: 작업 ID
        input_path: 입력 영상 경로
        output_path: 출력 영상 경로
    """
    try:
        processor = VideoProcessor()
        
        # 진행률 콜백
        def progress_callback(percent, sdlp):
            job_manager.update_progress(job_id, percent, sdlp)
        
        # 영상 처리 (동기 함수를 비동기로 실행)
        result = await asyncio.to_thread(
            processor.process_video,
            input_path,
            output_path,
            progress_callback
        )
        
        # 완료
        job_manager.complete_job(job_id, result)
        
    except Exception as e:
        print(f"❌ 영상 처리 실패: {str(e)}")
        import traceback
        traceback.print_exc()
        job_manager.fail_job(job_id, str(e))


@app.get("/api/external/status/{job_id}")
def get_status(job_id: str):
    """
    작업 상태 조회
    
    Args:
        job_id: 작업 ID
        
    Returns:
        작업 상태 정보
    """
    job = job_manager.get_job(job_id)
    
    if not job:
        raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
    
    # 응답 데이터 구성
    response = {
        "job_id": job.job_id,
        "status": job.status,
        "progress": job.progress,
        "sdlp": round(job.sdlp, 3),
        "risk_score": job.risk_score,
        "done": job.status == 'completed',
        "error": job.error
    }
    
    # 완료 시 영상 URL 추가
    if job.status == 'completed' and job.output_path:
        filename = os.path.basename(job.output_path)
        response["result_video_url"] = f"/outputs/{filename}"
        
        # 판정 결과
        if job.risk_score < 30:
            response["verdict"] = "정상 주행"
            response["alert"] = False
        elif job.risk_score < 70:
            response["verdict"] = "음주 의심"
            response["alert"] = True
            response["message"] = "음주운전이 의심됩니다."
        else:
            response["verdict"] = "음주 위험"
            response["alert"] = True
            response["message"] = "음주운전 위험! 즉시 정차하세요."
    
    return response


@app.get("/api/external/download/{job_id}")
def download_video(job_id: str):
    """
    처리된 영상 다운로드
    
    Args:
        job_id: 작업 ID
        
    Returns:
        영상 파일
    """
    job = job_manager.get_job(job_id)
    
    if not job or job.status != 'completed':
        raise HTTPException(status_code=404, detail="완료된 작업이 아닙니다.")
    
    if not os.path.exists(job.output_path):
        raise HTTPException(status_code=404, detail="파일을 찾을 수 없습니다.")
    
    filename = os.path.basename(job.output_path)
    
    return FileResponse(
        path=job.output_path,
        media_type="video/mp4",
        filename=f"processed_{filename}"
    )


# 서버 실행 (127.0.0.1로 변경!)
if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("🚀 SafeDriveAI 서버 시작!")
    print("📍 접속 주소: http://127.0.0.1:8000")
    print("📁 HTML 경로:", ROOT_DIR / "SafeDriveAI.html")
    print("📁 Backend 경로:", CURRENT_DIR)
    print("=" * 60)
    uvicorn.run(app, host="127.0.0.1", port=8000)