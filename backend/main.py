"""
main.py
SafeDriveAI 통합 서버 - 내부 카메라 + 외부 카메라 API
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import asyncio
import uuid
import os
import cv2
import threading
from pathlib import Path

# ============================================
# 외부 카메라 모듈 import
# ============================================
from outside.video_processor import VideoProcessor
from outside.job_manager import JobManager

# ============================================
# 내부 카메라 모듈 import
# ============================================
from inside.main_inside import generate_inside_frames, INSIDE_STATE, request_recalibration


# FastAPI 앱 생성
app = FastAPI(
    title="SafeDriveAI API",
    description="음주운전 감지 시스템 - 내부/외부 카메라 통합 API",
    version="2.0.0"
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 경로 설정
CURRENT_DIR = Path(__file__).parent  # backend 폴더
ROOT_DIR = CURRENT_DIR.parent  # SafeDriveAI 폴더

# 폴더 생성
UPLOAD_DIR = CURRENT_DIR / "uploads"
OUTPUT_DIR = CURRENT_DIR / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# 정적 파일 서빙
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

# Job Manager 인스턴스 (외부 카메라용)
job_manager = JobManager()

# ============================================
# 내부 카메라 스트리밍 관련
# ============================================
inside_generator = None
inside_lock = threading.Lock()


def get_inside_generator():
    """내부 카메라 제너레이터 싱글톤"""
    global inside_generator
    with inside_lock:
        if inside_generator is None:
            inside_generator = generate_inside_frames(camera_index=1)
        return inside_generator


def generate_mjpeg():
    """MJPEG 스트리밍 제너레이터"""
    gen = get_inside_generator()
    try:
        for frame in gen:
            if frame is None:
                continue
            # JPEG 인코딩
            ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ret:
                continue
            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n'
            )
    except GeneratorExit:
        pass


# ============================================
# 정적 파일 엔드포인트
# ============================================
@app.get("/", response_class=HTMLResponse)
def root():
    """루트 - HTML 파일 서빙"""
    html_path = ROOT_DIR / "SafeDriveAI.html"
    if html_path.exists():
        return html_path.read_text(encoding='utf-8')
    return "<h1>SafeDriveAI</h1><p>HTML 파일을 찾을 수 없습니다.</p>"


@app.get("/SafeDriveAI.html", response_class=HTMLResponse)
def get_html():
    html_path = ROOT_DIR / "SafeDriveAI.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="HTML 파일 없음")
    return html_path.read_text(encoding='utf-8')


@app.get("/SafeDriveAI.css")
def get_css():
    css_path = ROOT_DIR / "SafeDriveAI.css"
    if not css_path.exists():
        raise HTTPException(status_code=404, detail="CSS 파일 없음")
    return FileResponse(css_path, media_type="text/css")


@app.get("/SafeDriveAI.js")
def get_js():
    js_path = ROOT_DIR / "SafeDriveAI.js"
    if not js_path.exists():
        raise HTTPException(status_code=404, detail="JS 파일 없음")
    return FileResponse(js_path, media_type="application/javascript")


@app.get("/beep.mp3")
def get_beep():
    beep_path = ROOT_DIR / "beep.mp3"
    if not beep_path.exists():
        raise HTTPException(status_code=404, detail="beep.mp3 파일 없음")
    return FileResponse(beep_path, media_type="audio/mpeg")


@app.get("/health")
def health_check():
    return {"status": "healthy", "version": "2.0.0"}


# ============================================
# 내부 카메라 API (Inside Camera)
# ============================================
@app.get("/api/inside/stream")
def inside_stream():
    """
    내부 카메라 MJPEG 스트리밍
    웹캠에서 실시간으로 프레임을 받아 MJPEG로 전송
    """
    return StreamingResponse(
        generate_mjpeg(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/api/inside/status")
def inside_status():
    """
    내부 카메라 상태 조회
    - pitch: 고개 각도
    - eye_closed_sec: 눈 감은 시간(초)
    - flushed_value: 홍조 값
    - risk_level: NORMAL / SUSPECT / DANGER
    """
    return {
        "pitch": INSIDE_STATE.get("pitch", 0.0),
        "eye_closed_sec": INSIDE_STATE.get("eye_closed_sec", 0.0),
        "flushing_features": INSIDE_STATE.get("flushing_features", {"amp": 0.0, "mean_r": 0.0}), 
        "risk_level": INSIDE_STATE.get("risk_level", "NORMAL")
    }


@app.post("/api/inside/recalibrate")
def inside_recalibrate():
    """
    내부 카메라 영점 재조절
    'C' 키를 누르면 호출됨
    """
    request_recalibration()
    return {"status": "ok", "message": "영점 재조절 요청됨"}


# ============================================
# 외부 카메라 API (Outside Camera)
# ============================================
@app.post("/api/external/upload")
async def upload_video(video: UploadFile = File(...)):
    """
    외부 카메라 영상 업로드
    """
    if not video.filename.endswith(('.mp4', '.avi', '.mov')):
        raise HTTPException(
            status_code=400,
            detail="지원하지 않는 파일 형식입니다. (.mp4, .avi, .mov만 가능)"
        )
    
    job_id = str(uuid.uuid4())
    
    upload_path = UPLOAD_DIR / f"{job_id}_{video.filename}"
    output_filename = f"{job_id}_processed.mp4"
    output_path = OUTPUT_DIR / output_filename
    
    with open(upload_path, "wb") as f:
        content = await video.read()
        f.write(content)
    
    job_manager.create_job(job_id, str(output_path))
    
    asyncio.create_task(
        process_video_background(job_id, str(upload_path), str(output_path))
    )
    
    return {
        "job_id": job_id,
        "status": "processing",
        "message": "영상 처리가 시작되었습니다."
    }


async def process_video_background(job_id: str, input_path: str, output_path: str):
    """백그라운드 영상 처리"""
    try:
        processor = VideoProcessor()
        
        def progress_callback(percent, sdlp):
            job_manager.update_progress(job_id, percent, sdlp)
        
        result = await asyncio.to_thread(
            processor.process_video,
            input_path,
            output_path,
            progress_callback
        )
        
        job_manager.complete_job(job_id, result)
        
    except Exception as e:
        print(f"❌ 영상 처리 실패: {str(e)}")
        import traceback
        traceback.print_exc()
        job_manager.fail_job(job_id, str(e))


@app.get("/api/external/status/{job_id}")
def get_status(job_id: str):
    """작업 상태 조회"""
    job = job_manager.get_job(job_id)
    
    if not job:
        raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
    
    response = {
        "job_id": job.job_id,
        "status": job.status,
        "progress": job.progress,
        "sdlp": round(job.sdlp, 3),
        "risk_score": job.risk_score,
        "done": job.status == 'completed',
        "error": job.error
    }
    
    if job.status == 'completed' and job.output_path:
        filename = os.path.basename(job.output_path)
        response["result_video_url"] = f"/outputs/{filename}"
        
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
    """처리된 영상 다운로드"""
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


# ============================================
# 서버 실행
# ============================================
if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("🚀 SafeDriveAI 통합 서버 시작!")
    print("📍 접속 주소: http://127.0.0.1:8000")
    print("📁 ROOT 경로:", ROOT_DIR)
    print("📁 Backend 경로:", CURRENT_DIR)
    print("=" * 60)
    print("📹 내부 카메라: /api/inside/stream")
    print("🚗 외부 카메라: /api/external/upload")
    print("=" * 60)
    uvicorn.run(app, host="127.0.0.1", port=8000)
