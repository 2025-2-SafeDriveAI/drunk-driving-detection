from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import uuid
import threading
import webbrowser
import time
from video_processor import VideoProcessor

app = FastAPI(title="SafeDriveAI Backend")

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 디렉토리 설정
UPLOAD_FOLDER = '../uploads'
OUTPUT_FOLDER = '../outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# 작업 상태 관리
jobs = {}

# VideoProcessor 인스턴스 (싱글톤)
video_processor = None


def get_processor():
    """VideoProcessor 싱글톤 인스턴스 반환"""
    global video_processor
    if video_processor is None:
        print("Creating VideoProcessor instance...")
        video_processor = VideoProcessor()
    return video_processor


def process_video_async(job_id: str, input_path: str, output_path: str):
    """비동기로 영상 처리"""
    try:
        jobs[job_id]['status'] = 'processing'
        jobs[job_id]['progress'] = 0
        
        def update_progress(progress):
            jobs[job_id]['progress'] = progress
        
        processor = get_processor()
        result = processor.process_video(input_path, output_path, update_progress)
        
        jobs[job_id]['status'] = 'done'
        jobs[job_id]['progress'] = 100
        jobs[job_id]['result'] = result
        
    except Exception as e:
        print(f"Error processing video: {e}")
        jobs[job_id]['status'] = 'error'
        jobs[job_id]['error'] = str(e)


@app.post("/api/process")
async def upload_and_process(video: UploadFile = File(...)):
    """영상 업로드 및 처리 시작"""
    if not video.filename:
        raise HTTPException(status_code=400, detail="Empty filename")
    
    job_id = str(uuid.uuid4())
    
    input_filename = f"{job_id}_input.mp4"
    output_filename = f"{job_id}_output.mp4"
    
    input_path = os.path.join(UPLOAD_FOLDER, input_filename)
    output_path = os.path.join(OUTPUT_FOLDER, output_filename)
    
    with open(input_path, "wb") as f:
        content = await video.read()
        f.write(content)
    
    jobs[job_id] = {
        'status': 'queued',
        'input_path': input_path,
        'output_path': output_path,
        'progress': 0
    }
    
    thread = threading.Thread(
        target=process_video_async,
        args=(job_id, input_path, output_path)
    )
    thread.daemon = True
    thread.start()
    
    print(f"Job {job_id} created and processing started")
    
    return {'job_id': job_id, 'message': 'Video processing started'}


@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    """작업 상태 조회"""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    status = job['status']
    
    response = {
        'status': status,
        'progress': job.get('progress', 0),
        'done': (status == 'done')
    }
    
    if status == 'error':
        response['error'] = job.get('error', 'Unknown error')
    
    return response


@app.get("/api/result/{job_id}")
async def get_result(job_id: str):
    """처리된 영상 파일 반환"""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    
    if job['status'] != 'done':
        raise HTTPException(status_code=400, detail="Job not completed yet")
    
    output_path = job['output_path']
    
    if not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="Output file not found")
    
    return FileResponse(
        output_path,
        media_type='video/mp4',
        filename=os.path.basename(output_path)
    )


@app.get("/api/verdict/{job_id}")
async def get_verdict(job_id: str):
    """최종 판별 결과 조회"""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    
    if job['status'] != 'done':
        raise HTTPException(status_code=400, detail="Job not completed yet")
    
    result = job.get('result', {})
    final_verdict = result.get('final_verdict', {})
    
    return final_verdict


@app.get("/health")
async def health_check():
    """서버 상태 확인"""
    return {'status': 'ok', 'message': 'SafeDriveAI Backend is running'}


@app.get("/")
async def root():
    """루트 경로"""
    return {
        'name': 'SafeDriveAI Backend',
        'version': '1.0.0',
        'status': 'running',
        'docs': '/docs'
    }


def open_browser():
    """서버 시작 후 브라우저 자동 실행"""
    time.sleep(1.5)  # 서버가 완전히 시작될 때까지 대기
    
    # HTML 파일 경로
    html_path = os.path.abspath('../SafeDriveAI.html')
    
    if os.path.exists(html_path):
        print(f"\n🌐 Opening browser: {html_path}\n")
        webbrowser.open(f'file://{html_path}')
    else:
        print(f"\n⚠️ HTML file not found: {html_path}")
        print("Please open SafeDriveAI.html manually.\n")


if __name__ == '__main__':
    import uvicorn
    
    print("=" * 60)
    print("SafeDriveAI Backend Server (FastAPI)")
    print("=" * 60)
    print("Initializing...")
    print("Backend API: http://127.0.0.1:8000")
    print("API Docs: http://127.0.0.1:8000/docs")
    print("=" * 60)
    
    # 백그라운드에서 브라우저 자동 실행
    browser_thread = threading.Thread(target=open_browser, daemon=True)
    browser_thread.start()
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )