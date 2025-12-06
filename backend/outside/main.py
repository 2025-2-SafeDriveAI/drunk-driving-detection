"""
main.py
FastAPI 메인 서버 - 외부 카메라 API (JS 최종 버전 호환)
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import asyncio
import uuid
import os
from pathlib import Path

# ---------------------------------------------------------
# 사용자 모듈 임포트
# ---------------------------------------------------------
from lane_agent import LaneAgentCULane
# from config import * # 필요시 config 변수 사용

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
CURRENT_DIR = Path(__file__).parent 
ROOT_DIR = CURRENT_DIR.parent.parent

# 폴더 생성
UPLOAD_DIR = CURRENT_DIR / "uploads"
OUTPUT_DIR = CURRENT_DIR / "outputs"
MODELS_DIR = CURRENT_DIR / "log" # 모델 파일 폴더 (가정)
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# 정적 파일 서빙
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

# ---------------------------------------------------------
# 전역 변수 및 에이전트 초기화
# ---------------------------------------------------------
# 작업 상태를 저장할 인메모리 딕셔너리 (DB 대용)
jobs = {}

# LaneAgent 초기화 (모델 로드)
# 주의: 'culane_18.pth' 파일이 models 폴더나 지정된 경로에 있어야 합니다.
MODEL_PATH = str(MODELS_DIR / "culane_18.pth") 

# 모델 파일이 없으면 경고 출력 (실행은 되지만 추론 불가)
if not os.path.exists(MODEL_PATH):
    print(f"⚠️ 경고: 모델 파일을 찾을 수 없습니다: {MODEL_PATH}")
    print("   -> config.py나 main.py에서 모델 경로를 확인하세요.")
    # 임시 경로로 설정하거나 예외 처리 필요
    agent = None
else:
    print(f"✅ 모델 로드 중... ({MODEL_PATH})")
    try:
        agent = LaneAgentCULane(model_path=MODEL_PATH, model_type='18')
    except Exception as e:
        print(f"❌ 모델 초기화 실패: {e}")
        agent = None


# ---------------------------------------------------------
# API 엔드포인트
# ---------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def root():
    """루트 엔드포인트 - HTML 파일 서빙"""
    html_path = ROOT_DIR / "SafeDriveAI.html"
    if html_path.exists():
        return html_path.read_text(encoding='utf-8')
    return f"<html><body><h1>SafeDriveAI</h1><p>HTML not found at {html_path}</p></body></html>"

@app.get("/SafeDriveAI.html", response_class=HTMLResponse)
def get_html():
    html_path = ROOT_DIR / "SafeDriveAI.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="HTML file not found")
    return html_path.read_text(encoding='utf-8')

@app.get("/SafeDriveAI.css")
def get_css():
    css_path = ROOT_DIR / "SafeDriveAI.css"
    if not css_path.exists():
        raise HTTPException(status_code=404, detail="CSS file not found")
    return FileResponse(css_path, media_type="text/css")

@app.get("/SafeDriveAI.js")
def get_js():
    js_path = ROOT_DIR / "SafeDriveAI.js"
    if not js_path.exists():
        raise HTTPException(status_code=404, detail="JS file not found")
    return FileResponse(js_path, media_type="application/javascript")

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": agent is not None}


@app.post("/api/external/upload")
async def upload_video(video: UploadFile = File(...)):
    """영상 업로드 및 분석 요청"""
    
    if agent is None:
        raise HTTPException(status_code=500, detail="AI 모델이 로드되지 않았습니다. 서버 로그를 확인하세요.")

    if not video.filename.endswith(('.mp4', '.avi', '.mov')):
        raise HTTPException(status_code=400, detail="지원하지 않는 파일 형식입니다.")
    
    job_id = str(uuid.uuid4())
    
    upload_path = UPLOAD_DIR / f"{job_id}_{video.filename}"
    output_filename = f"{job_id}_processed.mp4"
    output_path = OUTPUT_DIR / output_filename
    
    # 파일 저장
    with open(upload_path, "wb") as f:
        content = await video.read()
        f.write(content)
    
    # jobs 딕셔너리에 초기 상태 등록
    jobs[job_id] = {
        'status': 'queued',
        'progress': 0,
        'current_data': {'sdlp': 0.0, 'risk': 0},
        'result': None,
        'output_path': str(output_path), # 다운로드용 경로 저장
        'error': None
    }
    
    # 백그라운드 처리 시작
    asyncio.create_task(
        run_analysis(job_id, str(upload_path), str(output_path))
    )
    
    return {
        "job_id": job_id,
        "status": "processing",
        "message": "영상 분석이 시작되었습니다."
    }

async def run_analysis(job_id: str, input_path: str, output_path: str):
    """LaneAgent를 사용한 백그라운드 처리 래퍼"""
    try:
        # 동기 함수인 process_video를 비동기 스레드에서 실행
        # lane_agent.py는 status_dict(여기서는 jobs)를 직접 업데이트함
        await asyncio.to_thread(
            agent.process_video, 
            input_path, 
            output_path, 
            job_id, 
            jobs
        )
    except Exception as e:
        print(f"❌ 작업 {job_id} 처리 중 오류: {e}")
        import traceback
        traceback.print_exc()
        jobs[job_id]['status'] = 'error'
        jobs[job_id]['error'] = str(e)


@app.get("/api/external/status/{job_id}")
def get_status(job_id: str):
    """LaneAgent 결과를 JS 클라이언트가 원하는 최상위 포맷으로 변환하여 상태 조회"""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
    
    job = jobs[job_id]
    
    # ⭐ 1. job 딕셔너리에서 SDLP와 Risk Score를 직접 가져옴 (LaneAgent의 업데이트 방식과 일치)
    realtime_sdlp = job.get('sdlp', 0.0) 
    realtime_risk_score = job.get('risk_score', 0)
    
    # 기본 응답 구조 설정
    response = {
        "job_id": job_id,
        "status": job['status'],
        "progress": job.get('progress', 0),
        
        # ⭐ 2. 실시간 SDLP와 Risk Score를 최상위 레벨에 직접 매핑 (JS 호환)
        "sdlp": round(realtime_sdlp, 3), 
        "risk_score": realtime_risk_score,
        
        "done": job['status'] == 'complete',
        "error": job.get('error'),
        "result_video_url": None 
    }
    
    # 완료 시 결과 데이터 매핑 (JS의 showResult 함수가 최종적으로 사용)
    if job['status'] == 'complete' and job.get('result'):
        result = job['result']
        
        # LaneAgent의 최종 결과를 최상위 필드로 사용
        response["result_video_url"] = result.get('video_url')
        response["sdlp"] = round(result['avg_sdlp'], 3) # 최종 SDLP 평균
        response["risk_score"] = result['risk_score'] # 최종 Risk Score
        response["verdict"] = result['verdict'] # 최종 판정 텍스트
        
        # 이전 final_status 로직은 제거하고 LaneAgent가 보낸 최종 데이터 사용
        # (JS가 필요로 할 수 있는 상세 데이터)
        response["detail"] = { 
            "departures": result.get('lane_departures', 0),
            "unstable_count": result.get('unstable_driving_count', 0),
        }


    return response

@app.get("/api/external/download/{job_id}")
def download_video(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
    
    job = jobs[job_id]
    if job['status'] != 'complete':
        raise HTTPException(status_code=400, detail="작업이 완료되지 않았습니다.")
        
    output_path = job.get('output_path')
    if not output_path or not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="파일을 찾을 수 없습니다.")
    
    filename = os.path.basename(output_path)
    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename=f"processed_{filename}"
    )

if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("🚀 SafeDriveAI (LaneAgent ver) 서버 시작!")
    print("📍 접속: http://127.0.0.1:8000")
    print(f"🤖 모델 경로 확인 필요: {MODEL_PATH}")
    print("=" * 60)
    uvicorn.run(app, host="127.0.0.1", port=8000)