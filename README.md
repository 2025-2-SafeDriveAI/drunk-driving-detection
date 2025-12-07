# SafeDriveAI 통합 프로젝트

음주·졸음 운전 탐지 시스템 - 내부 카메라 + 외부 카메라 통합 버전

## 📁 디렉토리 구조

```
SafeDriveAI/
├── SafeDriveAI.html     # 메인 HTML
├── SafeDriveAI.css      # 스타일
├── SafeDriveAI.js       # 프론트엔드 JS
├── beep.mp3             # 경고음
└── backend/
    ├── main.py          # ⭐ 통합 서버 (이것만 실행!)
    ├── requirements.txt # 의존성
    ├── uploads/         # 업로드 파일 저장
    ├── outputs/         # 처리된 영상 저장
    ├── inside/          # 내부 카메라 모듈
    │   ├── main_inside.py
    │   ├── core/
    │   │   ├── camera.py
    │   │   ├── face_mesh.py
    │   │   └── types.py
    │   ├── dropping/
    │   │   ├── drop_detector.py
    │   │   └── risk_analyzer.py
    │   ├── eye_tracking/
    │   │   ├── eye_tracking.py
    │   │   └── utils.py
    │   └── flush/
    │       ├── realtime_flushing.py
    │       ├── rppg_extractor.py
    │       ├── rppg_face.py
    │       ├── oneclass_autoencoder.py
    │       └── models/  ← 모델 파일 넣기!
    └── outside/         # 외부 카메라 모듈
        ├── lane_detector.py
        ├── lane_visualizer.py
        ├── video_processor.py
        └── job_manager.py
```

## 🚀 실행 방법

### 1. 의존성 설치
```bash
cd SafeDriveAI/backend
pip install -r requirements.txt
```

### 2. 모델 파일 복사 (중요!)
`backend/inside/flush/models/` 폴더에 다음 파일들을 넣으세요:
- `autoencoder_scaler.npz`
- `autoencoder_error_stats.npz`
- `autoencoder_flushing.pt`

### 3. 서버 실행
```bash
cd SafeDriveAI/backend
python main.py
```

### 4. 브라우저 접속
```
http://127.0.0.1:8000
```

## 🎮 사용 방법

### 내부 카메라 (왼쪽 패널)
- 웹캠이 자동으로 연결됩니다
- **C 키**: 영점 재조절 (정면 기준점 재설정)
- 실시간으로 pitch, 눈 감은 시간, 홍조 수치가 표시됩니다

### 외부 카메라 (오른쪽 패널)
- 주행 영상(.mp4)을 업로드하세요
- 차선 이탈 분석(SDLP) 결과가 표시됩니다
- 위험 감지 시 경고음 + 음성 알림이 재생됩니다

## 📡 API 엔드포인트

### 내부 카메라
- `GET /api/inside/stream` - MJPEG 스트림
- `GET /api/inside/status` - 상태 JSON
- `POST /api/inside/recalibrate` - 영점 재조절

### 외부 카메라
- `POST /api/external/upload` - 영상 업로드
- `GET /api/external/status/{job_id}` - 처리 상태
- `GET /api/external/download/{job_id}` - 결과 다운로드

## ⚠️ 주의사항

1. **웹캠 권한**: 브라우저에서 웹캠 권한을 허용해야 합니다
2. **Windows**: CAP_DSHOW 백엔드를 사용합니다
3. **모델 파일**: flush 분석을 위해 모델 파일이 필요합니다
