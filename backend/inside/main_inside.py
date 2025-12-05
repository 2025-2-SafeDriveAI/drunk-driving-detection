import cv2
import time
import numpy as np

# from backend.inside.core.camera import Camera
from backend.inside.core.face_mesh import FaceMeshExtractor
from backend.inside.core.types import FaceMeshResult
from backend.inside.dropping.drop_detector import HeadDropDetector
from backend.inside.dropping.risk_analyzer import RiskAnalyzer
from backend.inside.eye_tracking.eye_tracking import EyeClosureDetector
from backend.inside.flush.realtime_flushing import FlushingDetector


DISPLAY_ALPHA = 0.1
INSIDE_STATE = {
    "pitch": 0.0,
    "eye_closed_sec": 0.0,
    "flushed_value": 0.0,
    "risk_level": "NORMAL",
}

RECALIB_REQUEST = True

# --------------------------------
# PITCH 계산
# --------------------------------
def compute_pitch(face_res: FaceMeshResult) -> float:
    lms = face_res.landmarks
    eye_ids = [33, 133, 362, 263]
    y_eye = np.mean(lms[eye_ids, 1])
    y_fore = lms[10, 1]
    y_chin = lms[152, 1]
    dy = y_chin - y_eye
    face_h = y_chin - y_fore
    if face_h < 1:
        return 0.0
    return float((dy / face_h) * 300.0)


def compute_yaw_roll(face_res: FaceMeshResult):
    pts = face_res.landmarks
    EYE_IDS = [33, 133, 362, 263]
    eye_center = pts[EYE_IDS].mean(axis=0)

    CHEEK_LEFT, CHEEK_RIGHT = 234, 454
    d_l = np.linalg.norm(pts[CHEEK_LEFT][:2] - eye_center[:2])
    d_r = np.linalg.norm(pts[CHEEK_RIGHT][:2] - eye_center[:2])
    yaw = 0.0 if (d_l + d_r) < 1e-6 else ((d_r - d_l) / (d_r + d_l)) * 40.0

    left_eye = pts[EYE_IDS[:2]].mean(axis=0)
    # 📌 오타 수정: EYY_IDS -> EYE_IDS
    right_eye = pts[EYE_IDS[2:]].mean(axis=0)
    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]
    roll = float(np.degrees(np.arctan2(dy, dx)))

    return float(yaw), roll

def request_recalibration():
    """외부(FastAPI)에서 호출해서 다음 프레임에서 영점 재조절되도록 하는 함수"""
    global RECALIB_REQUEST
    RECALIB_REQUEST = True

# ======================================================
# 🔥 내부 프레임 생성기 — flush는 5초마다 한번만 업데이트됨
# ======================================================
def generate_inside_frames(camera_index: int = 1): 

    # cv2.VideoCapture 직접 사용 (기존 Camera 클래스 대신)
    camera = cv2.VideoCapture(camera_index)
    
    if not camera.isOpened():
        print(f"🚨🚨 카메라 인덱스 {camera_index}번을 열 수 없습니다! (isOpened=False) 🚨🚨")
        
        if camera_index == 1:
            print("🚨🚨 1번 실패! 0번 인덱스로 재시도합니다. 🚨🚨")
            camera.release()
            camera = cv2.VideoCapture(0)
            camera_index = 0
            if not camera.isOpened():
                print(f"🚨🚨 카메라 인덱스 0번도 열 수 없습니다! 🚨🚨")
                
                while True:
                    yield np.zeros((480, 640, 3), dtype=np.uint8)
                    time.sleep(0.1)
            else:
                print(f"✅✅ 카메라 인덱스 0번이 성공적으로 열렸습니다! 프레임 읽기를 시작합니다. ✅✅")
        else:
             while True:
                yield np.zeros((480, 640, 3), dtype=np.uint8)
                time.sleep(0.1)
    else:
        print(f"✅✅ 카메라 인덱스 {camera_index}번이 성공적으로 열렸습니다! 프레임 읽기를 시작합니다. ✅✅")


    face_mesh = FaceMeshExtractor()

    drop_detector = HeadDropDetector()
    risk_analyzer = RiskAnalyzer(
        window_sec=8.0,
        eval_interval=0.5,
        normal_pitch_deg=5.0,
        normal_yaw_deg=10.0,
    )

    eye_detector = EyeClosureDetector(
        ear_threshold=0.23,
        closed_threshold_sec=2.0
    )

    flush_detector = FlushingDetector()

    zero_pitch = zero_yaw = zero_roll = None
    last_t = last_pitch = last_yaw = None

    last_flushed_value = False  # ⭐ 불리언 판정 저장용
    
    # 🔥 추가: 특징 딕셔너리 초기화
    last_flush_features = flush_detector.get_features() 
    disp_pitch = None
    disp_yaw = None
    disp_drop = None

    # RiskAnalyzer 내부 레벨 (참고용)
    last_risk_level = "NORMAL"

    t0 = time.time()

    try:
        while True:
            ok, frame = camera.read()
            
            if not ok:
                yield np.zeros((480, 640, 3), dtype=np.uint8) 
                time.sleep(0.01)
                continue
            
            t = time.time() - t0

            face_res = face_mesh.process(frame) # frame 사용
            
            # Flush 특징 값은 매 프레임 업데이트가 아닌, 150프레임마다만 업데이트됩니다.
            # 하지만 get_features는 스무딩된 에러 값을 항상 반환합니다.
            last_flush_features = flush_detector.get_features()

            if face_res is None:
                # 얼굴이 없을 때 기본 값 설정
                risk = "NORMAL"
                pitch_rel = 0.0
                yaw_rel = 0.0
                flushed = False
                eye_result = {"closed_duration": 0.0, "drowsy": False}
                drop_event = False
                
                # Update INSIDE_STATE with default values
                INSIDE_STATE["pitch"] = 0.0
                INSIDE_STATE["eye_closed_sec"] = 0.0
                INSIDE_STATE["flushed_value"] = 0.0 
                INSIDE_STATE["risk_level"] = "NORMAL"
                
            else:
                pitch_deg = compute_pitch(face_res)
                yaw_deg, roll_deg = compute_yaw_roll(face_res)

            global RECALIB_REQUEST
            if RECALIB_REQUEST:
                RECALIB_REQUEST = False
                zero_pitch = pitch_deg
                zero_yaw = yaw_deg
                zero_roll = roll_deg
                drop_detector.reset()
                print("[Inside] Recalibrated: pitch=%.2f yaw=%.2f" % (zero_pitch, zero_yaw))

            # ----- 캘리브레이션 & 상대각 -----
            if zero_pitch is None:
                zero_pitch = pitch_deg
                zero_yaw = yaw_deg
                zero_roll = roll_deg
                print("[Init calib] pitch=%.2f yaw=%.2f" % (zero_pitch, zero_yaw))

            pitch_rel = zero_pitch - pitch_deg
            yaw_rel = yaw_deg - zero_yaw
            roll_rel = roll_deg - zero_roll

            # ----- 속도 -----
            if last_t is None:
                vel_pitch = 0.0
                vel_yaw = 0.0
            else:
                dt = max(1e-3, t - last_t)
                vel_pitch = (pitch_rel - last_pitch) / dt
                vel_yaw = (yaw_rel - last_yaw) / dt

                last_t = t
                last_pitch = pitch_rel
                last_yaw = yaw_rel

                # Drop detection
                drop_event, drop_val, _, _, _ = drop_detector.update(pitch_rel, t)

                # Eye closure
                eye_result = eye_detector.update(t, face_res)

                # 🔥 FLUSH (5초마다 1번 업데이트)
                flush_result = flush_detector.process(frame)
                
                if flush_result is not None:       # 새 불리언 결과 도착 (150프레임마다)
                    last_flushed_value = flush_result
                    
                    # 🔥 콘솔에 한 줄로 결과 출력 (150프레임마다)
                    amp = last_flush_features["amp"]
                    mean_r = last_flush_features["mean_r"]
                    smooth_err = last_flush_features["smooth_err"]
                    threshold = last_flush_features["threshold"]
                    
                    # 📌 Amp, MeanR, Flushed 결과 출력
                    status = "True" if last_flushed_value else "False"
                    print(f"🔥 [FLUSH DEBUG] Amp={amp:.3f}, MeanR={mean_r:.1f}, Flushed={status} (Err: {smooth_err:.4f}, TH: {threshold:.4f})")
                
                flushed = last_flushed_value        # 최신 불리언값 유지

                # Update risk analyzer
                risk_analyzer.update(
                    t=t,
                    pitch_rel=pitch_rel,
                    yaw_rel=yaw_rel,
                    roll_rel=roll_rel,
                    vel_pitch=vel_pitch,
                    vel_yaw=vel_yaw,
                    drop_event=drop_event
                )

                base_risk, _ = risk_analyzer.evaluate(t)

                # Final risk rule
                eye_closed = eye_result["drowsy"]

                if drop_event:
                    risk = "DANGER"
                elif eye_closed and flushed:
                    risk = "DANGER"
                elif eye_closed or flushed:
                    risk = "SUSPECT"
                else:
                    risk = "NORMAL"
            
                INSIDE_STATE["pitch"] = float(pitch_rel)
                INSIDE_STATE["eye_closed_sec"] = float(eye_result["closed_duration"])
                # 📌 복원 오차 값 (연속적인 값) 저장
                INSIDE_STATE["flushed_value"] = float(last_flush_features["smooth_err"]) 
                INSIDE_STATE["risk_level"] = risk

            yield frame

    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    print("📸 Running inside-monitor test...")
    for frame in generate_inside_frames():
        # cv2.imshow("Driver Monitor (Inside)", frame) 
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()