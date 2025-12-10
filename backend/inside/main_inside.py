"""
main_inside.py
내부 카메라 처리 - 얼굴 인식, 눈 감김, 홍조 감지
"""

import cv2
import time
import numpy as np

# 상대 경로 import (backend/inside/ 기준)
from .core.camera import Camera
from .core.face_mesh import FaceMeshExtractor
from .core.types import FaceMeshResult
from .dropping.drop_detector import HeadDropDetector
from .dropping.risk_analyzer import RiskAnalyzer
from .eye_tracking.eye_tracking import EyeClosureDetector
from .flush.realtime_flushing import FlushingDetector


DISPLAY_ALPHA = 0.1
INSIDE_STATE = {
     "pitch": 0.0,
     "eye_closed_sec": 0.0,
     "flushing_features": {
        "amp": 0.0,
        "mean_r": 0.0
    },"risk_level": "NORMAL",
}

RECALIB_REQUEST = True


# ========== NEW PITCH (EYE→CHIN vertical difference) ==========
def compute_pitch(face_res: FaceMeshResult) -> float:
    """
    Pitch definition:
      - 0: 정면
      - +: head down (nodding)
      - -: head up
    """
    lms = face_res.landmarks

    eye_ids = [33, 133, 362, 263]
    y_eye = np.mean(lms[eye_ids, 1])

    y_fore = lms[10, 1]
    y_chin = lms[152, 1]

    dy = (y_chin - y_eye)
    face_h = (y_chin - y_fore)

    if face_h < 1:
        return 0.0

    pitch = (dy / face_h) * 300.0
    return float(pitch)


# ========== yaw / roll helpers ==========
def compute_yaw_roll(face_res: FaceMeshResult) -> tuple[float, float]:
    pts = face_res.landmarks  # (N, 3)  x,y: pixel 좌표, z: depth

    EYE_IDS = [33, 133, 362, 263]
    eye_pts = pts[EYE_IDS]
    eye_center = eye_pts.mean(axis=0)

    CHEEK_LEFT = 234
    CHEEK_RIGHT = 454
    p_cheek_l = pts[CHEEK_LEFT]
    p_cheek_r = pts[CHEEK_RIGHT]

    # Yaw (left / right)
    d_l = np.linalg.norm(p_cheek_l[:2] - eye_center[:2])
    d_r = np.linalg.norm(p_cheek_r[:2] - eye_center[:2])
    if d_l + d_r < 1e-6:
        yaw = 0.0
    else:
        yaw = ((d_r - d_l) / (d_r + d_l)) * 40.0  # approx ±40deg

    # Roll (tilt)
    left_eye = eye_pts[:2].mean(axis=0)
    right_eye = eye_pts[2:].mean(axis=0)
    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]
    roll = float(np.degrees(np.arctan2(dy, dx)))

    return float(yaw), roll


def request_recalibration():
    """외부(FastAPI)에서 호출해서 다음 프레임에서 영점 재조절되도록 하는 함수"""
    global RECALIB_REQUEST
    RECALIB_REQUEST = True


def generate_inside_frames(camera_index: int = 0):
    camera = Camera(index=camera_index)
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
    zero_pitch = None
    zero_yaw = None
    zero_roll = None

    last_t = None
    last_pitch = None
    last_yaw = None

    disp_pitch = None
    disp_yaw = None
    disp_drop = None

    # RiskAnalyzer 내부 레벨
    last_risk_level = "NORMAL"

    # 🔹 flush 상태 저장용
    last_flushed_value = False
    last_flush_features = flush_detector.get_features()  # 초기값

    # 🔹 head-drop 2초 판별용 상태
    stable_start = None
    is_stable = False

    t0 = time.time()

    try:
        while True:
            ok, frame_info = camera.read()
            if not ok or frame_info is None:
                print("Camera read error")
                break

            frame = frame_info.frame
            t = time.time() - t0

            face_res = face_mesh.process(frame)

            if face_res is None:
                # 얼굴이 없는 경우에도 프레임은 그대로 스트림으로 보냄
                yield frame
                continue

            # ----- 각도 계산 -----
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

            # ----- 드롭 탐지 -----
            drop_event, drop_val, ema_p, base_p, drop_state = \
                drop_detector.update(pitch_rel, t)

            # ---- 안정적인 head-drop 감지 -----
            DROP_THRESHOLD = 4.0           
            RECOVER_THRESHOLD = 2.5        
            ENTER_STABLE_TIME = 0.3        
            REQUIRED_DROP_TIME = 2.0     
            is_low = pitch_rel > DROP_THRESHOLD

            if is_low:
                if stable_start is None:
                    stable_start = t
                if (t - stable_start) >= ENTER_STABLE_TIME:
                    is_stable = True
            else:
                if pitch_rel < RECOVER_THRESHOLD:
                    stable_start = None
                    is_stable = False

            if is_stable and stable_start is not None:
                is_drop = (t - stable_start) >= REQUIRED_DROP_TIME
            else:
                is_drop = False

            # ----- RiskAnalyzer -----
            risk_analyzer.update(
                t=t,
                pitch_rel=pitch_rel,
                yaw_rel=yaw_rel,
                roll_rel=roll_rel,
                vel_pitch=vel_pitch,
                vel_yaw=vel_yaw,
                drop_event=drop_event
            )
            ra_level, feats = risk_analyzer.evaluate(t)
            if ra_level is not None:
                last_risk_level = ra_level

            # ----- 눈 감김 분석 -----
            eye_result = eye_detector.update(t, face_res)
            eye_closed = eye_result["drowsy"]     # 2초 이상 감김 기준

            # ----- FLUSH(홍조) 분석 -----
            last_flush_features = flush_detector.get_features()
            flush_result = flush_detector.process(frame)

            if flush_result is not None:
                last_flushed_value = flush_result

            flushed = last_flushed_value  # 최신 불리언 상태

            # ----- 스무딩 -----
            if disp_pitch is None:
                disp_pitch = pitch_rel
                disp_yaw = yaw_rel
                disp_drop = drop_val
            else:
                disp_pitch = (1 - DISPLAY_ALPHA) * disp_pitch + DISPLAY_ALPHA * pitch_rel
                disp_yaw   = (1 - DISPLAY_ALPHA) * disp_yaw   + DISPLAY_ALPHA * yaw_rel
                disp_drop  = (1 - DISPLAY_ALPHA) * disp_drop  + DISPLAY_ALPHA * drop_val

            # ==========================
            #   최종 위험도 룰
            # ==========================
            if is_drop:
                final_risk = "DANGER"
            elif eye_closed and flushed:
                final_risk = "DANGER"
            elif eye_closed or flushed:
                final_risk = "SUSPECT"
            else:
                final_risk = "NORMAL"

            # ----- 상태 API로 전달할 값 업데이트 -----
            INSIDE_STATE["pitch"] = float(disp_pitch) 
            INSIDE_STATE["eye_closed_sec"] = float(eye_result["closed_duration"])
            INSIDE_STATE["risk_level"] = final_risk

            INSIDE_STATE["flushing_features"]["amp"] = float(last_flush_features["amp"])
            INSIDE_STATE["flushing_features"]["mean_r"] = float(last_flush_features["mean_r"])

            # 최종 프레임 반환
            yield frame

    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    for frame in generate_inside_frames():
        cv2.imshow("Driver Monitor (Inside)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
