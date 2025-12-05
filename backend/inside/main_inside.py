import cv2
import time
import numpy as np

from backend.inside.core.camera import Camera
from backend.inside.core.face_mesh import FaceMeshExtractor
from backend.inside.core.types import FaceMeshResult
from backend.inside.dropping.drop_detector import HeadDropDetector
from backend.inside.dropping.risk_analyzer import RiskAnalyzer
from backend.inside.eye_tracking.eye_tracking import EyeClosureDetector


DISPLAY_ALPHA = 0.1
INSIDE_STATE = {
    "pitch": 0.0,
    "eye_closed_sec": 0.0,
    "flushed_value": 0.0,
    "risk_level": "NORMAL",
}



# ========== NEW PITCH (EYE→CHIN vertical difference) ==========
def compute_pitch(face_res: FaceMeshResult) -> float:
    """
    Pitch definition:
      - 0: 정면
      - +: head down (nodding)
      - -: head up

    face_res.landmarks 는 (N, 3) ndarray, (x, y, z) in pixels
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


def generate_inside_frames(camera_index: int = 0):
    """
    FastAPI에서 사용할 웹캠 프레임 제너레이터.
    처리된 frame (BGR)을 계속 yield 해준다.
    오버레이(텍스트, 선 등)는 전혀 그리지 않는다.
    """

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

    zero_pitch = None
    zero_yaw = None
    zero_roll = None

    last_t = None
    last_pitch = None
    last_yaw = None

    disp_pitch = None
    disp_yaw = None
    disp_drop = None

    last_risk_level = "NORMAL"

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

            # ----- 초기 캘리브레이션 -----
            if zero_pitch is None:
                zero_pitch = pitch_deg
                zero_yaw = yaw_deg
                zero_roll = roll_deg
                print("[Init calib] pitch=%.2f yaw=%.2f" % (zero_pitch, zero_yaw))

            pitch_rel = zero_pitch - pitch_deg   # head down (+)
            yaw_rel = yaw_deg - zero_yaw
            roll_rel = roll_deg - zero_roll

            # ----- 속도 계산 -----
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

            # ----- 위험도 분석 -----
            risk_analyzer.update(
                t=t,
                pitch_rel=pitch_rel,
                yaw_rel=yaw_rel,
                roll_rel=roll_rel,
                vel_pitch=vel_pitch,
                vel_yaw=vel_yaw,
                drop_event=drop_event
            )
            risk_level, feats = risk_analyzer.evaluate(t)
            if risk_level is not None:
                last_risk_level = risk_level

            # ----- 눈 감김 분석 -----
            eye_result = eye_detector.update(t, face_res)
            if eye_result["drowsy"] and last_risk_level != "WARNING":
                last_risk_level = "WARNING"

            # ----- 스무딩 (나중에 상태 API에서 쓸 수 있음) -----
            if disp_pitch is None:
                disp_pitch = pitch_rel
                disp_yaw = yaw_rel
                disp_drop = drop_val
            else:
                disp_pitch = (1 - DISPLAY_ALPHA) * disp_pitch + DISPLAY_ALPHA * pitch_rel
                disp_yaw   = (1 - DISPLAY_ALPHA) * disp_yaw   + DISPLAY_ALPHA * yaw_rel
                disp_drop  = (1 - DISPLAY_ALPHA) * disp_drop  + DISPLAY_ALPHA * drop_val

            # 🔹 내부 상태 전역 변수 업데이트 (status API에서 사용)
            # 졸음/홍조/고개 떨어짐 룰은 나중에 더 정교하게 바꿀 수 있음
            eye_closed = eye_result["drowsy"]           # 2초 이상 감김
            flushed = False                             # 아직 홍조 탐지 없으니 일단 False
            head_drop = drop_event                      # 간단히 drop_event 사용

            if head_drop:
                risk_level = "DANGER"
            elif eye_closed and flushed:
                risk_level = "DANGER"
            elif eye_closed or flushed:
                risk_level = "SUSPECT"
            else:
                risk_level = "NORMAL"

            INSIDE_STATE["pitch"] = float(disp_pitch)
            INSIDE_STATE["eye_closed_sec"] = float(eye_result["closed_duration"])
            INSIDE_STATE["flushed_value"] = 1.0 if flushed else 0.0
            INSIDE_STATE["risk_level"] = risk_level

            # 최종 프레임 반환
            yield frame

    finally:
        camera.release()
        cv2.destroyAllWindows()


# 기존처럼 로컬에서만 테스트하고 싶을 때 사용
def main():
    for frame in generate_inside_frames():
        cv2.imshow("Driver Monitor (Inside)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
