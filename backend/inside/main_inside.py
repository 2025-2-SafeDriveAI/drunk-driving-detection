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
    window_name = "Driver Monitor (Inside)"

    try:
        while True:
            ok, frame_info = camera.read()
            if not ok or frame_info is None:
                print("Camera read error")
                break

            frame = frame_info.frame
            t = time.time() - t0
            h, w = frame.shape[:2]

            face_res = face_mesh.process(frame)

            if face_res is None:
                cv2.putText(frame, "No face detected", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(frame, "Press 'q' to quit", (20, h - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                # 웹 스트림에서도 그냥 이 프레임을 보냄
                yield frame
                continue

            pitch_deg = compute_pitch(face_res)
            yaw_deg, roll_deg = compute_yaw_roll(face_res)

            if zero_pitch is None:
                zero_pitch = pitch_deg
                zero_yaw = yaw_deg
                zero_roll = roll_deg
                print("[Init calib] pitch=%.2f yaw=%.2f" % (zero_pitch, zero_yaw))

            pitch_rel = zero_pitch - pitch_deg
            yaw_rel = yaw_deg - zero_yaw
            roll_rel = roll_deg - zero_roll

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

            drop_event, drop_val, ema_p, base_p, drop_state = \
                drop_detector.update(pitch_rel, t)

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

            eye_result = eye_detector.update(t, frame, face_res)
            if eye_result["drowsy"] and last_risk_level != "WARNING":
                last_risk_level = "WARNING"

            if disp_pitch is None:
                disp_pitch = pitch_rel
                disp_yaw = yaw_rel
                disp_drop = drop_val
            else:
                disp_pitch = (1 - DISPLAY_ALPHA) * disp_pitch + DISPLAY_ALPHA * pitch_rel
                disp_yaw   = (1 - DISPLAY_ALPHA) * disp_yaw   + DISPLAY_ALPHA * yaw_rel
                disp_drop  = (1 - DISPLAY_ALPHA) * disp_drop  + DISPLAY_ALPHA * drop_val

            cv2.putText(frame, f"Pitch: {disp_pitch:5.1f} deg", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Yaw:   {disp_yaw:5.1f} deg", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            cv2.putText(frame, f"State: {drop_state}", (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.putText(frame, f"Drop:  {disp_drop:4.1f}", (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)

            if last_risk_level in ("CAUTION", "WARNING"):
                color = (0, 255, 255) if last_risk_level == "CAUTION" else (0, 0, 255)
                cv2.putText(frame, f"RISK: {last_risk_level}", (20, 170),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

            # 여기서는 'c' 키를 받을 수 없으니, 웹 스트림에서는 재칼리브는 나중에 API로 빼도 됨

            # 최종 프레임 반환 (BGR)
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
