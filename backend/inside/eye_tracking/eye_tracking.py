import numpy as np
import cv2
import time

from . import utils

# EAR 계산에 사용할 6개 랜드마크 (MediaPipe FaceMesh 인덱스)
EAR_RIGHT = [33, 159, 158, 133, 153, 145]   # 오른쪽 눈
EAR_LEFT  = [362, 385, 386, 263, 374, 380]  # 왼쪽 눈


def eye_aspect_ratio(landmarks: np.ndarray, indices: list[int]) -> float:
    """
    landmarks: (N,3) ndarray, 각 행은 (x,y,z) 픽셀 좌표
    indices: EAR_RIGHT 또는 EAR_LEFT 인덱스 리스트
    return: EAR 값 (float)
    """
    # (x,y,z) 중 x,y만 사용
    pts = landmarks[indices, :2]  # shape: (6,2)

    # p1, p2, p3, p4, p5, p6 순서라고 가정
    (x1, y1) = pts[0]  # 양 끝 가로 (p1)
    (x4, y4) = pts[3]  # 양 끝 가로 (p4)
    (x2, y2) = pts[1]  # 위/아래 (p2)
    (x6, y6) = pts[5]  # 위/아래 (p6)
    (x3, y3) = pts[2]  # 위/아래 (p3)
    (x5, y5) = pts[4]  # 위/아래 (p5)

    def dist(a, b):
        return np.linalg.norm(np.array(a) - np.array(b))

    vert1 = dist((x2, y2), (x6, y6))
    vert2 = dist((x3, y3), (x5, y5))
    horiz = dist((x1, y1), (x4, y4))

    if horiz == 0:
        return 0.0

    ear = (vert1 + vert2) / (2.0 * horiz)
    return float(ear)

class EyeClosureDetector:
    """
    EAR(Eye Aspect Ratio)을 이용해서 눈 감김 / 졸림 상태를 감지하는 클래스.
    화면 그리기는 하지 않고, 상태 값만 반환한다.
    """
    def __init__(
        self,
        ear_threshold: float = 0.23,       # EAR 이 이 값 아래면 "감음"으로 판단
        closed_threshold_sec: float = 2.0  # 이 시간 이상 연속으로 감으면 졸림
    ):
        self.ear_threshold = ear_threshold
        self.closed_threshold_sec = closed_threshold_sec

        self.closed_start: float | None = None

    def update(self, t: float, face_res) -> dict:
        """
        t: 현재 시각 (main_inside에서 사용하는 t와 동일 단위)
        face_res: FaceMeshResult (core.types.FaceMeshResult)
        """
        landmarks = face_res.landmarks  # (N,3)

        # ===== EAR 계산 =====
        ear_right = eye_aspect_ratio(landmarks, EAR_RIGHT)
        ear_left  = eye_aspect_ratio(landmarks, EAR_LEFT)
        ear_avg   = (ear_right + ear_left) / 2.0

        # 눈 감김 여부 boolean
        is_closed = ear_avg < self.ear_threshold

        # ===== 감긴 시간 누적 =====
        if is_closed:
            if self.closed_start is None:
                self.closed_start = t
            closed_duration = t - self.closed_start
        else:
            closed_duration = 0.0
            self.closed_start = None

        # 졸림 상태: 일정 시간 이상 감고 있는 경우
        is_drowsy = closed_duration >= self.closed_threshold_sec

        return {
            "eye_closed": is_closed,
            "drowsy": is_drowsy,
            "ear_avg": ear_avg,
            "ear_right": ear_right,
            "ear_left": ear_left,
            "closed_duration": closed_duration,
        }
