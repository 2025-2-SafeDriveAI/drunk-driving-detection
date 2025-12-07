import numpy as np

# EAR 계산에 사용할 6개 랜드마크 (MediaPipe FaceMesh 인덱스)
EAR_RIGHT = [33, 159, 158, 133, 153, 145]
EAR_LEFT  = [362, 385, 386, 263, 374, 380]


def eye_aspect_ratio(landmarks: np.ndarray, indices: list[int]) -> float:
    """
    landmarks: (N,3) ndarray, 각 행은 (x,y,z) 픽셀 좌표
    indices: EAR_RIGHT 또는 EAR_LEFT 인덱스 리스트
    return: EAR 값 (float)
    """
    pts = landmarks[indices, :2]

    (x1, y1) = pts[0]
    (x4, y4) = pts[3]
    (x2, y2) = pts[1]
    (x6, y6) = pts[5]
    (x3, y3) = pts[2]
    (x5, y5) = pts[4]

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
    """
    def __init__(
        self,
        ear_threshold: float = 0.23,
        closed_threshold_sec: float = 2.0
    ):
        self.ear_threshold = ear_threshold
        self.closed_threshold_sec = closed_threshold_sec
        self.closed_start: float | None = None

    def update(self, t: float, face_res) -> dict:
        landmarks = face_res.landmarks

        ear_right = eye_aspect_ratio(landmarks, EAR_RIGHT)
        ear_left  = eye_aspect_ratio(landmarks, EAR_LEFT)
        ear_avg   = (ear_right + ear_left) / 2.0

        is_closed = ear_avg < self.ear_threshold

        if is_closed:
            if self.closed_start is None:
                self.closed_start = t
            closed_duration = t - self.closed_start
        else:
            closed_duration = 0.0
            self.closed_start = None

        is_drowsy = closed_duration >= self.closed_threshold_sec

        return {
            "eye_closed": is_closed,
            "drowsy": is_drowsy,
            "ear_avg": ear_avg,
            "ear_right": ear_right,
            "ear_left": ear_left,
            "closed_duration": closed_duration,
        }
