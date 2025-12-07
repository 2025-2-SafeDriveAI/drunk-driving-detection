import cv2
import numpy as np
import mediapipe as mp

from .types import FaceMeshResult


class FaceMeshExtractor:
    """
    MediaPipe Face Mesh를 사용해서 얼굴 랜드마크를 추출하는 클래스.
    """

    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def process(self, frame_bgr: "np.ndarray") -> FaceMeshResult | None:
        """
        프레임에서 얼굴 랜드마크를 추출.
        얼굴이 잡히지 않으면 None 반환.
        """
        if frame_bgr is None:
            return None

        h, w, _ = frame_bgr.shape

        # BGR -> RGB 변환 (MediaPipe는 RGB 사용)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.mesh.process(frame_rgb)

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]

        # MediaPipe는 [0,1] 정규화 좌표이므로, 픽셀 좌표로 변환
        pts = []
        for lm in face_landmarks.landmark:
            x = lm.x * w
            y = lm.y * h
            z = lm.z
            pts.append([x, y, z])

        landmarks = np.array(pts, dtype=np.float32)

        return FaceMeshResult(
            landmarks=landmarks,
            width=w,
            height=h,
        )
