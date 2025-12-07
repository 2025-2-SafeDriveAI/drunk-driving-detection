import cv2
import time
import numpy as np
from .types import FrameInfo


def adjust_gamma(image, gamma=2.0):
    """이미지에 감마 보정을 적용하는 함수"""
    inv = 1.0 / gamma
    table = (np.arange(256) / 255.0) ** inv * 255
    table = np.clip(table, 0, 255).astype("uint8")
    return cv2.LUT(image, table)


class Camera:
    """
    내부 카메라(Webcam)를 관리하는 클래스.
    """

    def __init__(self, index: int = 0, width: int | None = None, height: int | None = None):
        self.index = index
        # 윈도우 환경을 고려하여 CAP_DSHOW를 명시적으로 사용
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) 

        if width is not None:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not self.cap.isOpened():
            # 카메라 인덱스 0이 실패하면 1로 재시도
            self.cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                 raise RuntimeError(f"Failed to open camera at index {index} or 1")
            self.index = 1
            print(f"[INFO] Camera index switched to 1")

    def read(self) -> tuple[bool, FrameInfo | None]:
        """한 프레임을 읽어서 (성공 여부, FrameInfo) 반환"""
        ret, frame = self.cap.read()
        if not ret:
            return False, None

        t = time.time()
        return True, FrameInfo(t=t, frame=frame)

    def read_gamma(self, gamma: float = 2.0) -> tuple[bool, FrameInfo | None]:
        """한 프레임을 읽어서 Gamma 보정 후 반환"""
        ret, frame = self.cap.read()
        if not ret:
            return False, None

        gamma_frame = adjust_gamma(frame, gamma)
        t = time.time()
        return True, FrameInfo(t=t, frame=gamma_frame)

    def release(self) -> None:
        """카메라 자원 해제"""
        if self.cap.isOpened():
            self.cap.release()

    def __del__(self):
        self.release()
