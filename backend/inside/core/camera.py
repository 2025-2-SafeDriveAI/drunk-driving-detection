import cv2
import time
from .types import FrameInfo


class Camera:
    """
    내부 카메라(Webcam)를 관리하는 클래스.

    - 생성 시 cv2.VideoCapture(index)를 한 번만 연다.
    - read() 호출 시 현재 시간과 함께 프레임을 반환한다.
    - 사용이 끝나면 release()로 카메라 자원을 해제한다.
    """

    def __init__(self, index: int = 0, width: int | None = None, height: int | None = None):
        self.index = index
        self.cap = cv2.VideoCapture(index)

        if width is not None:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera at index {index}")

    def read(self) -> tuple[bool, FrameInfo | None]:
        """
        한 프레임을 읽어서 (성공 여부, FrameInfo) 반환.
        실패 시 (False, None) 반환.
        """
        ret, frame = self.cap.read()
        if not ret:
            return False, None

        t = time.time()
        return True, FrameInfo(t=t, frame=frame)

    def release(self) -> None:
        """카메라 자원 해제"""
        if self.cap.isOpened():
            self.cap.release()

    def __del__(self):
        self.release()
