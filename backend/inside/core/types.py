from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass
class FrameInfo:
    """
    카메라에서 읽어온 한 프레임 정보.
    - t: 프레임이 캡처된 시각 (time.time())
    - frame: OpenCV BGR 이미지 (ndarray, shape: (H, W, 3))
    """
    t: float
    frame: "np.ndarray"


@dataclass
class FaceMeshResult:
    """
    FaceMeshExtractor 결과.
    - landmarks: (N, 3) 배열, 각 행은 (x, y, z)
                 x, y는 '픽셀 좌표', z는 상대적인 깊이 값
    - width, height: 원본 이미지 크기
    """
    landmarks: "np.ndarray"  # shape: (N, 3)
    width: int
    height: int


@dataclass
class InsideDetectionResult:
    """
    추후 fusion/risk_fusion.py에서 사용할 수 있는,
    '한 시점에서의 내부 카메라 분석 결과'의 공통 포맷 예시.

    - t: 시각
    - head_drop: 고개 떨어짐 여부
    - eye_closed: 눈 감김 여부
    - pitch/yaw/roll: 머리 방향(필요하다면)
    - extra: 모듈별로 필요한 추가 정보들 (dict)
    """
    t: float
    head_drop: bool
    eye_closed: bool
    pitch: float | None = None
    yaw: float | None = None
    roll: float | None = None
    extra: dict[str, Any] | None = None
