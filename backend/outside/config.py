# config.py

import time
import os
import cv2
import torch
import numpy as np
import warnings
from PIL import Image
from torchvision import transforms
from collections import deque
import scipy.special 
from model.model import parsingNet # UFLD 모델 구조 정의 (외부 모듈)
from data.constant import tusimple_row_anchor, culane_row_anchor # 차선 앵커 Y 좌표 값 (외부 모듈)

# 경고 무시
warnings.simplefilter('ignore', np.RankWarning) # 랭크 경고 무시
warnings.filterwarnings("ignore", category=UserWarning) # 사용자 경고 무시

# 기본 설정값 (CULane Configuration)
DEVICE = torch.device("cpu") # 모델 추론에 사용할 장치 (CPU 또는 cuda)

GRIDING_NUM = 200 # UFLD 모델에서 차선이 나뉘는 가로 그리드 수
CLS_NUM_PER_LANE = 18 # 차선(Lane)당 예측하는 세로 앵커 포인트의 개수
NUM_LANES = 4 # 한 이미지에서 감지할 최대 차선 개수 (일반적으로 4개)
ROW_ANCHOR = culane_row_anchor # 차선 예측에 사용할 세로 앵커 포인트의 실제 Y 좌표 목록

# 시각화 및 SDLP 관련 설정
REAL_OVERLAY_COLOR = (0, 255, 0) # 감지된 차선 색상
DEVIATION_THRESHOLD_M = 0.8 # 차선 이탈 기준 편차
SDLP_THRESHOLD_M = 0.15 # 주행 안정도 기준 편차 비율
SMOOTHING_FACTOR = 0.9 # 이동 평균 필터 계수
PIXEL_TO_METER_FACTOR = 0.0125 # 이미지 1 픽셀이 실제로 몇 미터인지

# 차선 영역 오버레이 설정 및 물리 상수
MASK_COLOR = (0, 255, 0) # 차선 영역 색상
MASK_ALPHA = 0.25 # 차선 영역 마스크의 투명도
LANE_WIDTH_M = 3.5 # 표준 차선 폭
HALF_LANE_WIDTH_PX = int(LANE_WIDTH_M / 2 / PIXEL_TO_METER_FACTOR) # 표준 차선 폭의 절반에 해당하는 픽셀 수
STANDARD_LANE_WIDTH_PX = LANE_WIDTH_M / PIXEL_TO_METER_FACTOR # 표준 차선 폭에 해당하는 픽셀 수

# 경로 시각화 설정
PATH_COLOR = (0, 0, 255) # 차량의 주행 경로를 나타내는 선의 색상
PATH_THICKNESS = 15 # 주행 경로 선의 두께
PATH_POINT_COLOR = (0, 255, 255) # 주행 경로의 현재 끝점 또는 점들의 색상
PATH_POINT_RADIUS = 15 # 주행 경로 끝점 원의 반지름

# LDW 쿨타임 설정
LDW_COOLDOWN_SEC = 5.0 # 차선 이탈 다음 경고까지 대기하는 최소 시간

# BEV 설정 (Bird's-Eye View, 조감도)
BEV_SIZE = (300, 300) # 조감도 이미지의 크기
BEV_LANE_WIDTH_PX = 180 # 조감도 이미지에서 차선 폭을 표현할 픽셀 수