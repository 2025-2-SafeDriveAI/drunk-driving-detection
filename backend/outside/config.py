# config.py (수정됨: 상수만 남김)

# UFLD 모델 관련 상수 (모델 파일에서 import 필요)
DEVICE = "cpu" # 모델 추론에 사용할 장치 (torch.device("cpu")로 사용됨)
GRIDING_NUM = 200 # UFLD 모델에서 차선이 나뉘는 가로 그리드 수
CLS_NUM_PER_LANE = 18 # 차선(Lane)당 예측하는 세로 앵커 포인트의 개수
NUM_LANES = 4 # 한 이미지에서 감지할 최대 차선 개수

# 시각화 및 SDLP 관련 설정
REAL_OVERLAY_COLOR = (0, 255, 0) # 감지된 차선 색상
DEVIATION_THRESHOLD_M = 0.8 # 차선 이탈 기준 편차
SDLP_THRESHOLD_M = 0.15 # 주행 안정도 기준 편차 (미터)
SMOOTHING_FACTOR = 0.9 # 차선 중심 평활화 계수
PIXEL_TO_METER_FACTOR = 0.0125 # 이미지 1 픽셀이 실제로 몇 미터인지

# 차선 영역 오버레이 설정 및 물리 상수
MASK_COLOR = (0, 255, 0) # 차선 영역 색상
MASK_ALPHA = 0.25 # 차선 영역 마스크의 투명도
LANE_WIDTH_M = 3.5 # 표준 차선 폭
# 아래 두 상수는 lane_agent나 safety_analyzer에서 계산하여 사용
# HALF_LANE_WIDTH_PX = int(LANE_WIDTH_M / 2 / PIXEL_TO_METER_FACTOR) 
# STANDARD_LANE_WIDTH_PX = LANE_WIDTH_M / PIXEL_TO_METER_FACTOR 

# 경로 시각화 설정 (lane_agent에서 사용)
PATH_COLOR_PURPLE = (151, 0, 151) # 보라색 (경로 영역)
BEV_PATH_WIDTH_PX = 300 # BEV 공간에서 경로 영역의 폭 (lane_agent에서 재정의 제거)
PATH_COLOR = (0, 0, 255) # 주행 경로를 나타내는 선의 색상 (빨간색)
PATH_THICKNESS = 10 
PATH_POINT_COLOR = (0, 255, 255) 
PATH_POINT_RADIUS = 12 

# LDW 쿨타임 설정
LDW_COOLDOWN_SEC = 5.0 # 차선 이탈 다음 경고까지 대기하는 최소 시간

# BEV 설정 (Bird's-Eye View, 조감도)
BEV_SIZE = (300, 300) # 조감도 이미지의 크기
BEV_LANE_WIDTH_PX = 180 # 조감도 이미지에서 차선 폭을 표현할 픽셀 수