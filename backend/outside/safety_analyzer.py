# safety_analyzer.py
import numpy as np
from collections import deque
import time

# config에서 상수들을 가져옵니다. (안전 분석 기준)
SMOOTHING_FACTOR = 0.9      
PIXEL_TO_METER_FACTOR = 0.0125
LANE_WIDTH_M = 3.5  
HALF_LANE_WIDTH_PX = int(LANE_WIDTH_M / 2 / PIXEL_TO_METER_FACTOR) 
STANDARD_LANE_WIDTH_PX = LANE_WIDTH_M / PIXEL_TO_METER_FACTOR 
DEVIATION_THRESHOLD_M = 0.8
SDLP_THRESHOLD_M = 0.15
LDW_COOLDOWN_SEC = 5.0 

class SafetyAnalyzer:
    """
    차선 좌표를 기반으로 차량의 주행 안전 지표(편차, SDLP)를 계산,
    차선 이탈 및 불안정 주행 경고 상태를 관리.
    """
    def __init__(self, fps=30):
        self.fps = fps
        # deviation_history: 최근 3초 동안의 주행 위치 비율을 저장하는 큐
        self.deviation_history = deque(maxlen=int(fps * 3)) 
        self.smooth_center_x = None 
        
        # 경고 상태 및 쿨타임 추적 변수
        self.is_crossing_in_progress = False    # 현재 차선 이탈 경고가 진행 중인지 여부
        self.is_unstable_in_progress = False    # 현재 불안정 주행 경고가 진행 중인지 여부
        self.last_ldw_time = 0.0                # 마지막 LDW 경고 발생 시점

    def calculate_metrics(self, target_lanes_coords, mid_x):
        """
        주행 차선 쌍을 기준으로 차량의 편차와 SDLP 비율을 계산.
        
        Args:
            target_lanes_coords (list): 가장 가까운 좌/우 차선 쌍의 픽셀 좌표.
            mid_x (int): 화면 중앙(차량 위치)의 X 픽셀 좌표.
        """
        lane_center_x = mid_x 
        lane_width_px = STANDARD_LANE_WIDTH_PX
        all_x_mid = []
        
        # 1. 감지된 차선 쌍의 특정 깊이(Y) 지점 X 좌표 추출 (주행 안정화 영역)
        for lane_pts in target_lanes_coords:
            if len(lane_pts) > 3: 
                # 차선의 60% 지점(차량 앞쪽)을 기준으로 중심을 계산
                target_idx = int(len(lane_pts) * 0.6) 
                target_idx = min(target_idx, len(lane_pts) - 1) 
                all_x_mid.append(lane_pts[target_idx][0])
        
        # 2. 차선 중심(lane_center_x) 및 현재 차선 폭 계산
        if len(all_x_mid) >= 2:
            lane_center_x = (all_x_mid[0] + all_x_mid[1]) / 2  
            lane_width_px = all_x_mid[1] - all_x_mid[0] 
        elif len(all_x_mid) == 1:
            # 한쪽 차선만 감지되면, 표준 차선 폭을 기준으로 반대쪽 차선 중심을 추정
            lane_x = all_x_mid[0]
            if lane_x < mid_x: lane_center_x = lane_x + HALF_LANE_WIDTH_PX
            else: lane_center_x = lane_x - HALF_LANE_WIDTH_PX
            lane_width_px = STANDARD_LANE_WIDTH_PX 
            
        # 3. 차선 중심 평활화
        if len(all_x_mid) > 0:
            if self.smooth_center_x is None: self.smooth_center_x = lane_center_x
            else: 
                self.smooth_center_x = (self.smooth_center_x * SMOOTHING_FACTOR) + (lane_center_x * (1 - SMOOTHING_FACTOR))
            center_lane_x = self.smooth_center_x
        else:
             center_lane_x = self.smooth_center_x if self.smooth_center_x is not None else mid_x
        
        # 4. 최종 편차 계산
        deviation_px = mid_x - center_lane_x                       # 픽셀 단위 편차 (차선 중심 - 차량 중심)
        deviation_m = deviation_px * PIXEL_TO_METER_FACTOR         # 미터 단위 편차 (LDW 기준)
        
        # 5. SDLP 계산을 위한 주행 위치 비율 (position_ratio)
        if lane_width_px > 1e-6:
            position_ratio = deviation_px / lane_width_px          # 차선 폭 대비 편차 비율 (0에 가까울수록 중앙)
        else:
            position_ratio = 0.0
            
        # 6. SDLP 히스토리에 현재 위치 비율 저장
        self.deviation_history.append(position_ratio) 
        
        # 7. SDLP (Steering Deviation Look-ahead Prediction) 비율 계산
        current_sdlp_ratio = 0.0
        if len(self.deviation_history) >= int(self.fps * 3):
             # 히스토리의 표준 편차를 계산 (주행의 흔들림 정도)
             current_sdlp_ratio = np.std(np.array(self.deviation_history))

        # 8. SDLP 값을 리스트로 유지 (최종 분석에 사용하기 위함)
        # self.sdlp_values_for_analysis에 current_sdlp_ratio를 저장해야 하지만, 
        # 코드 복잡성 최소화를 위해, 최종 분석은 lane_agent에서 수행한다고 가정합니다.
        
        return center_lane_x, deviation_m, current_sdlp_ratio    
    
    def check_alerts(self, deviation_m, current_sdlp_ratio, current_time, lane_departure_count, unstable_driving_count):
        """LDW/SDLP 경고 기준에 따라 상태를 판단, 카운트를 업데이트."""
        
        # 1. 경고 플래그 설정
        is_crossing = abs(deviation_m) > DEVIATION_THRESHOLD_M          # 편차가 기준(0.8m) 초과?
        is_unstable = current_sdlp_ratio > SDLP_THRESHOLD_M             # SDLP가 기준(0.15) 초과?
        
        # 2. LDW 쿨타임 로직
        if is_crossing:
            # 경고가 현재 진행 중이 아니며, 쿨타임(5.0초)이 지났을 때만 경고 카운트 증가
            if not self.is_crossing_in_progress and (current_time - self.last_ldw_time > LDW_COOLDOWN_SEC): 
                lane_departure_count += 1
                self.is_crossing_in_progress = True
                self.last_ldw_time = current_time # 마지막 경고 시간 업데이트
                
        elif not is_crossing: 
            self.is_crossing_in_progress = False # 차선 안으로 돌아오면 경고 상태 해제
        
        # 3. 불안정 주행 카운트
        if is_unstable:
            # 경고가 현재 진행 중이 아닐 때만 카운트 증가
            if not self.is_unstable_in_progress: 
                unstable_driving_count += 1
                self.is_unstable_in_progress = True
        elif not is_unstable: 
            self.is_unstable_in_progress = False
            
        return is_crossing, is_unstable, lane_departure_count, unstable_driving_count
    
    def get_final_driving_state(self, deviation_history_m, unstable_driving_count):
        """
        누적된 데이터와 S자 주행 횟수를 기반으로 3단계 상태를 판단.

        Args:
            deviation_history_m (deque): 모든 프레임의 미터 단위 편차 (deviation_m) 기록.
            unstable_driving_count (int): 불안정 주행(S자 주행) 감지 횟수.
        """
        
        if not deviation_history_m:
             return {"status_text": "데이터 부족", "color_class": "default", "avg_sdlp": 0.0, "ratio_high_risk_20": 0.0}

        deviation_array = np.array(deviation_history_m)
        total_frames = len(deviation_array)
        
        # 1. 고위험 SDLP 비율 계산 (SDLP ≥ 0.20m)
        count_high_risk_20 = np.sum(np.abs(deviation_array) >= 0.20)
        ratio_high_risk_20 = count_high_risk_20 / total_frames
        
        # 2. 초고위험 SDLP 비율 계산 (SDLP ≥ 0.30m)
        count_high_risk_30 = np.sum(np.abs(deviation_array) >= 0.30)
        ratio_high_risk_30 = count_high_risk_30 / total_frames
        
        # 3. 평균 편차 (SDLP 대신 간단한 평균으로 사용)
        avg_deviation = np.std(deviation_array)

        # 4. 상태 판단 로직 적용
        status_data = {}

        if ratio_high_risk_30 >= 0.30 or unstable_driving_count >= 2:
            # 🚨 음주 위험 (빨간색)
            status_data = {
                "status_text": "🚨 음주 위험",
                "color_class": "red",
                "avg_sdlp": avg_deviation,
                "ratio_high_risk_20": ratio_high_risk_20,
                "s_turn_count": unstable_driving_count
            }

            
        elif ratio_high_risk_20 >= 0.30 or unstable_driving_count >= 1:
            # ⚠️ 음주 의심 (노란색)
            status_data = {
                "status_text": "⚠️ 음주 의심",
                "color_class": "yellow",
                "avg_sdlp": avg_deviation,
                "ratio_high_risk_20": ratio_high_risk_20,
                "s_turn_count": unstable_driving_count
            }
        else:
            # ✅ 정상 주행 (초록색)
            status_data = {
                "status_text": "✅ 정상 주행",
                "color_class": "green",
                "avg_sdlp": avg_deviation,
                "ratio_high_risk_20": ratio_high_risk_20,
                "s_turn_count": unstable_driving_count
            }
            
        return status_data