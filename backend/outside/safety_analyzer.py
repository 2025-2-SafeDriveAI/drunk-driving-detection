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
SDLP_THRESHOLD_M = 0.15 # 이 임계값은 이제 미터(m) 단위의 SDLP와 비교됩니다.
LDW_COOLDOWN_SEC = 5.0

class SafetyAnalyzer:
    """
    차선 좌표를 기반으로 차량의 주행 안전 지표(편차, SDLP, 위험도 점수)를 계산,
    차선 이탈 및 불안정 주행 경고 상태를 관리.
    """
    def __init__(self, fps=30):
        self.fps = fps
        # deviation_history: 최근 3초(fps*3) 동안의 미터 단위 편차(dev_m)를 저장
        self.deviation_history = deque(maxlen=int(fps * 3))
        self.smooth_center_x = None

        # 경고 상태 및 쿨타임 추적 변수
        self.is_crossing_in_progress = False
        self.is_unstable_in_progress = False
        self.last_ldw_time = 0.0

    def _calculate_risk_score(self, sdlp: float) -> int:
        """
        SDLP 기반 위험도 점수 계산 (0-100)
        (JobManager의 로직을 그대로 가져옴)
        """
        # SDLP 기준: < 0.20m: 정상(0-30점), 0.20-0.30m: 의심(30-70점), >= 0.30m: 위험(70-100점)
        
        if sdlp < 0.20:
            # 0.00m -> 0점, 0.20m -> 30점
            return int((sdlp / 0.20) * 30)
        elif sdlp < 0.30:
            # 0.20m -> 30점, 0.30m -> 70점
            return int(30 + ((sdlp - 0.20) / 0.10) * 40)
        else:
            # 0.30m -> 70점, 이후 증가 (최대 100점)
            return min(int(70 + ((sdlp - 0.30) / 0.20) * 30), 100)


    def calculate_metrics(self, target_lanes_coords, mid_x):
        """
        주행 차선 쌍을 기준으로 차량의 편차, SDLP (미터 단위) 및 위험도 점수를 계산.
        """
        lane_center_x = mid_x
        lane_width_px = STANDARD_LANE_WIDTH_PX
        all_x_mid = []

        # 1. 감지된 차선 쌍의 특정 깊이(Y) 지점 X 좌표 추출 (주행 안정화 영역)
        for lane_pts in target_lanes_coords:
            if len(lane_pts) > 3:
                target_idx = int(len(lane_pts) * 0.6)
                target_idx = min(target_idx, len(lane_pts) - 1)
                all_x_mid.append(lane_pts[target_idx][0])

        # 2. 차선 중심(lane_center_x) 및 현재 차선 폭 계산
        if len(all_x_mid) >= 2:
            lane_center_x = (all_x_mid[0] + all_x_mid[1]) / 2
            lane_width_px = all_x_mid[1] - all_x_mid[0]
        elif len(all_x_mid) == 1:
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
        deviation_px = mid_x - center_lane_x
        # 미터 단위 편차 (deviation_m) 계산
        deviation_m = deviation_px * PIXEL_TO_METER_FACTOR

        # ⭐ 5. SDLP 히스토리에 미터 편차(dev_m) 저장
        self.deviation_history.append(deviation_m)

        # ⭐ 6. SDLP (미터 단위) 계산
        current_sdlp_m = 0.0
        if len(self.deviation_history) >= int(self.fps * 3):
            current_sdlp_m = np.std(np.array(self.deviation_history))
            
        # ⭐ 7. 위험도 점수 계산
        risk_score = self._calculate_risk_score(current_sdlp_m)

        # 반환값에 risk_score 추가: center_lane_x, 미터 편차(deviation_m), 미터 SDLP(current_sdlp_m), 위험도 점수(risk_score)
        return center_lane_x, deviation_m, current_sdlp_m, risk_score

    def check_alerts(self, deviation_m, current_sdlp_m, current_time, lane_departure_count, unstable_driving_count):
        """LDW/SDLP 경고 기준에 따라 상태를 판단, 카운트를 업데이트."""

        # 1. 경고 플래그 설정
        is_crossing = abs(deviation_m) > DEVIATION_THRESHOLD_M
        is_unstable = current_sdlp_m > SDLP_THRESHOLD_M

        # 2. LDW 쿨타임 로직
        if is_crossing:
            if not self.is_crossing_in_progress and (current_time - self.last_ldw_time > LDW_COOLDOWN_SEC):
                lane_departure_count += 1
                self.is_crossing_in_progress = True
                self.last_ldw_time = current_time

        elif not is_crossing:
            self.is_crossing_in_progress = False

        # 3. 불안정 주행 카운트
        if is_unstable:
            if not self.is_unstable_in_progress:
                unstable_driving_count += 1
                self.is_unstable_in_progress = True
        elif not is_unstable:
            self.is_unstable_in_progress = False

        return is_crossing, is_unstable, lane_departure_count, unstable_driving_count

    def get_final_driving_state(self, deviation_history_m, unstable_driving_count):
        """
        누적된 데이터와 S자 주행 횟수를 기반으로 3단계 상태를 판단.
        """

        if not deviation_history_m:
            return {"status_text": "데이터 부족", "color_class": "default", "avg_sdlp": 0.0, "ratio_high_risk_20": 0.0, "risk_score": 0}

        deviation_array = np.array(deviation_history_m)
        total_frames = len(deviation_array)

        # 1. 고위험 SDLP 비율 계산 (편차 절댓값이 0.20m 이상인 프레임 비율)
        count_high_risk_20 = np.sum(np.abs(deviation_array) >= 0.20)
        ratio_high_risk_20 = count_high_risk_20 / total_frames

        # 2. 초고위험 SDLP 비율 계산 (편차 절댓값이 0.30m 이상인 프레임 비율)
        count_high_risk_30 = np.sum(np.abs(deviation_array) >= 0.30)
        ratio_high_risk_30 = count_high_risk_30 / total_frames

        # 3. 누적 편차의 표준 편차 (최종 SDLP 지표로 사용)
        avg_deviation = np.std(deviation_array)
        
        # ⭐ 4. 최종 위험도 점수 계산
        final_risk_score = self._calculate_risk_score(avg_deviation)

        # 5. 상태 판단 로직 적용
        if ratio_high_risk_30 >= 0.30 or unstable_driving_count >= 2:
            status_text = "🚨 음주 위험"
            color_class = "red"
        elif ratio_high_risk_20 >= 0.30 or unstable_driving_count >= 1:
            status_text = "⚠️ 음주 의심"
            color_class = "yellow"
        else:
            status_text = "✅ 정상 주행"
            color_class = "green"

        status_data = {
            "status_text": status_text,
            "color_class": color_class,
            "avg_sdlp": avg_deviation,
            "ratio_high_risk_20": ratio_high_risk_20,
            "s_turn_count": unstable_driving_count,
            "risk_score": final_risk_score # ⭐ 최종 위험도 점수 추가
        }

        return status_data