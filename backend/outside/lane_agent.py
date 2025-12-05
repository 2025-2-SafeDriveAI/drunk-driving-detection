# lane_agent.py

import time
import os
import cv2
import numpy as np
from collections import deque
import torch

# ---------------------------------------------------------
# 외부 모듈 임포트
# ---------------------------------------------------------
from ufld_detector import UFLDDetector 
from geometry_utils import HomographyTransformer 
from safety_analyzer import SafetyAnalyzer 
from config import * # 시각화 상수 (추가)
BEV_PATH_WIDTH_PX = 300 # BEV 공간에서 경로 영역의 폭 (픽셀 단위)
PATH_COLOR_PURPLE = (151, 0, 151) # RGB : 보라색
PATH_ALPHA = 1.0 # 투명도

# ---------------------------------------------------------
# LaneAgent 클래스 정의
# ---------------------------------------------------------
class LaneAgentCULane: 
    def __init__(self, model_path, model_type='18'):
        
        # -----------------------------------------------------
        # 외부 모듈 인스턴스 생성 및 초기화
        # -----------------------------------------------------
        self.detector = UFLDDetector(model_path, model_type) 
        self.transformer = HomographyTransformer()
        self.safety = None 
        
        # BEV/Path 관련 변수
        self.M = None
        self.Minv = None
        self.bev_initialized = False
        self.BEV_SIZE = BEV_SIZE
        self.BEV_LANE_WIDTH_PX = BEV_LANE_WIDTH_PX
        self.BEV_SCALE_FACTOR_PPM = 0.0 
        
        # 궤적 기록 (최근 100프레임 -> 70프레임으로 수정)
        self.path_history_bev_x = deque(maxlen=70) # <--- 수정됨
        
        # LDW/BEV 로직에 필요한 상수 복사
        self.LANE_WIDTH_M = LANE_WIDTH_M
        self.PIXEL_TO_METER_FACTOR = PIXEL_TO_METER_FACTOR

        # 미터 단위 편차 전체 기록
        self.deviation_history_m = deque()

    def _initialize_bev_params(self, width, height):
        self.transformer.initialize_bev_params(width, height)
        self.M = self.transformer.M
        self.Minv = self.transformer.Minv
        self.bev_initialized = self.transformer.bev_initialized
        self.BEV_SCALE_FACTOR_PPM = self.transformer.BEV_SCALE_FACTOR_PPM

    # -----------------------------------------------------
    # 차선 마스크 그리기
    # -----------------------------------------------------
    def _draw_lane_mask(self, overlay, target_lanes_coords, mask_color, mask_alpha):
        if len(target_lanes_coords) < 2: return overlay
        lane_left = target_lanes_coords[0]
        lane_right = target_lanes_coords[1]
        lane_right_rev = lane_right[::-1] 
        polygon_pts = np.concatenate((lane_left, lane_right_rev), axis=0)
        mask = np.zeros_like(overlay)
        cv2.fillPoly(mask, [polygon_pts], color=mask_color)
        return cv2.addWeighted(overlay, 1.0, mask, mask_alpha, 0)
    
# -----------------------------------------------------
    # ⭐ [핵심 수정] 도로 위 경로 시각화 (사다리꼴 구현)
    # -----------------------------------------------------
    def _draw_custom_path_on_road(self, overlay, center_lane_x, width, height):
        if not self.bev_initialized or self.Minv is None: return overlay
        
        BEV_W, BEV_H = self.BEV_SIZE
        
        # 1. 현재 프레임의 도로 중심점을 BEV 좌표로 변환
        bottom_y = height - 10 
        src_pt = np.float32([[[center_lane_x, bottom_y]]])
        bev_pt = cv2.perspectiveTransform(src_pt, self.M)[0][0]
        
        # 2. X 좌표 좌우 반전 및 큐에 저장
        current_bev_x = bev_pt[0]
        flipped_bev_x = BEV_W - current_bev_x 
        self.path_history_bev_x.append(flipped_bev_x)
        
        if not self.path_history_bev_x: return overlay

        # 4. 경로 좌표 생성 (NumPy 배열 연산으로 최적화)
        
        # X 좌표를 NumPy 배열로 변환
        x_coords = np.array(list(reversed(self.path_history_bev_x)), dtype=np.float32)

        # Y 좌표를 배열로 생성 (경로 길이 기반)
        path_len = len(x_coords)
        y_coords = np.arange(path_len, dtype=np.float32) * (400 / len(self.path_history_bev_x))

        
        # ====== 사다리꼴 모양을 위한 폭 오프셋 계산 ======
        distance_ratio = y_coords / np.max(y_coords) if np.max(y_coords) > 0 else 0
        
        MAX_HALF_WIDTH = BEV_PATH_WIDTH_PX / 2 # 가까운 곳 최대 폭 (150 px)
        MIN_HALF_WIDTH = 50 # 먼 곳 최소 폭 (50 px, 이 값을 조정하여 사다리꼴 모양을 바꿀 수 있습니다)
        
        # Y좌표(거리)에 비례하여 폭 오프셋 계산 (멀수록 좁고 가까울수록 넓음)
        half_width_offsets = MIN_HALF_WIDTH + (MAX_HALF_WIDTH - MIN_HALF_WIDTH) * distance_ratio
        # ===============================================

        
        # 4-1. 중심점 BEV 좌표 (N, 2)
        bev_points_center = np.stack([x_coords, y_coords], axis=1) 
        
        # 4-2. 좌/우 경로점 BEV 좌표 (N, 2)
        path_left_bev = np.stack([x_coords - half_width_offsets, y_coords], axis=1)
        path_right_bev = np.stack([x_coords + half_width_offsets, y_coords], axis=1)
            
        # 5. 역변환 (BEV -> 화면 좌표)
        road_points_center = cv2.perspectiveTransform(bev_points_center.reshape(-1, 1, 2), self.Minv).astype(np.int32)
        road_points_left = cv2.perspectiveTransform(path_left_bev.reshape(-1, 1, 2), self.Minv)
        road_points_right = cv2.perspectiveTransform(path_right_bev.reshape(-1, 1, 2), self.Minv)
        
        
        # 6. 그리기
        if road_points_center.size > 0:
            
            # --- 보라색 영역 그리기 ---
            polygon_pts = np.concatenate((road_points_left, road_points_right[::-1]), axis=0)
            
            path_mask = np.zeros_like(overlay)
            cv2.fillPoly(path_mask, [polygon_pts.astype(np.int32)], color=PATH_COLOR_PURPLE)
            
            overlay = cv2.addWeighted(overlay, 1.0, path_mask, PATH_ALPHA, 0)
            
            # --- 빨간색 중심선 및 노란색 점 그리기 ---
            cv2.polylines(overlay, [road_points_center], False, (0, 0, 255), 10) 

            head_pt = road_points_center[0][0] 
            cv2.circle(overlay, tuple(head_pt), 12, (0, 255, 255), -1)
            cv2.circle(overlay, tuple(head_pt), 13, (0, 0, 0), 2)

        return overlay
        
    # -----------------------------------------------------
    # 메인 비디오 처리 루프
    # -----------------------------------------------------
    def process_video(self, input_path, output_path, task_id, status_dict):
        
        self.path_history_bev_x.clear() 
        self.deviation_history_m.clear() 

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            status_dict[task_id] = {'status': 'error', 'error': 'Cannot open video'}
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.safety = SafetyAnalyzer(fps=self.fps)
        self._initialize_bev_params(width, height) 
        
        fourcc = cv2.VideoWriter_fourcc(*'vp09') 
        out = cv2.VideoWriter(output_path, fourcc, self.fps, (width, height))

        if not out.isOpened():
            status_dict[task_id] = {'status': 'error', 'error': 'Video Writer failed'}
            cap.release()
            return
        
        frame_count = 0
        lane_departure_count = 0
        unstable_driving_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            overlay = frame.copy() 
            mid_x = width // 2
            current_time = time.time()

            # 1. AI 추론
            if self.detector.model:
                dummy_input = self.detector.preprocess(frame)
                with torch.no_grad():
                    outputs = self.detector.model(dummy_input)

                all_lanes = self.detector.get_coordinates(outputs, width, height)
                target_lanes = self.transformer.get_closest_lanes(all_lanes, mid_x, height) 
            else:
                target_lanes = []
            
            # 2. 안전 분석 계산
            center_x, dev_m, sdlp = self.safety.calculate_metrics(target_lanes, mid_x)
            self.deviation_history_m.append(abs(dev_m))
            
            # 3. 경고 체크
            is_cross, is_unstable, lane_departure_count, unstable_driving_count = self.safety.check_alerts(
                dev_m, sdlp, current_time, lane_departure_count, unstable_driving_count)
            
            # 4. 시각화
            overlay = self._draw_lane_mask(overlay, target_lanes, MASK_COLOR, MASK_ALPHA)
            
            if is_cross:
                cv2.putText(overlay, "WARNING: Lane Departure!", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            if is_unstable:
                cv2.putText(overlay, "WARNING: Unstable Driving", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            cv2.putText(overlay, f"Deviation: {dev_m:.3f} m", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(overlay, f"SDLP: {sdlp:.3f}", (width - 300, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            
            # **[수정됨]** 최적화된 경로 그리기 함수 호출
            overlay = self._draw_custom_path_on_road(overlay, center_x, width, height)

            final_frame = cv2.addWeighted(overlay, 1.0, frame, 0.0, 0)
            out.write(final_frame)
            
            frame_count += 1
            if frame_count % 30 == 0: # 약 1초마다 업데이트
                progress = int((frame_count / total_frames) * 100)
                
                # 실시간 위험도 계산
                current_risk = 0
                if is_cross: 
                    current_risk = 2
                elif is_unstable: 
                    current_risk = 1
                
                # 누적 평균 SDLP 계산 (지금까지의 평균)
                running_avg_sdlp = 0.0
                if self.deviation_history_m:
                    running_avg_sdlp = np.mean(self.deviation_history_m)

                status_dict[task_id] = {
                    'status': 'processing', 
                    'progress': progress,
                    'current_data': {
                        'sdlp': running_avg_sdlp,
                        'risk': current_risk
                    }
                }
        cap.release()
        out.release()
        
        final_data = self.safety.get_final_driving_state(self.deviation_history_m, unstable_driving_count)
        video_name = os.path.basename(output_path)
        
        status_dict[task_id] = {
            'status': 'complete', 'progress': 100,
            'result': {
                'lane_departures': lane_departure_count, 
                'unstable_driving_count': unstable_driving_count, 
                'video_url': f'/outputs/{video_name}',
                'final_status': final_data
            } 
        }