# lane_agent.py (수정됨: 안전 분석 및 실시간 상태 업데이트 추가)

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
from safety_analyzer import SafetyAnalyzer # ⭐ SafetyAnalyzer 추가
from config import * 

PATH_COLOR_PURPLE = PATH_COLOR_PURPLE
BEV_PATH_WIDTH_PX = BEV_PATH_WIDTH_PX
PATH_ALPHA = 1.0 

# ---------------------------------------------------------
# LaneAgent 클래스 정의
# ---------------------------------------------------------
class LaneAgentCULane: 
    def __init__(self, model_path, model_type='18'):
        
        # 외부 모듈 인스턴스 생성 및 초기화
        self.detector = UFLDDetector(model_path, model_type) 
        self.transformer = HomographyTransformer()
        self.safety = None # ⭐ SafetyAnalyzer 인스턴스 저장용

        # BEV/Path 관련 변수
        self.M = None
        self.Minv = None
        self.bev_initialized = False
        self.BEV_SIZE = BEV_SIZE
        self.BEV_LANE_WIDTH_PX = BEV_LANE_WIDTH_PX
        self.BEV_SCALE_FACTOR_PPM = 0.0 
        
        # 궤적 기록 (시각화 전용, 최근 70프레임)
        self.path_history_bev_x = deque(maxlen=70) 
        
        # 차선 중심 평활화용 변수
        self.smooth_center_x = None 
        
        # LDW/BEV 로직에 필요한 상수 복사 
        self.LANE_WIDTH_M = LANE_WIDTH_M
        self.PIXEL_TO_METER_FACTOR = PIXEL_TO_METER_FACTOR
        self.SMOOTHING_FACTOR = SMOOTHING_FACTOR
        
        # ⭐ 미터 단위 편차 전체 기록 (안전 분석용)
        self.deviation_history_m = deque() 

    def _initialize_bev_params(self, width, height):
        self.transformer.initialize_bev_params(width, height)
        self.M = self.transformer.M
        self.Minv = self.transformer.Minv
        self.bev_initialized = self.transformer.bev_initialized
        self.BEV_SCALE_FACTOR_PPM = self.transformer.BEV_SCALE_FACTOR_PPM
    
    # -----------------------------------------------------
    # 도로 위 경로 시각화 (빨간 선, 보라색 면)
    # -----------------------------------------------------
    def _draw_custom_path_on_road(self, overlay, center_lane_x, width, height):
        if not self.bev_initialized or self.Minv is None: return overlay
        
        BEV_W, BEV_H = self.BEV_SIZE
        bottom_y = height - 10 
        src_pt = np.float32([[[center_lane_x, bottom_y]]])
        bev_pt = cv2.perspectiveTransform(src_pt, self.M)[0][0]
        
        current_bev_x = bev_pt[0]
        flipped_bev_x = BEV_W - current_bev_x 
        self.path_history_bev_x.append(flipped_bev_x)
        
        if not self.path_history_bev_x: return overlay

        x_coords = np.array(list(reversed(self.path_history_bev_x)), dtype=np.float32)
        path_len = len(x_coords)
        y_coords = np.arange(path_len, dtype=np.float32) * (400 / len(self.path_history_bev_x))
        
        distance_ratio = y_coords / np.max(y_coords) if np.max(y_coords) > 0 else 0
        MAX_HALF_WIDTH = BEV_PATH_WIDTH_PX / 2 
        MIN_HALF_WIDTH = 50 
        half_width_offsets = MIN_HALF_WIDTH + (MAX_HALF_WIDTH - MIN_HALF_WIDTH) * distance_ratio

        bev_points_center = np.stack([x_coords, y_coords], axis=1) 
        path_left_bev = np.stack([x_coords - half_width_offsets, y_coords], axis=1)
        path_right_bev = np.stack([x_coords + half_width_offsets, y_coords], axis=1)
            
        road_points_center = cv2.perspectiveTransform(bev_points_center.reshape(-1, 1, 2), self.Minv).astype(np.int32)
        road_points_left = cv2.perspectiveTransform(path_left_bev.reshape(-1, 1, 2), self.Minv)
        road_points_right = cv2.perspectiveTransform(path_right_bev.reshape(-1, 1, 2), self.Minv)
        
        if road_points_center.size > 0:
            polygon_pts = np.concatenate((road_points_left, road_points_right[::-1]), axis=0)
            path_mask = np.zeros_like(overlay)
            cv2.fillPoly(path_mask, [polygon_pts.astype(np.int32)], color=PATH_COLOR_PURPLE)
            overlay = cv2.addWeighted(overlay, 1.0, path_mask, PATH_ALPHA, 0)
            
            cv2.polylines(overlay, [road_points_center], False, PATH_COLOR, PATH_THICKNESS) 

            head_pt = road_points_center[0][0] 
            cv2.circle(overlay, tuple(head_pt), PATH_POINT_RADIUS, PATH_POINT_COLOR, -1)
            cv2.circle(overlay, tuple(head_pt), PATH_POINT_RADIUS + 1, (0, 0, 0), 2)

        return overlay
        
    # -----------------------------------------------------
    # 메인 비디오 처리 루프
    # -----------------------------------------------------
    def process_video(self, input_path, output_path, task_id=None, status_dict=None): 
        
        self.path_history_bev_x.clear() 
        self.deviation_history_m.clear() # ⭐ 안전 분석용 큐 초기화

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            if status_dict is not None and task_id is not None:
                status_dict[task_id] = {'status': 'error', 'error': 'Cannot open video'}
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.safety = SafetyAnalyzer(fps=self.fps) # ⭐ SafetyAnalyzer 초기화
        self._initialize_bev_params(width, height) 
        
        fourcc = cv2.VideoWriter_fourcc(*'vp09') 
        out = cv2.VideoWriter(output_path, fourcc, self.fps, (width, height))

        if not out.isOpened():
            if status_dict is not None and task_id is not None:
                status_dict[task_id] = {'status': 'error', 'error': 'Video Writer failed'}
            cap.release()
            return
        
        frame_count = 0
        lane_departure_count = 0 # ⭐ 경고 카운트 초기화
        unstable_driving_count = 0 # ⭐ 경고 카운트 초기화
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            overlay = frame.copy() 
            mid_x = width // 2
            current_time = time.time() # ⭐ 시간 측정 시작

            # 1. AI 추론
            if self.detector.model:
                dummy_input = self.detector.preprocess(frame)
                with torch.no_grad():
                    outputs = self.detector.model(dummy_input)
                all_lanes = self.detector.get_coordinates(outputs, width, height)
                target_lanes = self.transformer.get_closest_lanes(all_lanes, mid_x, height) 
            else:
                target_lanes = []
            
            # 2. 안전 분석 및 실시간 지표 계산
            # ⭐ SafetyAnalyzer를 호출하여 편차, SDLP, 리스크 점수 모두 획득
            center_x, dev_m, sdlp, risk_score = self.safety.calculate_metrics(target_lanes, mid_x)
            self.deviation_history_m.append(abs(dev_m)) 
            
            # 3. 경고 체크
            is_cross, is_unstable, lane_departure_count, unstable_driving_count = self.safety.check_alerts(
                dev_m, sdlp, current_time, lane_departure_count, unstable_driving_count)
            
            # 4. 시각화 (경로 그리기 함수 호출)
            overlay = self._draw_custom_path_on_road(overlay, center_x, width, height)
            
            # 5. 경고 표시 (LaneAgent에서 임시로 경고 텍스트 표시)
            if is_cross:
                cv2.putText(overlay, "WARNING: Lane Departure!", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            if is_unstable:
                cv2.putText(overlay, "WARNING: Unstable Driving", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            
            # 6. SDLP 및 Deviation 실시간 표시 (디버깅용)
            cv2.putText(overlay, f"SDLP: {sdlp:.3f} m", (width - 300, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)            
            cv2.putText(overlay, f"Deviation: {dev_m:.3f} m", (width - 300, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            
            final_frame = cv2.addWeighted(overlay, 1.0, frame, 0.0, 0)
            out.write(final_frame)
            
            frame_count += 1
            
            # ⭐ 7. 실시간 상태 업데이트 (HTML/JS 연동 핵심)
            if frame_count % 30 == 0 and status_dict is not None and task_id is not None: 
                progress = int((frame_count / total_frames) * 100)
                
                status_dict[task_id] = {
                    'status': 'processing', 
                    'progress': progress,
                    # ⭐ 실시간 SDLP 및 Risk Score 전송
                    'sdlp': sdlp, 
                    'risk_score': risk_score 
                }
            
        cap.release()
        out.release()
        
        # 8. 최종 결과 반환
        final_data = self.safety.get_final_driving_state(self.deviation_history_m, unstable_driving_count)
        video_name = os.path.basename(output_path)
        
        if status_dict is not None and task_id is not None:
             status_dict[task_id] = {
                'status': 'complete', 'progress': 100,
                'result': {
                    'video_url': f'/outputs/{video_name}',
                    # ⭐ 최종 SDLP 및 Risk Score 전송
                    'avg_sdlp': final_data['avg_sdlp'], 
                    'risk_score': final_data['risk_score'],
                    'verdict': final_data['status_text'] # 최종 판정 텍스트
                } 
            }
        
        print(f"✅ 비디오 처리 완료: {output_path}")