"""
lane_visualizer.py
도로 위 차량 경로 추적 시각화
"""

import cv2
import numpy as np


class LaneVisualizer:
    """차선 및 주행 영역 시각화 클래스"""
    
    def __init__(self, ipm_transformer=None):
        self.ipm_transformer = ipm_transformer
        
        self.vehicle_marker_color = (0, 255, 255)  # 노란색
        self.vehicle_path_color = (0, 0, 255)      # 빨간색
        self.driving_area_color = (255, 0, 128)    # 보라색
        self.prediction_line_color = (0, 255, 0)   # 초록색
        
        self.vehicle_path_history = []
        self.max_path_length = 300
        self.path_scroll_speed = 3
        
        self.driving_area_alpha = 0.3
    
    def draw_driving_area(self, frame, vehicle_x):
        height, width = frame.shape[:2]
        
        vehicle_y = height - 30
        vanishing_y = int(height * 0.77)
        vanishing_x = width // 2
        
        bottom_left = (vehicle_x - 150, vehicle_y)
        bottom_right = (vehicle_x + 150, vehicle_y)
        top_left = (vanishing_x - 40, vanishing_y)
        top_right = (vanishing_x + 40, vanishing_y)
        
        pts = np.array([bottom_left, top_left, top_right, bottom_right], dtype=np.int32)
        
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], self.driving_area_color)
        frame = cv2.addWeighted(overlay, self.driving_area_alpha, frame, 1 - self.driving_area_alpha, 0)
        cv2.polylines(frame, [pts], True, self.driving_area_color, 2, cv2.LINE_AA)
        
        return frame
    
    def draw_prediction_line(self, frame, vehicle_x):
        height, width = frame.shape[:2]
        
        vehicle_y = height - 30
        vanishing_y = int(height * 0.77)
        vanishing_x = width // 2
        
        num_dashes = 12
        for i in range(num_dashes):
            t1 = i / num_dashes
            t2 = (i + 0.6) / num_dashes
            
            x1 = int(vehicle_x + (vanishing_x - vehicle_x) * t1)
            y1 = int(vehicle_y + (vanishing_y - vehicle_y) * t1)
            x2 = int(vehicle_x + (vanishing_x - vehicle_x) * t2)
            y2 = int(vehicle_y + (vanishing_y - vehicle_y) * t2)
            
            thickness = max(1, int(5 * (1 - t1)))
            
            cv2.line(frame, (x1, y1), (x2, y2), self.prediction_line_color, thickness, cv2.LINE_AA)
        
        return frame
    
    def draw_lane_area_ipm(self, frame, left_lane, right_lane, vehicle_x, vehicle_y):
        height, width = frame.shape[:2]
        
        vehicle_fixed_y = height - 30
        vanishing_y = int(height * 0.77)
        
        frame = self.draw_driving_area(frame, vehicle_x)
        frame = self.draw_prediction_line(frame, vehicle_x)
        
        for i in range(len(self.vehicle_path_history) - 1):
            self.vehicle_path_history[i][1] -= self.path_scroll_speed
        
        self.vehicle_path_history = [
            point for point in self.vehicle_path_history 
            if point[1] > vanishing_y + 5
        ]
        
        if len(self.vehicle_path_history) > self.max_path_length:
            self.vehicle_path_history = self.vehicle_path_history[-self.max_path_length:]
        
        if len(self.vehicle_path_history) >= 2:
            path_points = np.array(self.vehicle_path_history, dtype=np.int32)
            
            cv2.polylines(
                frame,
                [path_points],
                isClosed=False,
                color=self.vehicle_path_color,
                thickness=4,
                lineType=cv2.LINE_AA
            )
            
            for idx, point in enumerate(self.vehicle_path_history):
                if idx % 4 == 0:
                    cv2.circle(frame, tuple(point), 3, self.vehicle_path_color, -1)
        
        cv2.circle(frame, (vehicle_x, vehicle_fixed_y), 15, (0, 200, 255), 3, cv2.LINE_AA)
        cv2.circle(frame, (vehicle_x, vehicle_fixed_y), 10, self.vehicle_marker_color, -1, cv2.LINE_AA)
        cv2.circle(frame, (vehicle_x, vehicle_fixed_y), 10, (0, 0, 0), 2, cv2.LINE_AA)
        
        return frame
    
    def draw_info_overlay_advanced(self, frame, sdlp, deviation_m, frame_count, total_frames):
        height, width = frame.shape[:2]
        
        deviation_text = f"Deviation: {sdlp:.2f}"
        text_size = cv2.getTextSize(deviation_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.rectangle(frame, (10, 10), (20 + text_size[0], 50), (0, 0, 0), -1)
        cv2.putText(frame, deviation_text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        p_text = f"P: {deviation_m:.2f} m"
        text_size_p = cv2.getTextSize(p_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.rectangle(frame, (width - text_size_p[0] - 20, 10), (width - 10, 50), (0, 0, 0), -1)
        cv2.putText(frame, p_text, (width - text_size_p[0] - 15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return frame
    
    def reset_path(self):
        self.vehicle_path_history = []
    
    def draw_lane_area(self, frame, left_lane, right_lane):
        height, width = frame.shape[:2]
        vehicle_x = width // 2
        vehicle_y = height - 30
        return self.draw_lane_area_ipm(frame, left_lane, right_lane, vehicle_x, vehicle_y)
    
    def draw_info_overlay(self, frame, sdlp, frame_count, total_frames):
        return self.draw_info_overlay_advanced(frame, sdlp, 0.0, frame_count, total_frames)
