"""
lane_detector.py
차선 감지 모듈 - Canny Edge Detection + Hough Transform
"""

import cv2
import numpy as np


class LaneDetector:
    """차선 감지 클래스"""
    
    def __init__(self):
        self.canny_low = 50
        self.canny_high = 150
        
        self.rho = 1
        self.theta = np.pi / 180
        self.threshold = 15
        self.min_line_length = 30
        self.max_line_gap = 250
        
        self.left_lane_history = []
        self.right_lane_history = []
        self.history_length = 10
        
        self.prev_left_lane = None
        self.prev_right_lane = None
    
    def detect_lanes(self, frame):
        height, width = frame.shape[:2]
        
        roi_vertices = np.array([[
            (int(width * 0.05), height),
            (int(width * 0.40), int(height * 0.30)),
            (int(width * 0.60), int(height * 0.30)),
            (int(width * 0.95), height)
        ]], dtype=np.int32)
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, self.canny_low, self.canny_high)
        
        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, roi_vertices, 255)
        masked_edges = cv2.bitwise_and(edges, mask)
        
        lines = cv2.HoughLinesP(
            masked_edges,
            rho=self.rho,
            theta=self.theta,
            threshold=self.threshold,
            minLineLength=self.min_line_length,
            maxLineGap=self.max_line_gap
        )
        
        if lines is None:
            return self.prev_left_lane, self.prev_right_lane
        
        left_lane, right_lane = self._classify_and_average_lanes(lines, width, height)
        
        left_lane = self._stabilize_lane(left_lane, self.left_lane_history, is_left=True)
        right_lane = self._stabilize_lane(right_lane, self.right_lane_history, is_left=False)
        
        self.prev_left_lane = left_lane
        self.prev_right_lane = right_lane
        
        return left_lane, right_lane
    
    def _classify_and_average_lanes(self, lines, width, height):
        left_lines = []
        right_lines = []
        
        center_x = width // 2
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            if x2 - x1 == 0:
                continue
            
            slope = (y2 - y1) / (x2 - x1)
            
            if abs(slope) < 0.3:
                continue
            
            mid_x = (x1 + x2) // 2
            
            if mid_x < center_x and slope < 0:
                left_lines.append(line[0])
            elif mid_x > center_x and slope > 0:
                right_lines.append(line[0])
        
        left_lane = self._average_lane(left_lines, height, width)
        right_lane = self._average_lane(right_lines, height, width)
        
        return left_lane, right_lane
    
    def _average_lane(self, lines, height, width):
        if len(lines) == 0:
            return None
        
        x_coords = []
        y_coords = []
        
        for line in lines:
            x1, y1, x2, y2 = line
            x_coords.extend([x1, x2])
            y_coords.extend([y1, y2])
        
        try:
            poly = np.polyfit(y_coords, x_coords, 1)
        except:
            return None
        
        y1 = int(height * 0.98)
        y2 = int(height * 0.35)
        
        x1 = int(poly[0] * y1 + poly[1])
        x2 = int(poly[0] * y2 + poly[1])
        
        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))
        
        return [(x1, y1), (x2, y2)]
    
    def _stabilize_lane(self, lane, history, is_left):
        if lane is None:
            if len(history) > 0:
                return self._average_history(history)
            else:
                return None
        
        history.append(lane)
        
        if len(history) > self.history_length:
            history.pop(0)
        
        return self._average_history(history)
    
    def _average_history(self, history):
        if len(history) == 0:
            return None
        
        x1_avg = int(np.mean([lane[0][0] for lane in history]))
        y1_avg = int(np.mean([lane[0][1] for lane in history]))
        x2_avg = int(np.mean([lane[1][0] for lane in history]))
        y2_avg = int(np.mean([lane[1][1] for lane in history]))
        
        return [(x1_avg, y1_avg), (x2_avg, y2_avg)]
