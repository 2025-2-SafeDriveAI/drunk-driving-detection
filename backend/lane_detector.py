"""
lane_detector.py
차선 감지 모듈 - Canny Edge Detection + Hough Transform
"""

import cv2
import numpy as np


class LaneDetector:
    """차선 감지 클래스"""
    
    def __init__(self):
        # Canny Edge Detection 파라미터
        self.canny_low = 50
        self.canny_high = 150
        
        # Hough Transform 파라미터 (개선됨!)
        self.rho = 1  # 2 → 1 (더 정밀하게)
        self.theta = np.pi / 180
        self.threshold = 20  # 30 → 20 (더 많은 라인 검출)
        self.min_line_length = 40  # 50 → 40
        self.max_line_gap = 150  # 100 → 150 (연결성 향상)
        
        # 차선 안정화 (이동 평균)
        self.left_lane_history = []
        self.right_lane_history = []
        self.history_length = 10  # 10프레임 평균
        
        # 이전 프레임 차선 저장
        self.prev_left_lane = None
        self.prev_right_lane = None
    
    def detect_lanes(self, frame):
        """
        프레임에서 좌우 차선 감지
        
        Args:
            frame: 입력 프레임 (BGR)
            
        Returns:
            left_lane: 좌측 차선 [(x1,y1), (x2,y2)] or None
            right_lane: 우측 차선 [(x1,y1), (x2,y2)] or None
        """
        height, width = frame.shape[:2]
        
        # 1. ROI 설정 (화면 하단 70% - 더 넓게!)
        roi_vertices = np.array([[
            (int(width * 0.05), height),              # 좌하
            (int(width * 0.40), int(height * 0.30)),  # 좌상 (더 높게!)
            (int(width * 0.60), int(height * 0.30)),  # 우상
            (int(width * 0.95), height)               # 우하
        ]], dtype=np.int32)
        
        # 2. Grayscale 변환
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 3. Gaussian Blur (노이즈 제거)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 4. Canny Edge Detection
        edges = cv2.Canny(blur, self.canny_low, self.canny_high)
        
        # 5. ROI 마스킹
        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, roi_vertices, 255)
        masked_edges = cv2.bitwise_and(edges, mask)
        
        # 6. Hough Transform으로 직선 검출
        lines = cv2.HoughLinesP(
            masked_edges,
            rho=self.rho,
            theta=self.theta,
            threshold=self.threshold,
            minLineLength=self.min_line_length,
            maxLineGap=self.max_line_gap
        )
        
        if lines is None:
            # 차선이 안 보이면 이전 프레임 차선 사용
            return self.prev_left_lane, self.prev_right_lane
        
        # 7. 좌우 차선 분류 및 평균화
        left_lane, right_lane = self._classify_and_average_lanes(lines, width, height)
        
        # 8. 차선 안정화 (이동 평균)
        left_lane = self._stabilize_lane(left_lane, self.left_lane_history, is_left=True)
        right_lane = self._stabilize_lane(right_lane, self.right_lane_history, is_left=False)
        
        # 이전 프레임 저장
        self.prev_left_lane = left_lane
        self.prev_right_lane = right_lane
        
        return left_lane, right_lane
    
    def _classify_and_average_lanes(self, lines, width, height):
        """
        검출된 라인들을 좌우로 분류하고 평균화 (개선됨!)
        
        Args:
            lines: Hough Transform 결과
            width: 프레임 너비
            height: 프레임 높이
            
        Returns:
            left_lane, right_lane
        """
        left_lines = []
        right_lines = []
        
        # 화면 중앙
        center_x = width // 2
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # 기울기 계산
            if x2 - x1 == 0:
                continue
            
            slope = (y2 - y1) / (x2 - x1)
            
            # 너무 수평인 선 제거
            if abs(slope) < 0.3:
                continue
            
            # 화면 중앙 기준으로 좌우 분류 (더 명확하게!)
            # 선분의 중점 계산
            mid_x = (x1 + x2) // 2
            
            # 좌측 차선: 중점이 화면 왼쪽 & 음수 기울기
            if mid_x < center_x and slope < 0:
                left_lines.append(line[0])
            # 우측 차선: 중점이 화면 오른쪽 & 양수 기울기
            elif mid_x > center_x and slope > 0:
                right_lines.append(line[0])
        
        # 평균 차선 계산
        left_lane = self._average_lane(left_lines, height, width)
        right_lane = self._average_lane(right_lines, height, width)
        
        return left_lane, right_lane
    
    def _average_lane(self, lines, height, width):
        """
        여러 선분을 평균내어 하나의 차선으로 (개선됨 - 더 안정적)
        
        Args:
            lines: 차선 선분 리스트
            height: 프레임 높이
            width: 프레임 너비
            
        Returns:
            [(x1, y1), (x2, y2)] or None
        """
        if len(lines) == 0:
            return None
        
        # 모든 점 수집
        x_coords = []
        y_coords = []
        
        for line in lines:
            x1, y1, x2, y2 = line
            x_coords.extend([x1, x2])
            y_coords.extend([y1, y2])
        
        # 선형 회귀로 평균 차선 계산
        try:
            poly = np.polyfit(y_coords, x_coords, 1)
        except:
            return None
        
        # 차선의 시작점(하단)과 끝점(상단) 계산 - 고정!
        y1 = int(height * 0.98)  # 화면 하단 98%
        y2 = int(height * 0.35)  # 화면 상단 35%까지 - 항상 고정!
        
        x1 = int(poly[0] * y1 + poly[1])
        x2 = int(poly[0] * y2 + poly[1])
        
        # 화면 밖으로 나가는 것 방지
        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))
        
        return [(x1, y1), (x2, y2)]
    
    def _stabilize_lane(self, lane, history, is_left):
        """
        차선 안정화 - 이동 평균
        
        Args:
            lane: 현재 프레임 차선
            history: 차선 히스토리 리스트
            is_left: 좌측 차선 여부
            
        Returns:
            안정화된 차선
        """
        if lane is None:
            # 차선 감지 실패 시 이전 평균 사용
            if len(history) > 0:
                return self._average_history(history)
            else:
                return None
        
        # 히스토리에 추가
        history.append(lane)
        
        # 히스토리 길이 제한
        if len(history) > self.history_length:
            history.pop(0)
        
        # 이동 평균 계산
        return self._average_history(history)
    
    def _average_history(self, history):
        """
        히스토리의 이동 평균 계산
        
        Args:
            history: 차선 히스토리 리스트
            
        Returns:
            평균 차선
        """
        if len(history) == 0:
            return None
        
        # 모든 좌표의 평균
        x1_avg = int(np.mean([lane[0][0] for lane in history]))
        y1_avg = int(np.mean([lane[0][1] for lane in history]))
        x2_avg = int(np.mean([lane[1][0] for lane in history]))
        y2_avg = int(np.mean([lane[1][1] for lane in history]))
        
        return [(x1_avg, y1_avg), (x2_avg, y2_avg)]