import cv2
import numpy as np
from collections import deque


class LaneDetector:
    """차선 검출 및 형광색 표시 클래스"""
    
    def __init__(self):
        self.lane_positions = deque(maxlen=90)  # 3초치 위치 기록 (30fps 기준)
        self.departure_count = 0
        self.frame_count = 0
        
    def detect_and_draw(self, frame):
        """
        차선을 검출하고 형광색으로 표시
        
        Args:
            frame: 입력 프레임 (BGR)
            
        Returns:
            result_frame: 차선이 표시된 프레임
            lane_info: 차선 정보 딕셔너리
        """
        height, width = frame.shape[:2]
        
        # 1. 차선 검출
        edges = self._preprocess(frame)
        lines = self._detect_lines(edges)
        
        # 2. 좌우 차선 분리 (height도 같이 전달)
        left_lines, right_lines = self._separate_lanes(lines, width, height)
        
        # 3. 차선 사이 형광색 영역 그리기
        result_frame, lane_info = self._draw_lane_area(
            frame, left_lines, right_lines, width, height
        )
        
        return result_frame, lane_info
    
    # ======================================================================
    # 1) 전처리 단계: 차선 색(흰/노랑) 위주로 마스크 + Canny 엣지
    # ======================================================================
    def _preprocess(self, frame):
        """영상 전처리 (차선 색 필터 + Canny Edge Detection)"""
        # HLS 색공간으로 변환
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)

        # 흰색 차선 마스크
        lower_white = np.array([0, 180, 0])
        upper_white = np.array([255, 255, 255])
        white_mask = cv2.inRange(hls, lower_white, upper_white)

        # 노란색 차선 마스크
        lower_yellow = np.array([15, 40, 80])
        upper_yellow = np.array([35, 204, 255])
        yellow_mask = cv2.inRange(hls, lower_yellow, upper_yellow)

        # 흰 + 노란색만 남기기
        mask = cv2.bitwise_or(white_mask, yellow_mask)
        masked = cv2.bitwise_and(frame, frame, mask=mask)

        # 그레이스케일 변환
        gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)

        # 가우시안 블러로 노이즈 제거
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Canny Edge Detection
        edges = cv2.Canny(blur, 50, 150)

        return edges

    # ======================================================================
    # 2) Hough로 직선 검출: 도로 부분만 ROI로 사용
    # ======================================================================
    def _detect_lines(self, edges):
        """Hough Transform으로 직선 검출"""
        height, width = edges.shape
        
        # ROI (Region of Interest) 설정 - 화면 하단 도로 영역만 사용
        mask = np.zeros_like(edges)
        roi_vertices = np.array([[
            (int(width * 0.05), height),
            (int(width * 0.45), int(height * 0.6)),
            (int(width * 0.55), int(height * 0.6)),
            (int(width * 0.95), height)
        ]], dtype=np.int32)
        cv2.fillPoly(mask, roi_vertices, 255)
        masked_edges = cv2.bitwise_and(edges, mask)
        
        # Hough Line Transform (노이즈 줄이도록 파라미터 약간 타이트하게)
        lines = cv2.HoughLinesP(
            masked_edges,
            rho=1,
            theta=np.pi / 180,
            threshold=40,
            minLineLength=60,   # 너무 짧은 선 제거
            maxLineGap=50
        )
        
        return lines

    # ======================================================================
    # 3) 좌/우 차선 분리: 위치 + 길이 + 기울기 모두 필터링
    # ======================================================================
    def _separate_lanes(self, lines, width, height):
        """검출된 직선들을 좌우 차선으로 분리"""
        left_lines = []
        right_lines = []
        
        if lines is None:
            return left_lines, right_lines
        
        for line in lines:
            x1, y1, x2, y2 = line[0]

            # 화면 위쪽(하늘/건물)에 떠 있는 직선은 제외
            if y1 < height * 0.5 and y2 < height * 0.5:
                continue

            # 너무 짧은 선 제거
            length = np.hypot(x2 - x1, y2 - y1)
            if length < 50:
                continue
            
            # 기울기 계산 (0으로 나누기 방지)
            if x2 - x1 == 0:
                continue
            slope = (y2 - y1) / (x2 - x1)
            
            # 왼쪽 차선: 음의 기울기, 화면 왼쪽 영역
            if slope < -0.4 and x1 < width * 0.5 and x2 < width * 0.6:
                left_lines.append([x1, y1, x2, y2])

            # 오른쪽 차선: 양의 기울기, 화면 오른쪽 영역
            elif slope > 0.4 and x1 > width * 0.4 and x2 > width * 0.5:
                right_lines.append([x1, y1, x2, y2])
        
        return left_lines, right_lines
    
    # ======================================================================
    # 4) 여러 선분을 평균내서 한 개의 대표 직선으로 만들기
    # ======================================================================
    def _average_lines(self, lines, height, width):
        """여러 선분을 하나의 평균 직선으로 변환"""
        if not lines:
            return None
        
        x_coords = []
        y_coords = []
        
        for x1, y1, x2, y2 in lines:
            x_coords.extend([x1, x2])
            y_coords.extend([y1, y2])
        
        if len(x_coords) < 2:
            return None
        
        # 다항식 피팅 (1차 직선)
        poly = np.polyfit(y_coords, x_coords, 1)
        
        # y좌표는 화면 하단(height)부터 중간(height*0.6)까지
        y1 = height
        y2 = int(height * 0.6)
        
        x1 = int(poly[0] * y1 + poly[1])
        x2 = int(poly[0] * y2 + poly[1])
        
        return [x1, y1, x2, y2]
    
    # ======================================================================
    # 5) 차선 사이 형광 영역 + 위치 비율 계산
    # ======================================================================
    def _draw_lane_area(self, frame, left_lines, right_lines, width, height):
        """차선 사이 형광색 영역 그리기"""
        overlay = frame.copy()
        lane_info = {
            'left_detected': bool(left_lines),
            'right_detected': bool(right_lines),
            'position_ratio': None
        }
        
        # 좌우 차선을 각각 하나의 직선으로 평균화
        left_lane = self._average_lines(left_lines, height, width)
        right_lane = self._average_lines(right_lines, height, width)
        
        # 양쪽 차선이 모두 검출된 경우
        if left_lane and right_lane:
            # 사다리꼴 영역 포인트 생성
            pts = np.array([
                [left_lane[0], left_lane[1]],    # 왼쪽 하단
                [left_lane[2], left_lane[3]],    # 왼쪽 상단
                [right_lane[2], right_lane[3]],  # 오른쪽 상단
                [right_lane[0], right_lane[1]]   # 오른쪽 하단
            ], dtype=np.int32)
            
            # 형광 녹색으로 영역 채우기 (투명도 적용)
            cv2.fillPoly(overlay, [pts], (0, 255, 0))
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            
            # 차선 자체도 선으로 그리기 (더 명확하게)
            cv2.line(
                frame,
                (left_lane[0], left_lane[1]),
                (left_lane[2], left_lane[3]),
                (0, 255, 255),
                3
            )
            cv2.line(
                frame,
                (right_lane[0], right_lane[1]),
                (right_lane[2], right_lane[3]),
                (0, 255, 255),
                3
            )
            
            # 차량 위치 계산 (차선 중앙 대비)
            lane_center = (left_lane[0] + right_lane[0]) / 2
            vehicle_center = width / 2
            lane_width = abs(right_lane[0] - left_lane[0])
            
            if lane_width > 0:
                position_ratio = (vehicle_center - lane_center) / lane_width
                lane_info['position_ratio'] = position_ratio
                self.lane_positions.append(position_ratio)
        
        return frame, lane_info
    
    # ======================================================================
    # 6) 차선 이탈 지표 계산
    # ======================================================================
    def calculate_departure_metrics(self):
        """차선 이탈 지표 계산"""
        if len(self.lane_positions) < 30:  # 최소 1초 데이터 필요
            return {
                'sdlp': 0,
                'departure_count': 0,
                'status': '데이터 수집 중'
            }
        
        positions = list(self.lane_positions)
        
        # 1. SDLP (Standard Deviation of Lane Position)
        sdlp = float(np.std(positions))
        
        # 2. 최근 3초간 이탈 횟수
        departure_count = sum(1 for p in positions if abs(p) > 0.35)
        
        # 3. 좌우 흔들림 패턴 (방향 전환 횟수)
        direction_changes = 0
        for i in range(1, len(positions) - 1):
            if (positions[i-1] < -0.1 and positions[i+1] > 0.1) or \
               (positions[i-1] > 0.1 and positions[i+1] < -0.1):
                direction_changes += 1
        
        return {
            'sdlp': sdlp,
            'departure_count': departure_count,
            'direction_changes': direction_changes,
            'weaving_detected': direction_changes >= 5
        }
