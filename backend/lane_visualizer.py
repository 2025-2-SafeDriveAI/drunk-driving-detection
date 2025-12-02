"""
lane_visualizer.py
도로 위 차량 경로 추적 - 과거는 아래로!
"""

import cv2
import numpy as np


class LaneVisualizer:
    """차선 및 주행 영역 시각화 클래스"""
    
    def __init__(self, ipm_transformer):
        """
        Args:
            ipm_transformer: IPMTransformer 인스턴스 (사용 안 함)
        """
        self.ipm_transformer = ipm_transformer
        
        # 색상 설정
        self.vehicle_marker_color = (0, 255, 255)  # 노란색 (차량)
        self.vehicle_path_color = (0, 0, 255)      # 빨간색 (경로)
        
        # 차량 경로 추적
        self.vehicle_path_history = []  # [(x, y), ...]
        self.max_path_length = 100      # 최대 경로 길이
        self.path_scroll_speed = 3      # 경로가 아래로 내려가는 속도
    
    def draw_lane_area_ipm(self, frame, left_lane, right_lane, vehicle_x, vehicle_y):
        """
        도로 위 차량 경로 추적 및 시각화
        
        Args:
            frame: 입력 프레임
            left_lane: 좌측 차선 (미사용)
            right_lane: 우측 차선 (미사용)
            vehicle_x: 차량 X 좌표 (좌우 위치)
            vehicle_y: 차량 Y 좌표 (미사용)
            
        Returns:
            시각화된 프레임
        """
        height, width = frame.shape[:2]
        
        # 차량은 항상 화면 85% 위치에 고정
        vehicle_fixed_y = int(height * 0.85)
        
        # 1. 새로운 점을 차량 위치에 추가
        self.vehicle_path_history.append([vehicle_x, vehicle_fixed_y])
        
        # 2. 모든 과거 경로를 아래로 이동! (차가 전진하는 효과)
        for i in range(len(self.vehicle_path_history) - 1):  # 마지막 점(현재)은 제외
            self.vehicle_path_history[i][1] += self.path_scroll_speed  # Y좌표 증가 = 아래로 이동
        
        # 3. 화면 밖으로 나간 점들 제거 (화면 아래쪽으로 벗어난 것들)
        self.vehicle_path_history = [
            point for point in self.vehicle_path_history 
            if point[1] < height  # 화면 높이보다 작으면 화면 안에 있음
        ]
        
        # 4. 경로 길이 제한 (너무 길어지지 않도록)
        if len(self.vehicle_path_history) > self.max_path_length:
            self.vehicle_path_history = self.vehicle_path_history[-self.max_path_length:]
        
        # 5. 빨간색 경로 그리기!
        if len(self.vehicle_path_history) >= 2:
            # 경로를 numpy 배열로 변환
            path_points = np.array(self.vehicle_path_history, dtype=np.int32)
            
            # 빨간색 선으로 도로에 그리기 (굵게!)
            cv2.polylines(
                frame,
                [path_points],
                isClosed=False,
                color=self.vehicle_path_color,  # 빨간색
                thickness=8,
                lineType=cv2.LINE_AA  # 부드러운 선
            )
            
            # 경로 위에 점들도 찍기 (더 명확하게)
            for point in self.vehicle_path_history:
                if 0 <= point[1] < height:  # 화면 안에 있는 점만
                    cv2.circle(frame, tuple(point), 3, self.vehicle_path_color, -1)
        
        # 6. 현재 차량 위치 마커 (노란색 점)
        cv2.circle(frame, (vehicle_x, vehicle_fixed_y), 12, self.vehicle_marker_color, -1)
        cv2.circle(frame, (vehicle_x, vehicle_fixed_y), 14, (0, 0, 0), 2)  # 검은 테두리
        
        return frame
    
    def draw_info_overlay_advanced(self, frame, sdlp, deviation_m, frame_count, total_frames):
        """
        고급 정보 오버레이 (Deviation, P 값 표시)
        
        Args:
            frame: 입력 프레임
            sdlp: 현재 SDLP 값 (Deviation)
            deviation_m: 현재 편차 (미터) (P 값)
            frame_count: 현재 프레임 번호
            total_frames: 전체 프레임 수
            
        Returns:
            정보가 표시된 프레임
        """
        height, width = frame.shape[:2]
        
        # 1. 화면 좌측 상단: Deviation (SDLP)
        deviation_text = f"Deviation: {sdlp:.2f}"
        
        # 배경 박스
        text_size = cv2.getTextSize(deviation_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.rectangle(
            frame,
            (10, 10),
            (20 + text_size[0], 50),
            (0, 0, 0),
            -1
        )
        
        # 텍스트
        cv2.putText(
            frame,
            deviation_text,
            (15, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )
        
        # 2. 화면 우측 상단: P 값 (편차)
        p_text = f"P: {deviation_m:.2f} m"
        
        text_size_p = cv2.getTextSize(p_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.rectangle(
            frame,
            (width - text_size_p[0] - 20, 10),
            (width - 10, 50),
            (0, 0, 0),
            -1
        )
        
        cv2.putText(
            frame,
            p_text,
            (width - text_size_p[0] - 15, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )
        
        return frame
    
    def reset_path(self):
        """경로 히스토리 초기화 (새 영상 처리 시 사용)"""
        self.vehicle_path_history = []
    
    # 하위 호환성을 위한 래퍼 함수들
    def draw_lane_area(self, frame, left_lane, right_lane):
        """하위 호환성을 위한 래퍼"""
        height, width = frame.shape[:2]
        vehicle_x = width // 2
        vehicle_y = int(height * 0.85)
        return self.draw_lane_area_ipm(frame, left_lane, right_lane, vehicle_x, vehicle_y)
    
    def draw_info_overlay(self, frame, sdlp, frame_count, total_frames):
        """하위 호환성을 위한 래퍼"""
        return self.draw_info_overlay_advanced(frame, sdlp, 0.0, frame_count, total_frames)