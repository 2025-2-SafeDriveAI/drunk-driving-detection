"""
video_processor.py
영상 처리 통합 모듈
"""

import cv2
import numpy as np
from collections import deque

from backend.outside.lane_detector import LaneDetector
from backend.outside.lane_visualizer import LaneVisualizer
# from ipm_transformer import IPMTransformer  ← 삭제!


class VideoProcessor:
    """영상 처리 클래스"""
    
    def __init__(self):
        self.lane_detector = LaneDetector()
        # self.ipm_transformer = IPMTransformer()  ← 삭제!
        self.lane_visualizer = None
        
        # SDLP 계산용
        self.lane_positions = deque(maxlen=90)
        self.pixels_per_meter = None
        self.LANE_WIDTH_METERS = 3.5
        
        # 통계
        self.current_sdlp = 0.0
        self.current_deviation_m = 0.0
        self.sdlp_history = []
    
    def process_video(self, input_path, output_path, progress_callback=None):
        """영상 처리 메인 함수"""
        cap = cv2.VideoCapture(input_path)
        
        if not cap.isOpened():
            raise ValueError(f"영상을 열 수 없습니다: {input_path}")
        
        # 영상 정보
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Visualizer 초기화 (IPM 없이!)
        self.lane_visualizer = LaneVisualizer(None)  # None으로 전달
        
        # VideoWriter 설정 (H.264 코덱)
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print("⚠️ avc1 코덱 실패, X264로 재시도...")
            fourcc = cv2.VideoWriter_fourcc(*'X264')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print("⚠️ X264 코덱 실패, mp4v로 재시도...")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        
        print(f"✅ 영상 처리 시작: {total_frames} 프레임, {fps} fps")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # 프레임 처리
            processed_frame = self.process_frame(frame, frame_count, total_frames)
            
            # 저장
            out.write(processed_frame)
            
            # 진행률 콜백
            if progress_callback:
                percent = int((frame_count / total_frames) * 100)
                progress_callback(percent, self.current_sdlp)
            
            # 콘솔 출력 (10프레임마다)
            if frame_count % 10 == 0:
                progress_pct = (frame_count / total_frames) * 100
                print(f"진행률: {progress_pct:.1f}% ({frame_count}/{total_frames}) - SDLP: {self.current_sdlp:.3f}m")
        
        cap.release()
        out.release()
        
        print(f"✅ 영상 처리 완료: {output_path}")
        
        # 통계 계산
        avg_sdlp = np.mean(self.sdlp_history) if len(self.sdlp_history) > 0 else 0.0
        
        return {
            'total_frames': total_frames,
            'avg_sdlp': avg_sdlp,
            'output_path': output_path
        }
    
    def process_frame(self, frame, frame_count, total_frames):
        """단일 프레임 처리"""
        height, width = frame.shape[:2]
        
        # 1. 차선 감지
        left_lane, right_lane = self.lane_detector.detect_lanes(frame)
        
        # 2. 픽셀-미터 변환 캘리브레이션
        if self.pixels_per_meter is None and left_lane and right_lane:
            lane_width_pixels = abs(right_lane[0][0] - left_lane[0][0])
            self.pixels_per_meter = lane_width_pixels / self.LANE_WIDTH_METERS
        
        # 3. 실제 차량 위치 계산
        vehicle_center_x = width // 2
        lane_center_x = None
        
        if left_lane and right_lane:
            lane_center_x = (left_lane[0][0] + right_lane[0][0]) // 2
            deviation_pixels = vehicle_center_x - lane_center_x
            
            self.lane_positions.append(deviation_pixels)
            
            if len(self.lane_positions) >= 90 and self.pixels_per_meter:
                positions_meters = [p / self.pixels_per_meter for p in self.lane_positions]
                self.current_sdlp = float(np.std(positions_meters))
                self.current_deviation_m = abs(deviation_pixels / self.pixels_per_meter)
                self.sdlp_history.append(self.current_sdlp)
        
        # 4. 실제 차량 위치
        if lane_center_x is not None:
            actual_vehicle_x = lane_center_x
        else:
            actual_vehicle_x = vehicle_center_x
        
        actual_vehicle_y = int(height * 0.95)
        
        # 5. 시각화
        result = self.lane_visualizer.draw_lane_area_ipm(
            frame, 
            left_lane, 
            right_lane, 
            actual_vehicle_x, 
            actual_vehicle_y
        )
        
        # 6. 정보 오버레이
        result = self.lane_visualizer.draw_info_overlay_advanced(
            result,
            self.current_sdlp,
            self.current_deviation_m,
            frame_count,
            total_frames
        )
        
        return result
