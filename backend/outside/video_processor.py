"""
video_processor.py
영상 처리 통합 모듈 - 회전 메타데이터 처리 추가
"""

import cv2
import numpy as np
import subprocess
import json
from collections import deque

from .lane_detector import LaneDetector
from .lane_visualizer import LaneVisualizer


class VideoProcessor:
    """영상 처리 클래스"""
    
    def __init__(self):
        self.lane_detector = LaneDetector()
        self.lane_visualizer = None
        
        self.lane_positions = deque(maxlen=90)
        self.pixels_per_meter = None
        self.LANE_WIDTH_METERS = 3.5
        
        self.current_sdlp = 0.0
        self.current_deviation_m = 0.0
        self.sdlp_history = []
    
    def get_video_rotation(self, video_path):
        """
        영상의 회전 메타데이터 확인
        ffprobe 사용 (ffmpeg 설치 필요)
        """
        try:
            cmd = [
                'ffprobe', '-v', 'quiet',
                '-print_format', 'json',
                '-show_streams',
                video_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                data = json.loads(result.stdout)
                for stream in data.get('streams', []):
                    if stream.get('codec_type') == 'video':
                        # 회전 정보 확인 (여러 위치에 있을 수 있음)
                        rotation = stream.get('tags', {}).get('rotate', '0')
                        if rotation == '0':
                            # side_data_list에서도 확인
                            for side_data in stream.get('side_data_list', []):
                                if 'rotation' in side_data:
                                    rotation = str(side_data['rotation'])
                                    break
                        return int(rotation)
        except FileNotFoundError:
            print("⚠️ ffprobe 없음 - OpenCV 메타데이터로 시도")
        except Exception as e:
            print(f"⚠️ 회전 정보 확인 실패: {e}")
        
        return 0
    
    def get_rotation_from_opencv(self, cap):
        """
        OpenCV에서 회전 정보 확인 (백업 방법)
        """
        try:
            # OpenCV 4.5+ 에서 지원
            rotation = cap.get(cv2.CAP_PROP_ORIENTATION_META)
            if rotation in [90, 180, 270]:
                return int(rotation)
        except:
            pass
        return 0
    
    def rotate_frame(self, frame, rotation):
        """
        프레임 회전 처리
        """
        if rotation == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rotation == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        elif rotation == 270 or rotation == -90:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame
    
    def process_video(self, input_path, output_path, progress_callback=None):
        cap = cv2.VideoCapture(input_path)
        
        if not cap.isOpened():
            raise ValueError(f"영상을 열 수 없습니다: {input_path}")
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # 🎯 회전 정보 확인
        rotation = self.get_video_rotation(input_path)
        if rotation == 0:
            rotation = self.get_rotation_from_opencv(cap)
        
        print(f"📐 영상 회전 정보: {rotation}°")
        
        # 🎯 회전 시 가로/세로 변경
        if rotation in [90, 270, -90]:
            width = original_height
            height = original_width
        else:
            width = original_width
            height = original_height
        
        self.lane_visualizer = LaneVisualizer(None)
        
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
        
        print(f"✅ 영상 처리 시작: {total_frames} 프레임, {fps} fps, 크기: {width}x{height}")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # 🎯 프레임 회전 적용
            if rotation != 0:
                frame = self.rotate_frame(frame, rotation)
            
            processed_frame = self.process_frame(frame, frame_count, total_frames)
            out.write(processed_frame)
            
            if progress_callback:
                percent = int((frame_count / total_frames) * 100)
                progress_callback(percent, self.current_sdlp)
            
            if frame_count % 10 == 0:
                progress_pct = (frame_count / total_frames) * 100
                print(f"진행률: {progress_pct:.1f}% ({frame_count}/{total_frames}) - SDLP: {self.current_sdlp:.3f}m")
        
        cap.release()
        out.release()
        
        print(f"✅ 영상 처리 완료: {output_path}")
        
        avg_sdlp = np.mean(self.sdlp_history) if len(self.sdlp_history) > 0 else 0.0
        
        return {
            'total_frames': total_frames,
            'avg_sdlp': avg_sdlp,
            'output_path': output_path
        }
    
    def process_frame(self, frame, frame_count, total_frames):
        height, width = frame.shape[:2]
        
        left_lane, right_lane = self.lane_detector.detect_lanes(frame)
        
        if self.pixels_per_meter is None and left_lane and right_lane:
            lane_width_pixels = abs(right_lane[0][0] - left_lane[0][0])
            self.pixels_per_meter = lane_width_pixels / self.LANE_WIDTH_METERS
        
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
        
        if lane_center_x is not None:
            actual_vehicle_x = lane_center_x
        else:
            actual_vehicle_x = vehicle_center_x
        
        actual_vehicle_y = int(height * 0.92)
        
        result = self.lane_visualizer.draw_lane_area_ipm(
            frame, 
            left_lane, 
            right_lane, 
            actual_vehicle_x, 
            actual_vehicle_y
        )
        
        result = self.lane_visualizer.draw_info_overlay_advanced(
            result,
            self.current_sdlp,
            self.current_deviation_m,
            frame_count,
            total_frames
        )
        
        return result