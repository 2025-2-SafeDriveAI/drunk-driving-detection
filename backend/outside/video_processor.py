import cv2
import os
from lane_detector import LaneDetector
from drunk_analyzer import DrunkDrivingAnalyzer


class VideoProcessor:
    """영상 처리 메인 클래스 (차선 검출 + 음주 판별)"""
    
    def __init__(self):
        print("Initializing VideoProcessor...")
        
        # 차선 검출 및 음주 분석 모듈만 초기화
        self.lane_detector = LaneDetector()
        self.drunk_analyzer = DrunkDrivingAnalyzer()
        
        print("VideoProcessor initialized!")
    
    def process_video(self, input_path, output_path, progress_callback=None):
        """
        영상을 처리하여 차선 검출, 음주 판별 수행
        
        Args:
            input_path: 입력 영상 경로
            output_path: 출력 영상 경로
            progress_callback: 진행률 콜백 함수 (선택)
            
        Returns:
            result: 처리 결과 딕셔너리
        """
        print(f"Processing video: {input_path}")
        
        # 영상 열기
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {input_path}")
        
        # 영상 정보 가져오기
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video info: {width}x{height} @ {fps}fps, {total_frames} frames")
        
        # 출력 영상 설정 (H.264 코덱 - 브라우저 호환)
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print("⚠️ avc1 codec failed, trying mp4v...")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        last_analysis = None
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # === 1. 차선 검출 및 형광색 표시 ===
                frame, lane_info = self.lane_detector.detect_and_draw(frame)
                
                # === 2. 음주 의심 분석 (30프레임마다) ===
                if frame_count % 30 == 0:  # 1초마다
                    lane_metrics = self.lane_detector.calculate_departure_metrics()
                    last_analysis = self.drunk_analyzer.analyze(lane_metrics)
                
                # === 3. 화면에 정보 표시 ===
                self._draw_info_overlay(frame, last_analysis)
                
                # 처리된 프레임 저장
                out.write(frame)
                
                # 진행률 콜백
                if progress_callback and frame_count % 30 == 0:
                    progress = int((frame_count / total_frames) * 100)
                    progress_callback(progress)
                
                # 진행 상황 출력
                if frame_count % 100 == 0:
                    print(f"Processed {frame_count}/{total_frames} frames ({frame_count/total_frames*100:.1f}%)")
        
        finally:
            cap.release()
            out.release()
        
        # === 최종 판단 ===
        final_verdict = self.drunk_analyzer.get_final_verdict()
        
        print(f"Processing complete! Output saved to: {output_path}")
        print(f"Final verdict: {final_verdict['status']}")
        
        return {
            'success': True,
            'output_path': output_path,
            'total_frames': frame_count,
            'final_verdict': final_verdict,
            'video_info': {
                'fps': fps,
                'width': width,
                'height': height
            }
        }
    
    def _draw_info_overlay(self, frame, analysis):
        """
        프레임에 분석 정보 오버레이
        
        Args:
            frame: 프레임
            analysis: 분석 결과
        """
        height, width = frame.shape[:2]
        
        # 반투명 배경
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 130), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # 텍스트 정보
        y_offset = 40
        line_height = 30
        
        # 분석 결과
        if analysis:
            level = analysis.get('level', '분석 중')
            risk_score = analysis.get('risk_score', 0)
            
            # 레벨에 따라 색상 변경
            if level == "위험":
                color = (0, 0, 255)  # 빨강
            elif level == "주의":
                color = (0, 165, 255)  # 주황
            else:
                color = (0, 255, 0)  # 초록
            
            cv2.putText(
                frame, f"Status: {level}",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )
            y_offset += line_height
            
            cv2.putText(
                frame, f"Risk Score: {risk_score}",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
            y_offset += line_height
            
            # SDLP 표시
            metrics = analysis.get('metrics', {})
            sdlp = metrics.get('sdlp', 0)
            cv2.putText(
                frame, f"SDLP: {sdlp:.3f}",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
        else:
            # 분석 전
            cv2.putText(
                frame, "Analyzing...",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )


def main():
    """테스트용 메인 함수"""
    processor = VideoProcessor()
    
    # 테스트 영상 처리
    input_video = "uploads/test.mp4"
    output_video = "outputs/result.mp4"
    
    if os.path.exists(input_video):
        result = processor.process_video(input_video, output_video)
        print("\n=== Processing Result ===")
        print(f"Success: {result['success']}")
        print(f"Final Verdict: {result['final_verdict']}")
    else:
        print(f"Test video not found: {input_video}")


if __name__ == "__main__":
    main()