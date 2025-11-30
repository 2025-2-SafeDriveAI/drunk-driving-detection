import cv2


class VehicleDetector:
    """임시: YOLO 없이 동작하는 차량 탐지 클래스"""
    
    def __init__(self, model_path='models/yolov8n.pt'):
        print("⚠️ WARNING: YOLO model disabled due to PyTorch error")
        print("   Vehicle detection will be skipped.")
        print("   Only lane detection will work.")
        self.model = None
    
    def detect_vehicles(self, frame, confidence_threshold=0.3):
        cv2.putText(
            frame,
            "Vehicle Detection: Disabled",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 165, 255),
            2
        )
        return frame, 0