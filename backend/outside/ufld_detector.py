# ufld_detector.py

import torch
import numpy as np
import scipy.special
from PIL import Image
import cv2
from torchvision import transforms
from model.model import parsingNet
from data.constant import culane_row_anchor

# config에서 상수들을 가져옵니다. (전역 상수 정의)
DEVICE = torch.device("cpu")
GRIDING_NUM = 200 
CLS_NUM_PER_LANE = 18 
ROW_ANCHOR = culane_row_anchor
NUM_LANES = 4 

class UFLDDetector: 
    """
    UFLD(Ultra-Fast Lane Detection) 모델 초기화,
    입력 이미지에서 차선 픽셀 좌표를 추출.
    """
    def __init__(self, model_path, model_type='18'):
        try:
            # 1. 모델 구조 정의
            self.model = parsingNet(pretrained = False, backbone=model_type,
                                    # 모델 출력 크기 설정: (그리드 수 + 1, 앵커 수, 차선 수)
                                    cls_dim = (GRIDING_NUM + 1, CLS_NUM_PER_LANE, NUM_LANES),
                                    use_aux=False).to(DEVICE) 
            
            # 2. 가중치 로드 및 CPU/GPU 맵핑
            state_dict = torch.load(model_path, map_location = 'cpu')['model'] 
            compatible_state_dict = {}

            for k, v in state_dict.items():
                if 'module.' in k:
                    compatible_state_dict[k[7:]] = v
                else:
                    compatible_state_dict[k] = v

            # 모델 가중치 로드 및 평가 모드 설정
            self.model.load_state_dict(compatible_state_dict, strict = False) 
            self.model.eval() # 추론 모드로 설정
            print("✅ UFLD parsingNet 모델 로드 성공. (CPU 모드)")
            
        except Exception as e:
            self.model = None
            print(f"❌ ERROR: UFLD 모델 로드 실패. 설정 확인 필요. ({e})")
            
        # 3. 이미지 전처리 설정
        self.resize_height = 288 
        self.resize_width = 800 
        self.data_transform = transforms.Compose([
            transforms.Resize((self.resize_height, self.resize_width)), # 이미지 크기 조정
            transforms.ToTensor(), # 이미지를 PyTorch 텐서로 변환
            # 이미지 픽셀 값을 표준화 (모델 학습 시 사용된 평균/표준편차)
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def preprocess(self, img):
        """
        입력 프레임(cv2/numpy 배열)을 UFLD 모델 입력에 맞게 변환.
        """
        # BGR을 RGB로 변환 후 PIL Image 객체 생성
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        # 전처리 파이프라인을 적용하고 배치 차원(unsqueeze(0))을 추가
        return self.data_transform(img).unsqueeze(0).to(DEVICE)
    
    def get_coordinates(self, out, width, height):
        """
        UFLD 모델의 출력(텐서)을 해석하여 실제 이미지 픽셀 좌표를 계산.
        
        Args:
            out (torch.Tensor): UFLD 모델의 로짓 출력.
            width (int): 원본 이미지의 너비.
            height (int): 원본 이미지의 높이.
        
        Returns:
            list[np.ndarray]: 감지된 각 차선에 대한 (x, y) 좌표 목록.
        """
        if out is None: return []
        
        # 1. 모델 출력 후처리
        out_j = out[0].data.cpu().numpy()
        out_j = out_j[:, ::-1, :] # Y축 순서를 뒤집음 (앵커 순서 맞추기 위함)
        
        # 2. 출력값을 Softmax를 적용하여 확률 분포로 변환
        prob = scipy.special.softmax(out_j[:-1, :, :], axis=0) 
        
        # 3. 차선의 X 좌표 예측 (기댓값 계산)
        # 모든 그리드의 확률을 반영한 평균 계산 -> 정확도 높임
        idx = np.arange(GRIDING_NUM) + 1 
        idx = idx.reshape(-1, 1, 1)
        loc = np.sum(prob * idx, axis=0)
        
        # 4. 차선이 감지되지 않은 앵커 포인트 정리
        out_j = np.argmax(out_j, axis=0)
        loc[out_j == GRIDING_NUM] = 0 
        out_j = loc
        
        lanes_coords = []
        
        # 5. 픽셀 좌표로 변환하기 위한 상수 설정
        IMG_W_IN = 800 
        IMG_H_IN = 288 
        COL_SAMPLE = np.linspace(0, IMG_W_IN - 1, GRIDING_NUM) 
        COL_SAMPLE_W = COL_SAMPLE[1] - COL_SAMPLE[0]
        
        # 6. 감지된 차선별로 좌표 추출
        for i in range(out_j.shape[1]): # i는 차선 인덱스 (0~3)
            lane_pts = []
            
            # 차선이 유효한 점을 3개 이상 가질 때만 처리
            if np.sum(out_j[:, i] != 0) > 2:
                for k in range(out_j.shape[0]): 
                    if out_j[k, i] > 0: 
                        # X 좌표 계산: (그리드 인덱스 * 그리드 폭) * (원본 너비 / 입력 너비)
                        x_coord = int(out_j[k, i] * COL_SAMPLE_W * width / IMG_W_IN) - 1
                        # Y 좌표 계산: ROW_ANCHOR[앵커 인덱스] * (원본 높이 / 입력 높이)
                        y_coord = int(height * (ROW_ANCHOR[CLS_NUM_PER_LANE-1-k] / IMG_H_IN)) - 1
                        
                        lane_pts.append((x_coord, y_coord))
                lanes_coords.append(np.array(lane_pts, dtype=np.int32))

        return lanes_coords