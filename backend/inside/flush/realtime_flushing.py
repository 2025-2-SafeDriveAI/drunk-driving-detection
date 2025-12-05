# backend/inside/flush/realtime_flushing.py

import os
import cv2
import numpy as np
import torch
from collections import deque

# from backend.inside.core.face_mesh import FaceMeshExtractor
# from backend.inside.flush.rppg_face import CheekROIExtractor
# from backend.inside.flush.oneclass_autoencoder import FlushingAutoencoder
# from backend.inside.flush.rppg_extractor import POSRPPGExtractor, compute_window_amplitude
# 위 import 문들은 이미 파일에 존재할 것이므로 생략하고 클래스 내부만 수정합니다.

from backend.inside.core.face_mesh import FaceMeshExtractor
from backend.inside.flush.rppg_face import CheekROIExtractor
from backend.inside.flush.oneclass_autoencoder import FlushingAutoencoder
from backend.inside.flush.rppg_extractor import POSRPPGExtractor, compute_window_amplitude


class FlushingDetector:
    def __init__(self):
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        MODEL_DIR = os.path.join(BASE_DIR, "models")

        scaler_path = os.path.join(MODEL_DIR, "autoencoder_scaler.npz")
        err_stats_path = os.path.join(MODEL_DIR, "autoencoder_error_stats.npz")
        model_path = os.path.join(MODEL_DIR, "autoencoder_flushing.pt")

        # Load normalizer
        scaler = np.load(scaler_path)
        self.mean = scaler["mean"]
        self.std = scaler["std"]

        # Load AE threshold
        err_stats = np.load(err_stats_path)
        self.THRESHOLD = err_stats["mean"] + 2 * err_stats["std"]

        # Model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = FlushingAutoencoder(input_dim=3).to(self.device)
        # 📌 torch 파일 로드는 파일 경로가 다를 수 있습니다. 필요한 경우 경로를 조정하세요.
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

        # ROI extract
        self.face_mesh = FaceMeshExtractor()
        self.roi_extractor = CheekROIExtractor(roi_scale=0.20)

        # rPPG
        self.rppg = POSRPPGExtractor(fs=30)

        # Window settings
        self.FRAME_WINDOW = 150
        self.rgb_buffer = []
        self.r_buffer = []

        # Smoothing
        self.smooth_err = None
        self.SMOOTH_ALPHA = 0.9

        # 🔥 추가: 현재 스무딩 에러 값을 포함한 특징 딕셔너리 저장용
        self.last_features = {
            "smooth_err": 0.0,
            "mean_r": 0.0,
            "amp": 0.0,
            "threshold": self.THRESHOLD
        }

        # Hybrid redness
        self.RED_THRESHOLD = 160
        self.decision_history = deque(maxlen=3)

    def adjust_gamma(self, image, gamma=2.0):
        inv = 1.0 / gamma
        table = (np.arange(256) / 255.0) ** inv * 255
        return cv2.LUT(image, table.astype("uint8"))

    def process(self, frame):
        """
        Returns:
            None → 아직 150프레임 미만 (결과 없음)
            True / False → 150프레임 단위로 계산된 결과
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        lm = self.face_mesh.process(rgb)
        if lm is None:
            # 🔥 얼굴이 없을 때, 특징을 0으로 리셋
            self.last_features["smooth_err"] = 0.0
            self.last_features["mean_r"] = 0.0
            self.last_features["amp"] = 0.0
            return None  # 얼굴 없음 → 판정 불가

        left_skin, right_skin, _, _ = self.roi_extractor.extract_rois(frame, lm)
        if left_skin.size == 0 or right_skin.size == 0:
            self.last_features["smooth_err"] = 0.0
            self.last_features["mean_r"] = 0.0
            self.last_features["amp"] = 0.0
            return None

        # Gamma on ROI
        left_g = self.adjust_gamma(left_skin)
        right_g = self.adjust_gamma(right_skin)

        H = min(left_g.shape[0], right_g.shape[0])
        W = min(left_g.shape[1], right_g.shape[1])
        merged = np.concatenate([left_g[:H, :W], right_g[:H, :W]], axis=1)

        mean_rgb = merged.reshape(-1, 3).mean(axis=0)

        self.rgb_buffer.append(mean_rgb)
        self.r_buffer.append(mean_rgb[0])

        # -------------------------------
        # 🔥 아직 window 미충분 → 판정 X
        # -------------------------------
        if len(self.rgb_buffer) < self.FRAME_WINDOW:
            # 윈도우 미충분 시 마지막 계산값 유지
            return None

        # ========================
        #   WINDOW 계산 시작
        # ========================
        rgb_ts = np.array(self.rgb_buffer)
        amp = compute_window_amplitude(self.rppg.extract(rgb_ts))
        mean_R = float(np.mean(self.r_buffer))
        std_R = float(np.std(self.r_buffer))

        feat = np.array([amp, mean_R, std_R], dtype=np.float32)
        feat_norm = (feat - self.mean) / (self.std + 1e-8)
        feat_tensor = torch.tensor(feat_norm, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            recon, _ = self.model(feat_tensor)
            err = torch.mean((feat_tensor - recon) ** 2).item()

        # Smoothing
        if self.smooth_err is None:
            self.smooth_err = err
        else:
            self.smooth_err = (
                self.SMOOTH_ALPHA * self.smooth_err +
                (1 - self.SMOOTH_ALPHA) * err
            )

        # 🔥 변경: 특징 딕셔너리에 값 업데이트
        self.last_features["smooth_err"] = self.smooth_err 
        self.last_features["mean_r"] = mean_R
        self.last_features["amp"] = amp
        
        ae_flush = self.smooth_err < self.THRESHOLD
        red_flush = mean_R > self.RED_THRESHOLD
        hybrid = int(ae_flush or red_flush)

        self.decision_history.append(hybrid)
        stable = (sum(self.decision_history) > len(self.decision_history) // 2)

        # Reset window
        self.rgb_buffer.clear()
        self.r_buffer.clear()

        # ========================
        # 🔥 150프레임마다 1번만 return
        # ========================
        return bool(stable)
    


    # 🔥 변경: 특징 딕셔너리를 통째로 반환
    def get_features(self):
        """
        Autoencoder 복원 오차 및 특징 값들을 반환
        """
        return self.last_features