"""
realtime_flushing.py
홍조 감지 모듈 - rPPG + Autoencoder 기반
"""

import os
import cv2
import numpy as np
import torch
from collections import deque

from ..core.face_mesh import FaceMeshExtractor
from .rppg_face import CheekROIExtractor
from .oneclass_autoencoder import FlushingAutoencoder
from .rppg_extractor import POSRPPGExtractor, compute_window_amplitude


class FlushingDetector:
    def __init__(self):
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        MODEL_DIR = os.path.join(BASE_DIR, "models")

        scaler_path = os.path.join(MODEL_DIR, "autoencoder_scaler.npz")
        err_stats_path = os.path.join(MODEL_DIR, "autoencoder_error_stats.npz")
        model_path = os.path.join(MODEL_DIR, "autoencoder_flushing.pt")

        # Load normalizer
        if os.path.exists(scaler_path):
            scaler = np.load(scaler_path)
            self.mean = scaler["mean"]
            self.std = scaler["std"]
        else:
            print(f"[WARNING] scaler 파일 없음: {scaler_path}")
            self.mean = np.array([0.0, 0.0, 0.0])
            self.std = np.array([1.0, 1.0, 1.0])

        # Load AE threshold
        if os.path.exists(err_stats_path):
            err_stats = np.load(err_stats_path)
            self.THRESHOLD = err_stats["mean"] + 2 * err_stats["std"]
        else:
            print(f"[WARNING] error_stats 파일 없음: {err_stats_path}")
            self.THRESHOLD = 0.1

        # Model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = FlushingAutoencoder(input_dim=3).to(self.device)
        
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        else:
            print(f"[WARNING] 모델 파일 없음: {model_path}")
        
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

        self.last_features = {
            "smooth_err": 0.0,
            "mean_r": 0.0,
            "amp": 0.0,
            "threshold": float(self.THRESHOLD)
        }

        # Hybrid redness
        self.RED_THRESHOLD = 160
        self.decision_history = deque(maxlen=3)

    def adjust_gamma(self, image, gamma=2.0):
        inv = 1.0 / gamma
        table = (np.arange(256) / 255.0) ** inv * 255
        return cv2.LUT(image, table.astype("uint8"))

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        lm = self.face_mesh.process(rgb)
        if lm is None:
            self.last_features["smooth_err"] = 0.0
            self.last_features["mean_r"] = 0.0
            self.last_features["amp"] = 0.0
            return None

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

        if len(self.rgb_buffer) < self.FRAME_WINDOW:
            return None

        # WINDOW 계산 시작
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

        return bool(stable)

    def get_features(self):
        return self.last_features