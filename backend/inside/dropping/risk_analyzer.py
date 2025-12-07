from collections import deque
import numpy as np


class RiskAnalyzer:
    """
    최근 window_sec 동안의 머리 움직임 패턴을 기반으로
    위험도를 평가하는 클래스.
    """

    def __init__(self,
                 window_sec=60.0,
                 eval_interval=2.0,
                 normal_pitch_deg=3.0,
                 normal_yaw_deg=5.0):
        self.window_sec = window_sec
        self.eval_interval = eval_interval
        self.normal_pitch_deg = normal_pitch_deg
        self.normal_yaw_deg = normal_yaw_deg

        # 시계열 저장
        self.pitch_hist = deque()
        self.yaw_hist = deque()
        self.roll_hist = deque()
        self.vel_pitch_hist = deque()
        self.vel_yaw_hist = deque()

        # drop 이벤트 저장
        self.drop_events = deque()

        self.last_eval_t = None

    def _prune_old(self, t_now):
        cutoff = t_now - self.window_sec
        for dq in [self.pitch_hist, self.yaw_hist, self.roll_hist,
                   self.vel_pitch_hist, self.vel_yaw_hist]:
            while dq and dq[0][0] < cutoff:
                dq.popleft()

        while self.drop_events and self.drop_events[0][0] < cutoff:
            self.drop_events.popleft()

    def update(self, t, pitch_rel, yaw_rel, roll_rel, vel_pitch, vel_yaw, drop_event=None):
        self.pitch_hist.append((t, pitch_rel))
        self.yaw_hist.append((t, yaw_rel))
        self.roll_hist.append((t, roll_rel))
        self.vel_pitch_hist.append((t, abs(vel_pitch)))
        self.vel_yaw_hist.append((t, abs(vel_yaw)))

        if drop_event is not None:
            self.drop_events.append(drop_event)

        self._prune_old(t)

    def _compute_features(self, t_now):
        features = {}

        n_drops = len(self.drop_events)
        if n_drops > 0:
            peak_drops = [d[2] for d in self.drop_events]
            durations = [d[1] - d[0] for d in self.drop_events]
            features["n_drops"] = n_drops
            features["max_peak_drop"] = float(np.max(peak_drops))
            features["mean_peak_drop"] = float(np.mean(peak_drops))
            features["total_drop_time"] = float(np.sum(durations))
        else:
            features["n_drops"] = 0
            features["max_peak_drop"] = 0.0
            features["mean_peak_drop"] = 0.0
            features["total_drop_time"] = 0.0

        def _get_vals(dq):
            if not dq:
                return np.array([])
            return np.array([v for _, v in dq])

        pitch_vals = _get_vals(self.pitch_hist)
        yaw_vals = _get_vals(self.yaw_hist)
        vel_pitch_vals = _get_vals(self.vel_pitch_hist)
        vel_yaw_vals = _get_vals(self.vel_yaw_hist)

        features["pitch_std"] = float(np.std(pitch_vals)) if pitch_vals.size > 0 else 0.0
        features["yaw_std"] = float(np.std(yaw_vals)) if yaw_vals.size > 0 else 0.0
        features["mean_abs_vel_pitch"] = float(np.mean(vel_pitch_vals)) if vel_pitch_vals.size > 0 else 0.0
        features["mean_abs_vel_yaw"] = float(np.mean(vel_yaw_vals)) if vel_yaw_vals.size > 0 else 0.0

        if self.pitch_hist and self.yaw_hist:
            n_frames = len(self.pitch_hist)
            cnt_normal = 0
            for (t_p, p), (t_y, y) in zip(self.pitch_hist, self.yaw_hist):
                if (abs(p) < self.normal_pitch_deg) and (abs(y) < self.normal_yaw_deg):
                    cnt_normal += 1
            features["normal_ratio"] = cnt_normal / max(1, n_frames)
        else:
            features["normal_ratio"] = 1.0

        return features

    def evaluate(self, t_now):
        if self.last_eval_t is None:
            self.last_eval_t = t_now
            return None, None

        if (t_now - self.last_eval_t) < self.eval_interval:
            return None, None

        self.last_eval_t = t_now

        features = self._compute_features(t_now)

        score = 0

        if features["n_drops"] >= 3:
            score += 1
        if features["max_peak_drop"] >= 10.0:
            score += 1
        if features["mean_abs_vel_pitch"] > 3.0:
            score += 1
        if features["mean_abs_vel_yaw"] > 3.0:
            score += 1
        if features["normal_ratio"] < 0.6:
            score += 1

        if score >= 3:
            risk_level = "WARNING"
        elif score == 2:
            risk_level = "CAUTION"
        else:
            risk_level = "NORMAL"

        return risk_level, features
