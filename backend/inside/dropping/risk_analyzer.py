from collections import deque
import numpy as np
import time

class RiskAnalyzer:
    """
    최근 window_sec 동안의 머리 움직임 패턴을 기반으로
    위험도를 평가하는 클래스.

    사용:
      - update(t, pitch_rel, yaw_rel, roll_rel, vel_pitch, vel_yaw, drop_event)
      - 주기적으로 evaluate(t) 호출 → (risk_level, features_dict)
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
        self.pitch_hist = deque()   # (t, pitch_rel)
        self.yaw_hist = deque()     # (t, yaw_rel)
        self.roll_hist = deque()    # (t, roll_rel)
        self.vel_pitch_hist = deque()  # (t, |vel_pitch|)
        self.vel_yaw_hist = deque()    # (t, |vel_yaw|)

        # drop 이벤트 저장
        self.drop_events = deque()  # (start, end, peak_drop)

        self.last_eval_t = None

    def _prune_old(self, t_now):
        # window 밖 데이터 제거
        cutoff = t_now - self.window_sec
        for dq in [self.pitch_hist, self.yaw_hist, self.roll_hist,
                   self.vel_pitch_hist, self.vel_yaw_hist]:
            while dq and dq[0][0] < cutoff:
                dq.popleft()

        # drop 이벤트도 시작 시간이 window 밖이면 제거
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

        # 드랍 관련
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

        # 각도 및 속도 관련
        def _get_vals(dq):
            if not dq:
                return np.array([])
            return np.array([v for _, v in dq])

        pitch_vals = _get_vals(self.pitch_hist)
        yaw_vals = _get_vals(self.yaw_hist)
        roll_vals = _get_vals(self.roll_hist)
        vel_pitch_vals = _get_vals(self.vel_pitch_hist)
        vel_yaw_vals = _get_vals(self.vel_yaw_hist)

        if pitch_vals.size > 0:
            features["pitch_std"] = float(np.std(pitch_vals))
        else:
            features["pitch_std"] = 0.0

        if yaw_vals.size > 0:
            features["yaw_std"] = float(np.std(yaw_vals))
        else:
            features["yaw_std"] = 0.0

        if vel_pitch_vals.size > 0:
            features["mean_abs_vel_pitch"] = float(np.mean(vel_pitch_vals))
        else:
            features["mean_abs_vel_pitch"] = 0.0

        if vel_yaw_vals.size > 0:
            features["mean_abs_vel_yaw"] = float(np.mean(vel_yaw_vals))
        else:
            features["mean_abs_vel_yaw"] = 0.0

        # 정면 유지 비율 (정상 범위 안에 있는 시간 비율)
        if self.pitch_hist and self.yaw_hist:
            # pitch/yaw 둘 다 window 내에 있을 때만
            n_frames = len(self.pitch_hist)
            cnt_normal = 0
            for (t_p, p), (t_y, y) in zip(self.pitch_hist, self.yaw_hist):
                if (abs(p) < self.normal_pitch_deg) and (abs(y) < self.normal_yaw_deg):
                    cnt_normal += 1
            features["normal_ratio"] = cnt_normal / max(1, n_frames)
        else:
            features["normal_ratio"] = 1.0  # 데이터 없으면 일단 정상으로 간주

        return features

    def evaluate(self, t_now):
        """
        eval_interval마다만 평가하도록 함.
        반환:
          (risk_level, features) 또는 (None, None)
        """
        if self.last_eval_t is None:
            self.last_eval_t = t_now
            return None, None

        if (t_now - self.last_eval_t) < self.eval_interval:
            return None, None

        self.last_eval_t = t_now

        features = self._compute_features(t_now)

        # ---- 간단한 규칙 기반 위험도 분류 ----
        score = 0

        # 1) drop 빈도/깊이
        if features["n_drops"] >= 3:
            score += 1
        if features["max_peak_drop"] >= 10.0:
            score += 1

        # 2) 흔들림 정도
        if features["mean_abs_vel_pitch"] > 3.0:
            score += 1
        if features["mean_abs_vel_yaw"] > 3.0:
            score += 1

        # 3) 정면 유지 비율
        if features["normal_ratio"] < 0.6:
            score += 1

        if score >= 3:
            risk_level = "WARNING"
        elif score == 2:
            risk_level = "CAUTION"
        else:
            risk_level = "NORMAL"

        return risk_level, features
