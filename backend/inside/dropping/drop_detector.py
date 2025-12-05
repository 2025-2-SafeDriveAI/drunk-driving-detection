class HeadDropDetector:
    """
    pitch_rel 스트림을 받아서 head drop 이벤트를 감지.
    정의:
      - baseline보다 pitch가 TH_ENTER 이상 더 "숙여지고"
      - T_HOLD 이상 유지되면 drop 한 번으로 기록
    """

    def __init__(
        self,
        alpha_ema=0.2,
        baseline_smooth=0.998,
        th_enter=2.0,
        th_exit=2.0,
        t_hold=0.35,
        cooldown=1.0,
    ):
        self.alpha_ema = alpha_ema
        self.baseline_smooth = baseline_smooth
        self.th_enter = th_enter
        self.th_exit = th_exit
        self.t_hold = t_hold
        self.cooldown = cooldown

        self.ema = None
        self.baseline = None
        self.state = "idle" 
        self.drop_start = None
        self.peak_drop = 0.0
        self.cooldown_end = 0.0

    def reset(self):
        """baseline / 상태 초기화 (영점 재조절용)"""
        self.ema = None
        self.baseline = None
        self.state = "idle"
        self.drop_start = None
        self.peak_drop = 0.0
        self.cooldown_end = 0.0

    def update(self, pitch_rel, t):
        """
        pitch_rel: '정면 기준' 상대 pitch (숙이면 +, 들면 -)
        t: 현재 시간 (초)

        반환:
          drop_event or None, 그리고 디버깅용 값들
          drop_event = (start_t, end_t, peak_drop)
        """
        # EMA 업데이트
        if self.ema is None:
            self.ema = pitch_rel
        else:
            self.ema = self.alpha_ema * pitch_rel + (1 - self.alpha_ema) * self.ema

        # baseline 초기화
        if self.baseline is None:
            self.baseline = self.ema

        # baseline 기준으로 얼마나 더 숙였는지
        drop = self.ema - self.baseline  # 숙이면 + 방향

        drop_event = None

        if self.state == "idle":
            if drop >= self.th_enter:
                self.state = "dropping"
                self.drop_start = t
                self.peak_drop = drop
            else:
                # 평소 자세에 baseline을 천천히 맞춰줌
                self.baseline = (
                    self.baseline_smooth * self.baseline
                    + (1 - self.baseline_smooth) * self.ema
                )

        elif self.state == "dropping":
            self.peak_drop = max(self.peak_drop, drop)

            if drop < self.th_exit:
                # 다시 올라가 버리면 드롭 취소
                self.state = "idle"
                self.drop_start = None
                self.peak_drop = 0.0
            else:
                # 일정 시간 유지되면 드롭 확정
                if (t - self.drop_start) >= self.t_hold:
                    drop_event = (self.drop_start, t, float(self.peak_drop))
                    self.state = "down"
                    self.cooldown_end = t + self.cooldown
                    self.drop_start = None
                    self.peak_drop = 0.0

        elif self.state == "down":
            if t >= self.cooldown_end:
                self.state = "idle"

        return drop_event, drop, self.ema, self.baseline, self.state
