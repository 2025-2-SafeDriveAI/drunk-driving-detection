class DrunkDrivingAnalyzer:
    """음주 운전 의심 행동 분석 클래스"""
    
    def __init__(self):
        self.total_frames = 0
        self.suspicious_frames = 0
        
        # 임계값 설정
        self.SDLP_THRESHOLD = 0.15  # 높을수록 좌우 흔들림이 심함
        self.DEPARTURE_THRESHOLD = 15  # 90프레임(3초) 중 이탈 횟수
        self.WEAVING_THRESHOLD = 5  # 방향 전환 횟수
    
    def analyze(self, lane_metrics):
        """
        차선 유지 상태를 분석하여 음주 의심 여부 판단
        
        Args:
            lane_metrics: lane_detector에서 반환한 지표 딕셔너리
                - sdlp: 차선 위치의 표준편차
                - departure_count: 이탈 횟수
                - direction_changes: 방향 전환 횟수
                - weaving_detected: S자 주행 여부
                
        Returns:
            result: 판별 결과 딕셔너리
                - is_suspicious: 음주 의심 여부 (bool)
                - level: 위험 수준 ('정상', '주의', '위험')
                - reasons: 의심 이유 리스트
                - confidence: 신뢰도 (0~1)
        """
        self.total_frames += 1
        
        sdlp = lane_metrics.get('sdlp', 0)
        departure_count = lane_metrics.get('departure_count', 0)
        direction_changes = lane_metrics.get('direction_changes', 0)
        weaving_detected = lane_metrics.get('weaving_detected', False)
        
        # 의심 플래그 및 점수 계산
        suspicious_flags = []
        risk_score = 0
        
        # 1. SDLP 체크 (좌우 흔들림)
        if sdlp > self.SDLP_THRESHOLD:
            suspicious_flags.append(f"차선 유지 불안정 (SDLP: {sdlp:.3f})")
            risk_score += 30
        
        # 2. 차선 이탈 빈도 체크
        if departure_count > self.DEPARTURE_THRESHOLD:
            suspicious_flags.append(f"잦은 차선 이탈 ({departure_count}회)")
            risk_score += 35
        
        # 3. S자 주행 패턴 체크
        if weaving_detected:
            suspicious_flags.append(f"S자 주행 패턴 감지")
            risk_score += 35
        
        # 최종 판단
        is_suspicious = len(suspicious_flags) >= 2 or risk_score >= 50
        
        if is_suspicious:
            self.suspicious_frames += 1
        
        # 위험 수준 결정
        if risk_score >= 70:
            level = "위험"
        elif risk_score >= 40:
            level = "주의"
        else:
            level = "정상"
        
        # 신뢰도 계산 (누적 프레임 고려)
        confidence = min(self.total_frames / 90, 1.0)  # 3초치 데이터로 100% 신뢰도
        
        result = {
            'is_suspicious': is_suspicious,
            'level': level,
            'reasons': suspicious_flags,
            'confidence': confidence,
            'risk_score': risk_score,
            'metrics': {
                'sdlp': sdlp,
                'departure_count': departure_count,
                'direction_changes': direction_changes
            }
        }
        
        return result
    
    def get_final_verdict(self):
        """
        전체 영상에 대한 최종 판단
        
        Returns:
            verdict: 최종 판단 딕셔너리
        """
        if self.total_frames == 0:
            return {
                'status': '분석 불가',
                'message': '처리된 프레임이 없습니다.'
            }
        
        suspicious_ratio = self.suspicious_frames / self.total_frames
        
        # 30% 이상의 프레임에서 의심 신호가 나타나면 음주 의심
        if suspicious_ratio >= 0.3:
            status = "🚨 음주 의심 대상자"
            message = f"영상의 {suspicious_ratio*100:.1f}%에서 비정상 주행 패턴이 감지되었습니다."
        elif suspicious_ratio >= 0.15:
            status = "⚠️ 주의 필요"
            message = f"일부 구간에서 불안정한 주행이 관찰되었습니다."
        else:
            status = "✅ 정상 주행"
            message = "정상적인 주행 패턴입니다."
        
        return {
            'status': status,
            'message': message,
            'suspicious_ratio': suspicious_ratio,
            'total_frames': self.total_frames,
            'suspicious_frames': self.suspicious_frames
        }