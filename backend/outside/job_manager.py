"""
job_manager.py
작업 상태 및 진행률 관리
"""

from typing import Dict, Optional
from datetime import datetime
from dataclasses import dataclass, asdict


@dataclass
class JobStatus:
    """작업 상태 데이터 클래스"""
    job_id: str
    status: str  # 'processing', 'completed', 'failed'
    progress: int  # 0-100
    sdlp: float
    risk_score: int
    output_path: Optional[str]
    error: Optional[str]
    created_at: str
    updated_at: str
    
    def to_dict(self):
        """딕셔너리로 변환"""
        return asdict(self)


class JobManager:
    """작업 관리 클래스"""
    
    def __init__(self):
        self.jobs: Dict[str, JobStatus] = {}
    
    def create_job(self, job_id: str, output_path: str = None):
        """
        새 작업 생성
        
        Args:
            job_id: 작업 ID
            output_path: 출력 파일 경로
        """
        now = datetime.now().isoformat()
        
        self.jobs[job_id] = JobStatus(
            job_id=job_id,
            status='processing',
            progress=0,
            sdlp=0.0,
            risk_score=0,
            output_path=output_path,
            error=None,
            created_at=now,
            updated_at=now
        )
    
    def update_progress(self, job_id: str, progress: int, sdlp: float = 0.0):
        """
        진행률 업데이트
        
        Args:
            job_id: 작업 ID
            progress: 진행률 (0-100)
            sdlp: 현재 SDLP 값
        """
        if job_id not in self.jobs:
            return
        
        job = self.jobs[job_id]
        job.progress = min(progress, 100)
        job.sdlp = sdlp
        job.risk_score = self._calculate_risk_score(sdlp)
        job.updated_at = datetime.now().isoformat()
    
    def complete_job(self, job_id: str, result: dict):
        """
        작업 완료
        
        Args:
            job_id: 작업 ID
            result: 처리 결과
        """
        if job_id not in self.jobs:
            return
        
        job = self.jobs[job_id]
        job.status = 'completed'
        job.progress = 100
        job.sdlp = result.get('avg_sdlp', 0.0)
        job.risk_score = self._calculate_risk_score(job.sdlp)
        job.updated_at = datetime.now().isoformat()
    
    def fail_job(self, job_id: str, error: str):
        """
        작업 실패
        
        Args:
            job_id: 작업 ID
            error: 에러 메시지
        """
        if job_id not in self.jobs:
            return
        
        job = self.jobs[job_id]
        job.status = 'failed'
        job.error = error
        job.updated_at = datetime.now().isoformat()
    
    def get_job(self, job_id: str) -> Optional[JobStatus]:
        """
        작업 조회
        
        Args:
            job_id: 작업 ID
            
        Returns:
            JobStatus or None
        """
        return self.jobs.get(job_id)
    
    def _calculate_risk_score(self, sdlp: float) -> int:
        """
        SDLP 기반 위험도 점수 계산 (0-100)
        
        Args:
            sdlp: SDLP 값 (미터)
            
        Returns:
            위험도 점수 (0-100)
        """
        # SDLP 기준:
        # < 0.20m: 정상 (0-30점)
        # 0.20-0.30m: 의심 (30-70점)
        # >= 0.30m: 위험 (70-100점)
        
        if sdlp < 0.20:
            return int((sdlp / 0.20) * 30)
        elif sdlp < 0.30:
            return int(30 + ((sdlp - 0.20) / 0.10) * 40)
        else:
            return min(int(70 + ((sdlp - 0.30) / 0.20) * 30), 100)