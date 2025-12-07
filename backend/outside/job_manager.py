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
        return asdict(self)


class JobManager:
    """작업 관리 클래스"""
    
    def __init__(self):
        self.jobs: Dict[str, JobStatus] = {}
    
    def create_job(self, job_id: str, output_path: str = None):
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
        if job_id not in self.jobs:
            return
        
        job = self.jobs[job_id]
        job.progress = min(progress, 100)
        job.sdlp = sdlp
        job.risk_score = self._calculate_risk_score(sdlp)
        job.updated_at = datetime.now().isoformat()
    
    def complete_job(self, job_id: str, result: dict):
        if job_id not in self.jobs:
            return
        
        job = self.jobs[job_id]
        job.status = 'completed'
        job.progress = 100
        job.sdlp = result.get('avg_sdlp', 0.0)
        job.risk_score = self._calculate_risk_score(job.sdlp)
        job.updated_at = datetime.now().isoformat()
    
    def fail_job(self, job_id: str, error: str):
        if job_id not in self.jobs:
            return
        
        job = self.jobs[job_id]
        job.status = 'failed'
        job.error = error
        job.updated_at = datetime.now().isoformat()
    
    def get_job(self, job_id: str) -> Optional[JobStatus]:
        return self.jobs.get(job_id)
    
    def _calculate_risk_score(self, sdlp: float) -> int:
        if sdlp < 0.20:
            return int((sdlp / 0.20) * 30)
        elif sdlp < 0.30:
            return int(30 + ((sdlp - 0.20) / 0.10) * 40)
        else:
            return min(int(70 + ((sdlp - 0.30) / 0.20) * 30), 100)
