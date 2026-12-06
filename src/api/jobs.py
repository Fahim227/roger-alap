from dataclasses import dataclass

import uuid
from dataclasses import dataclass, field
from datetime import datetime

from src.utils.helpers import get_logger

log = get_logger("api")


@dataclass
class IngestJob:
    id: str
    files: list[str]
    status: str = "queued"          # queued → running → done / failed
    chunks: int = 0
    error: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())




class JobStore:

    def __init__(self):
        self._jobs: dict[str, IngestJob] = {}

    def create_job(self,files: list[str]):
        job = IngestJob(id=uuid.uuid4().hex[:12], files=files)
        log.info(f"Job ------- {job.id} created")
        self._jobs[job.id] = job
        return  job

    def get(self, job_id: str) -> IngestJob | None:
        return self._jobs.get(job_id)