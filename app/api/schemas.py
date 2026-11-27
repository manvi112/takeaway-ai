from datetime import date

from pydantic import BaseModel, Field

from app.domain import Job, JobStatus
from app.schemas import MeetingResult


class MeetingCreate(BaseModel):
    transcript: str = Field(min_length=1, max_length=60000)
    meeting_date: date
    title: str | None = None


class MeetingCreated(BaseModel):
    id: str
    status: JobStatus


class MeetingOut(BaseModel):
    id: str
    status: JobStatus
    result: MeetingResult | None = None
    error: str | None = None

    @classmethod
    def from_job(cls, job: Job) -> "MeetingOut":
        return cls(id=job.id, status=job.status, result=job.result, error=job.error)
