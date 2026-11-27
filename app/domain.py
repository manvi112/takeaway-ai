"""Core objects the layers pass between each other. Knows nothing about HTTP or the database."""

from enum import StrEnum

from pydantic import BaseModel

from app.schemas import MeetingResult


class JobStatus(StrEnum):
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"


class Job(BaseModel):
    id: str
    status: JobStatus
    result: MeetingResult | None = None
    error: str | None = None
