"""Core objects the layers pass between each other. Knows nothing about HTTP or the database."""

from datetime import date, datetime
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


class Document(BaseModel):
    id: str
    meeting_date: date
    transcript: str
    title: str | None = None
    created_at: datetime | None = None


class Chunk(BaseModel):
    """One searchable piece of a document, with the vector that stands for its meaning."""

    id: str
    document_id: str
    position: int
    text: str
    embedding: list[float] | None = None
