from datetime import date

from pydantic import BaseModel, Field

from app.domain import Answer, Citation, Job, JobStatus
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


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    limit: int = Field(default=5, ge=1, le=20, description="How many passages to answer from.")


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]

    @classmethod
    def from_answer(cls, answer: Answer) -> "AskResponse":
        return cls(question=answer.question, answer=answer.answer, citations=answer.citations)
