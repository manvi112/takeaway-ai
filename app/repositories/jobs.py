from sqlalchemy import Engine
from sqlalchemy.orm import Mapped, Session, mapped_column

from app.db import Base
from app.domain import Job, JobStatus
from app.schemas import MeetingResult


class JobRow(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(primary_key=True)
    status: Mapped[str]
    result_json: Mapped[str | None]
    error: Mapped[str | None]


def to_row(job: Job) -> JobRow:
    return JobRow(
        id=job.id,
        status=job.status.value,
        result_json=job.result.model_dump_json() if job.result else None,
        error=job.error,
    )


def to_job(row: JobRow) -> Job:
    return Job(
        id=row.id,
        status=JobStatus(row.status),
        result=MeetingResult.model_validate_json(row.result_json) if row.result_json else None,
        error=row.error,
    )


class JobRepository:
    """The only place that talks to the jobs table."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def save(self, job: Job) -> None:
        with Session(self._engine) as session:
            session.merge(to_row(job))
            session.commit()

    def get(self, job_id: str) -> Job | None:
        with Session(self._engine) as session:
            row = session.get(JobRow, job_id)
            return to_job(row) if row else None
