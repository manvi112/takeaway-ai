import logging
import uuid
from datetime import date

from app.domain import Document, Job, JobStatus
from app.extraction.pipeline import ExtractionError, extract_long
from app.llm import LLMProvider, LLMUnavailableError
from app.observability import span
from app.repositories.documents import DocumentRepository
from app.repositories.jobs import JobRepository
from app.services.indexing import IndexingService

logger = logging.getLogger(__name__)


class MeetingService:
    """Everything the app does with a meeting, with no knowledge of HTTP."""

    def __init__(
        self,
        jobs: JobRepository,
        documents: DocumentRepository,
        indexing: IndexingService,
        llm: LLMProvider,
    ) -> None:
        self._repo = jobs
        self._documents = documents
        self._indexing = indexing
        self._llm = llm

    def create(self) -> Job:
        """Register a new job. The actual extraction happens later, in `run`."""
        job = Job(id=str(uuid.uuid4()), status=JobStatus.queued)
        self._repo.save(job)
        return job

    def get(self, meeting_id: str) -> Job | None:
        return self._repo.get(meeting_id)

    def run(
        self,
        meeting_id: str,
        transcript: str,
        meeting_date: date,
        title: str | None = None,
    ) -> None:
        """Extract action items and store the outcome. Never raises: failures become failed jobs."""
        self._repo.save(Job(id=meeting_id, status=JobStatus.running))
        # Everything the model does for this meeting is grouped under one trace.
        with span("meeting.run", metadata={"meeting_id": meeting_id}) as obs:
            job = self._process(meeting_id, transcript, meeting_date, title)
            outcome: dict = {"output": {"status": job.status.value}}
            if job.status == JobStatus.failed:
                outcome |= {"level": "ERROR", "status_message": job.error}
            obs.update(**outcome)
        self._repo.save(job)

    def _process(
        self, meeting_id: str, transcript: str, meeting_date: date, title: str | None
    ) -> Job:
        try:
            document = Document(
                id=meeting_id,
                meeting_date=meeting_date,
                transcript=transcript,
                title=title,
            )
            self._documents.save(document)
            self._index(document)
            result = extract_long(transcript, meeting_date.isoformat(), llm=self._llm.generate)
        except ExtractionError as e:
            logger.warning("Job %s failed: %s", meeting_id, e)
            return self._failed(meeting_id, "The model did not return a valid result.")
        except LLMUnavailableError as e:
            logger.warning("Job %s failed, model API unavailable: %s", meeting_id, e)
            return self._failed(
                meeting_id,
                "The AI service is busy or unavailable. Please try again in a few minutes.",
            )
        except Exception:
            logger.exception("Job %s failed with unexpected error", meeting_id)
            return self._failed(meeting_id, "Internal error while processing this meeting.")
        return Job(id=meeting_id, status=JobStatus.completed, result=result)

    @staticmethod
    def _failed(meeting_id: str, message: str) -> Job:
        return Job(id=meeting_id, status=JobStatus.failed, error=message)

    def _index(self, document: Document) -> None:
        """Make the meeting searchable. A failure here is logged but does not fail the job:
        the action items are what the caller asked for, and the meeting can be indexed again
        later."""
        try:
            count = self._indexing.index(document)
            logger.info("Indexed meeting %s as %d chunks", document.id, count)
        except Exception:
            logger.exception("Could not index meeting %s for search", document.id)
