from fastapi import APIRouter, BackgroundTasks, HTTPException

from app.api.deps import AskServiceDep, MeetingServiceDep
from app.api.schemas import AskRequest, AskResponse, MeetingCreate, MeetingCreated, MeetingOut
from app.llm import LLMUnavailableError
from app.services.ask import AnsweringError

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/meetings", response_model=MeetingCreated, status_code=202)
def create_meeting(
    body: MeetingCreate, background_tasks: BackgroundTasks, service: MeetingServiceDep
):
    job = service.create()
    background_tasks.add_task(service.run, job.id, body.transcript, body.meeting_date, body.title)
    return MeetingCreated(id=job.id, status=job.status)


@router.get("/meetings/{meeting_id}", response_model=MeetingOut)
def get_meeting(meeting_id: str, service: MeetingServiceDep):
    job = service.get(meeting_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Meeting not found")
    return MeetingOut.from_job(job)


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, service: AskServiceDep):
    """Answer a question from the meetings that have been indexed, with citations."""
    try:
        answer = service.ask(body.question, limit=body.limit)
    except LLMUnavailableError as e:
        raise HTTPException(
            status_code=503,
            detail="The AI service is busy or unavailable. Please try again in a few minutes.",
        ) from e
    except AnsweringError as e:
        raise HTTPException(
            status_code=502, detail="The model did not return a valid answer."
        ) from e
    return AskResponse.from_answer(answer)
