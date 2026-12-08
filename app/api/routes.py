from fastapi import APIRouter, BackgroundTasks, HTTPException

from app.api.deps import MeetingServiceDep
from app.api.schemas import MeetingCreate, MeetingCreated, MeetingOut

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
