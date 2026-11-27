from typing import Annotated

from fastapi import Depends

from app.db import get_engine
from app.llm import LLMProvider, build_provider
from app.repositories.jobs import JobRepository
from app.services.meetings import MeetingService


def get_llm() -> LLMProvider:
    return build_provider()


def get_meeting_service(llm: Annotated[LLMProvider, Depends(get_llm)]) -> MeetingService:
    return MeetingService(JobRepository(get_engine()), llm)


MeetingServiceDep = Annotated[MeetingService, Depends(get_meeting_service)]
