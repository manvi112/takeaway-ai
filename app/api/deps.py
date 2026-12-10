from typing import Annotated

from fastapi import Depends

from app.db import get_engine
from app.embeddings import EmbeddingProvider, build_embedding_provider
from app.llm import LLMProvider, build_provider
from app.repositories.documents import ChunkRepository, DocumentRepository
from app.repositories.jobs import JobRepository
from app.services.indexing import IndexingService
from app.services.meetings import MeetingService


def get_llm() -> LLMProvider:
    return build_provider()


def get_embeddings() -> EmbeddingProvider:
    return build_embedding_provider()


def get_meeting_service(
    llm: Annotated[LLMProvider, Depends(get_llm)],
    embeddings: Annotated[EmbeddingProvider, Depends(get_embeddings)],
) -> MeetingService:
    engine = get_engine()
    indexing = IndexingService(ChunkRepository(engine), embeddings)
    return MeetingService(JobRepository(engine), DocumentRepository(engine), indexing, llm)


MeetingServiceDep = Annotated[MeetingService, Depends(get_meeting_service)]
