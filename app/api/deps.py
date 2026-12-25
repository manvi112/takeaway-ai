from typing import Annotated

from fastapi import Depends

from app.config import get_settings
from app.db import get_engine
from app.embeddings import EmbeddingProvider, build_embedding_provider
from app.llm import LLMProvider, build_provider
from app.repositories.documents import ChunkRepository, DocumentRepository
from app.repositories.jobs import JobRepository
from app.reranking import Reranker, build_reranker
from app.services.ask import AskService
from app.services.indexing import IndexingService
from app.services.meetings import MeetingService
from app.services.search import SearchService


def get_llm() -> LLMProvider:
    return build_provider()


def get_embeddings() -> EmbeddingProvider:
    return build_embedding_provider()


def get_reranker() -> Reranker:
    return build_reranker()


def get_meeting_service(
    llm: Annotated[LLMProvider, Depends(get_llm)],
    embeddings: Annotated[EmbeddingProvider, Depends(get_embeddings)],
) -> MeetingService:
    engine = get_engine()
    indexing = IndexingService(ChunkRepository(engine), embeddings)
    return MeetingService(JobRepository(engine), DocumentRepository(engine), indexing, llm)


MeetingServiceDep = Annotated[MeetingService, Depends(get_meeting_service)]


def get_search_service(
    embeddings: Annotated[EmbeddingProvider, Depends(get_embeddings)],
    reranker: Annotated[Reranker, Depends(get_reranker)],
) -> SearchService:
    return SearchService(
        ChunkRepository(get_engine()),
        embeddings,
        reranker,
        candidates=get_settings().rerank_candidates,
    )


def get_ask_service(
    search: Annotated[SearchService, Depends(get_search_service)],
    llm: Annotated[LLMProvider, Depends(get_llm)],
) -> AskService:
    return AskService(search, llm)


AskServiceDep = Annotated[AskService, Depends(get_ask_service)]
