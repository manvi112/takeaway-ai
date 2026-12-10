import logging

from app.domain import SearchHit
from app.embeddings import EmbeddingProvider
from app.repositories.documents import ChunkRepository

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 5


class SearchService:
    """Finds the passages of past meetings that best match a question."""

    def __init__(self, chunks: ChunkRepository, embeddings: EmbeddingProvider) -> None:
        self._chunks = chunks
        self._embeddings = embeddings

    def search(self, question: str, *, limit: int = DEFAULT_LIMIT) -> list[SearchHit]:
        """Turn the question into a vector and return the closest chunks, nearest first."""
        question = question.strip()
        if not question:
            return []

        [vector] = self._embeddings.embed([question])
        hits = self._chunks.search(vector, limit=limit)
        logger.info("Question matched %d chunk(s)", len(hits))
        return hits
