import logging

from app.domain import SearchHit
from app.embeddings import EmbeddingProvider
from app.repositories.documents import ChunkRepository
from app.reranking import Reranker
from app.retrieval.context import with_meeting_context

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 5
DEFAULT_CANDIDATES = 20


class SearchService:
    """Finds the passages of past meetings that best match a question.

    With a reranker this runs in two stages. Without a reranker it is the vector search alone.
    """

    def __init__(
        self,
        chunks: ChunkRepository,
        embeddings: EmbeddingProvider,
        reranker: Reranker | None = None,
        *,
        candidates: int = DEFAULT_CANDIDATES,
    ) -> None:
        self._chunks = chunks
        self._embeddings = embeddings
        self._reranker = reranker
        self._candidates = candidates

    def search(self, question: str, *, limit: int = DEFAULT_LIMIT) -> list[SearchHit]:
        """Turn the question into a vector and return the best chunks, best first."""
        question = question.strip()
        if not question:
            return []

        [vector] = self._embeddings.embed([question])
        wanted = max(limit, self._candidates) if self._reranker else limit
        hits = self._chunks.search(vector, limit=wanted)
        logger.info("Question matched %d chunk(s)", len(hits))

        if self._reranker is None or len(hits) <= 1:
            return hits[:limit]
        return self._reranked(self._reranker, question, hits)[:limit]

    def _reranked(
        self, reranker: Reranker, question: str, hits: list[SearchHit]
    ) -> list[SearchHit]:
        """Order the hits by how well each one answers the question.

        A reranker that fails is not worth failing the request over: the vector order is a
        worse answer, not a wrong one, so it is logged and used instead.
        """
        try:
            # The same text the embedding model was given at indexing time. Without the
            # meeting and date in front, the reranker cannot tell when a chunk happened.
            passages = [
                with_meeting_context(hit.title, hit.meeting_date, hit.chunk.text) for hit in hits
            ]
            scores = reranker.score(question, passages)
        except Exception:
            logger.exception("Reranking failed; keeping the vector search order")
            return hits

        if len(scores) != len(hits):
            logger.error(
                "Reranker returned %d score(s) for %d passage(s); keeping the vector order",
                len(scores),
                len(hits),
            )
            return hits

        # sorted() is stable, so passages the reranker scores equally stay in distance order.
        ranked = sorted(zip(scores, hits, strict=True), key=lambda pair: pair[0], reverse=True)
        return [hit for _, hit in ranked]
