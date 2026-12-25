import logging

from app.domain import Chunk, Document
from app.embeddings import EmbeddingProvider
from app.repositories.documents import ChunkRepository
from app.retrieval.chunking import split_into_chunks
from app.retrieval.context import with_meeting_context

logger = logging.getLogger(__name__)


class IndexingService:
    """Turns a stored meeting into searchable pieces: split it, embed them, save them."""

    def __init__(self, chunks: ChunkRepository, embeddings: EmbeddingProvider) -> None:
        self._chunks = chunks
        self._embeddings = embeddings

    def index(self, document: Document) -> int:
        """Replace this document's chunks with freshly made ones. Returns how many there are."""
        texts = split_into_chunks(document.transcript)
        if not texts:
            self._chunks.replace_for_document(document.id, [])
            return 0

        vectors = self._embeddings.embed(
            [with_meeting_context(document.title, document.meeting_date, text) for text in texts]
        )

        chunks = [
            Chunk(
                # Same meeting and position always gives the same id, which makes a re-index
                # easy to follow when looking at the table by hand.
                id=f"{document.id}:{position}",
                document_id=document.id,
                position=position,
                text=text,
                embedding=vector,
            )
            for position, (text, vector) in enumerate(zip(texts, vectors, strict=True))
        ]
        self._chunks.replace_for_document(document.id, chunks)
        return len(chunks)
