from datetime import date

import pytest

from app.db import get_engine
from app.domain import Document
from app.repositories.documents import ChunkRepository
from app.services.indexing import IndexingService
from tests.fakes import FakeEmbeddingProvider

DOCUMENT = Document(
    id="m1",
    meeting_date=date(2026, 12, 4),
    title="Release Retro",
    transcript="\n".join(
        [
            "Nikhil: Good morning everyone.",
            "Shreya: I will finish the designs by Wednesday.",
            "Aarav: I will start the API on Monday.",
        ]
    ),
)


def build(embeddings: FakeEmbeddingProvider | None = None) -> IndexingService:
    return IndexingService(ChunkRepository(get_engine()), embeddings or FakeEmbeddingProvider())


def chunks_of(document_id: str = "m1"):
    return ChunkRepository(get_engine()).list_for_document(document_id)


def test_indexing_stores_a_chunk_per_piece_with_its_vector():
    count = build().index(DOCUMENT)

    stored = chunks_of()
    assert count == len(stored) == 1  # this transcript is short enough to be one chunk
    assert stored[0].text == DOCUMENT.transcript
    assert len(stored[0].embedding) == 384


def test_chunks_are_numbered_in_order():
    long_document = DOCUMENT.model_copy(
        update={"transcript": "\n".join(f"Speaker {i}: something said here." for i in range(80))}
    )

    build().index(long_document)

    stored = chunks_of()
    assert len(stored) > 1
    assert [chunk.position for chunk in stored] == list(range(len(stored)))


def test_indexing_the_same_meeting_again_replaces_its_chunks():
    build().index(DOCUMENT)
    shorter = DOCUMENT.model_copy(update={"transcript": "Nikhil: Just one line now."})

    build().index(shorter)

    stored = chunks_of()
    assert len(stored) == 1
    assert stored[0].text == "Nikhil: Just one line now."


def test_the_meeting_title_and_date_are_embedded_with_each_chunk():
    embeddings = FakeEmbeddingProvider()

    build(embeddings).index(DOCUMENT)

    assert embeddings.texts[0].startswith("Release Retro (2026-12-04)\n")
    # ...but only the chunk itself is stored, so the model later answers from clean text.
    assert not chunks_of()[0].text.startswith("Release Retro")


def test_every_chunk_of_a_meeting_is_embedded_in_one_call():
    embeddings = FakeEmbeddingProvider()
    long_document = DOCUMENT.model_copy(
        update={"transcript": "\n".join(f"Speaker {i}: something said here." for i in range(80))}
    )

    class CountingEmbeddings(FakeEmbeddingProvider):
        calls = 0

        def embed(self, texts):
            CountingEmbeddings.calls += 1
            return super().embed(texts)

    IndexingService(ChunkRepository(get_engine()), CountingEmbeddings()).index(long_document)

    assert CountingEmbeddings.calls == 1
    assert len(chunks_of()) > 1
    assert embeddings.texts == []


def test_an_empty_transcript_leaves_no_chunks():
    empty = DOCUMENT.model_copy(update={"transcript": "   \n\n"})

    assert build().index(empty) == 0
    assert chunks_of() == []


def test_a_broken_embedding_model_is_reported():
    class BrokenEmbeddings:
        def embed(self, texts):
            raise RuntimeError("model file is corrupt")

    service = IndexingService(ChunkRepository(get_engine()), BrokenEmbeddings())

    with pytest.raises(RuntimeError):
        service.index(DOCUMENT)
