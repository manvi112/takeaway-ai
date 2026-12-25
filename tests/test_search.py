import os
import uuid
from datetime import date

import pytest

from app.config import Settings
from app.db import Base
from app.domain import Chunk, Document, SearchHit
from app.repositories.documents import ChunkRepository, DocumentRepository
from app.services.search import SearchService
from tests.fakes import FakeEmbeddingProvider, FakeReranker

HIT = SearchHit(
    chunk=Chunk(id="c1", document_id="m1", position=0, text="a passage"),
    distance=0.12,
    meeting_date=date(2026, 12, 4),
    title="Release Retro",
)


class FakeChunks:
    """Stands in for the chunks table, so the service can be tested without Postgres."""

    def __init__(self, hits: list[SearchHit] | None = None) -> None:
        self.hits = hits if hits is not None else [HIT]
        self.asked_with: list[tuple[list[float], int]] = []

    def search(self, embedding: list[float], *, limit: int = 5) -> list[SearchHit]:
        self.asked_with.append((embedding, limit))
        return self.hits[:limit]


def test_the_question_is_embedded_and_the_vector_is_searched_with():
    embeddings = FakeEmbeddingProvider()
    chunks = FakeChunks()

    hits = SearchService(chunks, embeddings).search("what about the launch?")

    assert embeddings.texts == ["what about the launch?"]
    [(vector, limit)] = chunks.asked_with
    assert vector == embeddings.embed(["what about the launch?"])[0]  # the same vector
    assert limit == 5
    assert hits == [HIT]


def test_how_many_results_to_return_can_be_changed():
    chunks = FakeChunks()

    SearchService(chunks, FakeEmbeddingProvider()).search("anything", limit=2)

    assert chunks.asked_with[0][1] == 2


def test_an_empty_question_searches_for_nothing():
    embeddings = FakeEmbeddingProvider()
    chunks = FakeChunks()

    assert SearchService(chunks, embeddings).search("   ") == []
    assert embeddings.texts == []  # the model was never asked
    assert chunks.asked_with == []


POSTGRES_URL = os.environ.get("TEST_DATABASE_URL")


def unit_vector(first: float, second: float) -> list[float]:
    length = (first**2 + second**2) ** 0.5
    return [first / length, second / length] + [0.0] * 382


@pytest.mark.skipif(not POSTGRES_URL, reason="set TEST_DATABASE_URL to a Postgres database")
def test_chunks_come_back_closest_first():
    from sqlalchemy import create_engine

    from app.db import normalise_url

    engine = create_engine(normalise_url(POSTGRES_URL))
    Base.metadata.create_all(engine)
    document_id = f"test:{uuid.uuid4()}"
    documents = DocumentRepository(engine)
    chunks = ChunkRepository(engine)

    try:
        documents.save(
            Document(id=document_id, meeting_date=date(2026, 12, 4), transcript="t", title="T")
        )
        chunks.replace_for_document(
            document_id,
            [
                Chunk(
                    id=f"{document_id}:0",
                    document_id=document_id,
                    position=0,
                    text="nearest",
                    embedding=unit_vector(1, 0),
                ),
                Chunk(
                    id=f"{document_id}:1",
                    document_id=document_id,
                    position=1,
                    text="furthest",
                    embedding=unit_vector(0, 1),
                ),
                Chunk(
                    id=f"{document_id}:2",
                    document_id=document_id,
                    position=2,
                    text="middle",
                    embedding=unit_vector(0.8, 0.6),
                ),
            ],
        )

        hits = chunks.search(unit_vector(1, 0), limit=3)

        assert [hit.chunk.text for hit in hits] == ["nearest", "middle", "furthest"]
        assert hits[0].distance < hits[1].distance < hits[2].distance
        assert hits[0].title == "T"  # the meeting it came from, for citations
    finally:
        with engine.begin() as connection:
            from sqlalchemy import delete

            from app.repositories.documents import DocumentRow

            connection.execute(delete(DocumentRow).where(DocumentRow.id == document_id))


# --- reranking ---


def hit(text: str, distance: float) -> SearchHit:
    return SearchHit(
        chunk=Chunk(id=text, document_id="m1", position=0, text=text),
        distance=distance,
        meeting_date=date(2026, 12, 4),
        title="Release Retro",
    )


NEAR, MIDDLE, FAR = hit("near", 0.1), hit("middle", 0.2), hit("far", 0.3)


class BrokenReranker:
    def score(self, question: str, passages: list[str]) -> list[float]:
        raise RuntimeError("the model is not loaded")


class MiscountingReranker:
    def score(self, question: str, passages: list[str]) -> list[float]:
        return [1.0]  # one score, however many passages it was given


def search_with(reranker, hits, *, limit=5, **kwargs):
    chunks = FakeChunks(hits)
    service = SearchService(chunks, FakeEmbeddingProvider(), reranker, **kwargs)
    return chunks, service.search("what about the launch?", limit=limit)


def test_a_reranker_is_given_more_candidates_than_the_caller_asked_for():
    chunks, hits = search_with(FakeReranker(), [NEAR, MIDDLE, FAR], candidates=3, limit=2)

    assert chunks.asked_with[0][1] == 3  # three fetched for the reranker to choose from
    assert len(hits) == 2  # only the best two kept


def test_fewer_candidates_than_the_caller_asked_for_never_shrinks_the_results():
    chunks, hits = search_with(FakeReranker(), [NEAR, MIDDLE, FAR], candidates=1, limit=3)

    assert chunks.asked_with[0][1] == 3  # the limit wins over a smaller candidate count
    assert len(hits) == 3


def test_the_reranker_decides_the_order_rather_than_the_distance():
    _, hits = search_with(FakeReranker("far", "near"), [NEAR, MIDDLE, FAR], candidates=3)

    assert [h.chunk.text for h in hits] == ["far", "near", "middle"]


def test_passages_the_reranker_rates_equally_keep_their_distance_order():
    _, hits = search_with(FakeReranker(), [NEAR, MIDDLE, FAR], candidates=3)

    assert [h.chunk.text for h in hits] == ["near", "middle", "far"]


def test_the_reranker_is_shown_which_meeting_each_passage_came_from():
    """Without the meeting and date, the reranker cannot answer "what changed in November"."""
    reranker = FakeReranker()

    search_with(reranker, [NEAR, MIDDLE], candidates=2)

    assert reranker.questions == ["what about the launch?"]
    assert reranker.passages == [
        ["Release Retro (2026-12-04)\nnear", "Release Retro (2026-12-04)\nmiddle"]
    ]


def test_a_reranker_that_fails_leaves_the_vector_order_alone():
    _, hits = search_with(BrokenReranker(), [NEAR, MIDDLE, FAR], candidates=3)

    assert [h.chunk.text for h in hits] == ["near", "middle", "far"]


def test_a_reranker_that_returns_the_wrong_number_of_scores_is_ignored():
    _, hits = search_with(MiscountingReranker(), [NEAR, MIDDLE, FAR], candidates=3)

    assert [h.chunk.text for h in hits] == ["near", "middle", "far"]


def test_a_single_result_is_not_worth_reranking():
    reranker = FakeReranker()

    search_with(reranker, [NEAR], candidates=3)

    assert reranker.questions == []  # nothing to reorder, so the model is never asked


def test_without_a_reranker_only_what_was_asked_for_is_fetched():
    chunks = FakeChunks([NEAR, MIDDLE, FAR])

    SearchService(chunks, FakeEmbeddingProvider()).search("anything", limit=2)

    assert chunks.asked_with[0][1] == 2  # no candidates to spare for a reranker


def test_the_configured_candidate_count_reaches_the_service(monkeypatch):
    """The setting is only useful if whoever builds the service actually passes it on."""
    from app.api import deps

    monkeypatch.setattr(deps, "get_settings", lambda: Settings(_env_file=None, rerank_candidates=7))

    service = deps.get_search_service(FakeEmbeddingProvider(), FakeReranker())

    assert service._candidates == 7
