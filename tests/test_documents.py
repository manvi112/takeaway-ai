from datetime import date

from fastapi.testclient import TestClient
from sqlalchemy import text

from app.api.deps import get_llm
from app.db import get_engine
from app.domain import Document
from app.main import app
from app.repositories.documents import DocumentRepository
from tests.fakes import FakeEmbeddingProvider, FakeProvider

client = TestClient(app)
BODY = {
    "transcript": "Ravi: I'll send the updated budget by Friday.",
    "meeting_date": "2026-10-27",
    "title": "Budget sync",
}
VALID_RESPONSE = '{"summary": "s", "decisions": [], "action_items": []}'


def repo() -> DocumentRepository:
    return DocumentRepository(get_engine())


# --- the repository on its own ---


def test_missing_document_returns_none():
    assert repo().get("does-not-exist") is None


def test_saved_document_can_be_read_back():
    repo().save(
        Document(
            id="m1",
            meeting_date=date(2026, 10, 27),
            transcript="Ravi: hello there",
            title="Standup",
        )
    )

    document = repo().get("m1")

    assert document.transcript == "Ravi: hello there"
    assert document.meeting_date == date(2026, 10, 27)
    assert document.title == "Standup"
    assert document.created_at is not None  # filled in by the database


def test_saving_the_same_id_replaces_the_document():
    repo().save(Document(id="m1", meeting_date=date(2026, 10, 27), transcript="first"))
    repo().save(Document(id="m1", meeting_date=date(2026, 10, 27), transcript="second"))

    assert repo().get("m1").transcript == "second"


def test_a_document_needs_no_title():
    repo().save(Document(id="m1", meeting_date=date(2026, 10, 27), transcript="t"))

    assert repo().get("m1").title is None


# --- through the API ---


def test_posting_a_meeting_stores_its_transcript():
    app.dependency_overrides[get_llm] = lambda: FakeProvider(VALID_RESPONSE)

    meeting_id = client.post("/meetings", json=BODY).json()["id"]

    document = repo().get(meeting_id)
    assert document.transcript == BODY["transcript"]
    assert document.title == "Budget sync"
    assert document.meeting_date == date(2026, 10, 27)


def test_the_transcript_is_kept_even_when_the_extraction_fails():
    app.dependency_overrides[get_llm] = lambda: FakeProvider("not json", "not json", "not json")

    meeting_id = client.post("/meetings", json=BODY).json()["id"]

    assert client.get(f"/meetings/{meeting_id}").json()["status"] == "failed"
    assert repo().get(meeting_id).transcript == BODY["transcript"]


def test_a_database_failure_while_storing_does_not_leak_details():
    class BrokenDocuments:
        def save(self, document):
            raise RuntimeError("connection string with secret")

    from app.api.deps import get_meeting_service

    def broken_service():
        service = get_meeting_service(
            llm=FakeProvider(VALID_RESPONSE), embeddings=FakeEmbeddingProvider()
        )
        service._documents = BrokenDocuments()
        return service

    app.dependency_overrides[get_meeting_service] = broken_service
    try:
        meeting_id = client.post("/meetings", json=BODY).json()["id"]

        response = client.get(f"/meetings/{meeting_id}").json()
        assert response["status"] == "failed"
        assert response["error"] == "Internal error while processing this meeting."
    finally:
        app.dependency_overrides.pop(get_meeting_service, None)


# --- the chunks table is there, ready for the chunking step later in the week ---


def test_chunks_cannot_outlive_their_document():
    repo().save(Document(id="m1", meeting_date=date(2026, 10, 27), transcript="t"))
    engine = get_engine()
    with engine.begin() as connection:
        # sqlite only enforces foreign keys when asked to; Postgres always does.
        connection.execute(text("PRAGMA foreign_keys = ON"))
        connection.execute(
            text(
                "INSERT INTO chunks (id, document_id, position, text)"
                " VALUES ('c1', 'm1', 0, 'a piece of the meeting')"
            )
        )
        connection.execute(text("DELETE FROM documents WHERE id = 'm1'"))
        remaining = connection.execute(text("SELECT COUNT(*) FROM chunks")).scalar()

    assert remaining == 0
