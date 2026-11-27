from fastapi.testclient import TestClient

from app.api.deps import get_llm
from app.llm import LLMUnavailableError
from app.main import app
from tests.fakes import FakeProvider

client = TestClient(app)
BODY = {"transcript": "Hello world", "meeting_date": "2026-10-27"}

VALID_RESPONSE = '{"summary": "s", "decisions": [], "action_items": []}'


def use_llm(provider: FakeProvider) -> None:
    app.dependency_overrides[get_llm] = lambda: provider


def submit() -> str:
    return client.post("/meetings", json=BODY).json()["id"]


def test_job_completes():
    use_llm(FakeProvider(VALID_RESPONSE))

    meeting_id = submit()

    response = client.get(f"/meetings/{meeting_id}").json()
    assert response["status"] == "completed"
    assert response["result"]["summary"] == "s"


def test_job_fails_when_extraction_fails():
    use_llm(FakeProvider("not json", "still not json", "nope"))  # every attempt is invalid

    meeting_id = submit()

    response = client.get(f"/meetings/{meeting_id}").json()
    assert response["status"] == "failed"
    assert response["result"] is None
    assert response["error"] == "The model did not return a valid result."


def test_unexpected_crash_does_not_leak_details():
    use_llm(FakeProvider(RuntimeError("secret key abc123")))

    meeting_id = submit()

    response = client.get(f"/meetings/{meeting_id}").json()
    assert response["status"] == "failed"
    assert response["result"] is None
    assert "abc123" not in response["error"]
    assert response["error"] == "Internal error while processing this meeting."


def test_job_fails_with_clear_message_when_ai_service_is_unavailable():
    use_llm(FakeProvider(LLMUnavailableError("still failing after retries")))

    meeting_id = submit()

    response = client.get(f"/meetings/{meeting_id}").json()
    assert response["status"] == "failed"
    assert response["result"] is None
    assert response["error"] == (
        "The AI service is busy or unavailable. Please try again in a few minutes."
    )
