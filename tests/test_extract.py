import copy
import json
from datetime import date

import pytest

from app.extraction.pipeline import ExtractionError, extract, extract_long
from app.llm import LLMUnavailableError
from tests.fakes import FakeProvider

TRANSCRIPT = "Ravi said, I'll send the updated budget by Friday."

VALID_DATA = {
    "summary": "Ravi agreed to send the updated budget by Friday.",
    "decisions": [],
    "action_items": [
        {
            "task": "Send the updated budget",
            "owner": "Ravi",
            "due_date": "2026-10-30",
            "confidence": 1.0,
            "evidence": "I'll send the updated budget by Friday.",
        }
    ],
}
VALID_RESPONSE = json.dumps(VALID_DATA)


# --- extract(): one chunk, with retries ---


def test_valid_response_first_try():
    fake = FakeProvider(VALID_RESPONSE)

    result = extract(TRANSCRIPT, "2026-10-27", llm=fake.generate)

    assert result.action_items[0].owner == "Ravi"
    assert result.action_items[0].due_date == date(2026, 10, 30)
    assert len(fake.prompts) == 1


def test_json_wrapped_in_code_fences_is_accepted():
    fake = FakeProvider(f"```json\n{VALID_RESPONSE}\n```")

    result = extract(TRANSCRIPT, "2026-10-27", llm=fake.generate)

    assert result.action_items[0].owner == "Ravi"
    assert len(fake.prompts) == 1


def test_retries_after_invalid_json():
    fake = FakeProvider("this is not json", VALID_RESPONSE)

    result = extract(TRANSCRIPT, "2026-10-27", llm=fake.generate)

    assert result.action_items[0].owner == "Ravi"
    assert len(fake.prompts) == 2
    assert "Problems found" in fake.prompts[1]


def test_retry_prompt_names_the_field_that_broke_the_schema():
    too_confident = copy.deepcopy(VALID_DATA)
    too_confident["action_items"][0]["confidence"] = 5
    fake = FakeProvider(json.dumps(too_confident), VALID_RESPONSE)

    extract(TRANSCRIPT, "2026-10-27", llm=fake.generate)

    assert "confidence" in fake.prompts[1]


def test_gives_up_after_max_attempts():
    fake = FakeProvider("not json", "still not json", "nope")

    with pytest.raises(ExtractionError):
        extract(TRANSCRIPT, "2026-10-27", max_attempts=3, llm=fake.generate)

    assert len(fake.prompts) == 3


def test_max_attempts_must_be_positive():
    with pytest.raises(ValueError):
        extract(TRANSCRIPT, "2026-10-27", max_attempts=0, llm=FakeProvider().generate)


def test_retries_when_evidence_is_not_in_transcript():
    invented = copy.deepcopy(VALID_DATA)
    invented["action_items"][0]["evidence"] = "Ravi will fly to Mars"
    fake = FakeProvider(json.dumps(invented), VALID_RESPONSE)

    extract(TRANSCRIPT, "2026-10-27", llm=fake.generate)

    assert len(fake.prompts) == 2
    assert "Ravi will fly to Mars" in fake.prompts[1]


def test_curly_apostrophe_in_evidence_is_accepted():
    curly = copy.deepcopy(VALID_DATA)
    curly["action_items"][0]["evidence"] = "I’ll send the updated budget by Friday."
    fake = FakeProvider(json.dumps(curly))

    extract(TRANSCRIPT, "2026-10-27", llm=fake.generate)

    assert len(fake.prompts) == 1


def test_provider_errors_are_not_swallowed_or_retried_by_the_pipeline():
    # Network/rate-limit retries belong to RetryingProvider, not to the extraction pipeline.
    fake = FakeProvider(LLMUnavailableError("down"), VALID_RESPONSE)

    with pytest.raises(LLMUnavailableError):
        extract(TRANSCRIPT, "2026-10-27", llm=fake.generate)

    assert len(fake.prompts) == 1


# --- extract_long(): many chunks, merged ---

LONG_TRANSCRIPT = (
    "Priya: Can you send the budget?\n"
    "Ravi: I'll send the updated budget by Friday.\n"
    "Amit: I'll fix the login bug.\n"
    "Priya: Great."
)
# With max_chars=100 and overlap_lines=1 this splits into two chunks, and the Ravi line is in both.


def make_response(summary, decisions, items):
    return json.dumps({"summary": summary, "decisions": decisions, "action_items": items})


def make_item(task, owner, evidence):
    return {
        "task": task,
        "owner": owner,
        "due_date": None,
        "confidence": 0.9,
        "evidence": evidence,
    }


def test_extract_long_merges_chunks_and_removes_overlap_duplicates():
    budget = make_item("Send the budget", "Ravi", "I'll send the updated budget by Friday.")
    login = make_item("Fix the login bug", "Amit", "I'll fix the login bug.")
    fake = FakeProvider(
        make_response("Budget discussed.", ["Use PostgreSQL"], [budget]),
        make_response("Login bug claimed.", ["use postgresql"], [budget, login]),
    )

    result = extract_long(
        LONG_TRANSCRIPT, "2026-10-27", max_chars=100, overlap_lines=1, llm=fake.generate
    )

    assert len(fake.prompts) == 2
    assert [item.task for item in result.action_items] == ["Send the budget", "Fix the login bug"]
    assert result.decisions == ["Use PostgreSQL"]
    assert result.summary == "Budget discussed. Login bug claimed."


def test_extract_long_retries_only_the_failing_chunk():
    budget = make_item("Send the budget", "Ravi", "I'll send the updated budget by Friday.")
    fake = FakeProvider(
        make_response("One.", [], [budget]),
        "not json",
        make_response("Two.", [], []),
    )

    result = extract_long(
        LONG_TRANSCRIPT, "2026-10-27", max_chars=100, overlap_lines=1, llm=fake.generate
    )

    assert len(fake.prompts) == 3
    assert result.summary == "One. Two."


def test_extract_long_fails_if_one_chunk_never_becomes_valid():
    good = make_response("One.", [], [])
    fake = FakeProvider(good, "bad", "bad", "bad")  # second chunk fails all 3 attempts

    with pytest.raises(ExtractionError):
        extract_long(
            LONG_TRANSCRIPT, "2026-10-27", max_chars=100, overlap_lines=1, llm=fake.generate
        )


def test_extract_long_rejects_empty_transcript():
    fake = FakeProvider(VALID_RESPONSE)

    with pytest.raises(ValueError):
        extract_long("   \n\n", "2026-10-27", llm=fake.generate)

    assert fake.prompts == []  # nothing was sent to the model
