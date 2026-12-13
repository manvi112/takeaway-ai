"""Checks on the evaluation data itself, so a typo in a label cannot silently skew every score."""

import json
from datetime import date
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).resolve().parent.parent / "data" / "eval"
NAMES = sorted(p.name.removesuffix(".expected.json") for p in EVAL_DIR.glob("*.expected.json"))


def load(name: str) -> tuple[dict, str]:
    labels = json.loads((EVAL_DIR / f"{name}.expected.json").read_text(encoding="utf-8"))
    transcript = (EVAL_DIR / f"{name}.txt").read_text(encoding="utf-8")
    return labels, transcript


def test_the_golden_set_has_at_least_ten_meetings():
    assert len(NAMES) >= 10


@pytest.mark.parametrize("name", NAMES)
def test_header_date_matches_the_label(name):
    labels, transcript = load(name)

    assert transcript.splitlines()[0] == f"Meeting Date: {labels['meeting_date']}"


@pytest.mark.parametrize("name", NAMES)
def test_labels_are_well_formed(name):
    labels, _ = load(name)

    for item in labels["action_items"]:
        assert item["owner"] is None or isinstance(item["owner"], str)
        if item["due_date"] is not None:
            date.fromisoformat(item["due_date"])  # raises if it is not a real date
        assert item["evidence"], "every item needs at least one evidence line"


@pytest.mark.parametrize("name", NAMES)
def test_every_evidence_line_is_a_real_line_of_the_transcript(name):
    labels, transcript = load(name)
    lines = {line.strip() for line in transcript.splitlines()}

    for item in labels["action_items"]:
        for quote in item["evidence"]:
            assert quote.strip() in lines, f"not a line of {name}.txt: {quote!r}"


@pytest.mark.parametrize("name", NAMES)
def test_no_evidence_line_is_shared_by_two_items(name):
    labels, _ = load(name)
    seen: set[str] = set()

    for item in labels["action_items"]:
        for quote in item["evidence"]:
            # The scorer picks the first item that contains a quote, so a shared line is ambiguous.
            assert quote not in seen, f"{name}: used by two items: {quote!r}"
            seen.add(quote)


# --- the longer set used for retrieval, which has no labels ---

RETRIEVAL_DIR = EVAL_DIR.parent / "retrieval"
RETRIEVAL_NAMES = sorted(p.stem for p in RETRIEVAL_DIR.glob("*.txt"))


def test_there_are_retrieval_transcripts():
    assert len(RETRIEVAL_NAMES) >= 5


@pytest.mark.parametrize("name", RETRIEVAL_NAMES)
def test_each_retrieval_transcript_has_a_readable_header(name):
    from scripts.index_eval_set import read_header

    transcript = (RETRIEVAL_DIR / f"{name}.txt").read_text(encoding="utf-8")

    meeting_date, title = read_header(transcript, name)
    assert isinstance(meeting_date, date)
    assert title and title != name  # a real "Meeting:" line, not the fallback


@pytest.mark.parametrize("name", RETRIEVAL_NAMES)
def test_each_retrieval_transcript_is_long_enough_to_chunk(name):
    from app.retrieval.chunking import split_into_chunks

    transcript = (RETRIEVAL_DIR / f"{name}.txt").read_text(encoding="utf-8")

    # The whole point of this set: a meeting that fits in one chunk cannot test retrieval.
    assert len(split_into_chunks(transcript)) >= 3


# --- the retrieval questions, whose labels every later number depends on ---

QUESTIONS = json.loads((RETRIEVAL_DIR / "questions.json").read_text(encoding="utf-8"))["questions"]
KINDS = {"factual", "changed_decision", "person", "date", "cross_meeting", "unanswerable"}
DOCUMENT_IDS = {f"retrieval:{name}" for name in RETRIEVAL_NAMES}


def test_there_are_enough_questions_and_every_kind_is_covered():
    assert len(QUESTIONS) >= 15
    assert {question["kind"] for question in QUESTIONS} == KINDS


def test_question_ids_are_unique():
    ids = [question["id"] for question in QUESTIONS]

    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("question", QUESTIONS, ids=lambda q: q["id"])
def test_every_question_is_well_formed(question):
    assert question["kind"] in KINDS
    assert question["question"].strip()
    assert question["note"].strip()  # why this label is right, for whoever reads it next

    for document_id in question["answers_in"]:
        assert document_id in DOCUMENT_IDS, f"no such transcript: {document_id}"

    if question["kind"] == "unanswerable":
        assert question["answers_in"] == []
    else:
        assert question["answers_in"], "an answerable question needs at least one source"


@pytest.mark.parametrize("question", QUESTIONS, ids=lambda q: q["id"])
def test_a_trap_is_never_also_a_correct_answer(question):
    trap = question.get("trap")
    if trap is None:
        return

    # A trap is the meeting that looks right but is stale. It cannot also be the right answer.
    assert trap in DOCUMENT_IDS
    assert trap not in question["answers_in"]
