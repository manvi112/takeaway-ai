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
