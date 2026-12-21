"""Scoring for answers: did it cite the right meeting, say the right thing, and know when
it could not answer?

Pure functions, no database and no model, so they are quick to test and easy to read.
"""

import re
from dataclasses import dataclass


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def contains_any(answer: str, wordings: list[str]) -> bool:
    haystack = normalise(answer)
    return any(normalise(wording) in haystack for wording in wordings)


@dataclass
class AnswerScore:
    cited_correct: bool
    cited_stale: bool
    declined: bool
    key_fact_found: bool | None


def score_answer(
    answer: str,
    cited_documents: list[str],
    expected: list[str],
    *,
    trap: str | None = None,
    answer_contains: list[str] | None = None,
) -> AnswerScore:
    cited = set(cited_documents)
    cited_correct = bool(cited & set(expected))
    return AnswerScore(
        cited_correct=cited_correct,
        cited_stale=trap is not None and trap in cited and not cited_correct,
        declined=not cited,
        key_fact_found=contains_any(answer, answer_contains) if answer_contains else None,
    )
