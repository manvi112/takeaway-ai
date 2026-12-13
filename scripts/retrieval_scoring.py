"""Scoring for retrieval: did the search find the right meeting, and how high up?
"""

from dataclasses import dataclass


def distinct_in_order(document_ids: list[str]) -> list[str]:
    """The meetings the retrieved chunks came from, each once, in the order they appeared.
    """
    seen: list[str] = []
    for document_id in document_ids:
        if document_id not in seen:
            seen.append(document_id)
    return seen


@dataclass
class QuestionScore:
    hit: bool  # was any correct meeting retrieved at all
    rank: int | None  # position of the first correct meeting, counting from 1
    reciprocal_rank: float  # 1/rank, or 0 if it was never found
    recall: float  # of the meetings that should have been found, the share that were
    trap_outranked_answer: bool  # the stale meeting came back above the right one


def score_question(
    retrieved: list[str], expected: list[str], *, trap: str | None = None
) -> QuestionScore:
    """Compare the meetings retrieved, in order, against the ones that hold the answer."""
    meetings = distinct_in_order(retrieved)
    found = [meeting for meeting in meetings if meeting in expected]
    rank = meetings.index(found[0]) + 1 if found else None

    trap_outranked = False
    if trap is not None and trap in meetings:
        trap_rank = meetings.index(trap) + 1
        trap_outranked = rank is None or trap_rank < rank

    return QuestionScore(
        hit=bool(found),
        rank=rank,
        reciprocal_rank=1 / rank if rank else 0.0,
        recall=len(found) / len(expected) if expected else 0.0,
        trap_outranked_answer=trap_outranked,
    )


def average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
