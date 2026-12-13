import pytest

from scripts import run_retrieval_experiment as exp
from scripts.upload_retrieval_dataset import answerable_questions

RIGHT = "retrieval:billing_checkpoint"
TRAP = "retrieval:billing_kickoff"
OTHER = "retrieval:hiring_planning"


def output(meetings: list[str], distance: float = 0.4) -> dict:
    return {"retrieved": meetings, "meetings": meetings, "best_distance": distance}


EXPECTED = {"answers_in": [RIGHT], "trap": TRAP}


def value_of(evaluator, out: dict, expected: dict = EXPECTED) -> float:
    return evaluator(output=out, expected_output=expected).value


def test_a_correct_meeting_first_scores_full_marks():
    out = output([RIGHT, OTHER])

    assert value_of(exp.retrieval_hit, out) == 1.0
    assert value_of(exp.reciprocal_rank, out) == 1.0
    assert value_of(exp.recall, out) == 1.0
    assert value_of(exp.stale_outranked_answer, out) == 0.0


def test_second_place_halves_the_reciprocal_rank():
    out = output([OTHER, RIGHT])

    assert value_of(exp.retrieval_hit, out) == 1.0
    assert value_of(exp.reciprocal_rank, out) == 0.5


def test_a_miss_scores_zero_everywhere():
    out = output([OTHER])

    assert value_of(exp.retrieval_hit, out) == 0.0
    assert value_of(exp.reciprocal_rank, out) == 0.0
    assert value_of(exp.recall, out) == 0.0


def test_the_stale_meeting_ranking_first_is_flagged():
    out = output([TRAP, RIGHT])

    assert value_of(exp.retrieval_hit, out) == 1.0  # the answer was found
    assert value_of(exp.stale_outranked_answer, out) == 1.0  # but shown second


def test_half_the_sources_is_half_recall():
    out = output([RIGHT, OTHER])

    assert value_of(exp.recall, out, {"answers_in": [RIGHT, TRAP], "trap": None}) == 0.5


def test_distance_is_reported_as_is():
    assert exp.best_distance(output=output([RIGHT], distance=0.317)).value == 0.317


def test_nothing_retrieved_counts_as_the_furthest_possible():
    assert (
        exp.best_distance(output={"retrieved": [], "meetings": [], "best_distance": None}).value
        == 1.0
    )


def test_every_evaluator_says_which_meetings_came_back():
    comment = exp.retrieval_hit(output=output([RIGHT, OTHER]), expected_output=EXPECTED).comment

    assert RIGHT in comment


# --- what gets uploaded ---


def test_only_answerable_questions_are_uploaded():
    kinds = {question["kind"] for question in answerable_questions()}

    assert "unanswerable" not in kinds
    assert len(answerable_questions()) >= 15


@pytest.mark.parametrize("question", answerable_questions(), ids=lambda q: q["id"])
def test_every_uploaded_question_has_what_the_evaluators_need(question):
    assert question["question"].strip()
    assert question["answers_in"]  # otherwise recall divides by zero
