import pytest

from scripts import run_ask_experiment as exp
from scripts.evaluate_retrieval import load_questions

RIGHT = "retrieval:billing_checkpoint"
TRAP = "retrieval:billing_kickoff"

ANSWERABLE = {"answers_in": [RIGHT], "trap": TRAP, "answer_contains": ["cut"]}
UNANSWERABLE = {"answers_in": [], "trap": None, "answer_contains": None}


def output(answer: str, cited: list[str]) -> dict:
    return {"answer": answer, "cited": cited, "cited_chunks": [], "error": None}


def value_of(evaluator, out: dict, expected: dict = ANSWERABLE) -> float:
    return evaluator(output=out, expected_output=expected).value


def test_a_correct_cited_answer_scores_full_marks():
    out = output("Refunds were cut from the first phase.", [RIGHT])

    assert value_of(exp.cited_correct, out) == 1.0
    assert value_of(exp.key_fact_found, out) == 1.0
    assert value_of(exp.cited_stale, out) == 0.0


def test_citing_the_wrong_meeting_only_scores_zero():
    out = output("Refunds were cut from the first phase.", [TRAP])

    assert value_of(exp.cited_correct, out) == 0.0
    assert value_of(exp.cited_stale, out) == 1.0


def test_citing_the_stale_meeting_beside_the_right_one_is_not_a_fault():
    out = output("Originally hosted, but later reversed, so refunds were cut.", [TRAP, RIGHT])

    assert value_of(exp.cited_correct, out) == 1.0
    assert value_of(exp.cited_stale, out) == 0.0


def test_an_answer_in_other_words_still_has_to_use_one_of_them():
    out = output("Refunds ship in the first release.", [RIGHT])

    assert value_of(exp.key_fact_found, out) == 0.0


def test_declining_an_unanswerable_question_scores_full_marks():
    out = output("The meetings do not mention the office wifi password.", [])

    assert value_of(exp.declined_when_unanswerable, out, UNANSWERABLE) == 1.0


def test_answering_an_unanswerable_question_scores_zero():
    out = output("The wifi password is hunter2.", [RIGHT])

    assert value_of(exp.declined_when_unanswerable, out, UNANSWERABLE) == 0.0


def test_a_failed_call_scores_zero_rather_than_stopping_the_run():
    out = {"answer": "", "cited": [], "cited_chunks": [], "error": "the model gave up"}

    assert value_of(exp.cited_correct, out) == 0.0
    assert value_of(exp.key_fact_found, out) == 0.0


# --- the evaluators skip what they cannot judge ---


def test_citations_are_not_scored_for_an_unanswerable_question():
    out = output("The meetings do not mention it.", [])

    assert exp.cited_correct(output=out, expected_output=UNANSWERABLE) is None


def test_declining_is_not_scored_for_an_answerable_question():
    out = output("Refunds were cut.", [RIGHT])

    assert exp.declined_when_unanswerable(output=out, expected_output=ANSWERABLE) is None


def test_staleness_is_not_scored_for_a_question_with_no_trap():
    out = output("Refunds were cut.", [RIGHT])
    no_trap = {"answers_in": [RIGHT], "trap": None, "answer_contains": ["cut"]}

    assert exp.cited_stale(output=out, expected_output=no_trap) is None


def test_the_key_fact_is_not_scored_when_the_question_has_no_expected_wording():
    out = output("They decided against annual billing for now.", [RIGHT])
    unlabelled = {"answers_in": [RIGHT], "trap": None, "answer_contains": None}

    assert exp.key_fact_found(output=out, expected_output=unlabelled) is None


# --- what gets uploaded ---


def test_every_question_is_uploaded_including_the_unanswerable_ones():
    kinds = {question["kind"] for question in load_questions()}

    assert "unanswerable" in kinds


@pytest.mark.parametrize("question", load_questions(), ids=lambda q: q["id"])
def test_every_uploaded_question_has_what_the_evaluators_need(question):
    assert question["question"].strip()
    # answers_in decides which evaluators apply, so it has to be present either way:
    # a list of meetings for an answerable question, and empty for an unanswerable one.
    assert isinstance(question["answers_in"], list)
    assert bool(question["answers_in"]) == (question["kind"] != "unanswerable")
