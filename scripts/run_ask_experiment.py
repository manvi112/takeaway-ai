"""Run /ask over the Langfuse question set and record how well it answered.

Each evaluator returns None for a question it does not apply to, which Langfuse drops.
That keeps every average honest: "declined" is scored over the unanswerable questions
only, and a question with no expected wording is left out of the key-fact average rather
than counted as a pass.

Usage: uv run python -m scripts.run_ask_experiment --run-name "baseline"
"""

import argparse
from datetime import datetime

from langfuse import Evaluation

from app import observability
from app.services.ask import AnsweringError, AskService
from scripts.ask_scoring import score_answer
from scripts.evaluate_ask import build_service
from scripts.upload_ask_dataset import DATASET_NAME


def make_task(service: AskService, limit: int):
    """The thing being measured: a question in, the answer and its citations out."""

    def task(*, item, **kwargs) -> dict:
        try:
            answer = service.ask(item.input["question"], limit=limit)
        except AnsweringError as exc:
            # A failure is a result too. It scores zero rather than stopping the run.
            return {"answer": "", "cited": [], "cited_chunks": [], "error": str(exc)}

        return {
            "answer": answer.answer,
            "cited": [citation.document_id for citation in answer.citations],
            # Not scored, but this is what tells you whether a wrong answer used the
            # wrong half of the right meeting.
            "cited_chunks": [f"{c.document_id}:{c.position}" for c in answer.citations],
            "error": None,
        }

    return task


def _score(output: dict, expected_output: dict):
    return score_answer(
        output["answer"],
        output["cited"],
        expected_output["answers_in"],
        trap=expected_output.get("trap"),
        answer_contains=expected_output.get("answer_contains"),
    )


def _is_unanswerable(expected_output: dict) -> bool:
    """A question no meeting covers, so the only right move is to decline."""
    return not expected_output["answers_in"]


def cited_correct(*, output, expected_output, **kwargs) -> Evaluation | None:
    """1 when a citation points at a meeting that holds the answer.

    Skipped for unanswerable questions, which have no meeting to cite.
    """
    if _is_unanswerable(expected_output):
        return None

    score = _score(output, expected_output)
    cited = ", ".join(output["cited"]) or "nothing"
    return Evaluation(name="cited_correct", value=float(score.cited_correct), comment=cited)


def declined_when_unanswerable(*, output, expected_output, **kwargs) -> Evaluation | None:
    """1 when the model admitted the meetings do not cover the question.

    Only the unanswerable questions are scored. Elsewhere a decline already shows up as a
    missing citation, so scoring it twice would hide it among easy passes.
    """
    if not _is_unanswerable(expected_output):
        return None

    score = _score(output, expected_output)
    return Evaluation(
        name="declined_when_unanswerable",
        value=float(score.declined),
        comment="declined" if score.declined else "answered anyway",
    )


def cited_stale(*, output, expected_output, **kwargs) -> Evaluation | None:
    """1 when the out-of-date meeting was cited and the right one was not. Lower is better.

    Only questions that have a trap are scored. Citing the stale meeting alongside the
    right one is how a reversal gets explained, so it does not count against the answer.
    """
    trap = expected_output.get("trap")
    if not trap:
        return None

    score = _score(output, expected_output)
    return Evaluation(name="cited_stale", value=float(score.cited_stale), comment=trap)


def key_fact_found(*, output, expected_output, **kwargs) -> Evaluation | None:
    """1 when the answer uses one of the wordings a correct answer would use.

    A plain substring check, so a 0 is a reason to read the answer rather than proof of a
    failure. Skipped where the question has no single fact to look for.
    """
    wordings = expected_output.get("answer_contains")
    if not wordings:
        return None

    score = _score(output, expected_output)
    return Evaluation(
        name="key_fact_found",
        value=float(score.key_fact_found),
        comment=f"looked for: {', '.join(wordings)}",
    )


EVALUATORS = [cited_correct, declined_when_unanswerable, cited_stale, key_fact_found]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an /ask experiment on the question set.")
    parser.add_argument("--run-name", help='a label for this run, e.g. "baseline"')
    parser.add_argument("--limit", type=int, default=5, help="how many passages to answer from")
    parser.add_argument(
        "--no-rerank", action="store_true", help="skip reranking, to compare with the baseline"
    )
    args = parser.parse_args()

    client = observability.require_client()
    dataset = client.get_dataset(DATASET_NAME)

    result = dataset.run_experiment(
        name="takeaway-ask",
        run_name=args.run_name or f"run {datetime.now():%Y-%m-%d %H:%M}",
        description=(
            f"Answer from the indexed meetings, top {args.limit} passages,"
            f" {'without' if args.no_rerank else 'with'} reranking."
        ),
        task=make_task(build_service(rerank=not args.no_rerank), args.limit),
        evaluators=EVALUATORS,
    )
    print(result.format())
    observability.flush()


if __name__ == "__main__":
    main()
