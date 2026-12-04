"""Run the pipeline on every meeting in the Langfuse dataset and score the results there.

Usage: uv run python -m scripts.run_experiment --run-name "baseline"
Upload the data first with: uv run python -m scripts.upload_dataset

Every run shows up in Langfuse under Datasets > takeaway-golden-set, with one score per
meeting for each metric below, so two runs (for example before and after a prompt change)
can be compared side by side.
"""

import argparse
import json
from datetime import datetime

from langfuse import Evaluation

from app import observability
from app.extraction.pipeline import ExtractionError, extract_long
from app.llm import LLMProvider, LLMUnavailableError, build_provider
from app.schemas import ActionItem
from scripts.scoring import score_meeting
from scripts.upload_dataset import DATASET_NAME


def make_task(llm: LLMProvider):
    """The thing being tested: transcript in, extracted meeting out."""

    def task(*, item, **kwargs) -> dict:
        data = item.input
        try:
            result = extract_long(data["transcript"], data["meeting_date"], llm=llm.generate)
        except (ExtractionError, LLMUnavailableError) as exc:
            # Keep a failed meeting in the statistics, as an empty result with an error.
            return {"error": str(exc), "action_items": []}
        return result.model_dump(mode="json")

    return task


def _score(output: dict, expected_output: dict) -> dict:
    # Rebuilt from JSON text because ActionItem expects dates as real dates, not strings.
    items = [ActionItem.model_validate_json(json.dumps(i)) for i in output["action_items"]]
    return score_meeting(items, expected_output["action_items"])


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else 1.0


def recall(*, output, expected_output, **kwargs) -> Evaluation:
    """Of the action items that should be found, how many were."""
    s = _score(output, expected_output)
    comment = "; ".join(f"missed: {quote}" for quote in s["missed"]) or "nothing missed"
    return Evaluation(name="recall", value=_ratio(s["found"], s["expected"]), comment=comment)


def precision(*, output, expected_output, **kwargs) -> Evaluation:
    """Of the items reported, how many were real (the rest are invented)."""
    s = _score(output, expected_output)
    comment = "; ".join(f"invented: {q}" for q in s["invented_quotes"]) or "nothing invented"
    value = _ratio(s["found"], s["found"] + s["invented"])
    return Evaluation(name="precision", value=value, comment=comment)


def owner_accuracy(*, output, expected_output, **kwargs) -> Evaluation:
    """Of the items that should exist, how many were found with the right owner."""
    s = _score(output, expected_output)
    return Evaluation(name="owner_accuracy", value=_ratio(s["owner_correct"], s["expected"]))


def due_accuracy(*, output, expected_output, **kwargs) -> Evaluation:
    """Of the items that should exist, how many were found with the right due date."""
    s = _score(output, expected_output)
    return Evaluation(name="due_accuracy", value=_ratio(s["due_correct"], s["expected"]))


def extraction_succeeded(*, output, **kwargs) -> Evaluation:
    """1 if the pipeline produced a valid result, 0 if it gave up or the AI service failed."""
    error = output.get("error")
    return Evaluation(name="extraction_succeeded", value=0.0 if error else 1.0, comment=error)


EVALUATORS = [recall, precision, owner_accuracy, due_accuracy, extraction_succeeded]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an experiment on the golden set.")
    parser.add_argument("--run-name", help='a label for this run, e.g. "baseline" or "prompt v2"')
    args = parser.parse_args()

    client = observability.require_client()
    dataset = client.get_dataset(DATASET_NAME)

    result = dataset.run_experiment(
        name="takeaway-extraction",
        run_name=args.run_name or f"run {datetime.now():%Y-%m-%d %H:%M}",
        description="Action item extraction on the golden set.",
        task=make_task(build_provider()),
        evaluators=EVALUATORS,
    )
    print(result.format())
    observability.flush()


if __name__ == "__main__":
    main()
