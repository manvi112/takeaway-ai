"""Upload the evaluation set (data/eval/) to Langfuse as a dataset.

Usage: uv run python -m scripts.upload_dataset
Safe to run again: every item has a fixed id, so running it after you edit a transcript or a
label updates that item instead of adding a copy.
"""

import json
from pathlib import Path

from app import observability

EVAL_DIR = Path("data/eval")
DATASET_NAME = "takeaway-golden-set"


def load_cases() -> list[dict]:
    """One case per meeting: what goes into the pipeline and what should come out."""
    cases = []
    for path in sorted(EVAL_DIR.glob("*.expected.json")):
        name = path.name.removesuffix(".expected.json")
        labels = json.loads(path.read_text(encoding="utf-8"))
        transcript = (EVAL_DIR / f"{name}.txt").read_text(encoding="utf-8")
        cases.append(
            {
                "name": name,
                "input": {"transcript": transcript, "meeting_date": labels["meeting_date"]},
                "expected_output": {"action_items": labels["action_items"]},
            }
        )
    return cases


def main() -> None:
    client = observability.require_client()
    cases = load_cases()

    try:
        client.get_dataset(DATASET_NAME)
    except Exception:  # not found yet (a real problem, like bad keys, will fail again below)
        client.create_dataset(
            name=DATASET_NAME,
            description="Synthetic meetings with hand-written action items (data/eval/README.md).",
        )

    for case in cases:
        client.create_dataset_item(
            dataset_name=DATASET_NAME,
            id=f"{DATASET_NAME}:{case['name']}",
            input=case["input"],
            expected_output=case["expected_output"],
            metadata={"meeting": case["name"]},
        )
    observability.flush()
    print(f"Uploaded {len(cases)} meetings to the Langfuse dataset '{DATASET_NAME}'.")


if __name__ == "__main__":
    main()
