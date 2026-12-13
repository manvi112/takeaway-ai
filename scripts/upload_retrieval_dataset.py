"""Upload the retrieval questions to Langfuse as a dataset.

Usage: uv run python -m scripts.upload_retrieval_dataset
"""

from app import observability
from scripts.evaluate_retrieval import load_questions

DATASET_NAME = "takeaway-retrieval-set"


def answerable_questions() -> list[dict]:
    return [question for question in load_questions() if question["kind"] != "unanswerable"]


def main() -> None:
    client = observability.require_client()
    questions = answerable_questions()

    try:
        client.get_dataset(DATASET_NAME)
    except Exception:
        client.create_dataset(
            name=DATASET_NAME,
            description="Questions about the meetings in data/retrieval/, with the meetings "
            "that answer them. See data/retrieval/README.md.",
        )

    for question in questions:
        client.create_dataset_item(
            dataset_name=DATASET_NAME,
            id=f"{DATASET_NAME}:{question['id']}",
            input={"question": question["question"]},
            expected_output={
                "answers_in": question["answers_in"],
                "trap": question.get("trap"),
            },
            metadata={"kind": question["kind"], "note": question["note"]},
        )

    observability.flush()
    print(f"Uploaded {len(questions)} questions to the Langfuse dataset '{DATASET_NAME}'.")


if __name__ == "__main__":
    main()
