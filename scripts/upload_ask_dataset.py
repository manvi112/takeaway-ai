"""Upload the questions to Langfuse as the dataset the /ask experiment runs on.

Unlike the retrieval set this keeps the unanswerable questions. Declining to answer is a
behaviour worth measuring, and it only exists at the answering step: retrieval always
returns its nearest chunks, whether or not any of them is relevant.

Usage: uv run python -m scripts.upload_ask_dataset
"""

from app import observability
from scripts.evaluate_retrieval import load_questions

DATASET_NAME = "takeaway-ask-set"


def main() -> None:
    client = observability.require_client()
    questions = load_questions()

    try:
        client.get_dataset(DATASET_NAME)
    except Exception:
        client.create_dataset(
            name=DATASET_NAME,
            description="Questions about the meetings in data/retrieval/, with the meetings "
            "that answer them and the wordings a correct answer uses. Includes the "
            "unanswerable ones. See data/retrieval/README.md.",
        )

    for question in questions:
        # A fixed id means re-running this updates the items instead of duplicating them.
        client.create_dataset_item(
            dataset_name=DATASET_NAME,
            id=f"{DATASET_NAME}:{question['id']}",
            input={"question": question["question"]},
            # The labels travel as expected_output so the evaluators can reach them. They
            # never reach the prompt: the task below is given item.input only.
            expected_output={
                "answers_in": question["answers_in"],
                "trap": question.get("trap"),
                "answer_contains": question.get("answer_contains"),
            },
            metadata={"kind": question["kind"], "note": question["note"]},
        )

    observability.flush()
    print(f"Uploaded {len(questions)} questions to the Langfuse dataset '{DATASET_NAME}'.")


if __name__ == "__main__":
    main()
