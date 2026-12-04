import json

from scripts import run_experiment as exp
from tests.fakes import FakeProvider

EXPECTED = {
    "action_items": [
        {
            "owner": "Ravi",
            "due_date": "2026-10-30",
            "evidence": ["Ravi: I'll send the updated budget by Friday."],
        },
        {
            "owner": None,
            "due_date": None,
            "evidence": ["Priya: Someone should email the client about our progress."],
        },
    ]
}

FOUND = {
    "task": "Send the budget",
    "owner": "Ravi",
    "due_date": "2026-10-30",
    "confidence": 1.0,
    "evidence": "I'll send the updated budget by Friday.",
}
INVENTED = {**FOUND, "task": "Fly to Mars", "evidence": "Ravi will fly to Mars next year"}


def test_scores_for_one_correct_item_and_one_invented_item():
    output = {"summary": "s", "decisions": [], "action_items": [FOUND, INVENTED]}

    kwargs = {"output": output, "expected_output": EXPECTED}
    assert exp.recall(**kwargs).value == 0.5  # found 1 of 2 expected
    assert exp.precision(**kwargs).value == 0.5  # 1 real out of 2 reported
    assert exp.owner_accuracy(**kwargs).value == 0.5
    assert exp.due_accuracy(**kwargs).value == 0.5
    assert exp.extraction_succeeded(**kwargs).value == 1.0


def test_a_failed_extraction_scores_zero_instead_of_disappearing():
    output = {"error": "gave up", "action_items": []}

    assert exp.extraction_succeeded(output=output).value == 0.0
    assert exp.recall(output=output, expected_output=EXPECTED).value == 0.0


def test_task_turns_pipeline_errors_into_an_error_output():
    class Item:
        input = {"transcript": "Ravi: hello there", "meeting_date": "2026-10-27"}

    task = exp.make_task(FakeProvider("not json", "not json", "not json"))

    output = task(item=Item())

    assert output["action_items"] == []
    assert "No valid result" in output["error"]


def test_task_returns_the_extracted_meeting():
    transcript = "Ravi: I'll send the updated budget by Friday."
    response = json.dumps(
        {
            "summary": "Ravi will send the budget.",
            "decisions": [],
            "action_items": [{**FOUND, "evidence": transcript}],
        }
    )

    class Item:
        input = {"transcript": transcript, "meeting_date": "2026-10-27"}

    output = exp.make_task(FakeProvider(response))(item=Item())

    assert output["action_items"][0]["owner"] == "Ravi"
