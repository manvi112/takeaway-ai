"""Test doubles for the LLM layer."""

from app.schemas import MeetingResult


class FakeProvider:
    """An LLMProvider that returns scripted outcomes: an exception is raised, a str is returned.

    Records every prompt it receives in `prompts`.
    """

    def __init__(self, *outcomes: str | Exception) -> None:
        self._outcomes = list(outcomes)
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


STUB_RESULT = MeetingResult(summary="stub", decisions=[], action_items=[])
STUB_RESPONSE = STUB_RESULT.model_dump_json()
