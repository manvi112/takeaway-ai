from contextlib import contextmanager

import pytest

from app import observability
from app.config import Settings
from app.llm import GeminiProvider, RetryingProvider, TracingProvider, build_provider
from app.usage import record_usage
from tests.fakes import FakeProvider


class RecordingObservation:
    def __init__(self, record: dict) -> None:
        self.record = record

    def update(self, **kwargs) -> None:
        self.record["updates"].append(kwargs)


class RecordingGeneration:
    """Stands in for Langfuse: remembers every generation that was opened."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    @contextmanager
    def __call__(self, name, *, model, input):
        record = {"name": name, "model": model, "input": input, "updates": []}
        self.records.append(record)
        yield RecordingObservation(record)


class FakeResponse:
    """Looks like a Gemini response: has .usage with token counts."""

    class usage:  # noqa: N801
        total_input_tokens = 12
        total_output_tokens = 34


class UsageReportingProvider:
    def generate(self, prompt: str) -> str:
        record_usage(FakeResponse())
        return "answer"


def test_a_call_is_recorded_with_prompt_answer_and_tokens():
    recorder = RecordingGeneration()
    provider = TracingProvider(UsageReportingProvider(), model="m1", generation=recorder)

    assert provider.generate("hello") == "answer"

    [record] = recorder.records
    assert record["model"] == "m1"
    assert record["input"] == "hello"
    assert record["updates"] == [{"output": "answer", "usage_details": {"input": 12, "output": 34}}]


def test_tokens_from_an_earlier_call_are_not_reused():
    recorder = RecordingGeneration()
    UsageReportingProvider().generate("warm-up")  # leaves token counts behind
    provider = TracingProvider(FakeProvider("ok"), model="m", generation=recorder)

    provider.generate("hi")

    assert recorder.records[0]["updates"] == [{"output": "ok"}]


def test_failures_are_recorded_and_re_raised():
    recorder = RecordingGeneration()
    provider = TracingProvider(FakeProvider(ValueError("boom")), model="m", generation=recorder)

    with pytest.raises(ValueError):
        provider.generate("hi")

    [update] = recorder.records[0]["updates"]
    assert update["level"] == "ERROR"
    assert "boom" in update["status_message"]


def test_every_retry_attempt_is_its_own_recorded_call():
    from app.llm import TransientLLMError

    recorder = RecordingGeneration()
    traced = TracingProvider(
        FakeProvider(TransientLLMError("429"), "ok"), model="m", generation=recorder
    )
    provider = RetryingProvider(traced, sleep=lambda seconds: None)

    assert provider.generate("hi") == "ok"

    assert len(recorder.records) == 2
    assert recorder.records[0]["updates"][0]["level"] == "ERROR"
    assert recorder.records[1]["updates"] == [{"output": "ok"}]


def test_content_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(
        "app.observability.get_settings", lambda: Settings(langfuse_capture_content=False)
    )

    assert "secret transcript" not in observability.content("secret transcript")
    assert "17 characters" in observability.content("secret transcript")


def test_without_keys_tracing_is_a_silent_no_op(monkeypatch):
    monkeypatch.undo()  # the autouse fixture disabled the client; test the real decision instead
    monkeypatch.setattr(observability, "_initialised", False)
    monkeypatch.setattr(observability, "_client", None)
    monkeypatch.setattr(
        "app.observability.get_settings",
        lambda: Settings(langfuse_public_key=None, langfuse_secret_key=None),
    )

    with observability.generation("x", model="m", input="p") as obs:
        obs.update(output="anything")  # must not fail or send anything
    with observability.span("y") as obs:
        obs.update(output="anything")
    observability.flush()

    assert observability._client is None


def test_production_provider_stack_is_retry_around_tracing_around_gemini():
    provider = build_provider()

    assert isinstance(provider, RetryingProvider)
    assert isinstance(provider._inner, TracingProvider)
    assert isinstance(provider._inner._inner, GeminiProvider)


def test_scripts_stop_with_a_clear_message_when_langfuse_is_not_configured():
    import pytest

    with pytest.raises(SystemExit, match="LANGFUSE_PUBLIC_KEY"):
        observability.require_client()
