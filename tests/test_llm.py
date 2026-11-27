import pytest
from google.genai import errors

from app.llm import (
    GeminiProvider,
    LLMUnavailableError,
    RetryingProvider,
    TransientLLMError,
)
from app.llm.retry import MAX_DELAY, MAX_RETRIES, backoff_seconds
from tests.fakes import FakeProvider


def api_error(code: int) -> errors.APIError:
    return errors.APIError(code, {"error": {"message": "test"}})


def retrying(*outcomes: str | Exception) -> tuple[RetryingProvider, FakeProvider, list[float]]:
    inner = FakeProvider(*outcomes)
    sleeps: list[float] = []
    return RetryingProvider(inner, sleep=sleeps.append), inner, sleeps


# --- RetryingProvider: works with any provider, knows nothing about Gemini ---


def test_success_on_first_try_never_sleeps():
    provider, _, sleeps = retrying("ok")

    assert provider.generate("hi") == "ok"
    assert sleeps == []


def test_retries_temporary_errors_then_succeeds():
    provider, inner, sleeps = retrying(TransientLLMError("429"), TransientLLMError("503"), "ok")

    assert provider.generate("hi") == "ok"
    assert len(inner.prompts) == 3
    assert len(sleeps) == 2


def test_gives_up_after_max_retries():
    provider, inner, sleeps = retrying(*[TransientLLMError("429")] * (MAX_RETRIES + 1))

    with pytest.raises(LLMUnavailableError):
        provider.generate("hi")

    assert len(inner.prompts) == MAX_RETRIES + 1
    assert len(sleeps) == MAX_RETRIES


def test_other_errors_are_not_retried():
    provider, inner, sleeps = retrying(ValueError("bug"), "never reached")

    with pytest.raises(ValueError):
        provider.generate("hi")

    assert len(inner.prompts) == 1
    assert sleeps == []


def test_backoff_grows_and_is_capped():
    first = backoff_seconds(0)
    third = backoff_seconds(2)

    assert 1.0 <= first <= 1.5  # 1s plus up to 50% jitter
    assert 4.0 <= third <= 6.0
    assert backoff_seconds(20) <= MAX_DELAY


# --- GeminiProvider: translates vendor errors into the app's own error types ---


def gemini_raising(monkeypatch, exc: Exception) -> GeminiProvider:
    provider = GeminiProvider(api_key="test-key", model="test-model")

    def fail(prompt):
        raise exc

    monkeypatch.setattr(provider, "_call", fail)
    return provider


@pytest.mark.parametrize("exc", [api_error(429), api_error(503), ConnectionError("reset")])
def test_gemini_temporary_errors_become_transient(monkeypatch, exc):
    with pytest.raises(TransientLLMError):
        gemini_raising(monkeypatch, exc).generate("hi")


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_gemini_permanent_errors_pass_through(monkeypatch, code):
    with pytest.raises(errors.APIError):
        gemini_raising(monkeypatch, api_error(code)).generate("hi")


def test_gemini_without_api_key_fails_clearly():
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiProvider(api_key=None, model="m").generate("hi")
