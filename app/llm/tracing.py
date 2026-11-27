from collections.abc import Callable
from contextlib import AbstractContextManager

from app import observability
from app.llm.base import LLMProvider
from app.usage import pop_last_call_usage


class TracingProvider:
    """Wraps any LLMProvider and records each call (prompt, answer, tokens, errors) in Langfuse.

    Put it directly around the real provider and inside RetryingProvider, so every retry
    attempt is its own recorded call and failures are visible.
    """

    def __init__(
        self,
        inner: LLMProvider,
        *,
        model: str,
        generation: Callable[..., AbstractContextManager] = observability.generation,
    ) -> None:
        self._inner = inner
        self._model = model
        self._generation = generation

    def generate(self, prompt: str) -> str:
        with self._generation("llm.generate", model=self._model, input=prompt) as obs:
            pop_last_call_usage()  # forget any earlier call
            try:
                answer = self._inner.generate(prompt)
            except Exception as exc:
                obs.update(level="ERROR", status_message=f"{type(exc).__name__}: {exc}")
                raise
            update: dict = {"output": observability.content(answer)}
            usage = pop_last_call_usage()
            if usage is not None:
                update["usage_details"] = {"input": usage[0], "output": usage[1]}
            obs.update(**update)
            return answer
