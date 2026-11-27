import logging
import random
import time
from collections.abc import Callable

from app.llm.base import LLMProvider, LLMUnavailableError, TransientLLMError

logger = logging.getLogger(__name__)

MAX_RETRIES = 3  # so up to 4 tries in total
BASE_DELAY = 1.0  # seconds; doubles after every failed try
MAX_DELAY = 30.0  # no single wait is longer than this


def backoff_seconds(attempt: int) -> float:
    """Wait before retry number `attempt` (0, 1, 2, ...): 1s, 2s, 4s, ... plus a little jitter."""
    delay = BASE_DELAY * 2**attempt
    delay += random.uniform(0, delay / 2)  # jitter, so parallel jobs don't retry in lockstep
    return min(delay, MAX_DELAY)


class RetryingProvider:
    """Wraps any LLMProvider and retries temporary failures with exponential backoff.

    If they last, raises LLMUnavailableError. Any other error passes through immediately.
    `sleep` can be replaced in tests so they do not really wait.
    """

    def __init__(
        self,
        inner: LLMProvider,
        *,
        max_retries: int = MAX_RETRIES,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._inner = inner
        self._max_retries = max_retries
        self._sleep = sleep

    def generate(self, prompt: str) -> str:
        for attempt in range(self._max_retries + 1):
            try:
                return self._inner.generate(prompt)
            except TransientLLMError as exc:
                if attempt == self._max_retries:
                    raise LLMUnavailableError(
                        f"Model API still failing after {self._max_retries} retries"
                    ) from exc
                wait = backoff_seconds(attempt)
                logger.warning(
                    "Model API call failed (%s); retry %d/%d in %.1fs",
                    type(exc).__name__,
                    attempt + 1,
                    self._max_retries,
                    wait,
                )
                self._sleep(wait)
        raise AssertionError("unreachable")  # the loop always returns or raises
