from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class UsageTracker:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    def add(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.calls += 1


# Holds the tracker of the job running in this thread, or None if nobody is tracking.
_current: ContextVar[UsageTracker | None] = ContextVar("usage_tracker", default=None)


@contextmanager
def track_usage() -> Iterator[UsageTracker]:
    tracker = UsageTracker()
    token = _current.set(tracker)
    try:
        yield tracker
    finally:
        _current.reset(token)  # restores the previous tracker, so nesting works


# Token counts of the most recent model call in this thread, for tracing (see pop_last_call_usage).
_last_call: ContextVar[tuple[int, int] | None] = ContextVar("last_call_usage", default=None)


def record_usage(response) -> None:
    """Remember this response's token counts, and add them to the active tracker if there is one."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    input_tokens = getattr(usage, "total_input_tokens", None) or 0
    output_tokens = getattr(usage, "total_output_tokens", None) or 0
    _last_call.set((input_tokens, output_tokens))
    tracker = _current.get()
    if tracker is not None:
        tracker.add(input_tokens, output_tokens)


def pop_last_call_usage() -> tuple[int, int] | None:
    """(input_tokens, output_tokens) of the last model call, or None. Clears it, so call it
    right after the call you care about."""
    value = _last_call.get()
    _last_call.set(None)
    return value
