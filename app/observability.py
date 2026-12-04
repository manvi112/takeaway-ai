"""Tracing with Langfuse. Switched off (and free of cost) unless the keys are configured.

The rest of the app only uses `span` and `generation`. Whether anything is really sent
to Langfuse is decided here and nowhere else.
"""

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Protocol

from app.config import get_settings

logger = logging.getLogger(__name__)

_client: Any = None
_initialised = False
_init_lock = threading.Lock()  # background jobs run in several threads


class Observation(Protocol):
    def update(self, **kwargs: Any) -> Any: ...


class _NoopObservation:
    def update(self, **kwargs: Any) -> None:
        pass


_NOOP = _NoopObservation()


def _get_client() -> Any:
    """The Langfuse client, or None when tracing is not configured."""
    global _client, _initialised
    if not _initialised:
        with _init_lock:
            if not _initialised:  # another thread may have finished while we waited
                settings = get_settings()
                if settings.langfuse_public_key and settings.langfuse_secret_key:
                    from langfuse import Langfuse

                    _client = Langfuse(
                        public_key=settings.langfuse_public_key,
                        secret_key=settings.langfuse_secret_key,
                        base_url=settings.langfuse_base_url,
                    )
                    logger.info("Langfuse tracing enabled")
                _initialised = True  # set last, so no thread sees "initialised" with no client
    return _client


def require_client() -> Any:
    """The Langfuse client, for scripts that cannot do anything useful without it."""
    client = _get_client()
    if client is None:
        raise SystemExit(
            "Langfuse is not configured. Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env."
        )
    return client


def content(text: str) -> str:
    """The text to record: the text itself, or a placeholder if content capture is off."""
    if get_settings().langfuse_capture_content:
        return text
    return f"[not captured, {len(text)} characters]"


@contextmanager
def span(name: str, *, metadata: dict[str, Any] | None = None) -> Iterator[Observation]:
    """A step that groups everything inside it into one trace (for example, one meeting)."""
    client = _get_client()
    if client is None:
        yield _NOOP
        return
    with client.start_as_current_observation(as_type="span", name=name, metadata=metadata) as obs:
        yield obs


@contextmanager
def generation(name: str, *, model: str, input: str) -> Iterator[Observation]:
    """One model call. Shows up in Langfuse with its prompt, answer, tokens and latency."""
    client = _get_client()
    if client is None:
        yield _NOOP
        return
    with client.start_as_current_observation(
        as_type="generation", name=name, model=model, input=content(input)
    ) as obs:
        yield obs


def flush() -> None:
    """Send anything still waiting. Call before the process exits."""
    client = _get_client()
    if client is not None:
        client.flush()
