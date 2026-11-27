"""The contract between the app and any language-model vendor.

The rest of the code depends only on what is defined here, never on a vendor SDK.
"""

from typing import Protocol


class LLMProvider(Protocol):
    """Anything that can turn a prompt into text."""

    def generate(self, prompt: str) -> str: ...


class TransientLLMError(Exception):
    """A temporary failure (rate limit, overload, network) that may succeed if retried.

    Providers translate their vendor-specific errors into this, so the retry logic
    does not need to know anything about a vendor SDK.
    """


class LLMUnavailableError(Exception):
    """The model API stayed unavailable (rate limited, overloaded, unreachable) after retries."""
