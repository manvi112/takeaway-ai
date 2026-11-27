from app.config import get_settings
from app.llm.base import LLMProvider, LLMUnavailableError, TransientLLMError
from app.llm.gemini import GeminiProvider
from app.llm.retry import RetryingProvider

__all__ = [
    "GeminiProvider",
    "LLMProvider",
    "LLMUnavailableError",
    "RetryingProvider",
    "TransientLLMError",
    "build_provider",
]


def build_provider() -> LLMProvider:
    """The provider the app uses in production: Gemini, with retries."""
    settings = get_settings()
    return RetryingProvider(GeminiProvider(settings.gemini_api_key, settings.gemini_model))
