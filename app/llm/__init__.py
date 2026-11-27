from app.config import get_settings
from app.llm.base import LLMProvider, LLMUnavailableError, TransientLLMError
from app.llm.gemini import GeminiProvider
from app.llm.retry import RetryingProvider
from app.llm.tracing import TracingProvider

__all__ = [
    "GeminiProvider",
    "LLMProvider",
    "LLMUnavailableError",
    "RetryingProvider",
    "TracingProvider",
    "TransientLLMError",
    "build_provider",
]


def build_provider() -> LLMProvider:
    """The provider the app uses in production: Gemini, traced, with retries."""
    settings = get_settings()
    gemini = GeminiProvider(settings.gemini_api_key, settings.gemini_model)
    return RetryingProvider(TracingProvider(gemini, model=settings.gemini_model))
