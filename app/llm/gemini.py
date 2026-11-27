from google import genai
from google.genai import errors

from app.llm.base import TransientLLMError
from app.usage import record_usage


def _is_transient(exc: Exception) -> bool:
    """True for temporary problems that may go away. Permanent ones (bad key, bad request) fail."""
    if isinstance(exc, errors.APIError):
        code = exc.code or 0
        return code == 429 or code >= 500
    if isinstance(exc, TimeoutError | ConnectionError):
        return True
    # Network-level failures raised by the HTTP library underneath the SDK (timeouts, resets).
    return type(exc).__module__.split(".")[0] in {"httpx", "httpx2"}


class GeminiProvider:
    """LLMProvider backed by the Gemini API (google-genai SDK)."""

    def __init__(self, api_key: str | None, model: str) -> None:
        self._api_key = api_key
        self._model = model

    def generate(self, prompt: str) -> str:
        if not self._api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Add it to your .env file.")
        try:
            return self._call(prompt)
        except Exception as exc:
            if _is_transient(exc):
                raise TransientLLMError(str(exc)) from exc
            raise

    def _call(self, prompt: str) -> str:
        with genai.Client(api_key=self._api_key) as client:
            interaction = client.interactions.create(model=self._model, input=prompt)
            record_usage(interaction)
            return interaction.output_text
