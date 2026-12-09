from functools import lru_cache

from app.config import get_settings
from app.embeddings.base import EMBEDDING_DIMENSIONS, EmbeddingProvider
from app.embeddings.local import SentenceTransformerProvider

__all__ = [
    "EMBEDDING_DIMENSIONS",
    "EmbeddingProvider",
    "SentenceTransformerProvider",
    "build_embedding_provider",
]


@lru_cache
def build_embedding_provider() -> EmbeddingProvider:
    """The provider the app uses, built once and shared so the model is loaded only once."""
    return SentenceTransformerProvider(get_settings().embedding_model)
