import logging
from functools import lru_cache

from app.config import get_settings
from app.embeddings.base import EMBEDDING_DIMENSIONS, EmbeddingProvider
from app.embeddings.local import SentenceTransformerProvider

logger = logging.getLogger(__name__)

__all__ = [
    "EMBEDDING_DIMENSIONS",
    "EmbeddingProvider",
    "SentenceTransformerProvider",
    "build_embedding_provider",
    "warm_up",
]


@lru_cache
def build_embedding_provider() -> SentenceTransformerProvider:
    """The provider the app uses, built once and shared so the model is loaded only once."""
    return SentenceTransformerProvider(get_settings().embedding_model)


def warm_up() -> None:
    """Load the embedding model at startup, so no request has to wait for it.

    A failure here is logged but does not stop the app from starting: extracting action items
    does not need embeddings, and a meeting that cannot be indexed is still extracted and
    stored. The cost is that search quietly has nothing to search, hence the loud log line.
    """
    try:
        build_embedding_provider().warm_up()
        logger.info("Embedding model ready")
    except Exception:
        logger.exception("Could not load the embedding model: meetings will not be searchable")
