import logging
from functools import lru_cache

from app.config import get_settings
from app.reranking.base import Reranker
from app.reranking.local import CrossEncoderReranker

logger = logging.getLogger(__name__)

__all__ = ["CrossEncoderReranker", "Reranker", "build_reranker", "warm_up"]


@lru_cache
def build_reranker() -> CrossEncoderReranker:
    """The reranker the app uses, built once and shared so the model is loaded only once."""
    return CrossEncoderReranker(get_settings().reranker_model)


def warm_up() -> None:
    """Load the reranking model at startup, so no question has to wait for it.

    As with embeddings, a failure here is logged but does not stop the app. Search still
    works without reranking: passages just come back in the order the vector search found
    them, which is worse but not wrong.
    """
    try:
        build_reranker().warm_up()
        logger.info("Reranking model ready")
    except Exception:
        logger.exception("Could not load the reranking model: results will not be reranked")
