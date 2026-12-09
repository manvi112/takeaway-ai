import logging
from collections.abc import Callable
from typing import Any

from app.embeddings.base import EMBEDDING_DIMENSIONS

logger = logging.getLogger(__name__)


def load_sentence_transformer(model_name: str) -> Any:
    """Import sentence-transformers and load the model.

    The import lives inside the function because it pulls in PyTorch, which takes seconds.
    Nothing pays that cost until a model is actually loaded.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class SentenceTransformerProvider:
    """EmbeddingProvider backed by a model that runs on this machine, with no API calls.

    The model is loaded the first time it is needed and then kept, because loading takes
    seconds and the very first load also downloads the model. `load` can be replaced in tests.
    """

    def __init__(
        self,
        model_name: str,
        *,
        load: Callable[[str], Any] = load_sentence_transformer,
    ) -> None:
        self._model_name = model_name
        self._load_model = load
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            logger.info("Loading embedding model %s", self._model_name)
            model = self._load_model(self._model_name)
            size = model.get_sentence_embedding_dimension()
            if size != EMBEDDING_DIMENSIONS:
                raise RuntimeError(
                    f"{self._model_name} produces {size} numbers per text, but the chunks table"
                    f" stores {EMBEDDING_DIMENSIONS}. Change EMBEDDING_DIMENSIONS and write a"
                    " migration before using this model."
                )
            self._model = model
        return self._model

    def warm_up(self) -> None:
        """Load the model now, so the first request does not have to wait for it."""
        self._load()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Turn each text into a vector. Pass them all at once: a batch is far faster than
        one call per text."""
        if not texts:
            return []
        # Unit length, so cosine similarity is the dot product and every stored vector
        # is on the same scale.
        vectors = self._load().encode(texts, normalize_embeddings=True)
        return [vector.tolist() for vector in vectors]
