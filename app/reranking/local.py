import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


def load_cross_encoder(model_name: str) -> Any:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


class CrossEncoderReranker:
    """A Reranker backed by a cross-encoder that runs on this machine, with no API calls."""

    def __init__(
        self,
        model_name: str,
        *,
        load: Callable[[str], Any] = load_cross_encoder,
    ) -> None:
        self._model_name = model_name
        self._load_model = load
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            logger.info("Loading reranking model %s", self._model_name)
            self._model = self._load_model(self._model_name)
        return self._model

    def warm_up(self) -> None:
        self._load()

    def score(self, question: str, passages: list[str]) -> list[float]:
        """Score each passage against the question. Higher is more relevant.

        These are raw model outputs, not probabilities. They rank passages within one
        question and mean nothing compared across questions, so never threshold on them.
        """
        if not passages:
            return []

        pairs = [(question, passage) for passage in passages]
        return [float(score) for score in self._load().predict(pairs)]
