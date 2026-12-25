"""Test doubles for the model layers."""

import hashlib
import math
import random

from app.embeddings.base import EMBEDDING_DIMENSIONS
from app.schemas import MeetingResult


class FakeProvider:
    """An LLMProvider that returns scripted outcomes: an exception is raised, a str is returned.

    Records every prompt it receives in `prompts`.
    """

    def __init__(self, *outcomes: str | Exception) -> None:
        self._outcomes = list(outcomes)
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


STUB_RESULT = MeetingResult(summary="stub", decisions=[], action_items=[])
STUB_RESPONSE = STUB_RESULT.model_dump_json()


class FakeEmbeddingProvider:
    """An EmbeddingProvider that invents a vector for each text, without loading any model.

    The same text always gets the same vector and different texts get different ones, which is
    enough to test the plumbing. It cannot be used to test that similar texts land near each
    other: only a real model does that.
    """

    def __init__(self, dimensions: int = EMBEDDING_DIMENSIONS) -> None:
        self.dimensions = dimensions
        self.texts: list[str] = []

    def warm_up(self) -> None:
        """Nothing to load, but startup calls this on whatever provider it is given."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        seed = hashlib.sha256(text.encode()).hexdigest()
        numbers = [random.Random(f"{seed}:{i}").uniform(-1, 1) for i in range(self.dimensions)]
        length = math.sqrt(sum(n * n for n in numbers))  # unit length, like the real provider
        return [n / length for n in numbers]


class FakeReranker:
    """A Reranker that prefers the passages it was given, without loading any model.

    Pass the passage texts in the order they should come back. Anything not listed scores
    zero, so with no preferences at all the vector order is left alone.
    """

    def __init__(self, *preferred: str) -> None:
        self.preferred = list(preferred)
        self.questions: list[str] = []
        self.passages: list[list[str]] = []

    def warm_up(self) -> None:
        """Nothing to load, but startup calls this on whatever reranker it is given."""

    def score(self, question: str, passages: list[str]) -> list[float]:
        self.questions.append(question)
        self.passages.append(passages)
        return [self._score(passage) for passage in passages]

    def _score(self, passage: str) -> float:
        """Matches on a substring, so a test can name a passage without its meeting header."""
        for position, wanted in enumerate(self.preferred):
            if wanted in passage:
                return float(len(self.preferred) - position)
        return 0.0
