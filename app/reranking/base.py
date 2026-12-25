"""A reranker reads the question and one passage *together* and says how well that passage
answers it. That is the whole difference from an embedding model, which has to turn a
passage into a vector before it has ever seen the question, and so cannot take the question
into account.
"""

from typing import Protocol


class Reranker(Protocol):

    def score(self, question: str, passages: list[str]) -> list[float]: ...
