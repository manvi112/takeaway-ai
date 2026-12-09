"""The contract between the app and whichever model turns text into vectors.

The rest of the code depends only on what is defined here, never on a particular model.
"""

from typing import Protocol

# The length of every vector we store. It belongs to the model: all-MiniLM-L6-v2 produces 384
# numbers. Changing the model to one with a different length means changing this number, writing
# a migration for the chunks column, and embedding every chunk again.
EMBEDDING_DIMENSIONS = 384


class EmbeddingProvider(Protocol):
    """Anything that can turn pieces of text into vectors."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...
