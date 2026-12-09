import pytest

from app.embeddings import build_embedding_provider
from app.embeddings.base import EMBEDDING_DIMENSIONS
from app.embeddings.local import SentenceTransformerProvider
from tests.fakes import FakeEmbeddingProvider


class StubModel:
    """Stands in for a loaded sentence-transformers model."""

    def __init__(self, dimensions: int = EMBEDDING_DIMENSIONS) -> None:
        self.dimensions = dimensions
        self.calls: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimensions

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        self.kwargs = kwargs
        return [_Row([0.1] * self.dimensions) for _ in texts]


class _Row(list):
    def tolist(self):
        return list(self)


def use_stub(model: StubModel) -> SentenceTransformerProvider:
    loaded: list[str] = []

    def load(name):
        loaded.append(name)
        return model

    provider = SentenceTransformerProvider("some/model", load=load)
    provider.loaded = loaded
    return provider


def test_embedding_a_batch_returns_one_vector_per_text():
    model = StubModel()
    provider = use_stub(model)

    vectors = provider.embed(["one", "two", "three"])

    assert len(vectors) == 3
    assert len(vectors[0]) == EMBEDDING_DIMENSIONS
    assert model.calls == [["one", "two", "three"]]  # one batch, not three calls


def test_vectors_are_asked_for_in_unit_length():
    model = StubModel()
    provider = use_stub(model)

    provider.embed(["one"])

    assert model.kwargs["normalize_embeddings"] is True


def test_the_model_is_loaded_once_and_reused():
    provider = use_stub(StubModel())

    provider.embed(["one"])
    provider.embed(["two"])

    assert provider.loaded == ["some/model"]


def test_nothing_to_embed_loads_no_model():
    provider = use_stub(StubModel())

    assert provider.embed([]) == []
    assert provider.loaded == []


def test_a_model_of_the_wrong_size_is_refused():
    provider = use_stub(StubModel(dimensions=768))

    with pytest.raises(RuntimeError, match="768"):
        provider.embed(["one"])


def test_the_app_builds_one_shared_provider():
    build_embedding_provider.cache_clear()

    first = build_embedding_provider()
    second = build_embedding_provider()

    assert first is second
    assert isinstance(first, SentenceTransformerProvider)


# --- the fake used by other tests ---


def test_the_fake_gives_the_same_text_the_same_vector():
    fake = FakeEmbeddingProvider()

    [one, two, three] = fake.embed(["a", "b", "a"])

    assert one == three
    assert one != two
    assert len(one) == EMBEDDING_DIMENSIONS
    assert fake.texts == ["a", "b", "a"]
