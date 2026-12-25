import pytest

from app.reranking.local import CrossEncoderReranker


class FakeCrossEncoder:
    """Stands in for the sentence-transformers model, so no PyTorch is needed to test."""

    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def predict(self, pairs):
        self.pairs.extend(pairs)
        # Arbitrary, but it varies with the passage, which is all the tests need.
        return [len(passage) for _, passage in pairs]


@pytest.fixture
def loads():
    """A loader that records how often it ran, so laziness can be checked."""
    calls = []
    model = FakeCrossEncoder()

    def load(model_name: str):
        calls.append(model_name)
        return model

    load.calls = calls
    load.model = model
    return load


def test_the_question_is_paired_with_every_passage(loads):
    reranker = CrossEncoderReranker("a-model", load=loads)

    reranker.score("when do we launch?", ["first", "second"])

    assert loads.model.pairs == [("when do we launch?", "first"), ("when do we launch?", "second")]


def test_one_score_comes_back_per_passage(loads):
    reranker = CrossEncoderReranker("a-model", load=loads)

    scores = reranker.score("anything", ["ab", "abcd"])

    assert scores == [2.0, 4.0]
    assert all(isinstance(score, float) for score in scores)


def test_no_passages_means_no_model_call(loads):
    reranker = CrossEncoderReranker("a-model", load=loads)

    assert reranker.score("anything", []) == []
    assert loads.calls == []  # the model was never even loaded


def test_the_model_is_loaded_once_and_only_when_needed(loads):
    reranker = CrossEncoderReranker("a-model", load=loads)
    assert loads.calls == []  # constructing it loads nothing

    reranker.score("anything", ["one"])
    reranker.score("another", ["two"])

    assert loads.calls == ["a-model"]


def test_warming_up_loads_the_model_before_any_question(loads):
    reranker = CrossEncoderReranker("a-model", load=loads)

    reranker.warm_up()

    assert loads.calls == ["a-model"]
