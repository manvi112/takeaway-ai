import itertools

import pytest

from app.api.deps import get_embeddings, get_llm, get_reranker
from app.config import Settings
from app.db import Base, configure_engine, get_engine
from app.main import app
from app.repositories import documents as _documents  # noqa: F401  (registers the tables)
from app.repositories import jobs as _jobs  # noqa: F401
from tests.fakes import STUB_RESPONSE, FakeEmbeddingProvider, FakeProvider, FakeReranker


def _no_real_models(model_name: str):
    raise AssertionError(
        f"A test tried to load the real model {model_name!r}. Pass your own loader or use a"
        " fake: loading one downloads weights and imports PyTorch."
    )


@pytest.fixture(autouse=True)
def isolate_tests(tmp_path, monkeypatch):
    """Every test gets its own empty database and can never reach the real model.

    The app's LLM dependency is replaced by a fake that always returns a valid stub result.
    Tests that need a specific model behaviour override `get_llm` themselves.
    """
    monkeypatch.setattr("app.observability._get_client", lambda: None)  # never send traces
    # Settings that ignore the developer's .env, so results never depend on local configuration.
    monkeypatch.setattr(
        "app.observability.get_settings",
        lambda: Settings(
            _env_file=None,
            langfuse_public_key=None,
            langfuse_secret_key=None,
            langfuse_capture_content=True,
        ),
    )
    # Startup warms both models up for real. Point the builders at fakes so no test ever
    # downloads a model or imports PyTorch; the warm-up code itself still runs, so the
    # tests that check what happens when a model cannot load stay meaningful.
    monkeypatch.setattr("app.embeddings.build_embedding_provider", FakeEmbeddingProvider)
    monkeypatch.setattr("app.reranking.build_reranker", FakeReranker)
    # And if some other path reaches for a real model anyway, say so loudly rather than
    # quietly downloading weights and making the suite take minutes.
    monkeypatch.setattr("app.embeddings.local.load_sentence_transformer", _no_real_models)
    monkeypatch.setattr("app.reranking.local.load_cross_encoder", _no_real_models)
    configure_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(get_engine())  # tests build tables directly; see test_migrations
    app.dependency_overrides[get_llm] = lambda: FakeProvider(*itertools.repeat(STUB_RESPONSE, 50))
    app.dependency_overrides[get_embeddings] = lambda: FakeEmbeddingProvider()
    # A reranker with no preferences scores everything equally, so the API tests keep
    # seeing results in plain distance order. Tests about reranking build their own.
    app.dependency_overrides[get_reranker] = lambda: FakeReranker()
    yield
    app.dependency_overrides.clear()
