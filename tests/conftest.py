import itertools

import pytest

from app.api.deps import get_embeddings, get_llm
from app.config import Settings
from app.db import Base, configure_engine, get_engine
from app.main import app
from app.repositories import documents as _documents  # noqa: F401  (registers the tables)
from app.repositories import jobs as _jobs  # noqa: F401
from tests.fakes import STUB_RESPONSE, FakeEmbeddingProvider, FakeProvider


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
    configure_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(get_engine())  # tests build tables directly; see test_migrations
    app.dependency_overrides[get_llm] = lambda: FakeProvider(*itertools.repeat(STUB_RESPONSE, 50))
    app.dependency_overrides[get_embeddings] = lambda: FakeEmbeddingProvider()
    yield
    app.dependency_overrides.clear()
