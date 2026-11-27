import itertools

import pytest

from app.api.deps import get_llm
from app.db import configure_engine, init_db
from app.main import app
from tests.fakes import STUB_RESPONSE, FakeProvider


@pytest.fixture(autouse=True)
def isolate_tests(tmp_path):
    """Every test gets its own empty database and can never reach the real model.

    The app's LLM dependency is replaced by a fake that always returns a valid stub result.
    Tests that need a specific model behaviour override `get_llm` themselves.
    """
    configure_engine(f"sqlite:///{tmp_path / 'test.db'}")
    init_db()
    app.dependency_overrides[get_llm] = lambda: FakeProvider(*itertools.repeat(STUB_RESPONSE, 50))
    yield
    app.dependency_overrides.clear()
