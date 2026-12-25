from fastapi.testclient import TestClient

from app.main import app


def test_the_embedding_model_is_loaded_when_the_app_starts(monkeypatch):
    loaded = []
    monkeypatch.setattr("app.embeddings.warm_up", lambda: loaded.append(True))

    with TestClient(app):
        pass

    assert loaded == [True]


def test_the_reranking_model_is_loaded_when_the_app_starts(monkeypatch):
    loaded = []
    monkeypatch.setattr("app.reranking.warm_up", lambda: loaded.append(True))

    with TestClient(app):
        pass

    assert loaded == [True]


def test_the_app_still_starts_when_the_embedding_model_cannot_load(monkeypatch):
    class BrokenProvider:
        def warm_up(self):
            raise RuntimeError("model file is missing")

    monkeypatch.setattr("app.embeddings.build_embedding_provider", BrokenProvider)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200


def test_the_app_still_starts_when_the_reranking_model_cannot_load(monkeypatch):
    class BrokenReranker:
        def warm_up(self):
            raise RuntimeError("model file is missing")

    monkeypatch.setattr("app.reranking.build_reranker", BrokenReranker)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
