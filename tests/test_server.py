import importlib

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from fake_news.model.tree_based import RandomForestModel  # noqa: E402
from fake_news.utils.features import Datapoint  # noqa: E402


def _datapoint(text, label, count):
    return Datapoint(statement=text, label=label, barely_true_count=count, false_count=count,
                     half_true_count=count, mostly_true_count=count, pants_fire_count=count)


@pytest.fixture
def client(tmp_path, monkeypatch):
    config = {"model_output_path": str(tmp_path), "featurizer_output_path": str(tmp_path),
              "credit_bins_path": "tests/fixtures/optimal_credit_bins.json", "params": {"random_state": 0}}
    model = RandomForestModel(config)
    model.train([_datapoint("taxes went up by ten percent", True, 1),
                 _datapoint("aliens built the white house", False, 30),
                 _datapoint("unemployment fell last year", True, 2)], cache_featurizer=True)
    model.save(str(tmp_path / "model.pkl"))
    
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("MAX_STATEMENT_LENGTH", "100")
    import fake_news.server.main as main
    main = importlib.reload(main)
    with TestClient(main.app) as test_client:
        yield test_client


def test_health_reports_loaded_model(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_probabilities_and_verdict(client):
    response = client.post("/api/predict-fakeness", json={"text": "taxes went up by ten percent"})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in (0, 1)
    assert abs(sum(body["probs"]) - 1.0) < 1e-6
    assert body["verdict"] == ("real" if body["label"] == 1 else "fake")
    assert body["confidence"] == max(body["probs"])


@pytest.mark.parametrize("text", ["", "   ", "x" * 101])
def test_predict_rejects_invalid_text(client, text):
    assert client.post("/api/predict-fakeness", json={"text": text}).status_code == 422


def test_batch_predict(client):
    response = client.post("/api/predict-fakeness/batch",
                           json={"texts": [{"text": "unemployment fell"}, {"text": "aliens built it"}]})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_batch_rejects_empty_list(client):
    assert client.post("/api/predict-fakeness/batch", json={"texts": []}).status_code == 422


def test_missing_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "does-not-exist"))
    import fake_news.server.main as main
    main = importlib.reload(main)
    with TestClient(main.app) as test_client:
        assert test_client.get("/health").json()["model_loaded"] is False
        assert test_client.post("/api/predict-fakeness", json={"text": "hello world"}).status_code == 503
