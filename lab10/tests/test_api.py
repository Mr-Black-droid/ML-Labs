import numpy as np
from fastapi.testclient import TestClient
from app.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True


def test_predict_valid_28x28():
    with TestClient(app) as client:
        img = np.zeros((28, 28), dtype=np.float32).tolist()
        resp = client.post("/predict", json={"image": img})
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["probabilities"]) == 10
        assert abs(sum(body["probabilities"]) - 1.0) < 1e-4
        assert 0 <= body["predicted_class"] <= 9
        assert 0.0 <= body["confidence"] <= 1.0


def test_predict_bad_shape_returns_400():
    with TestClient(app) as client:
        bad_img = np.zeros((14, 14), dtype=np.float32).tolist()
        resp = client.post("/predict", json={"image": bad_img})
        assert resp.status_code == 400


def test_predict_out_of_range_returns_400():
    with TestClient(app) as client:
        out_of_range = np.full((28, 28), 20.0, dtype=np.float32).tolist()
        resp = client.post("/predict", json={"image": out_of_range})
        assert resp.status_code == 400