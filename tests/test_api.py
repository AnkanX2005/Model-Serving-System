import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_health_and_ready(client):
    assert client.get("/health/live").json() == {"status": "alive"}
    ready = client.get("/health/ready")
    assert ready.status_code == 200 and "model_version" in ready.json()


def test_predict_happy_path(client, sample_row):
    r = client.post("/predict", json={"features": sample_row})
    body = r.json()
    assert r.status_code == 200
    assert body["label_name"] in ("malignant", "benign")
    assert 0.5 <= body["probability"] <= 1.0
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-4


def test_wrong_feature_count_is_rejected(client):
    r = client.post("/predict", json={"features": [1.0, 2.0]})
    assert r.status_code == 422 and "expects 30" in r.json()["detail"]


def test_bad_types_and_unknown_keys_are_rejected(client, sample_row):
    assert client.post("/predict", json={"features": ["a"] * 30}).status_code == 422
    assert client.post("/predict", json={"features": sample_row, "extra": 1}).status_code == 422
    assert client.post("/predict", json={}).status_code == 422


def test_batch_endpoint_and_size_limit(model_dir, sample_row):
    s = Settings(model_dir=model_dir, max_request_batch=3, drift_interval_s=3600)
    with TestClient(create_app(s)) as c:
        ok = c.post("/predict/batch", json={"instances": [sample_row] * 3})
        assert ok.status_code == 200 and len(ok.json()["predictions"]) == 3
        too_big = c.post("/predict/batch", json={"instances": [sample_row] * 4})
        assert too_big.status_code == 413


def test_model_info(client):
    info = client.get("/model/info").json()
    assert info["n_features"] == 30 and len(info["feature_names"]) == 30


def test_metrics_endpoint_exposes_our_metrics(client, sample_row):
    client.post("/predict", json={"features": sample_row})
    text = client.get("/metrics").text
    for name in ("http_requests_total", "http_request_duration_seconds_bucket",
                 "model_inference_duration_seconds", "batch_size_bucket", "model_info"):
        assert name in text
    assert 'path="/predict"' in text


def test_onnx_backend_matches_sklearn(model_dir, sample_row):
    outs = []
    for backend in ("sklearn", "onnx"):
        s = Settings(model_dir=model_dir, backend=backend, drift_interval_s=3600)
        with TestClient(create_app(s)) as c:
            outs.append(c.post("/predict", json={"features": sample_row}).json())
    assert outs[0]["label"] == outs[1]["label"]
    assert abs(outs[0]["probability"] - outs[1]["probability"]) < 1e-3


def test_batching_can_be_disabled(model_dir, sample_row):
    s = Settings(model_dir=model_dir, batching_enabled=False, drift_interval_s=3600)
    with TestClient(create_app(s)) as c:
        assert c.post("/predict", json={"features": sample_row}).status_code == 200


def test_drift_endpoint_detects_shifted_traffic(client, model_dir):
    ref = np.load(model_dir / "reference_features.npy")
    shifted = (ref[:60] + 4 * ref.std(axis=0)).tolist()
    for row in shifted:
        assert client.post("/predict", json={"features": row}).status_code == 200
    report = client.get("/drift", params={"refresh": "true"}).json()
    assert report["status"] == "drift" and len(report["drifted_features"]) > 5


def test_shadow_model_is_compared_without_affecting_answers(model_dir, sample_row):
    import time
    from prometheus_client import REGISTRY

    def shadow_rows():
        return REGISTRY.get_sample_value("shadow_predictions_total") or 0.0

    before = shadow_rows()
    s = Settings(model_dir=model_dir, backend="sklearn", shadow_backend="onnx", drift_interval_s=3600)
    with TestClient(create_app(s)) as c:
        answers = [c.post("/predict", json={"features": sample_row}) for _ in range(5)]
        assert all(a.status_code == 200 for a in answers)
        time.sleep(0.5)  # shadow work is asynchronous
    assert shadow_rows() - before >= 5          # the candidate really scored the traffic
    assert (REGISTRY.get_sample_value("shadow_disagreements_total") or 0.0) == 0.0  # same model, same labels


def test_missing_model_fails_fast_with_clear_message(tmp_path):
    import pytest
    from app.predictors import ModelLoadError
    with pytest.raises(ModelLoadError, match="Train a model first"):
        with TestClient(create_app(Settings(model_dir=tmp_path))):
            pass
