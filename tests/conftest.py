"""Shared fixtures.  A tiny model is trained ONCE per test session in a temp folder."""
import pytest

from app.config import Settings
from app.main import create_app
from scripts.export_onnx import export
from scripts.train_model import train


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("artifacts")
    train(path, model_type="random_forest", n_estimators=20)  # small = fast tests
    export(path)
    return path


@pytest.fixture()
def settings(model_dir):
    return Settings(model_dir=model_dir, backend="sklearn", drift_min_samples=20,
                    drift_interval_s=3600)  # background loop effectively off in tests


@pytest.fixture()
def client(settings):
    from fastapi.testclient import TestClient
    # `with` runs startup/shutdown (lifespan), exactly like a real server.
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture()
def sample_row(model_dir):
    import numpy as np
    return np.load(model_dir / "reference_features.npy")[0].tolist()
