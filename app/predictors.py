"""Model loading and prediction.

The rest of the service never talks to scikit-learn or ONNX Runtime directly.
It only knows the tiny `BasePredictor` interface:  X (n_rows x n_features)  ->
(labels, probabilities).  This is the *Strategy pattern*: swapping the model
technology (plain sklearn -> ONNX -> quantized ONNX) is a one-word config change
and nothing else in the code has to change.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np

from app.config import BACKEND_FILES


class ModelLoadError(RuntimeError):
    """Raised at startup when a model file is missing or unreadable."""


# --------------------------------------------------------------------------
# Metadata: facts ABOUT the model, written by scripts/train_model.py
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelMetadata:
    version: str
    model_type: str
    n_features: int
    feature_names: List[str]
    class_names: List[str]
    trained_at: str
    metrics: Dict[str, float]


def load_metadata(model_dir: Path) -> ModelMetadata:
    path = Path(model_dir) / "metadata.json"
    if not path.exists():
        raise ModelLoadError(
            f"{path} not found. Train a model first:  python -m scripts.train_model"
        )
    data = json.loads(path.read_text())
    return ModelMetadata(
        version=data["version"],
        model_type=data["model_type"],
        n_features=int(data["n_features"]),
        feature_names=list(data["feature_names"]),
        class_names=list(data["class_names"]),
        trained_at=data["trained_at"],
        metrics={k: float(v) for k, v in data.get("metrics", {}).items()},
    )


def load_reference(model_dir: Path) -> np.ndarray:
    """Training-time feature matrix used as the 'normal' baseline for drift checks."""
    path = Path(model_dir) / "reference_features.npy"
    if not path.exists():
        raise ModelLoadError(f"{path} not found. Re-run the training script.")
    return np.load(path)


# --------------------------------------------------------------------------
# Predictors
# --------------------------------------------------------------------------
class BasePredictor(ABC):
    """Common interface every backend implements."""

    backend: str = "base"

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities, shape (n_rows, n_classes), float64."""

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (labels, probabilities).

        argmax gives the column index of the largest probability.  Because our
        classes are numbered 0..k-1 in column order, that index *is* the label.
        """
        proba = self.predict_proba(X)
        return proba.argmax(axis=1), proba


class SklearnPredictor(BasePredictor):
    """Runs the original scikit-learn model that was saved with joblib."""

    backend = "sklearn"

    def __init__(self, path: Path):
        self._model = joblib.load(path)  # loaded ONCE; reused by every request

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict_proba(X), dtype=np.float64)


class OnnxPredictor(BasePredictor):
    """Runs an ONNX model with ONNX Runtime (usually faster than sklearn).

    ONNX is a portable file format for models; ONNX Runtime is a fast C++ engine
    that executes it.  The same class serves the quantized (int8) file too.
    """

    def __init__(self, path: Path, backend: str = "onnx", intra_threads: int = 1):
        import onnxruntime as ort  # imported here so sklearn-only setups still start

        options = ort.SessionOptions()
        options.intra_op_num_threads = intra_threads  # threads used inside one call
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        output_names = [o.name for o in self._session.get_outputs()]
        if "probabilities" not in output_names:
            raise ModelLoadError(
                f"{path} has no 'probabilities' output (found {output_names}). "
                "Re-export with scripts/export_onnx.py."
            )
        self.backend = backend

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # ONNX models exported with FloatTensorType expect float32 input.
        out = self._session.run(
            ["probabilities"], {self._input_name: np.ascontiguousarray(X, dtype=np.float32)}
        )[0]
        return np.asarray(out, dtype=np.float64)


def load_predictor(backend: str, model_dir: Path, intra_threads: int = 1) -> BasePredictor:
    """Factory: turn the word in MODEL_BACKEND into a ready-to-use predictor."""
    if backend not in BACKEND_FILES:
        raise ModelLoadError(
            f"Unknown backend '{backend}'. Choose one of {sorted(BACKEND_FILES)}."
        )
    path = Path(model_dir) / BACKEND_FILES[backend]
    if not path.exists():
        raise ModelLoadError(
            f"{path} not found for backend '{backend}'. "
            "Run: python -m scripts.train_model && python -m scripts.export_onnx"
        )
    if backend == "sklearn":
        return SklearnPredictor(path)
    return OnnxPredictor(path, backend=backend, intra_threads=intra_threads)
