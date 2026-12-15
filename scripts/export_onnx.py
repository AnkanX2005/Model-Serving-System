"""Convert the trained scikit-learn model to ONNX and prove the two agree.

Usage:  python -m scripts.export_onnx --model-dir artifacts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType


def final_estimator(model):
    """If the model is a Pipeline, return its last step (the actual classifier)."""
    return model.steps[-1][1] if hasattr(model, "steps") else model


def export(model_dir: Path, tolerance: float = 1e-3) -> Path:
    model_dir = Path(model_dir)
    model = joblib.load(model_dir / "model.joblib")
    meta = json.loads((model_dir / "metadata.json").read_text())
    n_features = meta["n_features"]

    onnx_model = convert_sklearn(
        model,
        initial_types=[("input", FloatTensorType([None, n_features]))],  # None = any batch size
        # zipmap=False -> probabilities come out as a plain matrix, not a list of dicts
        options={type(final_estimator(model)): {"zipmap": False}},
        target_opset={"": 17, "ai.onnx.ml": 3},
    )
    out_path = model_dir / "model.onnx"
    out_path.write_bytes(onnx_model.SerializeToString())

    # Parity check: a conversion that silently changes predictions is worse than no conversion.
    import onnxruntime as ort
    reference = np.load(model_dir / "reference_features.npy")[:300]
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    onnx_proba = session.run(["probabilities"], {"input": reference.astype(np.float32)})[0]
    sk_proba = model.predict_proba(reference)
    max_diff = float(np.abs(onnx_proba - sk_proba).max())
    same_labels = float((onnx_proba.argmax(1) == sk_proba.argmax(1)).mean())
    print(f"ONNX written to {out_path}  max|proba diff|={max_diff:.2e}  label agreement={same_labels:.1%}")
    if max_diff > tolerance:
        raise SystemExit(f"Parity check FAILED (diff {max_diff:.2e} > {tolerance}). Do not deploy this file.")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="artifacts")
    export(Path(parser.parse_args().model_dir))
