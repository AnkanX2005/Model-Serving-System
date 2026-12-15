"""Train a model and write every artifact the serving app needs.

Usage (from the project root):
    python -m scripts.train_model                       # random forest
    python -m scripts.train_model --model-type mlp      # neural net (for quantization demo)

Produces, inside --output-dir (default: artifacts/):
    model.joblib              the fitted scikit-learn model
    metadata.json             version, feature names, class names, test metrics
    reference_features.npy    the TRAINING inputs, the baseline for drift checks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _snake(name: str) -> str:
    """'mean radius' -> 'mean_radius' (clean Prometheus label values)."""
    return re.sub(r"\W+", "_", name.strip()).lower()


def build_model(model_type: str, n_estimators: int, seed: int):
    if model_type == "random_forest":
        # n_jobs=1: one request must not grab all CPU cores; we scale with
        # more workers/containers instead, which is easier to reason about.
        return RandomForestClassifier(n_estimators=n_estimators, n_jobs=1, random_state=seed)
    if model_type == "mlp":
        # Scaling is part of the pipeline so serving needs no separate step.
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600, random_state=seed),
        )
    raise ValueError(f"unknown model_type {model_type!r}")


def train(output_dir: Path, model_type: str = "random_forest",
          n_estimators: int = 200, seed: int = 42) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_breast_cancer()  # bundled with scikit-learn: no download needed
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.25, stratify=data.target, random_state=seed
    )

    model = build_model(model_type, n_estimators, seed)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, proba.argmax(axis=1))),
        "roc_auc": float(roc_auc_score(y_test, proba[:, 1])),
    }

    model_path = output_dir / "model.joblib"
    joblib.dump(model, model_path)
    np.save(output_dir / "reference_features.npy", X_train.astype(np.float64))

    version = f"{model_type}-{hashlib.sha256(model_path.read_bytes()).hexdigest()[:8]}"
    metadata = {
        "version": version,
        "model_type": model_type,
        "n_features": int(X_train.shape[1]),
        "feature_names": [_snake(n) for n in data.feature_names],
        "class_names": [str(n) for n in data.target_names],  # index 0 = malignant, 1 = benign
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": metrics,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--model-type", choices=["random_forest", "mlp"], default="random_forest")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    meta = train(Path(args.output_dir), args.model_type, args.n_estimators, args.seed)
    print(f"Trained {meta['version']}  accuracy={meta['metrics']['accuracy']:.4f}  "
          f"roc_auc={meta['metrics']['roc_auc']:.4f}  -> {args.output_dir}/")


if __name__ == "__main__":
    main()
