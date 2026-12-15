"""Offline micro-benchmark: how fast is each backend, at each batch size?

This is the "find the bottleneck" step.  Before touching the web layer, measure
the raw model.  Usage:  python -m scripts.benchmark --model-dir artifacts
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from app.config import BACKEND_FILES
from app.predictors import load_predictor, load_reference


def bench(predictor, X: np.ndarray, repeats: int) -> np.ndarray:
    for _ in range(5):  # warm-up
        predictor.predict(X)
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        predictor.predict(X)
        times.append((time.perf_counter() - t) * 1000)
    return np.array(times)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="artifacts")
    p.add_argument("--repeats", type=int, default=100)
    args = p.parse_args()

    model_dir = Path(args.model_dir)
    reference = load_reference(model_dir)
    backends = [b for b, f in BACKEND_FILES.items() if (model_dir / f).exists()]

    print(f"{'backend':<10} {'batch':>5} {'p50 ms':>9} {'p95 ms':>9} {'ms/row':>9} {'rows/s':>10}")
    for backend in backends:
        predictor = load_predictor(backend, model_dir)
        for batch in (1, 8, 32, 128):
            t = bench(predictor, reference[:batch], args.repeats)
            p50, p95 = np.percentile(t, 50), np.percentile(t, 95)
            print(f"{backend:<10} {batch:>5} {p50:>9.3f} {p95:>9.3f} {p50/batch:>9.4f} {batch/(p50/1000):>10.0f}")


if __name__ == "__main__":
    main()
