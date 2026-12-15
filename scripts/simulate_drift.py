"""Send fake traffic to a running service, optionally shifted away from training data.

    python -m scripts.simulate_drift --shift 0      # normal traffic   -> status "ok"
    python -m scripts.simulate_drift --shift 3      # +3 std on 10 features -> status "drift"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx
import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model-dir", default="artifacts")
    p.add_argument("-n", type=int, default=300, help="number of requests")
    p.add_argument("--shift", type=float, default=3.0, help="shift in standard deviations")
    p.add_argument("--n-shifted", type=int, default=10, help="how many features to shift")
    args = p.parse_args()

    ref = np.load(Path(args.model_dir) / "reference_features.npy")
    rng = np.random.default_rng(0)
    std = ref.std(axis=0)
    shift_vec = np.zeros(ref.shape[1])
    shift_vec[: args.n_shifted] = args.shift * std[: args.n_shifted]

    with httpx.Client(base_url=args.url, timeout=10) as client:
        for _ in range(args.n):
            row = ref[rng.integers(len(ref))] + shift_vec
            client.post("/predict", json={"features": row.tolist()}).raise_for_status()
        report = client.get("/drift", params={"refresh": "true"}).json()

    print(f"status={report['status']}  samples={report.get('n_samples')}  "
          f"drifted={report.get('drifted_features')}")
    worst = sorted(report.get("features", []), key=lambda f: -f["psi"])[:5]
    print(json.dumps(worst, indent=2))


if __name__ == "__main__":
    main()
