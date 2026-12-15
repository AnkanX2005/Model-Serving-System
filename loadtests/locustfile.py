"""Locust load test.

Locust simulates many users hitting the API at once and reports requests/second
and latency percentiles.  Each simulated user repeatedly:
  * sends ONE row to /predict  (weight 10, the realistic common case)
  * sends 16 rows to /predict/batch (weight 1)

Run headless (no browser):
    locust -f loadtests/locustfile.py --headless -u 50 -r 10 -t 30s \
           --host http://localhost:8000 --csv results/run
Run with the web UI:       locust -f loadtests/locustfile.py --host http://localhost:8000
Simulate drifted traffic:  DRIFT_SHIFT=3 locust ...   (shifts 10 features by 3 std)
"""
import os
import random
from pathlib import Path

import numpy as np
from locust import HttpUser, between, task

ARTIFACTS = Path(os.getenv("MODEL_DIR", "artifacts"))
REFERENCE = np.load(ARTIFACTS / "reference_features.npy")   # realistic rows to send
DRIFT_SHIFT = float(os.getenv("DRIFT_SHIFT", "0"))          # in standard deviations
_SHIFT = np.zeros(REFERENCE.shape[1])
_SHIFT[:10] = DRIFT_SHIFT * REFERENCE.std(axis=0)[:10]


def random_row() -> list:
    return (REFERENCE[random.randrange(len(REFERENCE))] + _SHIFT).tolist()


class PredictionUser(HttpUser):
    wait_time = between(0.0, 0.01)  # almost no think-time -> stress test

    @task(10)
    def predict_single(self):
        with self.client.post("/predict", json={"features": random_row()},
                              name="/predict", catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"status {resp.status_code}")
            elif "probability" not in resp.json():
                resp.failure("response has no 'probability'")

    @task(1)
    def predict_batch(self):
        rows = [random_row() for _ in range(16)]
        self.client.post("/predict/batch", json={"instances": rows}, name="/predict/batch")
