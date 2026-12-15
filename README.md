# Model Serving System

A trained model is useless until it answers requests **quickly** and **reliably**.
This project serves a scikit-learn model over HTTP and walks through the full
production cycle:

```
basic endpoint -> containerize -> load test -> find bottleneck
      -> optimize (micro-batching, ONNX, quantization) -> monitor (Prometheus, drift)
      -> scale (load balancer, autoscaling, canary / shadow releases)
```

| Feature | Where |
|---|---|
| Load model **once** at startup, warm it up | `app/service.py`, `app/main.py` (lifespan) |
| Input validation (types, NaN/inf, feature count) | `app/schemas.py`, `app/service.py` |
| Dynamic micro-batching | `app/batching.py` |
| Swappable backends: sklearn / ONNX / int8 ONNX | `app/predictors.py`, `scripts/` |
| Prometheus metrics | `app/metrics.py`, `GET /metrics` |
| Drift monitoring (PSI + KS) | `app/drift.py`, `GET /drift` |
| Shadow deployment | `app/shadow.py` |
| Load testing | `loadtests/locustfile.py` |
| Containers, load balancer, canary, autoscaling | `Dockerfile`, `docker-compose.yml`, `deploy/` |

**Read [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md)** for the complete explanation
(why, how, every module, every import) and the flow chart (`docs/flowchart.mmd`).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m scripts.train_model        # -> artifacts/model.joblib, metadata.json, reference_features.npy
python -m scripts.export_onnx        # -> artifacts/model.onnx (+ parity check)
python -m pytest -q                  # 21 tests

uvicorn app.main:app --port 8000     # baseline (sklearn). Docs UI: http://localhost:8000/docs
```

Try it:

```bash
curl localhost:8000/model/info
python - <<'PY'
import json, numpy as np, urllib.request
row = np.load("artifacts/reference_features.npy")[0].tolist()
req = urllib.request.Request("http://localhost:8000/predict",
      data=json.dumps({"features": row}).encode(), headers={"content-type": "application/json"})
print(urllib.request.urlopen(req).read().decode())
PY
```

## The dev cycle in commands

```bash
python -m scripts.benchmark                       # 1. measure the raw model
MODEL_BACKEND=sklearn BATCHING_ENABLED=false uvicorn app.main:app --port 8000   # 2. baseline
make loadtest                                     # 3. Locust: find the bottleneck
MODEL_BACKEND=sklearn  uvicorn app.main:app --port 8000   # 4a. + micro-batching
MODEL_BACKEND=onnx     uvicorn app.main:app --port 8000   # 4b. + ONNX
make drift-demo                                   # 5. watch drift fire
docker compose up --build                         # 6. LB + canary + Prometheus (:8080, :9090)
```

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | `artifacts` | folder with model files |
| `MODEL_BACKEND` | `sklearn` | `sklearn`, `onnx`, `onnx_int8` |
| `BATCHING_ENABLED` | `true` | micro-batch single requests |
| `MAX_BATCH_SIZE` / `MAX_WAIT_MS` | `32` / `5` | flush when full / when oldest waited this long |
| `INFERENCE_WORKERS` | `2` | threads running the model |
| `QUEUE_MAXSIZE` | `1000` | beyond this -> HTTP 503 |
| `DRIFT_WINDOW` / `PSI_THRESHOLD` | `500` / `0.25` | rows compared / alarm level |
| `SHADOW_BACKEND` | *(off)* | e.g. `onnx`: score traffic with a candidate silently |

## Tested vs. not tested

Tested in development: all Python code (21 automated tests), training, ONNX export,
int8 quantization, Locust load tests, live drift and shadow demos.
**Not executed** (no Docker / Kubernetes / nginx available while building): the
`Dockerfile`, `docker-compose.yml`, `deploy/nginx.conf` and `deploy/k8s/*`. They are
syntax-checked, but run them yourself and expect to fix small things.
