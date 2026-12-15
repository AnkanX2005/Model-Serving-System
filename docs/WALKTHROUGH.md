# Model Serving System: the complete walkthrough

*Goal of this document: after reading it, a complete beginner should be able to answer
any question about this project: why each piece exists, how it works, what every
import and library does.*

**Contents**
1. [Why this project exists](#1-why-this-project-exists)
2. [The big picture](#2-the-big-picture)
3. [Flow chart](#3-flow-chart)
4. [Folder structure](#4-folder-structure)
5. [Vocabulary you need first](#5-vocabulary-you-need-first)
6. [Libraries: what, how, and what they depend on](#6-libraries)
7. [Follow ONE request through the system](#7-follow-one-request)
8. [Module-by-module explanation](#8-module-by-module)
9. [The development cycle with real measurements](#9-the-development-cycle)
10. [Scaling and safe releases](#10-scaling-and-safe-releases)
11. [Honest limitations](#11-honest-limitations)
12. [Questions a novice (or interviewer) might ask](#12-questions-and-answers)
13. [Your turn: exercises](#13-your-turn)

---

## 1. Why this project exists

Training a model is only half the job. A model in a notebook helps nobody. A
**model serving system** is the program that sits between the world (apps, websites,
other services) and the model and answers *"what does the model say about this input?"*
thousands of times a day. It must be:

* **Fast**: users notice 500 ms; a fraud check in a payment flow may get 50 ms.
* **Reliable**: it must reject garbage input politely, never crash, and say clearly
  when it is overloaded instead of silently becoming slow.
* **Observable**: if it gets slow or the data changes, you must find out from
  dashboards and alerts, not from angry users.
* **Updatable**: you must be able to ship a new model without risking everyone.

Each part of this repo answers one of those four needs:

| Need | Solution in this repo |
|---|---|
| Fast | load model once, warm-up, micro-batching, ONNX, int8 quantization |
| Reliable | Pydantic validation, explicit error codes (422/413/503), health endpoints, bounded queue |
| Observable | Prometheus metrics, drift detection (PSI/KS), alert rules |
| Updatable | shadow deployment, canary routing, readiness probes |

**The model used.** To keep the focus on serving, the model is deliberately simple:
scikit-learn's bundled *breast cancer* dataset (30 numeric measurements per
sample -> "malignant" or "benign"). It is a teaching example, not medical software.
Everything about the serving system works the same for any model that maps a
matrix of numbers to probabilities.

## 2. The big picture

There are three phases in the life of the system:

1. **Offline (build time)**: `scripts/` trains a model and saves *artifacts*
   (files): the model, facts about it (`metadata.json`), and a copy of the
   training inputs (`reference_features.npy`) that later serves as the "what normal
   looks like" baseline for drift detection. A script then converts the model to
   ONNX (a faster format) and optionally shrinks it (int8 quantization).
2. **Startup (once per server process)**: the app reads the artifacts, loads the model
   **once** into memory, runs a few warm-up predictions, starts the background helpers
   (batcher, drift monitor, shadow runner) and only then reports "ready".
3. **Serving (every request)**: validate -> (optionally) wait briefly to join a batch ->
   predict -> reply. Every step updates Prometheus metrics. In the background, drift is
   re-checked every few seconds and a candidate model may silently score the same traffic.

**Why "load once"?** Loading a model reads a file, builds Python objects and allocates
memory (hundreds of milliseconds to minutes for big models). Doing that per request would
make every answer absurdly slow. Instead the model lives in memory for the server's whole life.

## 3. Flow chart

The same diagram is in `docs/flowchart.mmd` (Mermaid; GitHub renders it automatically).

```mermaid
flowchart TD
    subgraph OFFLINE["OFFLINE: build time (scripts/)"]
        T1[train_model.py<br/>train sklearn model] --> A1[(model.joblib)]
        T1 --> A2[(metadata.json)]
        T1 --> A3[(reference_features.npy)]
        A1 --> E1[export_onnx.py<br/>convert + parity check] --> A4[(model.onnx)]
        A4 --> Q1[quantize_onnx.py<br/>optional int8] --> A5[(model_int8.onnx)]
    end

    subgraph STARTUP["STARTUP: once per container (lifespan)"]
        S1[Settings.from_env] --> S2[load metadata + reference]
        S2 --> S3[load predictor ONCE<br/>sklearn / onnx / onnx_int8]
        S3 --> S4[warm-up predictions]
        S4 --> S5[start DriftMonitor, ShadowRunner, MicroBatcher]
        S5 --> S6{{ready = True}}
    end
    A1 & A2 & A3 & A4 & A5 -.-> S2

    subgraph REQUEST["PER REQUEST: POST /predict"]
        C[Client / Locust] --> LB[nginx load balancer<br/>stable x2 + canary]
        LB --> MW[middleware: start timer, in-flight +1]
        MW --> V1{Pydantic valid?<br/>finite floats, no extra keys}
        V1 -- no --> R422[HTTP 422]
        V1 -- yes --> V2{feature count = n_features?}
        V2 -- no --> R422
        V2 -- yes --> D1[DriftMonitor.observe<br/>append row to window]
        D1 --> Q{batching on?}
        Q -- yes --> QU[asyncio.Queue]
        QU -- full --> R503[HTTP 503 + Retry-After]
        QU --> COL[collector: wait until batch full<br/>OR max_wait_ms]
        COL --> BATCH[np.stack rows into one matrix]
        Q -- no --> DIRECT[single-row matrix]
        BATCH --> POOL[worker thread pool]
        DIRECT --> POOL
        POOL --> PRED[predictor.predict<br/>labels + probabilities]
        PRED --> SPLIT[split results, resolve each Future]
        PRED -.copy of batch.-> SH[ShadowRunner<br/>candidate model, compare only]
        SPLIT --> FMT[format JSON + model_version + latency_ms]
        FMT --> MW2[middleware: record count + latency histogram]
        MW2 --> RESP[HTTP 200]
    end
    S6 --> C

    subgraph MONITOR["MONITORING (background)"]
        DL[drift loop every N s] --> EV[PSI + KS per feature<br/>live window vs reference]
        EV --> G[Prometheus gauges]
        MET[GET /metrics] --> PROM[(Prometheus)]
        G --> MET
        SH --> MET
        MW2 --> MET
        PROM --> AL[alerts: p95, errors, drift, shadow]
    end
    D1 -.window.-> EV
```

## 4. Folder structure

```
model-serving-system/
├── app/                      <- the running service (what ships in the container)
│   ├── config.py             settings from environment variables
│   ├── schemas.py            request/response shapes (Pydantic)
│   ├── predictors.py         load model files, run predictions (sklearn / ONNX)
│   ├── batching.py           MicroBatcher: group concurrent requests
│   ├── drift.py              PSI + KS drift detection
│   ├── shadow.py             silent candidate-model comparison
│   ├── metrics.py            Prometheus metric definitions
│   ├── service.py            ModelService: ties everything together
│   └── main.py               FastAPI app: URLs, middleware, error mapping
├── scripts/                  <- run by a human, offline
│   ├── train_model.py        train + write artifacts
│   ├── export_onnx.py        sklearn -> ONNX (+ parity check)
│   ├── quantize_onnx.py      ONNX -> int8 ONNX
│   ├── benchmark.py          raw model speed per backend / batch size
│   └── simulate_drift.py     send shifted traffic to see drift fire
├── loadtests/locustfile.py   Locust load test
├── tests/                    21 automated tests
├── monitoring/               prometheus.yml, alerts.yml
├── deploy/                   nginx.conf (load balancer/canary), k8s/ manifests
├── artifacts/                generated model files (git-ignored)
├── Dockerfile, docker-compose.yml, Makefile
├── requirements.txt          runtime libraries
└── requirements-dev.txt      + training, testing, load-testing libraries
```

**Why split `app/` and `scripts/`?** The container needs only `app/` + the artifacts.
Training tools (skl2onnx, onnx, locust, pytest) are big and are never needed to *answer*
requests, so they stay out of the production image (that is what the two-stage Dockerfile does).

## 5. Vocabulary you need first

* **Latency**: time for ONE request to get its answer (milliseconds).
* **Throughput**: requests handled per second (RPS).
* **p50 / p95 / p99**: percentiles of latency. p95 = 95% of requests were at least this fast. We
  watch p95/p99 rather than the average because averages hide the slow minority that users feel.
* **Endpoint**: a URL the service answers (`POST /predict`).
* **Inference**: using a trained model to make a prediction (as opposed to training).
* **Feature**: one input number (e.g. "mean radius"). A *row* is all features for one sample.
* **Batch**: several rows scored in one model call. Matrix shape = (rows, features).
* **Micro-batching**: the *server* collects single-row requests that arrive within a few
  milliseconds into one batch.
* **ONNX**: *Open Neural Network Exchange*, a portable model file format; **ONNX Runtime** is a fast
  C++ engine that runs it.
* **Quantization**: storing weights as 8-bit integers instead of 32-bit floats: smaller and
  sometimes faster, tiny accuracy cost. Works for matrix-multiplication models (neural nets), **not** for trees.
* **Prometheus**: a monitoring system that *scrapes* (periodically downloads) `/metrics` and stores time series.
* **Counter / Gauge / Histogram**: Prometheus metric kinds: only-up number / up-and-down number / bucketed distribution (to compute percentiles).
* **Input (data) drift**: live inputs start to differ from training inputs.
* **PSI**: Population Stability Index, a number measuring how much a distribution moved. **KS test**: statistical test of "are these two samples from the same distribution?".
* **Event loop / async**: Python's way to juggle thousands of waiting requests on one thread: `await` means "pause me, run someone else, wake me when my result is ready".
* **Future**: a placeholder for a result that does not exist yet. A request creates one, awaits it, and the batcher fills it in later.
* **Thread pool**: a few worker threads that run blocking work (the model call) so the event loop stays responsive.
* **Backpressure / load shedding**: when overloaded, refuse new work quickly (HTTP 503) instead of letting every request become slow.
* **Liveness vs readiness**: liveness = "process is alive" (restart if not); readiness = "model loaded, send me traffic".
* **Load balancer**: distributes requests across several copies (replicas) of the service.
* **Canary release**: send a small share of real traffic (e.g. 10%) to the new version first. **Shadow deployment**: new version sees copies of real traffic but its answers are discarded.
* **Horizontal scaling**: more copies of the service. **Vertical scaling**: a bigger machine.

## 6. Libraries

### Third-party libraries (installed with pip)

| Library | What it is | How we use it | Notable dependencies (installed automatically) |
|---|---|---|---|
| **fastapi** | Web framework for building HTTP APIs with Python type hints | Defines URLs, validates input, builds `/docs` automatically, runs startup/shutdown hooks (`lifespan`), middleware, exception handlers | **starlette** (the web toolkit it is built on), **pydantic** (validation) |
| **pydantic** (v2) | Data validation using type annotations | `schemas.py`: turns JSON into typed objects or a 422 error | `pydantic-core` (Rust engine) |
| **uvicorn[standard]** | ASGI server: the program that listens on a port and feeds requests to FastAPI | `uvicorn app.main:app`. The `[standard]` extra adds `uvloop` (faster event loop) and `httptools` (faster HTTP parsing) | `h11`, `click`, optional `uvloop`, `httptools` |
| **numpy** | Fast arrays/matrices in C | Every model input/output is a numpy array; batching = `np.stack` | none (pure compiled core) |
| **scipy** | Scientific algorithms | Only `scipy.stats.ks_2samp` (KS test) in `drift.py` | numpy |
| **scikit-learn** | Classic ML: models, metrics, datasets | Training (`RandomForestClassifier`, `MLPClassifier`, `StandardScaler`, `Pipeline`, metrics, `train_test_split`, `load_breast_cancer`) and the `sklearn` serving backend | numpy, scipy, joblib, threadpoolctl |
| **joblib** | Efficient save/load of Python objects with big arrays | `joblib.dump` / `joblib.load` for `model.joblib` | none |
| **onnxruntime** | Engine that executes ONNX models | `OnnxPredictor`: creates an `InferenceSession` and calls `.run()`; also quantization tools | numpy, protobuf, flatbuffers, packaging |
| **prometheus-client** | Official Prometheus library for Python | Declares Counters/Gauges/Histograms, renders them as text for `/metrics` | none |
| **skl2onnx** *(dev)* | Converts scikit-learn models to ONNX | `export_onnx.py` | onnx, scikit-learn, onnxconverter-common |
| **onnx** *(dev)* | Reads/writes ONNX files | `quantize_onnx.py` inspects which operators the graph contains | numpy, protobuf |
| **locust** *(dev)* | Load-testing tool where users are Python classes | `loadtests/locustfile.py` | gevent, flask, requests, and others |
| **pytest** *(dev)* | Test runner | `tests/` | pluggy, iniconfig, packaging |
| **httpx** *(dev)* | HTTP client | FastAPI's `TestClient` uses it; `simulate_drift.py` uses it to send requests | httpcore, anyio, certifi, idna |

### Python standard library (nothing to install)

`asyncio` (event loop, Queue, Future, Semaphore, tasks) · `concurrent.futures` (ThreadPoolExecutor) ·
`threading` (Lock) · `collections.deque` (fixed-size window) · `dataclasses` · `pathlib` (file paths) ·
`typing` (type hints) · `abc` (abstract base classes) · `contextlib` (`asynccontextmanager`) ·
`os` (environment variables) · `time` (clocks) · `json` · `hashlib` (model fingerprint) ·
`re` (regular expressions) · `datetime` (timestamps) · `argparse` (command-line options) · `random`.

---

## 7. Follow ONE request

A client sends `POST /predict` with `{"features": [17.99, 10.38, ... 30 numbers ...]}`.
Here is every stop, with the *shape* of the data at each stop. (Batching is on, the default.)

| # | Where | What happens | Data at this point |
|---|---|---|---|
| 1 | uvicorn | Accepts the TCP connection, parses HTTP, hands it to FastAPI | raw bytes -> request |
| 2 | `main.py` middleware `observe_requests` | Starts a stopwatch, `IN_PROGRESS +1` | - |
| 3 | FastAPI + `schemas.PredictRequest` | Parses JSON, checks "features" exists, every item is a finite float, no unknown keys. Failure -> **422** | Python `list[float]`, length 30 |
| 4 | `main.get_service` (dependency) | Is the model loaded? If not -> **503 not ready** | `ModelService` object |
| 5 | `ModelService.to_matrix` | Checks length equals `n_features` (from metadata), else `InvalidInputError` -> **422** | numpy array `(1, 30)`, float64 |
| 6 | `DriftMonitor.observe` | Copies the row into a fixed-size sliding window | window of up to 500 rows |
| 7 | `MicroBatcher.submit` | Puts the row `(30,)` plus a new **Future** into the queue. Queue full -> **503 + Retry-After** | `_Pending(features, future, enqueued_at)` |
| 8 | `MicroBatcher._collect_loop` | Collects this and other rows until 32 rows OR 5 ms since the first | list of `_Pending` |
| 9 | `MicroBatcher._run_batch` | Drops cancelled rows, records queue-wait and batch-size metrics, `np.stack` -> one matrix, runs the model **in a worker thread** | matrix `(n, 30)` |
| 10 | `ModelService._predict_sync` -> `predictor.predict` | The model runs. sklearn: `predict_proba`. ONNX: cast to float32, `session.run`. Then `argmax` | labels `(n,)`, probabilities `(n, 2)` |
| 11 | `_run_batch` (continued) | Row *i* of the result goes into the *i*-th Future, which wakes the matching request. Then the batch is also handed to the shadow runner (if configured) | `(int label, probability_row)` per request |
| 12 | `ModelService._format` | Adds class names, rounds, increments the `model_predictions_total` counter | dict |
| 13 | `main.predict` | Adds `model_version` and `latency_ms`; FastAPI checks it against `PredictResponse` and serialises JSON | JSON |
| 14 | middleware `finally:` block | Records count + latency, `IN_PROGRESS -1`. The `/predict` **route template** is the label (never the raw URL) to keep metric cardinality bounded | metrics updated |

Things that happen **outside** the request path: the drift loop (every 15 s), Prometheus scraping
`/metrics` (every 5 s), and the shadow model scoring a copy of the batch.

---

## 8. Module-by-module

### 8.1 `app/config.py`: settings

**Why it exists.** A service has many knobs (batch size, backend, thresholds). Hard-coding them
means rebuilding the image to change one. Reading them from environment variables means the *same image*
can be the stable release (`MODEL_BACKEND=sklearn`) and the canary (`MODEL_BACKEND=onnx`).

| Import | Why |
|---|---|
| `from __future__ import annotations` | Lets type hints like `Optional[Path]` be written lazily; avoids evaluation-order problems |
| `os` | `os.getenv("NAME", default)` reads environment variables |
| `dataclasses.dataclass` | Generates `__init__`/`__repr__` for a class that only holds data. `frozen=True` makes it read-only |
| `pathlib.Path` | Object-oriented, cross-platform file paths (`Path("a") / "b.txt"`) |
| `typing.Optional` | Marks "this value may be `None`" |

* `BACKEND_FILES`: dictionary mapping a backend name to the file it needs. Single source of truth used by the
  loader and the benchmark script.
* `_env_bool(name, default)`: environment variables are always strings; this turns `"true"/"1"/"yes"/"on"` into `True`.
* `Settings`: one attribute per knob, with defaults. Frozen so no code can change settings mid-flight.
* `Settings.from_env()`: reads each variable, converts to the right type (`int(...)`, `float(...)`), builds the object.
  Tests skip it and build `Settings(...)` directly, which is why settings are a plain dataclass.

### 8.2 `app/schemas.py`: the API contract

**Why it exists.** Never trust input. Pydantic checks it before any of our code runs, and FastAPI uses
the same classes to generate the interactive docs at `/docs`.

| Import | Why |
|---|---|
| `typing.Annotated, Dict, List` | `Annotated[float, Field(...)]` attaches extra rules to a type |
| `pydantic.BaseModel` | Base class: subclasses become validated data objects |
| `pydantic.ConfigDict` | Class-level options (`extra="forbid"` = reject unknown JSON keys) |
| `pydantic.Field` | Per-field rules: `min_length`, `allow_inf_nan`, descriptions |

* `FiniteFloat`: a float that refuses NaN and infinity (they silently corrupt many models).
* `PredictRequest`: `features: List[FiniteFloat]`, at least one item.
* `BatchPredictRequest`: `instances: List[List[FiniteFloat]]`.
* `Prediction`: `label`, `label_name`, `probability` (of the predicted class), `probabilities` (all classes).
* `PredictResponse(Prediction)`: the same plus `model_version` and `latency_ms`. **Why include the version?** When
  you debug a bad prediction or compare stable vs canary, you must know which model answered.
* `BatchPredictResponse`, `ModelInfo`: shapes of the other responses.
* *Not* validated here: the exact number of features (30). That depends on the loaded model, not on code, so `ModelService.to_matrix` checks it.

### 8.3 `app/metrics.py`: Prometheus metric definitions

**Why it exists.** "If you can't measure it, you can't fix it". Defining every metric in one file
makes the dashboard vocabulary easy to find.

Import: `prometheus_client.Counter, Gauge, Histogram`, the three metric types.

| Metric | Type | Meaning | Why we need it |
|---|---|---|---|
| `http_requests_total{method,path,status}` | Counter | requests served | traffic and error rate: `rate()` gives per-second |
| `http_request_duration_seconds` | Histogram | end-to-end latency | p50/p95/p99 via `histogram_quantile` |
| `http_requests_in_progress` | Gauge | currently running | saturation signal |
| `requests_rejected_total{reason}` | Counter | invalid_input / overloaded / batch_too_large | tells you *why* requests fail |
| `model_info{version,backend,model_type}` | Gauge (=1) | which model runs | dashboards can group by version; canary vs stable |
| `model_predictions_total{model_version,label}` | Counter | predictions by class | sudden change in class mix = another drift signal |
| `model_inference_duration_seconds{backend}` | Histogram | time inside `predict` | separates *model* time from *HTTP + queue* time (key for finding bottlenecks) |
| `batch_size` | Histogram | rows per model call | is batching actually working? |
| `batch_queue_wait_seconds` | Histogram | time spent waiting to join a batch | the latency cost of batching |
| `batch_queue_depth` | Gauge | requests waiting | a growing queue = overloaded |
| `feature_drift_psi / _ks_statistic / _ks_pvalue{feature}` | Gauge | drift scores | alerting on drift |
| `drift_features_drifted`, `drift_window_samples`, `drift_last_check_timestamp_seconds` | Gauge | summary | "is the monitor alive?" |
| `shadow_*` | Counter / Histogram | shadow model health & agreement | decide whether a candidate is safe |

`LATENCY_BUCKETS` (1 ms ... 5 s) are the histogram's bucket boundaries. Percentiles are *estimated* from
bucket counts, so buckets should surround the latencies you care about.

### 8.4 `app/predictors.py`: loading and running models

**Why it exists.** It isolates every model-technology detail. The rest of the service only calls
`predictor.predict(X)`. Switching sklearn -> ONNX is a config change, not a code change (the *Strategy pattern*).

| Import | Why |
|---|---|
| `json` | Read `metadata.json` |
| `abc.ABC, abstractmethod` | Define an interface that subclasses *must* implement |
| `dataclass` | `ModelMetadata` is a plain record |
| `Path` | file paths |
| `typing Dict, List, Tuple` | type hints |
| `joblib` | load the sklearn model file |
| `numpy` | arrays |
| `app.config.BACKEND_FILES` | backend name -> filename |
| `onnxruntime` (imported **inside** `OnnxPredictor.__init__`) | lazy import so a sklearn-only setup works even if ONNX Runtime is missing |

* `ModelLoadError`: raised at startup with an *actionable* message ("Train a model first: python -m scripts.train_model"). Failing at startup beats failing on the first user request.
* `ModelMetadata` + `load_metadata`: reads version, feature names, class names, metrics. Used for validation (feature count) and for human-readable output.
* `load_reference`: loads `reference_features.npy`, the training inputs, for drift baselines.
* `BasePredictor`: abstract; `predict_proba(X)` must be implemented; `predict(X)` is shared: `argmax(axis=1)` picks the most likely column. Because our labels are 0..k-1 in column order, the column index *is* the label.
* `SklearnPredictor`: `joblib.load` once in `__init__`; `predict_proba` calls the model, converts to float64.
* `OnnxPredictor`: builds an `InferenceSession` with options: `intra_op_num_threads` (threads inside a single call; 1 keeps behaviour predictable when many replicas share a machine), `CPUExecutionProvider`. Remembers the input name; checks the model has a `probabilities` output; `predict_proba` casts input to float32 (what the exported model expects) and requests the `probabilities` output. `ort.InferenceSession.run` is thread-safe, which is why many worker threads can share one session.
* `load_predictor(backend, model_dir, threads)`: *factory*: validates the backend name, finds the file, builds the right class.

### 8.5 `app/batching.py`: dynamic micro-batching

**Why it exists.** Measured on this project: scikit-learn's random forest takes ~15 ms per call
whether it scores 1 row or 128 (a fixed per-call cost of walking 200 trees from Python). So 32 separate calls cost ~480 ms, one call with 32 rows costs ~16 ms. The server cannot ask clients to batch, so it batches *for* them.

| Import | Why |
|---|---|
| `asyncio` | Queue, Future, Semaphore, tasks, `wait_for`: the whole concurrency machinery |
| `time` | `perf_counter()` high-resolution timestamps |
| `concurrent.futures.Executor` | type of the thread pool we hand work to |
| `dataclass` | `_Pending` record |
| `typing Callable, Optional, Set, Tuple` | type hints for callbacks |
| `numpy` | `np.stack` |
| `app.metrics` | record batch size and queue wait |

**Classes and functions**

* `QueueFullError`: raised when the queue is at `queue_maxsize`; `main.py` turns it into HTTP 503.
* `_Pending(features, future, enqueued_at)`: one waiting request.
* `MicroBatcher.__init__`: stores config. Queue/semaphore are created later because they must be created *inside* the running event loop.
* `start()`: creates the `asyncio.Queue`, the `Semaphore` (limits concurrent batches to the number of workers), and launches `_collect_loop` as a background task.
* `stop()`: cancels the collector, waits for batches already running, fails requests still queued.
* `queue_size`: used by the `batch_queue_depth` gauge.
* `submit(features)` *(called by every request)*: creates a Future, `put_nowait` onto the queue (raising `QueueFullError` if full), then `await future`. The request sleeps (costing nothing) until its answer is delivered.
* `_collect_loop()` *(one per server)*: 1) `await queue.get()` sleeps until a request exists; 2) sets a deadline = now + `max_wait`; 3) keeps taking rows: first anything already waiting (free), then `wait_for(queue.get(), remaining)` until full or deadline; 4) **`await slots.acquire()`**: if all workers are busy, wait here. Meanwhile new requests pile up, so the next batch is bigger. This is the "dynamic" part: batch size automatically grows with load; 5) launches `_run_batch` as a task, so the loop can start collecting the next batch immediately.
* `_batch_finished` releases the semaphore slot.
* `_run_batch(batch)`: filters out futures already cancelled (client disconnected), records metrics, `np.stack`, `run_in_executor` (model runs in a worker thread so the event loop keeps accepting requests), on exception sets the exception on *every* waiting future (each caller gets the error; the collector survives), on success sets each future's result, then calls `on_batch` for the shadow model inside try/except so shadow failures can never affect real traffic.

**The trade-off.** `max_wait_ms` adds up to that many milliseconds of latency to the *first* request of a batch in exchange for throughput. Under heavy load the wait is rarely used, because batches fill instantly.

### 8.6 `app/drift.py`: input drift detection

**Why it exists.** Models fail silently when data changes. Comparing live inputs to training inputs is the cheapest early warning.

| Import | Why |
|---|---|
| `threading` | `Lock`: `observe()` (event-loop thread) and `evaluate()` (worker thread) touch the same window |
| `time` | timestamps |
| `collections.deque` | sliding window with `maxlen`: old rows drop out automatically |
| `typing Dict, List` | type hints |
| `numpy` | quantiles, searchsorted, bincount |
| `scipy.stats` | `ks_2samp` |
| `app.metrics` | publish gauges |

* `make_bin_edges(reference, bins)`: inner bucket boundaries from *quantiles* of the reference data, so each bucket holds about the same share of training rows. `np.unique` removes duplicate edges (constant / few-valued features).
* `_bucket_shares(values, edges)`: `np.searchsorted` tells each value which bucket it falls in; `np.bincount` counts them; divide by the total to get shares.
* `_psi_from_edges` / `compute_psi`: `PSI = sum((live% - ref%) * ln(live% / ref%))`. Shares are clipped at 0.0001 so `ln(0)` can't happen. 0 = identical distributions. A constant feature (no edges) returns 0.
* `psi_status(psi, threshold)`: `< 0.1` ok, `0.1 .. threshold` warning, `>= threshold (0.25)` drift.
* `DriftMonitor.__init__`: stores reference, **pre-computes the bucket edges per feature once**, creates the window and lock.
* `observe(X)`: appends rows under the lock; very cheap, called on every prediction.
* `evaluate()`: snapshot the window under the lock; if fewer than `min_samples` rows -> `insufficient_data` (judging 5 rows would only create false alarms). Otherwise, per feature: PSI, KS statistic and p-value, status. Overall = `drift` if at least 25% of features are in `drift`. Then publishes to Prometheus.
* `publish_drift_metrics(report)`: copies the report into gauges.

**PSI vs KS, simply.** PSI answers *"how big is the change?"* (and is stable regardless of sample size). KS answers *"is there any real change at all?"* (but with lots of rows it flags tiny harmless changes). We therefore **decide status with PSI and report KS alongside**.

### 8.7 `app/shadow.py`: shadow deployments

**Why it exists.** To test a new model on real traffic without any user risk.

Imports: `asyncio` (tasks), `time`, `ThreadPoolExecutor` (its *own* one-thread pool), `typing.Set`, `numpy`, `app.metrics`, `BasePredictor`.

* `ShadowRunner.schedule(X, labels, proba)`: if too many shadow jobs are pending -> drop (counter `shadow_dropped_total`); else create a task. The task set holds references because Python may garbage-collect tasks nobody references.
* `_run`: runs the candidate in its own thread, records latency, count of rows scored, how many predicted a *different class* than production, and the max probability difference per row. Any exception is only counted.
* `close()`: shuts the thread pool down.

Guard rails: separate thread, bounded backlog, swallowed exceptions. The candidate can be slow or broken without hurting production.

### 8.8 `app/service.py`: `ModelService`, the orchestrator

**Why it exists.** Keeps `main.py` thin (web only) and puts all behaviour in an object that can be tested without a web server.

Imports: `asyncio`, `time`, `ThreadPoolExecutor` (the inference worker threads), typing, `numpy`, `app.metrics`, `MicroBatcher`, `Settings`, `DriftMonitor`, `load_metadata/load_predictor/load_reference/BasePredictor/ModelMetadata`, `ShadowRunner`.

* `InvalidInputError`: valid JSON but unfit for the model; mapped to HTTP 422.
* `startup()`: load metadata -> reference -> predictor (**once**) -> create thread pool -> **warm-up** (3 predictions; the first call to any model is slow because of lazy initialisation, so we pay it before the first real user) -> optional shadow -> optional drift monitor + background loop -> optional batcher (and wire `QUEUE_DEPTH` to its size) -> set `model_info` -> `ready = True`.
* `shutdown()`: `ready=False`, cancel background work, stop batcher, close pools.
* `to_matrix(rows)`: checks every row's length against `n_features`; builds the float64 matrix.
* `_predict_sync(X)`: **the only place the model is called.** Times it and records `model_inference_duration_seconds`.
* `predict_one(features)`: validate -> drift observe -> if batching: `batcher.submit`, else run directly in the executor (and schedule shadow) -> `_format`.
* `predict_batch(instances)`: same, but the client already sent a batch, so it goes straight to the executor (no extra waiting).
* `_format(label, proba_row)`: builds the response dict and increments the predictions counter.
* `drift_report(refresh)`: returns the last report, or recomputes (in a worker thread so the event loop isn't blocked).
* `_drift_loop()`: sleeps `drift_interval_s`, evaluates, forever; exceptions swallowed since monitoring must never take down serving.

### 8.9 `app/main.py`: the web layer

| Import | Why |
|---|---|
| `time` | request stopwatch |
| `asynccontextmanager` | turns a generator into the startup/shutdown context for FastAPI's `lifespan` |
| `Optional` | type hints |
| `fastapi.Depends, FastAPI, HTTPException, Request, Response` | app object; dependency injection; raise HTTP errors; access request; build raw responses |
| `fastapi.responses.JSONResponse` | custom status codes + headers |
| `prometheus_client.CONTENT_TYPE_LATEST, generate_latest` | render all metrics as Prometheus text |
| `app.metrics`, `QueueFullError`, `Settings`, schemas, `InvalidInputError`, `ModelService` | our own modules |

* `create_app(settings)`: *application factory*: builds a configured app. Tests pass custom settings; the module-level `app = create_app()` is what `uvicorn app.main:app` uses.
* `lifespan`: code before `yield` runs once at startup (create `ModelService`, `await startup()`, store in `app.state`); after `yield`, shutdown.
* `observe_requests` (middleware): wraps every request: in-flight gauge, stopwatch, and in a `finally:` block (so errors are counted too) count + latency. Uses the matched route's template as `path` label to avoid unbounded label values.
* Exception handlers: `InvalidInputError` -> 422; `QueueFullError` -> 503 with `Retry-After: 1`.
* `get_service` (dependency): returns the ready service or raises 503. Injected into routes with `Depends`.
* `GET /health/live`: always `alive` if the process answers. `GET /health/ready`: 200 only after startup finished.
* `POST /predict`, `POST /predict/batch` (413 if more than `max_request_batch` rows; protects memory), `GET /model/info`, `GET /drift?refresh=true`, `GET /metrics`.

### 8.10 `scripts/train_model.py`

Imports: `argparse` (CLI flags), `hashlib` (SHA-256 fingerprint of the model file -> version string, so the same bytes always give the same version), `json`, `re` (clean feature names), `datetime/timezone` (UTC timestamp), `Path`, `joblib`, `numpy`, and from scikit-learn: `load_breast_cancer`, `RandomForestClassifier`, `accuracy_score`, `roc_auc_score`, `train_test_split`, `MLPClassifier`, `make_pipeline`, `StandardScaler`.

* `_snake`: `"mean radius"` -> `"mean_radius"` (clean metric labels).
* `build_model`: random forest (`n_jobs=1`, so one request does not grab every core) or an MLP wrapped in a pipeline with `StandardScaler`.
* `train`: split 75/25 stratified (keeps class proportions), fit, evaluate, save `model.joblib`, `reference_features.npy` (training inputs), `metadata.json`.
* `main`: parses arguments and calls `train`.

### 8.11 `scripts/export_onnx.py`

Imports: `argparse`, `json`, `Path`, `joblib`, `numpy`, `skl2onnx.convert_sklearn`, `skl2onnx.common.data_types.FloatTensorType` (declares the input is a float32 tensor of shape `[None, n_features]`; `None` = any batch size). Inside `export`, `onnxruntime` for the parity check.

* `final_estimator`: if the model is a Pipeline, return its last step so we can set conversion options on the classifier.
* `export`: converts with `zipmap: False` (plain probability matrix instead of a list of dicts, which is slow to build), writes `model.onnx`, then **parity check**: runs both models on 300 reference rows and aborts if probabilities differ by more than `1e-3`. A silent conversion bug is worse than no conversion.

### 8.12 `scripts/quantize_onnx.py`

Imports: `argparse`, `Path`, `numpy`, `onnx` (inspect the graph), `onnxruntime.quantization.quantize_dynamic, QuantType`.

* Looks at the operators in the graph. No `MatMul/Gemm/Conv` (as in tree models) -> prints why quantization would not help and exits. Otherwise `quantize_dynamic(..., QInt8)` and compares fp32 vs int8: file size and label agreement.

### 8.13 `scripts/benchmark.py`, `scripts/simulate_drift.py`, `loadtests/locustfile.py`

* `benchmark.py`: imports `argparse, time, Path, numpy, BACKEND_FILES, load_predictor, load_reference`. For every backend file that exists, times `predict` at batch sizes 1/8/32/128 (after 5 warm-up calls) and prints p50, p95, ms/row, rows/s. This isolates **model speed** from **web overhead**.
* `simulate_drift.py`: imports `argparse, json, Path, httpx, numpy`. Sends rows from the training data, optionally shifted by *k* standard deviations on the first N features, then calls `/drift?refresh=true`.
* `locustfile.py`: imports `os, random, Path, numpy, locust.HttpUser/between/task`. A `PredictionUser` repeatedly sends a realistic row (weight 10) or a 16-row batch (weight 1). `catch_response=True` lets the test mark a 200-status response as a failure if the body is wrong. `DRIFT_SHIFT` env var shifts the data so you can load-test *and* trigger drift.

### 8.14 Tests

`conftest.py` trains a tiny 20-tree model once per session in a temp folder (fixtures `model_dir`, `settings`, `client`, `sample_row`). `test_drift.py` (statistics behave correctly), `test_batching.py` (grouping, no starvation of a lone request, error propagation, load shedding), `test_api.py` (health, happy path, every validation failure, batch limit, metrics exposed, ONNX == sklearn, batching off, drift fires, shadow really scores traffic, clear error when the model is missing).

---

## 9. The development cycle

The rule: **never optimize before you measure.** The cycle is *basic endpoint -> containerize -> load test -> find bottleneck -> optimize -> monitor*.

All numbers below were measured while building this project on a **1-vCPU sandbox with Locust running on the same CPU**, so treat them as *relative* (which option is faster), not as absolute capacity. Your machine will differ.

**Step 1: basic endpoint.** `MODEL_BACKEND=sklearn BATCHING_ENABLED=false`. Correct, simple.

**Step 2: containerize.** `Dockerfile`: stage 1 trains and exports; stage 2 is a slim runtime with only `app/` + artifacts, runs as a non-root user, has a `HEALTHCHECK`, and starts **one** uvicorn worker per container (Prometheus counters live inside one process; we scale by adding containers). *Not executed during development, see section 11.*

**Step 3: raw model benchmark** (`python -m scripts.benchmark`, random forest, 200 trees):

| backend | batch 1 | batch 32 | batch 128 |
|---|---|---|---|
| sklearn | ~15.5 ms | ~16.5 ms | ~12.8 ms |
| ONNX | ~0.016 ms | ~0.30 ms | ~1.06 ms |

Finding #1: sklearn's cost is almost **flat in batch size** (a big fixed overhead per call), so batching is a huge win for it. Finding #2: ONNX removes most of that fixed overhead.

**Step 4: load test** (Locust, 50 users, 15 s, `/predict`):

| configuration | requests/s | p50 | p95 | p99 |
|---|---|---|---|---|
| A. sklearn, no batching | 57 | 790 ms | 1000 ms | 1075 ms |
| B. sklearn + micro-batching | 210 | 190 ms | 350 ms | 410 ms |
| C. ONNX + micro-batching | 547 | 66 ms | 120 ms | 160 ms |

The bottleneck in A was the model call, not FastAPI: each request paid ~15 ms of inference serially, so with 50 concurrent users the queue of waiting requests dominated latency. In B the average batch held ~10 rows (`batch_size_sum / batch_size_count` in `/metrics`), dividing the fixed cost across them: ~3.7x throughput. In C the model call became so cheap that the remaining time is HTTP parsing, JSON, Pydantic and Locust itself. Further gains would come from more replicas, not from a faster model.

**Step 5: quantization.** For a *neural* model (`--model-type mlp`) int8 shrank the file from 51 KB to 17 KB with 100% label agreement and max probability difference ~0.02. This network is tiny, so the speed gain was negligible. Quantization pays off for big networks. For the random forest it is not applicable (the script says so).

**Step 6: monitoring.** `/metrics` -> Prometheus -> alert rules in `monitoring/alerts.yml` (p95 latency, 5xx rate, drift, shadow disagreement, replica down). In a live demo, normal traffic gave `status=ok`; traffic shifted by +3 standard deviations on 10 features gave `status=drift` with PSI around 7-8 on those features (KS p-values ~1e-230) and `drift_features_drifted 10`.

## 10. Scaling and safe releases

* **Horizontal scaling.** Because the service is *stateless* (the model is read-only; the drift window is
  only a monitoring aid), you can run any number of identical copies. `docker-compose.yml` runs two stable replicas + one canary behind **nginx**.
  Kubernetes does the same with a `Deployment` + `Service`.
* **Readiness vs liveness probes.** A new Pod receives traffic only when `/health/ready` returns 200 (model loaded and warmed up). If `/health/live` fails, the Pod is restarted.
* **Backpressure.** Bounded queue -> HTTP 503 with `Retry-After`. nginx's `proxy_next_upstream http_503` retries on another replica. An honest "busy" is better than a 30-second answer.
* **Autoscaling.** `deploy/k8s/hpa.yaml` scales on CPU (works with plain metrics-server). `deploy/k8s/keda-latency-scaler.yaml` scales on **p95 latency** read from Prometheus (needs KEDA). Latency is closer to what users feel than CPU, but CPU-based is simpler to start with.
* **Dynamic batching** is the within-a-process half of scaling (section 8.5).
* **Canary.** A small slice of real traffic goes to the new version: nginx `weight=` in compose (~9%), replica ratio in Kubernetes (1 of 10 Pods). Because every metric is labelled with the model version (`model_info`) and each response contains `model_version`, you can compare error rate and latency between versions. Promote by scaling the canary up; **roll back** by setting weight 0 / scaling it to zero.
* **Shadow.** `SHADOW_BACKEND=onnx` makes a stable server also score every batch with a candidate and compare (disagreement rate, probability gap, latency, errors) with *zero* user-visible effect. Typical order: shadow first (no risk) -> canary (small risk) -> full rollout.

## 11. Honest limitations

* **Docker, docker-compose, nginx and Kubernetes files were not executed** while building (no such tools in the build sandbox). They are syntax-checked only. Expect to fix small things when you first run them.
* The load-test numbers come from a single shared CPU; relative ordering is meaningful, absolute values are not.
* The ONNX speed-up here is dramatic because a 200-tree forest called through scikit-learn has a high fixed overhead. Do not expect the same ratio for every model.
* Drift detection looks at **inputs only** (not labels or model accuracy) and uses a 500-row window; small windows are noisy, so the monitor refuses to judge below 100 rows.
* One uvicorn worker per container (deliberate). To use many cores on one machine, run several containers/processes.
* The canary split is per request, not sticky per user. No authentication, rate limiting or TLS (normally handled by a gateway).
* The model is a toy (breast-cancer dataset). Not for medical use.
* Shadow scoring consumes CPU on the same machine; on a very busy single core it will compete with real traffic (its backlog is bounded and it can be turned off).

## 12. Questions and answers

**Why FastAPI and not Flask?** FastAPI is async (one process can wait on thousands of requests while a model runs in a thread), validates input from type hints, and generates `/docs`. That fits micro-batching naturally.

**Why load the model at startup, not at the first request?** The first user would wait for loading; and a crash would show up in production instead of at deploy time. The readiness probe keeps traffic away until it is done.

**What is "warm-up" and why do it?** The first prediction of a model is slower (memory allocation, caches, lazy initialisation). We run 3 dummy predictions during startup so no real user pays that.

**Why not just add more uvicorn workers?** You can, but then each process has its own batcher (smaller batches), its own copy of the model in memory, and Prometheus counters would need multiprocess mode. Many small single-worker containers are simpler to scale and observe.

**Why does batching reduce latency under load if it adds a wait?** The wait is at most 5 ms. Without batching, under load, requests queue up behind each other waiting for the model, which costs far more than 5 ms.

**What happens if the model crashes during a batch?** The exception is set on every request in that batch (they get HTTP 500) and the collector keeps running; the next batch is unaffected (there is a test for this).

**What if a client disconnects while waiting?** Its Future is cancelled; `_run_batch` skips cancelled rows so no work is wasted.

**What does `run_in_executor` do?** Runs a blocking function in a worker thread and lets the event loop `await` its result, so the server stays responsive during model calls. It helps because numpy / ONNX Runtime release the GIL during heavy computation.

**Why is the Pydantic check separate from the feature-count check?** Pydantic knows the *shape of JSON*; only the loaded model knows how many features it needs.

**Why PSI *and* KS?** PSI = how large the shift is; KS = whether any difference is statistically real. KS alone over-reacts with many rows; PSI alone gives no significance.

**Why is the PSI threshold 0.25?** Industry rule of thumb: <0.1 stable, 0.1-0.25 moderate, >0.25 significant. Tune it for your data.

**Why does `metrics.py` use route templates, not raw URLs?** A label like `/users/123`, `/users/124`, ... creates unlimited time series and can crash Prometheus ("cardinality explosion").

**Why "zipmap=False" when exporting?** ONNX's default wraps each probability row in a dictionary, which is slow to build and awkward to read. A plain float matrix is faster.

**Why cast to float32 for ONNX?** The exported graph declares float32 inputs. (Float32 precision is why we compare with a tolerance, not exact equality.)

**Why does `/predict/batch` skip the micro-batcher?** It is already a batch; waiting to merge it with others would add latency for no benefit.

**What is the difference between canary and shadow?** Canary: real users get the new model's answers (small share). Shadow: nobody gets them; they are only compared.

**What would you add next?** Grafana dashboards, authentication/rate limiting at a gateway, output-drift and accuracy monitoring when ground-truth labels arrive, a model registry (MLflow) and automated promotion, GPU batching for large neural models.

## 13. Your turn

Reading is not learning. Do these in order. Hints first; peek at solutions in the code only after you tried.

1. **Run it.** Train, export, start the server, call `/predict` with the `curl`/Python snippet from the README. Open `http://localhost:8000/docs` and try it from the browser.
2. **Predict before you measure.** Before running the benchmark, write down which backend you think is fastest at batch size 1 and by how much. Then run `python -m scripts.benchmark`. Were you right?
3. **Break validation on purpose.** Send 29 features. Send the string `"abc"`. Send `"extra": 1`. Which status code does each get, and *which module* produced it? (Hint: two different layers are involved.)
4. **Change one thing yourself (required).** Pick one:
   * *Easy:* change `max_wait_ms` from 5 to 0 and from 5 to 50, rerun `make loadtest` each time; record RPS and p95. What trade-off do you see?
   * *Medium:* add a `GET /version` endpoint returning only the model version. (Hint: look at how `ready` in `main.py` reaches `service.metadata`.)
   * *Medium:* add a new Prometheus counter `requests_by_model_version_total` and increment it in `ModelService._format`. (Hint: copy the style of `PREDICTIONS` in `metrics.py`.)
   * *Harder:* make the drift status `warning` when more than 10% of features are in `warning`. (Hint: `DriftMonitor.evaluate`.) Then add a test in `tests/test_drift.py`.
5. **Test your change.** Run `python -m pytest -q`; write at least one new test for your change.
6. **Explain it out loud** (rubber-duck style): *what happens to a request that arrives while the batcher is full of in-flight batches?* If you can answer without looking, you understand section 8.5.
7. **Stretch:** run `docker compose up --build`, send load to `localhost:8080`, and watch `model_info`/`http_requests_total` in Prometheus (`localhost:9090`) to see the canary receive ~9% of traffic.
