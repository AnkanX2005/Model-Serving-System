"""Prometheus metrics.

Prometheus works by *scraping*: every few seconds it calls GET /metrics on our
service and stores the numbers.  We only have to declare the metrics here and
update them from the code.  Three kinds are used:

* Counter   - only goes up (requests served, errors).  Use rate() to get "per second".
* Gauge     - goes up and down (requests in flight, queue depth, drift score).
* Histogram - counts observations into buckets so Prometheus can compute
              percentiles like p95 latency with histogram_quantile().

All metrics are created once, at import time, in the default registry.
"""
from prometheus_client import Counter, Gauge, Histogram

# Latency buckets in seconds: 1 ms ... 5 s.  Chosen so p50/p95/p99 of a fast
# model service land in the middle of the range instead of in the last bucket.
LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)

# --------------------------------------------------------------------------
# HTTP layer (filled by the middleware in main.py)
# --------------------------------------------------------------------------
REQUEST_COUNT = Counter(
    "http_requests_total", "HTTP requests handled.", ["method", "path", "status"]
)
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "End-to-end HTTP latency as seen by the server.",
    ["method", "path"],
    buckets=LATENCY_BUCKETS,
)
IN_PROGRESS = Gauge("http_requests_in_progress", "Requests currently being processed.")
REJECTED = Counter(
    "requests_rejected_total", "Requests refused before inference.", ["reason"]
)

# --------------------------------------------------------------------------
# Model layer (filled by app/service.py and app/batching.py)
# --------------------------------------------------------------------------
MODEL_INFO = Gauge(
    "model_info", "Always 1; the labels say which model is loaded.",
    ["version", "backend", "model_type"],
)
PREDICTIONS = Counter(
    "model_predictions_total", "Predictions produced, by predicted class.",
    ["model_version", "label"],
)
INFERENCE_LATENCY = Histogram(
    "model_inference_duration_seconds",
    "Time spent inside the model's predict call (one call may cover a whole batch).",
    ["backend"],
    buckets=LATENCY_BUCKETS,
)
BATCH_SIZE = Histogram(
    "batch_size", "Rows per model call produced by the micro-batcher.",
    buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256),
)
QUEUE_WAIT = Histogram(
    "batch_queue_wait_seconds",
    "How long a request waited in the micro-batch queue before inference started.",
    buckets=LATENCY_BUCKETS,
)
QUEUE_DEPTH = Gauge("batch_queue_depth", "Requests currently waiting in the batch queue.")

# --------------------------------------------------------------------------
# Drift monitoring (filled by app/drift.py)
# --------------------------------------------------------------------------
DRIFT_PSI = Gauge("feature_drift_psi", "Population Stability Index per feature.", ["feature"])
DRIFT_KS_STAT = Gauge("feature_drift_ks_statistic", "KS statistic per feature.", ["feature"])
DRIFT_KS_PVALUE = Gauge("feature_drift_ks_pvalue", "KS test p-value per feature.", ["feature"])
DRIFT_FEATURES = Gauge("drift_features_drifted", "Number of features currently flagged as drifted.")
DRIFT_SAMPLES = Gauge("drift_window_samples", "Rows in the live window used for the last check.")
DRIFT_LAST_CHECK = Gauge("drift_last_check_timestamp_seconds", "Unix time of the last drift check.")

# --------------------------------------------------------------------------
# Shadow deployment (filled by app/shadow.py)
# --------------------------------------------------------------------------
SHADOW_REQUESTS = Counter("shadow_predictions_total", "Rows scored by the shadow model.")
SHADOW_DISAGREEMENTS = Counter(
    "shadow_disagreements_total", "Rows where shadow and primary predicted different classes."
)
SHADOW_ERRORS = Counter("shadow_errors_total", "Shadow model calls that raised an exception.")
SHADOW_DROPPED = Counter("shadow_dropped_total", "Shadow jobs skipped because of backlog.")
SHADOW_LATENCY = Histogram(
    "shadow_inference_duration_seconds", "Latency of the shadow model call.",
    buckets=LATENCY_BUCKETS,
)
SHADOW_PROBA_DIFF = Histogram(
    "shadow_probability_abs_diff",
    "Max absolute probability difference between shadow and primary, per row.",
    buckets=(0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0),
)
