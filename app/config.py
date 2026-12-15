"""Central configuration.

Every tunable knob of the service lives here and can be overridden with an
environment variable, so the SAME Docker image can behave differently in
different environments (stable vs. canary, batching on/off, ...) without
rebuilding it.  This follows the "12-factor app" idea: config lives in the
environment, not in code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# The model "backends" we know how to load, mapped to the file each one needs
# inside the model directory.  See app/predictors.py for what each one does.
BACKEND_FILES = {
    "sklearn": "model.joblib",
    "onnx": "model.onnx",
    "onnx_int8": "model_int8.onnx",
}


def _env_bool(name: str, default: bool) -> bool:
    """Read an environment variable as a boolean ("1", "true", "yes", "on")."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable bag of settings (frozen=True so nobody mutates it by accident)."""

    # --- model -----------------------------------------------------------
    model_dir: Path = Path("artifacts")
    backend: str = "sklearn"  # one of BACKEND_FILES
    onnx_intra_threads: int = 1  # CPU threads ONNX Runtime may use per call

    # --- micro-batching --------------------------------------------------
    batching_enabled: bool = True
    max_batch_size: int = 32  # flush the batch when this many requests wait
    max_wait_ms: float = 5.0  # ...or when the oldest request waited this long
    queue_maxsize: int = 1000  # beyond this we shed load with HTTP 503
    inference_workers: int = 2  # threads that run the model concurrently

    # --- request limits ----------------------------------------------------
    max_request_batch: int = 256  # max rows accepted by /predict/batch

    # --- drift monitoring ------------------------------------------------
    drift_enabled: bool = True
    drift_window: int = 500  # how many recent requests to compare
    drift_min_samples: int = 100  # do not judge drift on fewer rows than this
    drift_interval_s: float = 15.0  # how often the background check runs
    drift_bins: int = 10  # number of PSI buckets
    psi_threshold: float = 0.25  # PSI above this = "significant shift"

    # --- shadow deployment -----------------------------------------------
    shadow_backend: Optional[str] = None  # e.g. "onnx"; None disables shadowing
    shadow_model_dir: Optional[Path] = None  # defaults to model_dir
    shadow_max_pending: int = 50  # drop shadow work beyond this backlog

    @classmethod
    def from_env(cls) -> "Settings":
        """Build Settings by reading environment variables (with defaults)."""
        shadow_dir = os.getenv("SHADOW_MODEL_DIR")
        return cls(
            model_dir=Path(os.getenv("MODEL_DIR", "artifacts")),
            backend=os.getenv("MODEL_BACKEND", "sklearn"),
            onnx_intra_threads=int(os.getenv("ONNX_INTRA_THREADS", "1")),
            batching_enabled=_env_bool("BATCHING_ENABLED", True),
            max_batch_size=int(os.getenv("MAX_BATCH_SIZE", "32")),
            max_wait_ms=float(os.getenv("MAX_WAIT_MS", "5")),
            queue_maxsize=int(os.getenv("QUEUE_MAXSIZE", "1000")),
            inference_workers=int(os.getenv("INFERENCE_WORKERS", "2")),
            max_request_batch=int(os.getenv("MAX_REQUEST_BATCH", "256")),
            drift_enabled=_env_bool("DRIFT_ENABLED", True),
            drift_window=int(os.getenv("DRIFT_WINDOW", "500")),
            drift_min_samples=int(os.getenv("DRIFT_MIN_SAMPLES", "100")),
            drift_interval_s=float(os.getenv("DRIFT_INTERVAL_S", "15")),
            drift_bins=int(os.getenv("DRIFT_BINS", "10")),
            psi_threshold=float(os.getenv("PSI_THRESHOLD", "0.25")),
            shadow_backend=os.getenv("SHADOW_BACKEND") or None,
            shadow_model_dir=Path(shadow_dir) if shadow_dir else None,
            shadow_max_pending=int(os.getenv("SHADOW_MAX_PENDING", "50")),
        )
