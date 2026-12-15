"""ModelService: the object that owns everything needed to answer a prediction.

main.py (the web layer) stays thin: it only translates HTTP <-> Python calls.
All real work - loading, validating, batching, predicting, drift, shadow -
happens here, which also makes it testable without starting a web server.
"""
from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np

from app import metrics
from app.batching import MicroBatcher
from app.config import Settings
from app.drift import DriftMonitor
from app.predictors import (
    BasePredictor, ModelMetadata, load_metadata, load_predictor, load_reference,
)
from app.shadow import ShadowRunner


class InvalidInputError(ValueError):
    """The request is well-formed JSON but does not fit the model (wrong length...)."""


class ModelService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.ready = False
        self.metadata: Optional[ModelMetadata] = None
        self.predictor: Optional[BasePredictor] = None
        self.drift: Optional[DriftMonitor] = None
        self.shadow: Optional[ShadowRunner] = None
        self.batcher: Optional[MicroBatcher] = None
        self._executor: Optional[ThreadPoolExecutor] = None
        self._drift_task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------------ startup / shutdown
    async def startup(self) -> None:
        """Load the model ONCE, warm it up, start background workers."""
        s = self.settings
        self.metadata = load_metadata(s.model_dir)
        reference = load_reference(s.model_dir)
        self.predictor = load_predictor(s.backend, s.model_dir, s.onnx_intra_threads)
        self._executor = ThreadPoolExecutor(max_workers=s.inference_workers, thread_name_prefix="infer")

        # Warm-up: the first call to a model is slow (lazy allocations, caches).
        # Do it now so the first REAL user does not pay for it.
        warm = np.atleast_2d(reference[0])
        for _ in range(3):
            self.predictor.predict(warm)

        if s.shadow_backend:
            shadow_predictor = load_predictor(
                s.shadow_backend, s.shadow_model_dir or s.model_dir, s.onnx_intra_threads
            )
            self.shadow = ShadowRunner(shadow_predictor, s.shadow_max_pending)

        if s.drift_enabled:
            self.drift = DriftMonitor(
                reference, self.metadata.feature_names, window=s.drift_window,
                min_samples=s.drift_min_samples, bins=s.drift_bins,
                psi_threshold=s.psi_threshold,
            )
            self._drift_task = asyncio.create_task(self._drift_loop(), name="drift-loop")

        if s.batching_enabled:
            self.batcher = MicroBatcher(
                predict_fn=self._predict_sync,
                executor=self._executor,
                max_batch_size=s.max_batch_size,
                max_wait_ms=s.max_wait_ms,
                queue_maxsize=s.queue_maxsize,
                max_concurrent_batches=s.inference_workers,
                on_batch=self.shadow.schedule if self.shadow else None,
            )
            await self.batcher.start()
            metrics.QUEUE_DEPTH.set_function(lambda: self.batcher.queue_size)

        metrics.MODEL_INFO.labels(
            version=self.metadata.version, backend=self.predictor.backend,
            model_type=self.metadata.model_type,
        ).set(1)
        self.ready = True  # /health/ready flips to 200 only now

    async def shutdown(self) -> None:
        self.ready = False
        if self._drift_task:
            self._drift_task.cancel()
        if self.batcher:
            await self.batcher.stop()
        if self.shadow:
            self.shadow.close()
        if self._executor:
            self._executor.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ validation
    def to_matrix(self, rows: List[List[float]]) -> np.ndarray:
        """Convert validated JSON lists into a (n_rows, n_features) float matrix."""
        n = self.metadata.n_features
        for i, row in enumerate(rows):
            if len(row) != n:
                raise InvalidInputError(
                    f"row {i} has {len(row)} features but the model expects {n}"
                )
        return np.asarray(rows, dtype=np.float64)

    # ------------------------------------------------------------------ prediction
    def _predict_sync(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The one place the model is actually called (runs in a worker thread)."""
        started = time.perf_counter()
        labels, proba = self.predictor.predict(X)
        metrics.INFERENCE_LATENCY.labels(backend=self.predictor.backend).observe(
            time.perf_counter() - started
        )
        return labels, proba

    async def predict_one(self, features: List[float]) -> Dict:
        X = self.to_matrix([features])
        if self.drift:
            self.drift.observe(X)
        if self.batcher:                                   # path A: join a micro-batch
            label, proba_row = await self.batcher.submit(X[0])
        else:                                              # path B: score immediately
            labels, proba = await asyncio.get_running_loop().run_in_executor(
                self._executor, self._predict_sync, X
            )
            label, proba_row = int(labels[0]), proba[0]
            if self.shadow:
                self.shadow.schedule(X, labels, proba)
        return self._format(label, proba_row)

    async def predict_batch(self, instances: List[List[float]]) -> List[Dict]:
        X = self.to_matrix(instances)
        if self.drift:
            self.drift.observe(X)
        labels, proba = await asyncio.get_running_loop().run_in_executor(
            self._executor, self._predict_sync, X
        )
        if self.shadow:
            self.shadow.schedule(X, labels, proba)
        return [self._format(int(l), p) for l, p in zip(labels, proba)]

    def _format(self, label: int, proba_row: np.ndarray) -> Dict:
        names = self.metadata.class_names
        metrics.PREDICTIONS.labels(model_version=self.metadata.version, label=names[label]).inc()
        return {
            "label": label,
            "label_name": names[label],
            "probability": round(float(proba_row[label]), 6),
            "probabilities": {n: round(float(p), 6) for n, p in zip(names, proba_row)},
        }

    # ------------------------------------------------------------------ drift
    async def drift_report(self, refresh: bool = False) -> Dict:
        if self.drift is None:
            return {"status": "disabled"}
        if refresh:
            report = await asyncio.get_running_loop().run_in_executor(None, self.drift.evaluate)
            return report
        return self.drift.latest

    async def _drift_loop(self) -> None:
        """Re-check drift every few seconds, off the request path."""
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(self.settings.drift_interval_s)
            try:
                await loop.run_in_executor(None, self.drift.evaluate)
            except Exception:
                pass  # monitoring must never crash serving
