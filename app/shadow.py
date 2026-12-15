"""Shadow deployment: test a candidate model on REAL traffic without any risk.

Idea: every request is answered by the primary (production) model exactly as
before.  In the background we ALSO score the same rows with a candidate model
and only compare the two.  Users never see the candidate's answers, so even a
broken candidate cannot hurt them - but we learn, with real data, whether it
agrees with production, how fast it is, and whether it crashes.

Safety rules implemented here:
* runs on its own single-thread executor (cannot steal the primary's threads);
* if too much shadow work is pending, new jobs are DROPPED, not queued;
* every exception is swallowed and counted.
"""
from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Set

import numpy as np

from app import metrics
from app.predictors import BasePredictor


class ShadowRunner:
    def __init__(self, predictor: BasePredictor, max_pending: int = 50):
        self._predictor = predictor
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shadow")
        self._max_pending = max_pending
        self._tasks: Set[asyncio.Task] = set()

    def schedule(self, X: np.ndarray, labels: np.ndarray, proba: np.ndarray) -> None:
        """Fire-and-forget: called right after the primary answered."""
        if len(self._tasks) >= self._max_pending:
            metrics.SHADOW_DROPPED.inc()
            return
        task = asyncio.get_running_loop().create_task(self._run(X, labels, proba))
        self._tasks.add(task)  # keep a reference or the task may be garbage-collected
        task.add_done_callback(self._tasks.discard)

    async def _run(self, X: np.ndarray, labels: np.ndarray, proba: np.ndarray) -> None:
        started = time.perf_counter()
        try:
            s_labels, s_proba = await asyncio.get_running_loop().run_in_executor(
                self._executor, self._predictor.predict, X
            )
        except Exception:
            metrics.SHADOW_ERRORS.inc()
            return
        metrics.SHADOW_LATENCY.observe(time.perf_counter() - started)
        metrics.SHADOW_REQUESTS.inc(len(X))
        metrics.SHADOW_DISAGREEMENTS.inc(int((s_labels != labels).sum()))
        for diff in np.abs(s_proba - proba).max(axis=1):
            metrics.SHADOW_PROBA_DIFF.observe(float(diff))

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
