"""Dynamic micro-batching.

WHY: calling a model once per request wastes time on fixed overhead (Python
calls, thread hand-off, tree traversal setup, ...).  Scoring 32 rows in ONE call
is usually far cheaper than 32 separate calls.  But clients send ONE row at a
time, so the server must *collect* concurrent requests into a batch itself.

HOW (the classic recipe):
  1. Every request puts its row in an asyncio.Queue and awaits a Future.
  2. A single background "collector" task pulls the first row, then keeps
     pulling more until EITHER the batch is full (max_batch_size) OR the first
     row has waited max_wait_ms.  That bounded wait is the price of batching.
  3. The batch is stacked into one numpy matrix and handed to a worker thread.
  4. When the model returns, each row's result is written into its Future,
     waking the matching request.

"Dynamic" = under light load batches are tiny (low latency); under heavy load
requests pile up while workers are busy, so the next batch fills instantly
(high throughput).  The service adapts without any tuning at run time.
"""
from __future__ import annotations

import asyncio
import time
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Callable, Optional, Set, Tuple

import numpy as np

from app import metrics

# predict_fn: (n x d matrix) -> (labels (n,), probabilities (n x k))
PredictFn = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]
# on_batch: called after a batch succeeded (used for shadow deployment)
OnBatchFn = Callable[[np.ndarray, np.ndarray, np.ndarray], None]


class QueueFullError(RuntimeError):
    """The queue is at capacity: we shed load instead of letting latency explode."""


@dataclass
class _Pending:
    features: np.ndarray        # one row, shape (d,)
    future: asyncio.Future      # where the answer will be delivered
    enqueued_at: float          # perf_counter() timestamp, for queue-wait metric


class MicroBatcher:
    def __init__(
        self,
        predict_fn: PredictFn,
        executor: Executor,
        max_batch_size: int = 32,
        max_wait_ms: float = 5.0,
        queue_maxsize: int = 1000,
        max_concurrent_batches: int = 2,
        on_batch: Optional[OnBatchFn] = None,
    ):
        self._predict_fn = predict_fn
        self._executor = executor
        self._max_batch_size = max_batch_size
        self._max_wait_s = max_wait_ms / 1000.0
        self._queue_maxsize = queue_maxsize
        self._max_concurrent = max_concurrent_batches
        self._on_batch = on_batch

        self._queue: Optional[asyncio.Queue] = None
        self._collector: Optional[asyncio.Task] = None
        self._slots: Optional[asyncio.Semaphore] = None
        self._inflight: Set[asyncio.Task] = set()

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        """Create the queue and launch the collector (must run inside the event loop)."""
        self._queue = asyncio.Queue(maxsize=self._queue_maxsize)
        self._slots = asyncio.Semaphore(self._max_concurrent)
        self._collector = asyncio.create_task(self._collect_loop(), name="batch-collector")

    async def stop(self) -> None:
        """Stop collecting, let running batches finish, fail anything still queued."""
        if self._collector:
            self._collector.cancel()
            try:
                await self._collector
            except asyncio.CancelledError:
                pass
        if self._inflight:
            await asyncio.gather(*self._inflight, return_exceptions=True)
        while self._queue is not None and not self._queue.empty():
            pending = self._queue.get_nowait()
            if not pending.future.done():
                pending.future.set_exception(RuntimeError("service shutting down"))

    @property
    def queue_size(self) -> int:
        return self._queue.qsize() if self._queue is not None else 0

    # ------------------------------------------------------------------ public API
    async def submit(self, features: np.ndarray) -> Tuple[int, np.ndarray]:
        """Queue one row and wait for its (label, probability_row)."""
        if self._queue is None:
            raise RuntimeError("MicroBatcher.start() was not called")
        future = asyncio.get_running_loop().create_future()
        try:
            self._queue.put_nowait(_Pending(features, future, time.perf_counter()))
        except asyncio.QueueFull:
            raise QueueFullError("batch queue is full") from None
        return await future

    # ------------------------------------------------------------------ internals
    async def _collect_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            first = await self._queue.get()           # sleep until at least one request exists
            batch = [first]
            deadline = loop.time() + self._max_wait_s  # the oldest request's patience budget

            while len(batch) < self._max_batch_size:
                try:                                    # grab anything already waiting (free)
                    batch.append(self._queue.get_nowait())
                    continue
                except asyncio.QueueEmpty:
                    pass
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:                                    # otherwise wait, but only until the deadline
                    batch.append(await asyncio.wait_for(self._queue.get(), timeout=remaining))
                except asyncio.TimeoutError:
                    break

            # Backpressure: if every worker is busy, wait here.  Meanwhile new
            # requests accumulate in the queue, so the NEXT batch will be bigger.
            await self._slots.acquire()
            task = asyncio.create_task(self._run_batch(batch))
            self._inflight.add(task)
            task.add_done_callback(self._batch_finished)

    def _batch_finished(self, task: asyncio.Task) -> None:
        self._inflight.discard(task)
        self._slots.release()

    async def _run_batch(self, batch: list) -> None:
        # Skip rows whose client already gave up (timeout / disconnect).
        batch = [p for p in batch if not p.future.done()]
        if not batch:
            return

        started = time.perf_counter()
        for p in batch:
            metrics.QUEUE_WAIT.observe(started - p.enqueued_at)
        metrics.BATCH_SIZE.observe(len(batch))

        X = np.stack([p.features for p in batch])  # (n, d): the whole point of batching
        try:
            labels, proba = await asyncio.get_running_loop().run_in_executor(
                self._executor, self._predict_fn, X
            )
        except Exception as exc:  # one bad batch must not kill the collector
            for p in batch:
                if not p.future.done():
                    p.future.set_exception(exc)
            return

        for i, p in enumerate(batch):
            if not p.future.done():
                p.future.set_result((int(labels[i]), proba[i]))

        if self._on_batch is not None:
            try:
                self._on_batch(X, labels, proba)  # must be fast & non-blocking
            except Exception:
                pass  # shadow problems must never affect real traffic
