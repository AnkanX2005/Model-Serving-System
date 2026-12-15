import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from app.batching import MicroBatcher, QueueFullError


def make_predict(calls):
    def predict(X):
        calls.append(len(X))
        labels = (X[:, 0] > 0).astype(int)
        proba = np.stack([1 - labels, labels], axis=1).astype(float)
        return labels, proba
    return predict


def run(coro):
    return asyncio.run(coro)


def test_concurrent_requests_are_grouped_and_answered_correctly():
    calls = []

    async def scenario():
        b = MicroBatcher(make_predict(calls), ThreadPoolExecutor(2), max_batch_size=8, max_wait_ms=50)
        await b.start()
        rows = [np.array([i - 10.0, 0.0]) for i in range(20)]
        results = await asyncio.gather(*(b.submit(r) for r in rows))
        await b.stop()
        return rows, results

    rows, results = run(scenario())
    assert [r[0] for r in results] == [int(row[0] > 0) for row in rows]  # each caller got ITS answer
    assert sum(calls) == 20 and max(calls) <= 8 and len(calls) < 20       # fewer model calls than requests


def test_single_request_is_not_stuck_waiting_for_a_full_batch():
    calls = []

    async def scenario():
        b = MicroBatcher(make_predict(calls), ThreadPoolExecutor(1), max_batch_size=32, max_wait_ms=10)
        await b.start()
        out = await asyncio.wait_for(b.submit(np.array([1.0, 0.0])), timeout=1.0)
        await b.stop()
        return out

    assert run(scenario())[0] == 1 and calls == [1]


def test_model_errors_reach_the_caller_and_batcher_survives():
    state = {"fail": True}

    def flaky(X):
        if state["fail"]:
            raise RuntimeError("boom")
        return make_predict([])(X)

    async def scenario():
        b = MicroBatcher(flaky, ThreadPoolExecutor(1), max_wait_ms=1)
        await b.start()
        with pytest.raises(RuntimeError):
            await b.submit(np.array([1.0, 0.0]))
        state["fail"] = False
        ok = await b.submit(np.array([1.0, 0.0]))  # still alive
        await b.stop()
        return ok

    assert run(scenario())[0] == 1


def test_full_queue_sheds_load():
    async def scenario():
        b = MicroBatcher(make_predict([]), ThreadPoolExecutor(1), queue_maxsize=1)
        b._queue = asyncio.Queue(maxsize=1)  # no collector running -> queue fills up
        b._queue.put_nowait(object())
        with pytest.raises(QueueFullError):
            await b.submit(np.array([1.0, 0.0]))

    run(scenario())
