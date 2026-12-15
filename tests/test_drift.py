import numpy as np

from app.drift import DriftMonitor, compute_psi


def test_psi_is_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
    assert compute_psi(a, b) < 0.05


def test_psi_is_large_for_shifted_distribution():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 5000), rng.normal(2, 1, 5000)
    assert compute_psi(a, b) > 0.25


def test_constant_feature_does_not_crash():
    assert compute_psi(np.ones(100), np.ones(50)) == 0.0


def test_monitor_needs_enough_samples():
    rng = np.random.default_rng(0)
    mon = DriftMonitor(rng.normal(size=(500, 3)), ["a", "b", "c"], min_samples=50)
    mon.observe(rng.normal(size=(10, 3)))
    assert mon.evaluate()["status"] == "insufficient_data"


def test_monitor_detects_shift_and_ok_traffic():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(2000, 4))
    mon = DriftMonitor(ref, list("abcd"), window=400, min_samples=100)
    mon.observe(rng.normal(size=(400, 4)))
    assert mon.evaluate()["status"] == "ok"

    shifted = rng.normal(size=(400, 4)) + 3  # all features move by 3 std
    mon.observe(shifted)                     # window=400 -> old rows are pushed out
    report = mon.evaluate()
    assert report["status"] == "drift"
    assert set(report["drifted_features"]) == set("abcd")
