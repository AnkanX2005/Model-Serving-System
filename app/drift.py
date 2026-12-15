"""Input drift detection (PSI + Kolmogorov-Smirnov).

WHY: a model is trained on yesterday's data.  If the data arriving today looks
different (a sensor is recalibrated, a new customer segment appears, a bug
changes a unit from cm to mm) the model silently gets worse - and you won't see
errors, because it still returns numbers.  Comparing LIVE inputs with the
TRAINING inputs is the cheapest early-warning system.

Two complementary statistics, computed for each feature separately:

* PSI (Population Stability Index): cut the reference data into buckets by
  quantiles, then measure how much the share of live rows per bucket moved.
      PSI = sum( (live% - ref%) * ln(live% / ref%) )
  Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift.
  It measures MAGNITUDE of the shift and is not affected by sample size.

* KS test (two-sample Kolmogorov-Smirnov): finds the largest gap between the
  two cumulative distributions and returns a p-value.  Small p-value = "these
  two samples very likely come from different distributions".  It measures
  STATISTICAL SIGNIFICANCE, but with large samples even tiny, harmless
  differences become "significant" - so we use PSI to decide status and report
  KS next to it.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Dict, List

import numpy as np
from scipy import stats

from app import metrics

_EPS = 1e-4  # floor for bucket shares so log(0) / division by zero cannot happen


def make_bin_edges(reference: np.ndarray, bins: int = 10) -> np.ndarray:
    """Inner bucket edges from reference quantiles (so each bucket holds ~equal share)."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1])
    return np.unique(edges)  # duplicates appear for discrete / constant features


def _bucket_shares(values: np.ndarray, inner_edges: np.ndarray) -> np.ndarray:
    # searchsorted returns, for every value, the index of the bucket it falls in
    idx = np.searchsorted(inner_edges, values, side="right")
    counts = np.bincount(idx, minlength=len(inner_edges) + 1)
    return counts / max(len(values), 1)


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two 1-D samples."""
    edges = make_bin_edges(reference, bins)
    return _psi_from_edges(reference, current, edges)


def _psi_from_edges(reference: np.ndarray, current: np.ndarray, edges: np.ndarray) -> float:
    if len(edges) == 0:  # constant feature: a single bucket, nothing can shift
        return 0.0
    ref = np.clip(_bucket_shares(reference, edges), _EPS, None)
    cur = np.clip(_bucket_shares(current, edges), _EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_status(psi: float, threshold: float) -> str:
    if psi >= threshold:
        return "drift"
    if psi >= 0.1:
        return "warning"
    return "ok"


class DriftMonitor:
    """Keeps a sliding window of recent live rows and compares it to the reference."""

    def __init__(
        self,
        reference: np.ndarray,
        feature_names: List[str],
        window: int = 500,
        min_samples: int = 100,
        bins: int = 10,
        psi_threshold: float = 0.25,
        feature_share_alarm: float = 0.25,
    ):
        self._reference = np.asarray(reference, dtype=np.float64)
        self._names = list(feature_names)
        self._min_samples = min_samples
        self._psi_threshold = psi_threshold
        self._share_alarm = feature_share_alarm
        # Pre-compute bucket edges once: the reference never changes.
        self._edges = [make_bin_edges(self._reference[:, j], bins) for j in range(len(self._names))]
        self._rows: deque = deque(maxlen=window)  # old rows fall out automatically
        self._lock = threading.Lock()              # observe() and evaluate() run on different threads
        self.latest: Dict = {"status": "insufficient_data", "n_samples": 0}

    def observe(self, X: np.ndarray) -> None:
        """Record live rows (called on every prediction; must stay very cheap)."""
        with self._lock:
            for row in np.atleast_2d(X):
                self._rows.append(np.array(row, dtype=np.float64))

    def evaluate(self) -> Dict:
        """Compute PSI and KS for every feature over the current window."""
        with self._lock:
            live = np.array(self._rows) if self._rows else np.empty((0, len(self._names)))
        n = len(live)
        if n < self._min_samples:
            report = {"status": "insufficient_data", "n_samples": n,
                      "min_samples": self._min_samples, "checked_at": time.time()}
            self.latest = report
            return report

        features = []
        for j, name in enumerate(self._names):
            ref_col, live_col = self._reference[:, j], live[:, j]
            psi = _psi_from_edges(ref_col, live_col, self._edges[j])
            ks = stats.ks_2samp(ref_col, live_col)
            features.append({
                "feature": name,
                "psi": round(psi, 5),
                "ks_statistic": round(float(ks.statistic), 5),
                "ks_pvalue": float(ks.pvalue),
                "status": psi_status(psi, self._psi_threshold),
            })

        drifted = [f["feature"] for f in features if f["status"] == "drift"]
        overall = "drift" if len(drifted) / len(features) >= self._share_alarm else (
            "warning" if drifted or any(f["status"] == "warning" for f in features) else "ok"
        )
        report = {
            "status": overall,
            "n_samples": n,
            "drifted_features": drifted,
            "features": features,
            "checked_at": time.time(),
        }
        self.latest = report
        publish_drift_metrics(report)
        return report


def publish_drift_metrics(report: Dict) -> None:
    """Copy a drift report into Prometheus gauges so it can be graphed / alerted on."""
    for f in report.get("features", []):
        metrics.DRIFT_PSI.labels(feature=f["feature"]).set(f["psi"])
        metrics.DRIFT_KS_STAT.labels(feature=f["feature"]).set(f["ks_statistic"])
        metrics.DRIFT_KS_PVALUE.labels(feature=f["feature"]).set(f["ks_pvalue"])
    metrics.DRIFT_FEATURES.set(len(report.get("drifted_features", [])))
    metrics.DRIFT_SAMPLES.set(report.get("n_samples", 0))
    metrics.DRIFT_LAST_CHECK.set(report.get("checked_at", time.time()))
