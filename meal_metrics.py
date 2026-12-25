"""Post-meal spike metrics from CGM readings. All glucose in mg/dL, time in minutes.

Each meal window is a baseline reading at meal start plus the readings after it. With the
windows from `Data Pipelines/meal.py` (X: (N, 24), 12 before + 12 after):

    from meal_metrics import spike_metrics
    m = spike_metrics(X[:, 11], X[:, 12:])      # baseline = last reading before the meal
    m["delta_peak"], m["time_to_peak"], m["iauc"]

`post` can also be simulated paths of shape (N, n_paths, T) with baseline (N,); the result
arrays then come back shaped (N, n_paths).

Metrics (post readings are at 5, 10, ..., 5*T minutes after meal start):
    peak            max post-meal glucose
    delta_peak      peak - baseline
    time_to_peak    minutes from meal start to the first peak reading
    iauc            incremental area under the curve above baseline (mg/dL * min), trapezoids
                    from t=0, with exact crossing points so only area above baseline counts
    end_delta       last reading - baseline (how far from baseline the window ends)
    returned        1.0 if glucose comes back within `tol` of baseline after the peak, else 0.0
    recovery_slope  (last reading - peak) / minutes from peak to end (mg/dL/min, negative
                    means falling); NaN when the peak is the last reading
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STEP_MIN = 5  # Dexcom grid
METRICS = (
    "peak",
    "delta_peak",
    "time_to_peak",
    "iauc",
    "end_delta",
    "returned",
    "recovery_slope",
)


def incremental_auc(baseline, post, step=STEP_MIN):
    """Area above baseline (mg/dL * min), counting t=0 at baseline. Dips below add nothing."""
    post = np.asarray(post, dtype=float)
    base = np.asarray(baseline, dtype=float)[..., None]
    inc = np.concatenate([np.zeros_like(post[..., :1]), post - base], axis=-1)
    a, b = inc[..., :-1], inc[..., 1:]
    both_up = (a >= 0) & (b >= 0)
    # one end above, one below: keep the triangle above the crossing
    pos, neg = np.maximum(a, b), np.minimum(a, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing = np.where(pos - neg > 0, pos**2 / (2 * (pos - neg)), 0.0)
    area = np.where(both_up, (a + b) / 2, np.where((pos > 0) & (neg < 0), crossing, 0.0))
    return area.sum(axis=-1) * step


def spike_metrics(baseline, post, step=STEP_MIN, tol=5.0):
    """Spike metrics for every meal (or simulated path). Returns a dict of arrays."""
    post = np.asarray(post, dtype=float)
    if post.ndim < 1 or post.shape[-1] == 0:
        raise ValueError("post must have at least one reading on its last axis.")
    base = np.asarray(baseline, dtype=float)
    base = base.reshape(base.shape + (1,) * (post.ndim - 1 - base.ndim))  # (N,) -> (N, 1)
    base = np.broadcast_to(base, post.shape[:-1])
    if not (np.isfinite(post).all() and np.isfinite(base).all()):
        raise ValueError("Glucose readings must all be finite.")

    T = post.shape[-1]
    i_peak = post.argmax(axis=-1)  # first peak
    peak = np.take_along_axis(post, i_peak[..., None], -1)[..., 0]
    t = step * np.arange(1, T + 1)

    after_peak = np.arange(T) > i_peak[..., None]
    near_base = np.abs(post - base[..., None]) <= tol
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(
            i_peak < T - 1, (post[..., -1] - peak) / (step * (T - 1 - i_peak)), np.nan
        )

    return {
        "peak": peak,
        "delta_peak": peak - base,
        "time_to_peak": t[i_peak].astype(float),
        "iauc": incremental_auc(base, post, step),
        "end_delta": post[..., -1] - base,
        "returned": (after_peak & near_base).any(axis=-1).astype(float),
        "recovery_slope": slope,
    }


def metrics_frame(baseline, post, **kw):
    """spike_metrics for observed (N, T) windows as a DataFrame, one row per meal."""
    return pd.DataFrame(spike_metrics(baseline, post, **kw))


def from_meal_windows(X, n_before=12, **kw):
    """Metrics straight from meal.py windows: baseline is the last pre-meal reading."""
    X = np.asarray(X, dtype=float)
    return metrics_frame(X[:, n_before - 1], X[:, n_before:], **kw)
