import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meal_metrics import from_meal_windows, incremental_auc, spike_metrics  # noqa: E402


def test_triangle_spike():
    # 100 -> up 10 per step to 160 at 30 min -> back down to 100 at 60 min
    post = np.array([110, 120, 130, 140, 150, 160, 150, 140, 130, 120, 110, 100.0])
    m = spike_metrics(100.0, post)
    assert m["peak"] == 160
    assert m["delta_peak"] == 60
    assert m["time_to_peak"] == 30
    assert m["iauc"] == pytest.approx(0.5 * 60 * 60)  # triangle: base 60 min, height 60
    assert m["end_delta"] == 0
    assert m["returned"] == 1.0
    assert m["recovery_slope"] == pytest.approx(-60 / 30)


def test_flat_curve_has_no_area():
    m = spike_metrics(120.0, np.full(12, 120.0))
    assert m["delta_peak"] == 0
    assert m["iauc"] == 0
    assert m["time_to_peak"] == 5  # first reading is the (tied) peak
    assert m["returned"] == 1.0


def test_dip_below_baseline_adds_no_area():
    post = np.array([90, 80, 90, 100.0])  # never above baseline 100
    m = spike_metrics(100.0, post)
    assert m["iauc"] == 0
    assert m["delta_peak"] == 0


def test_crossing_counts_only_area_above_baseline():
    # 0 -> +10 at 5 min -> -10 at 10 min: positive triangle up to 5 min, then
    # a triangle above baseline from 5 min to the crossing at 7.5 min.
    area = incremental_auc(100.0, np.array([110.0, 90.0]))
    assert area == pytest.approx(0.5 * 5 * 10 + 0.5 * 2.5 * 10)


def test_rising_to_end_has_no_recovery():
    post = 100 + 5 * np.arange(1, 13, dtype=float)
    m = spike_metrics(100.0, post)
    assert m["time_to_peak"] == 60
    assert np.isnan(m["recovery_slope"])
    assert m["returned"] == 0.0
    assert m["end_delta"] == 60


def test_broadcasts_over_paths():
    rng = np.random.default_rng(0)
    base = np.array([100.0, 150.0])
    paths = base[:, None, None] + rng.normal(0, 10, size=(2, 30, 12)).cumsum(-1)
    m = spike_metrics(base, paths)
    for v in m.values():
        assert v.shape == (2, 30)
    one = spike_metrics(base[1], paths[1, 7])
    assert m["iauc"][1, 7] == pytest.approx(one["iauc"])
    assert m["delta_peak"][1, 7] == pytest.approx(one["delta_peak"])


def test_from_meal_windows_uses_last_pre_meal_reading():
    X = np.vstack([np.r_[np.full(12, 100.0), np.full(12, 130.0)]])
    df = from_meal_windows(X)
    assert df.loc[0, "delta_peak"] == 30
    assert df.loc[0, "iauc"] == pytest.approx(0.5 * 5 * 30 + 11 * 5 * 30)


def test_rejects_non_finite():
    with pytest.raises(ValueError):
        spike_metrics(100.0, np.array([110.0, np.nan]))
