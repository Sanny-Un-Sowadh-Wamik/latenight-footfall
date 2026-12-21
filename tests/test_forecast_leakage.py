"""Forecast features and training rows at an origin must not depend on anything after the origin."""

import numpy as np
import pandas as pd

from latenight import forecast as F


def make(seed=0, T=80, n=6):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-06", periods=T, freq="7D")
    w = pd.DataFrame(rng.gamma(5, 20, (T, n)), index=idx, columns=range(n))
    wx = pd.DataFrame({"week": idx, "tmax": rng.normal(20, 5, T), "rain": rng.gamma(1, 5, T)})
    return w, wx, F.holiday_weeks(idx)


def test_features_do_not_change_when_the_future_changes():
    w, wx, hol = make()
    origin = 60
    base = F.features_at(w, hol, wx, origin, 3)
    w2, wx2 = w.copy(), wx.copy()
    w2.iloc[origin + 1 :] = 9999.0
    wx2.loc[origin + 1 :, ["tmax", "rain"]] = -5.0
    pd.testing.assert_frame_equal(base, F.features_at(w2, hol, wx2, origin, 3))


def test_training_pairs_only_use_targets_up_to_the_origin():
    w, wx, hol = make(seed=1)
    origin, h = 60, 4
    X, y = F.train_rows(w, hol, wx, origin, h)
    w2, wx2 = w.copy(), wx.copy()
    w2.iloc[origin + 1 :] = 123456.0
    wx2.loc[origin + 1 :, ["tmax", "rain"]] = 77.0
    X2, y2 = F.train_rows(w2, hol, wx2, origin, h)
    pd.testing.assert_frame_equal(X, X2)
    pd.testing.assert_series_equal(y, y2)
    assert len(X) > 100


def test_weather_features_are_lagged_never_the_target_weeks():
    w, wx, hol = make(seed=2)
    f = F.features_at(w, hol, wx, 50, 5)
    assert np.allclose(f["tmax_last"], wx["tmax"].iloc[50])
    assert not np.allclose(f["tmax_last"], wx["tmax"].iloc[55])


def test_metrics():
    assert abs(F.smape(np.array([100.0]), np.array([100.0]))) < 1e-9
    assert F.mase_scale(pd.Series([1.0, 2.0, 4.0, 3.0])) == (1 + 2 + 1) / 3
