"""Rolling-origin forecasting of weekly night-time footfall. Every feature at origin t uses data up to t only."""

from __future__ import annotations

import warnings
from typing import Any

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C

H = C.FORECAST_HORIZON_WEEKS
LAGS = (0, 1, 2, 3, 7)  # lag k means value k weeks before the origin week (0 = the origin week itself)


def holiday_weeks(index: pd.DatetimeIndex) -> pd.Series:
    vic = holidays.country_holidays("AU", subdiv="VIC", years=range(2024, 2028))
    days = pd.to_datetime(list(vic.keys()))
    return pd.Series([int(((days >= w) & (days < w + pd.Timedelta(days=7))).sum()) for w in index], index=index)


def wide_series(panel: pd.DataFrame, sensors: set[int]) -> pd.DataFrame:
    w = panel[panel["sensor"].isin(sensors)].pivot_table(index="week", columns="sensor", values="night_mean")
    return w.sort_index()


def features_at(w: pd.DataFrame, hol: pd.Series, wx: pd.DataFrame, origin: int, h: int) -> pd.DataFrame:
    """Feature rows for every sensor at `origin` (an integer position) for target origin+h. Uses only rows <= origin
    (holidays of the target week are deterministic and known in advance)."""
    hist = w.iloc[: origin + 1]
    sm = hist.mean()  # sensor scale from history up to the origin; features are ratios to it
    f = {f"lag{k}": hist.iloc[origin - k] / sm for k in LAGS}
    out = pd.DataFrame(f)
    out["mean4"] = hist.iloc[max(0, origin - 3) : origin + 1].mean() / sm
    out["log_scale"] = np.log1p(sm)
    out["_sm"] = sm
    tgt = w.index[origin] + pd.Timedelta(weeks=h)
    out["hol_target"] = float(hol.get(tgt, 0))
    out["woy_sin"] = np.sin(2 * np.pi * tgt.isocalendar().week / 52)
    out["woy_cos"] = np.cos(2 * np.pi * tgt.isocalendar().week / 52)
    wk = wx.set_index("week").reindex(w.index[: origin + 1]).ffill().iloc[origin]
    out["tmax_last"], out["rain_last"] = wk["tmax"], wk["rain"]
    return out


def train_rows(
    w: pd.DataFrame, hol: pd.Series, wx: pd.DataFrame, origin: int, h: int
) -> tuple[pd.DataFrame, pd.Series]:
    """Training pairs whose *target* week is <= origin (so nothing after the origin is used)."""
    xs, ys = [], []
    for o in range(max(LAGS), origin - h + 1):
        x = features_at(w, hol, wx, o, h)
        y = w.iloc[o + h]
        ok = y.notna() & x["lag0"].notna()
        xs.append(x[ok])
        ys.append((y / x["_sm"] - x["lag0"])[ok])  # residual over the naive forecast, in units of the sensor scale
    return pd.concat(xs), pd.concat(ys)


def smape(a: np.ndarray, f: np.ndarray) -> float:
    return float(np.mean(2 * np.abs(a - f) / (np.abs(a) + np.abs(f) + 1e-9)))


def mase_scale(hist: pd.Series) -> float:
    d = hist.dropna().diff().abs().dropna()
    return float(d.mean()) if len(d) else float("nan")


def fit_lgb(X: pd.DataFrame, y: pd.Series, seed: int = C.SEED) -> dict[str, lgb.LGBMRegressor]:
    X = X.drop(columns=["_sm"])
    params = dict(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        verbose=-1,
    )
    lo, hi = (1 - C.PI_LEVEL) / 2, 1 - (1 - C.PI_LEVEL) / 2
    common: dict[str, Any] = dict(params)
    return {
        "mean": lgb.LGBMRegressor(**common).fit(X, y),
        "lo": lgb.LGBMRegressor(objective="quantile", alpha=lo, **common).fit(X, y),
        "hi": lgb.LGBMRegressor(objective="quantile", alpha=hi, **common).fit(X, y),
    }


def evaluate_sensors(w: pd.DataFrame, wx: pd.DataFrame) -> pd.DataFrame:
    """Per-sensor rolling-origin evaluation of naive, seasonal naive, ETS and LightGBM (+ interval coverage)."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    hol = holiday_weeks(pd.DatetimeIndex(w.index))
    T = len(w)
    origins = [T - 1 - H - C.FORECAST_ORIGIN_STEP_WEEKS * k for k in range(C.FORECAST_ORIGINS)][::-1]
    rows = []
    for origin in origins:
        models = {}
        for h in range(1, H + 1):
            X, y = train_rows(w, hol, wx, origin, h)
            models[h] = fit_lgb(X, y)
        for sid in w.columns:
            hist = w[sid].iloc[: origin + 1]
            scale = mase_scale(hist)
            if hist.notna().sum() < 40 or np.isnan(scale) or scale == 0:
                continue
            filled = hist.interpolate(limit_direction="both")
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ets = ETSModel(filled.reset_index(drop=True), error="add", trend=None, seasonal=None).fit(
                        disp=False
                    )
                    fc = ets.get_prediction(start=len(filled), end=len(filled) + H - 1)
                    ets_mean = fc.predicted_mean.to_numpy()
                    ci = fc.pred_int(alpha=1 - C.PI_LEVEL).to_numpy()
            except Exception:
                ets_mean, ci = np.full(H, np.nan), np.full((H, 2), np.nan)
            for h in range(1, H + 1):
                actual = w[sid].iloc[origin + h]
                if np.isnan(actual):
                    continue
                last = filled.iloc[-1]
                sn_idx = origin + h - 52
                seasonal = w[sid].iloc[sn_idx] if sn_idx >= 0 and not np.isnan(w[sid].iloc[sn_idx]) else last
                xrow = features_at(w, hol, wx, origin, h).loc[[sid]]
                sm = float(xrow["_sm"].iloc[0])
                xf = xrow.drop(columns=["_sm"])
                if xrow["lag0"].isna().any():
                    continue
                m = models[h]
                preds = {
                    "naive": last,
                    "seasonal_naive": seasonal,
                    "ets": ets_mean[h - 1],
                    "lightgbm": (float(m["mean"].predict(xf)[0]) + float(xf["lag0"].iloc[0])) * sm,
                }
                lag0 = float(xf["lag0"].iloc[0])
                lo_, hi_ = (float(m["lo"].predict(xf)[0]) + lag0) * sm, (float(m["hi"].predict(xf)[0]) + lag0) * sm
                for name, f in preds.items():
                    rows.append(
                        {
                            "origin": origin,
                            "horizon": h,
                            "sensor": sid,
                            "model": name,
                            "actual": actual,
                            "forecast": f,
                            "scale": scale,
                            "lo": (lo_ if name == "lightgbm" else ci[h - 1, 0] if name == "ets" else np.nan),
                            "hi": (hi_ if name == "lightgbm" else ci[h - 1, 1] if name == "ets" else np.nan),
                        }
                    )
    return pd.DataFrame(rows)


def summarise(res: pd.DataFrame) -> pd.DataFrame:
    res = res.dropna(subset=["forecast"]).copy()
    res["ae"] = (res["actual"] - res["forecast"]).abs()
    res["mase_i"] = res["ae"] / res["scale"]
    res["smape_i"] = 2 * res["ae"] / (res["actual"].abs() + res["forecast"].abs() + 1e-9)
    res["covered"] = ((res["actual"] >= res["lo"]) & (res["actual"] <= res["hi"])).where(res["lo"].notna())
    g = res.groupby("model").agg(
        mase=("mase_i", "mean"), smape=("smape_i", "mean"), coverage=("covered", "mean"), n=("ae", "size")
    )
    return g.sort_values("mase")


def evaluate_cbd(w: pd.DataFrame, wx: pd.DataFrame) -> pd.DataFrame:
    """CBD-level weekly night footfall (mean over sensors with data): naive, seasonal naive, ETS, SARIMAX (Fourier + holiday)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    s = w.mean(axis=1, skipna=True).where(w.notna().sum(axis=1) >= 30)
    s = s.interpolate(limit_direction="both")
    hol = holiday_weeks(pd.DatetimeIndex(s.index))
    T = len(s)
    four = pd.DataFrame(
        {f"{f}{k}": getattr(np, f)(2 * np.pi * k * np.arange(T + H) / 52) for k in (1, 2) for f in ("sin", "cos")}
    )
    hol_ext = pd.concat(
        [hol, pd.Series(0, index=pd.date_range(s.index[-1] + pd.Timedelta(weeks=1), periods=H, freq="7D"))]
    )
    four["hol"] = hol_ext.to_numpy()
    origins = [T - 1 - H - C.FORECAST_ORIGIN_STEP_WEEKS * k for k in range(C.FORECAST_ORIGINS)][::-1]
    rows = []
    for o in origins:
        hist = s.iloc[: o + 1]
        scale = mase_scale(hist)
        for name in ("naive", "seasonal_naive", "sarimax"):
            if name == "sarimax":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = SARIMAX(hist.to_numpy(), exog=four.iloc[: o + 1], order=(1, 0, 0), trend="c").fit(disp=False)
                    fc = fit.get_forecast(H, exog=four.iloc[o + 1 : o + 1 + H])
                    mean, ci = np.asarray(fc.predicted_mean), np.asarray(fc.conf_int(alpha=1 - C.PI_LEVEL))
            for h in range(1, H + 1):
                a = s.iloc[o + h]
                if name == "naive":
                    f, lo, hi = hist.iloc[-1], np.nan, np.nan
                elif name == "seasonal_naive":
                    f, lo, hi = (s.iloc[o + h - 52] if o + h - 52 >= 0 else hist.iloc[-1]), np.nan, np.nan
                else:
                    f, lo, hi = mean[h - 1], ci[h - 1, 0], ci[h - 1, 1]
                rows.append(
                    {
                        "origin": o,
                        "horizon": h,
                        "model": name,
                        "actual": a,
                        "forecast": f,
                        "lo": lo,
                        "hi": hi,
                        "scale": scale,
                    }
                )
    return pd.DataFrame(rows)
