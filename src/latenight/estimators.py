"""Staggered difference-in-differences: Callaway-Sant'Anna group-time ATT with a sensor-clustered bootstrap.

Y[i, t] is a sensor x week matrix (NaN = missing/outage). Cohort g_i is the first post week (0 = never treated);
base_i is the last pre-donut week. ATT(g, t) = mean over cohort-g sensors of (Y_t - Y_base) minus the same quantity over
the control sensors (never-treated, or not-yet-treated at t and at base).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


@dataclass
class Panel:
    Y: np.ndarray  # (n, T)
    g: np.ndarray  # (n,) first post week, 0 = never
    base: np.ndarray  # (n,) base week index (-1 = never)
    sensors: np.ndarray  # (n,)

    @property
    def cohorts(self) -> list[int]:
        return sorted({int(x) for x in self.g if x > 0})


def to_panel(frame: pd.DataFrame, y: str = "y") -> Panel:
    wide = frame.pivot_table(index="sensor", columns="wk", values=y, aggfunc="first")
    wide = wide.reindex(columns=range(int(frame["wk"].max()) + 1))
    meta = frame.groupby("sensor")[["g", "base"]].first().loc[wide.index]
    return Panel(
        wide.to_numpy(float),
        meta["g"].to_numpy(int),
        meta["base"].to_numpy(int),
        wide.index.to_numpy(),
    )


def _att_for_sample(
    p: Panel, idx: np.ndarray, controls: str, window: tuple[int, int]
) -> dict[tuple[int, int], tuple[float, int]]:
    """{(cohort g, event time e): (ATT, n_treated)} for the sensors in idx."""
    Y, g, base = p.Y[idx], p.g[idx], p.base[idx]
    T = Y.shape[1]
    out: dict[tuple[int, int], tuple[float, int]] = {}
    never = g == 0
    for coh in sorted({int(x) for x in g if x > 0}):
        treated = g == coh
        b = int(base[treated][0])
        if b < 0:
            continue
        for t in range(max(0, coh + window[0]), min(T, coh + window[1] + 1)):
            if t == b:
                continue
            d_t = Y[treated, t] - Y[treated, b]
            ok_t = ~np.isnan(d_t)
            if controls == "never":
                ctrl = never
            else:  # not yet treated at both t and the base week (and never treated)
                ctrl = never | ((g > max(t, b)) & ~treated)
            d_c = Y[ctrl, t] - Y[ctrl, b]
            ok_c = ~np.isnan(d_c)
            if ok_t.sum() == 0 or ok_c.sum() < 3:
                continue
            out[(coh, t - coh)] = (float(d_t[ok_t].mean() - d_c[ok_c].mean()), int(ok_t.sum()))
    return out


def aggregate(att: dict[tuple[int, int], tuple[float, int]], window: tuple[int, int]) -> tuple[pd.Series, float]:
    """Event-time effects (cohort-size weighted) and the average post effect (cohort-mean of post weeks, size weighted)."""
    by_e: dict[int, list[tuple[float, int]]] = {}
    by_c: dict[int, list[tuple[float, int]]] = {}
    for (coh, e), (a, n) in att.items():
        by_e.setdefault(e, []).append((a, n))
        if e >= 0 and e <= window[1]:
            by_c.setdefault(coh, []).append((a, n))
    ev = pd.Series({e: sum(a * n for a, n in v) / sum(n for _, n in v) for e, v in sorted(by_e.items())})
    num = den = 0.0
    for v in by_c.values():
        n = max(n for _, n in v)
        num += n * float(np.mean([a for a, _ in v]))
        den += n
    return ev, (num / den if den else float("nan"))


def estimate(
    p: Panel,
    controls: str = "never",
    window: tuple[int, int] = C.EVENT_WINDOW_WEEKS,
    n_boot: int = C.N_BOOT,
    seed: int = C.SEED,
) -> dict:
    n = len(p.g)
    full = _att_for_sample(p, np.arange(n), controls, window)
    ev, avg = aggregate(full, window)
    rng = np.random.default_rng(seed)
    boots_e, boots_avg = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if (p.g[idx] == 0).sum() < 3 or (p.g[idx] > 0).sum() < 3:
            continue
        e_b, a_b = aggregate(_att_for_sample(p, idx, controls, window), window)
        boots_e.append(e_b.reindex(ev.index))
        boots_avg.append(a_b)
    be = pd.concat(boots_e, axis=1) if boots_e else pd.DataFrame(index=ev.index)
    se = be.std(axis=1, ddof=1)
    lo, hi = be.quantile(0.025, axis=1), be.quantile(0.975, axis=1)
    ba = np.asarray(boots_avg, float)
    ba = ba[~np.isnan(ba)]
    table = pd.DataFrame(
        {
            "event_time": ev.index,
            "att": ev.values,
            "se": se.reindex(ev.index).values,
            "lo": lo.reindex(ev.index).values,
            "hi": hi.reindex(ev.index).values,
        }
    )
    treated_per_e: dict[int, int] = {}
    for (_coh, e), (_, nn) in full.items():
        treated_per_e[e] = treated_per_e.get(e, 0) + nn
    table["n_treated"] = table["event_time"].map(treated_per_e)
    out = {
        "event_study": table,
        "avg_post": avg,
        "avg_post_se": float(np.std(ba, ddof=1)) if len(ba) > 2 else float("nan"),
        "avg_post_ci": (float(np.quantile(ba, 0.025)), float(np.quantile(ba, 0.975)))
        if len(ba) > 2
        else (np.nan, np.nan),
        "n_boot_used": int(len(ba)),
        "n_treated": int((p.g > 0).sum()),
        "n_control": int((p.g == 0).sum()),
    }
    # two-sided bootstrap p-value: share of centred bootstrap draws at least as extreme as the estimate
    if len(ba) > 2 and not np.isnan(avg):
        out["avg_post_p"] = float(np.mean(np.abs(ba - ba.mean()) >= abs(avg)))
    out.update(pretrend_test(table, be, p))
    out["_boot_avg"] = ba
    return out


def pretrend_test(table: pd.DataFrame, boots: pd.DataFrame, p: Panel) -> dict:
    """Joint Wald test that all leads before each cohort's base week equal zero (bootstrap covariance, ridge)."""
    base_gap = {int(g_): int(g_ - b_) for g_, b_ in zip(p.g, p.base, strict=True) if g_ > 0}
    max_gap = max(base_gap.values()) if base_gap else 1
    leads = table[table["event_time"] < -max_gap]["event_time"].tolist()
    if len(leads) < 2 or boots.empty:
        return {"pretrend_p": float("nan"), "pretrend_k": len(leads), "pretrend_stat": float("nan")}
    theta = table.set_index("event_time").loc[leads, "att"].to_numpy()
    cov = np.cov(boots.loc[leads].dropna(axis=1).to_numpy(), rowvar=True)
    cov = np.atleast_2d(cov) + 1e-8 * np.eye(len(leads))
    stat = float(theta @ np.linalg.solve(cov, theta))
    return {
        "pretrend_stat": stat,
        "pretrend_k": len(leads),
        "pretrend_p": float(1 - stats.chi2.cdf(stat, len(leads))),
    }


def twfe_static(frame: pd.DataFrame) -> dict:
    """Plain two-way fixed-effects static DiD: y ~ treated_now | sensor + week, clustered by sensor."""
    import pyfixest as pf

    fit = pf.feols("y ~ treated_now | sensor + wk", data=frame, vcov={"CRV1": "sensor"})
    t = fit.tidy().loc["treated_now"]
    return {
        "coef": float(t["Estimate"]),
        "se": float(t["Std. Error"]),
        "lo": float(t["2.5%"]),
        "hi": float(t["97.5%"]),
    }


def _imputation_effect(df: pd.DataFrame, max_post: int) -> float:
    """Borusyak-Jaravel-Spiess imputation: fit sensor + week effects on untreated observations only, impute the
    untreated outcome for treated observations, average the gap over post weeks 0..max_post."""
    from scipy.sparse import csr_matrix, hstack
    from scipy.sparse.linalg import lsqr

    un = df[df["treated_now"] == 0]
    tr = df[(df["treated_now"] == 1) & ((df["wk"] - df["g"]) <= max_post)]
    sensors_ = {s: i for i, s in enumerate(un["sensor"].unique())}
    weeks_ = {w: i for i, w in enumerate(un["wk"].unique())}

    def design(d: pd.DataFrame) -> csr_matrix:
        rows = np.arange(len(d))
        s_ = d["sensor"].map(sensors_).to_numpy()
        w_ = d["wk"].map(weeks_).to_numpy()
        ok_s, ok_w = ~np.isnan(s_.astype(float)), ~np.isnan(w_.astype(float))
        a = csr_matrix((np.ones(ok_s.sum()), (rows[ok_s], s_[ok_s].astype(int))), shape=(len(d), len(sensors_)))
        b = csr_matrix((np.ones(ok_w.sum()), (rows[ok_w], w_[ok_w].astype(int))), shape=(len(d), len(weeks_)))
        return hstack([a, b]).tocsr()

    beta = lsqr(design(un), un["y"].to_numpy(float), atol=1e-10, btol=1e-10, iter_lim=5000)[0]
    covered = tr["sensor"].isin(sensors_) & tr["wk"].isin(weeks_)
    tr = tr[covered]
    if tr.empty:
        return float("nan")
    return float((tr["y"].to_numpy(float) - design(tr) @ beta).mean())


def imputation_static(
    frame: pd.DataFrame, max_post: int = C.EVENT_WINDOW_WEEKS[1], n_boot: int = 200, seed: int = C.SEED
) -> dict:
    """Imputation (did2s-type) average post effect with a sensor-cluster bootstrap."""
    est = _imputation_effect(frame, max_post)
    rng = np.random.default_rng(seed)
    ids = frame["sensor"].unique()
    by = {s: d for s, d in frame.groupby("sensor")}
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids))
        parts = []
        for k, s in enumerate(pick):
            d = by[s].copy()
            d["sensor"] = k  # relabel duplicates as distinct clusters
            parts.append(d)
        v = _imputation_effect(pd.concat(parts), max_post)
        if not np.isnan(v):
            draws.append(v)
    d_ = np.asarray(draws)
    return {
        "coef": est,
        "se": float(d_.std(ddof=1)) if len(d_) > 2 else float("nan"),
        "lo": float(np.quantile(d_, 0.025)) if len(d_) > 2 else float("nan"),
        "hi": float(np.quantile(d_, 0.975)) if len(d_) > 2 else float("nan"),
    }
