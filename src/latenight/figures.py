"""Matplotlib figures (Okabe-Ito based palette, no chart junk)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, GREEN, WINE, GREY, INK = "#0b63a8", "#c2410c", "#00875a", "#7a1f3d", "#9a9a9a", "#1c1917"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#555",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.color": "#eee",
        "grid.linewidth": 0.8,
    }
)


def save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def cohorts(counts: dict[str, int], n_never: int, n_early: int, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.bar(list(counts), list(counts.values()), color=BLUE)
    ax.set_title("Treated sensors by cohort (month of the first new late-night licence within 100 m)")
    ax.set_ylabel("sensors")
    ax.tick_params(axis="x", rotation=45)
    return save(fig, out)


def event_study(es: pd.DataFrame, out: Path, title: str, donut_note: bool = True) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    pre, post = es[es.event_time < 0], es[es.event_time >= 0]
    for d, c in ((pre, GREY), (post, WINE)):
        ax.fill_between(d.event_time, d.lo, d.hi, color=c, alpha=0.18, linewidth=0)
        ax.plot(d.event_time, d.att, "o-", color=c, ms=3.5, lw=1.4)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(-0.5, color=INK, lw=0.8, ls="--")
    ax.set_xlabel("weeks relative to first post week (gap = donut weeks dropped around the event month)")
    ax.set_ylabel("effect on log(1 + night pedestrians/hour)")
    ax.set_title(title)
    if donut_note:
        ax.text(-4, ax.get_ylim()[1] * 0.9, "donut", ha="center", color="#666", fontsize=8.5)
    return save(fig, out)


def forest(
    rows: list[tuple[str, float, float, float]],
    out: Path,
    title: str,
    xlabel: str = "average post-event effect (log points)",
) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.2))
    for i, (_name, est, lo, hi) in enumerate(rows[::-1]):
        ax.plot([lo, hi], [i, i], color=BLUE, lw=2)
        ax.plot(est, i, "o", color=WINE, ms=6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    return save(fig, out)


def permutation(draws: list[float], observed: float, p: float, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.hist(draws, bins=40, color=GREY, alpha=0.8)
    ax.axvline(observed, color=WINE, lw=2)
    ax.axvline(-observed, color=WINE, lw=1, ls=":")
    ax.set_title(f"Randomisation inference: 1,000 random re-assignments (two-sided p = {p:.2f})")
    ax.set_xlabel("average post effect under random assignment")
    ax.text(observed, ax.get_ylim()[1] * 0.92, " observed", color=WINE, fontsize=9)
    return save(fig, out)


def twfe_demo(d: dict, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    names = ["Plain TWFE", "Callaway-Sant'Anna"]
    means, sds = [d["twfe_mean"], d["cs_mean"]], [d["twfe_sd"], d["cs_sd"]]
    ax.barh(names, means, xerr=sds, color=[ORANGE, BLUE], capsize=3)
    ax.axvline(d["truth"], color=INK, lw=1.5, ls="--")
    ax.set_ylim(-0.55, 1.9)
    ax.text(d["truth"], 1.55, " true average effect", fontsize=9, va="bottom")
    ax.set_title(f"Simulation, {d['reps']} replications: mean estimate and spread across replications")
    ax.set_xlabel("estimated average post effect (log points)")
    ax.grid(axis="y", visible=False)
    return save(fig, out)


def forecast_bars(summ: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.bar(summ.index, summ["mase"], color=[BLUE if m != "lightgbm" else WINE for m in summ.index])
    ax.axhline(1.0, color=INK, lw=0.8, ls="--")
    ax.set_ylabel("MASE (1 = in-sample 1-week naive)")
    ax.set_title("Per-sensor weekly night-time forecasts, rolling origin, horizon 1-8 weeks")
    ax.grid(axis="x", visible=False)
    return save(fig, out)


def forecast_example(actual: pd.Series, fc: dict[str, np.ndarray], origin: int, out: Path, lo=None, hi=None) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.plot(actual.index, actual.to_numpy(), color=INK, lw=1.6, label="actual")
    idx = actual.index[origin + 1 : origin + 1 + len(next(iter(fc.values())))]
    for (name, v), c in zip(fc.items(), (BLUE, ORANGE, GREEN), strict=False):
        ax.plot(idx, v, "o-", ms=3, color=c, label=name)
    if lo is not None:
        ax.fill_between(idx, lo, hi, color=GREEN, alpha=0.15)
    ax.axvline(actual.index[origin], color=GREY, ls="--")
    ax.set_title("CBD average night-time pedestrians per hour: forecast from one origin")
    ax.legend(frameon=False, ncol=4, fontsize=8)
    return save(fig, out)
