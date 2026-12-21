"""Simulated staggered-adoption panel with known effects (used by tests and the TWFE demonstration)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate(
    seed=3,
    n_never=60,
    per_cohort=15,
    T=70,
    cohorts=(20, 35, 50),
    effects=(0.30, 0.10, -0.15),
    trend=0.0,
):
    rng = np.random.default_rng(seed)
    rows, sid = [], 0
    groups = [(0, 0.0)] * 1 + list(zip(cohorts, effects, strict=True))
    sizes = [n_never] + [per_cohort] * len(cohorts)
    for (g, eff), size in zip(groups, sizes, strict=True):
        for _ in range(size):
            u = rng.normal(0, 1)
            for t in range(T):
                treated = g > 0 and t >= g
                # effects grow with exposure time for the first cohort (dynamic) to stress TWFE
                dyn = eff * (1 + 0.02 * (t - g)) if treated else 0.0
                rows.append(
                    {
                        "sensor": sid,
                        "wk": t,
                        "g": g,
                        "base": g - 1 if g else -1,
                        "y": u + 0.01 * t * trend + 0.5 * np.sin(t / 7) + dyn + rng.normal(0, 0.15),
                        "treated_now": int(treated),
                    }
                )
            sid += 1
    return pd.DataFrame(rows)
