"""The estimators must recover a known effect in simulation, and TWFE must be shown to mislead when effects differ."""

import numpy as np
import pandas as pd

from latenight import estimators as E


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


def test_cs_recovers_cohort_weighted_average_effect():
    df = simulate()
    res = E.estimate(E.to_panel(df), window=(-16, 12), n_boot=200, seed=1)
    truth = np.mean(
        [0.30 * (1 + 0.02 * 6), 0.10 * (1 + 0.02 * 6), -0.15 * (1 + 0.02 * 6)]
    )  # equal cohort sizes, mean over 0..12
    lo, hi = res["avg_post_ci"]
    assert lo <= truth <= hi, (res["avg_post"], res["avg_post_ci"], truth)
    assert abs(res["avg_post"] - truth) < 0.05


def test_pre_trend_test_does_not_reject_when_trends_are_parallel():
    res = E.estimate(E.to_panel(simulate(seed=5)), n_boot=200, seed=2)
    assert res["pretrend_k"] >= 5
    assert res["pretrend_p"] > 0.05


def test_pre_trend_test_rejects_when_treated_units_trend_differently():
    df = simulate(seed=7)
    df.loc[df["g"] > 0, "y"] += (
        0.04 * df.loc[df["g"] > 0, "wk"]
    )  # diverging pre-trends for treated cohorts
    res = E.estimate(E.to_panel(df), n_boot=200, seed=2)
    assert res["pretrend_p"] < 0.05


def test_twfe_can_be_badly_biased_with_heterogeneous_effects_while_cs_is_not():
    df = simulate(seed=11, n_never=10, per_cohort=25, effects=(0.40, 0.05, -0.30))
    truth = np.mean([0.40, 0.05, -0.30]) * 1.12
    cs = E.estimate(E.to_panel(df), n_boot=100, seed=1, controls="notyet")["avg_post"]
    tw = E.twfe_static(df)["coef"]
    assert abs(cs - truth) < 0.04, (cs, truth)
    assert abs(tw - truth) > abs(cs - truth), (cs, tw, truth)


def test_missing_weeks_are_not_treated_as_zero():
    df = simulate(seed=2)
    holes = df.sample(frac=0.15, random_state=1).index
    res = E.estimate(E.to_panel(df.drop(holes)), n_boot=100, seed=1)
    assert abs(res["avg_post"] - np.mean([0.30, 0.10, -0.15]) * 1.12) < 0.08
