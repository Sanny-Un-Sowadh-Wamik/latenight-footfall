"""`make report`: run the plan end to end, write results/ and figures/, then render the HTML/PDF report."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis, figures
from . import estimators as E
from . import forecast as F
from . import panel as P
from . import weather as W
from .analysis import jsonable


def simulate_demo(reps: int = 200) -> dict:
    """Monte Carlo on the staggered design from tests/test_estimators.py: unequal cohort effects make TWFE mislead."""
    from .simulate import simulate

    truth = float(np.mean([0.40, 0.05, -0.30]) * 1.12)
    cs, tw = [], []
    for k in range(reps):
        df = simulate(seed=1000 + k, n_never=10, per_cohort=25, effects=(0.40, 0.05, -0.30))
        cs.append(E.estimate(E.to_panel(df), n_boot=0, controls="notyet")["avg_post"])
        tw.append(E.twfe_static(df)["coef"])
    cs_a, tw_a = np.asarray(cs), np.asarray(tw)
    rmse = lambda v: float(np.sqrt(((v - truth) ** 2).mean()))  # noqa: E731
    return {
        "truth": truth,
        "reps": reps,
        "cs_mean": float(cs_a.mean()),
        "cs_sd": float(cs_a.std(ddof=1)),
        "cs_rmse": rmse(cs_a),
        "twfe_mean": float(tw_a.mean()),
        "twfe_sd": float(tw_a.std(ddof=1)),
        "twfe_rmse": rmse(tw_a),
    }


def forecasting() -> dict:
    out = Path("results")
    panel = P.weekly_panel()
    el = P.usable_sensors(panel)
    w = F.wide_series(panel, el)
    wx = W.weekly(W.fetch())
    sens = F.evaluate_sensors(w, wx)
    sens.to_csv(out / "forecast_sensors.csv", index=False)
    cbd = F.evaluate_cbd(w, wx)
    cbd.to_csv(out / "forecast_cbd.csv", index=False)
    ss = F.summarise(sens)
    cb = cbd.assign(scale=cbd["scale"])
    cbs = F.summarise(cb)
    res = {
        "sensors": ss.reset_index().to_dict("records"),
        "cbd": cbs.reset_index().to_dict("records"),
        "n_sensors": int(w.shape[1]),
        "n_weeks": int(w.shape[0]),
    }
    figures.forecast_bars(ss, Path("figures/forecast_mase.png"))
    cbd_series = w.mean(axis=1).where(w.notna().sum(axis=1) >= 30).interpolate(limit_direction="both")
    last = cbd["origin"].max()
    d = cbd[cbd["origin"] == last]
    figures.forecast_example(
        cbd_series,
        {m: g.sort_values("horizon")["forecast"].to_numpy() for m, g in d.groupby("model")},
        int(last),
        Path("figures/forecast_cbd.png"),
    )
    return res


def main() -> None:
    Path("results").mkdir(exist_ok=True)
    r = analysis.run()
    es = pd.DataFrame(r["primary"]["event_study"])
    figures.cohorts(
        r["sample"]["cohorts"],
        r["sample"]["status_counts"]["never"],
        r["sample"]["status_counts"]["early"],
        Path("figures/cohorts.png"),
    )
    figures.event_study(
        es, Path("figures/event_study.png"), "Event study: new late-night licence within 100 m of a sensor"
    )
    est = r["estimators"]
    rows = [
        (
            "Callaway-Sant'Anna (never-treated)",
            est["callaway_santanna_never"]["avg_post"],
            *est["callaway_santanna_never"]["avg_post_ci"],
        ),
        (
            "Callaway-Sant'Anna (not-yet-treated)",
            est["callaway_santanna_notyet"]["avg_post"],
            *est["callaway_santanna_notyet"]["avg_post_ci"],
        ),
        ("Imputation (BJS)", est["imputation_bjs"]["coef"], est["imputation_bjs"]["lo"], est["imputation_bjs"]["hi"]),
        ("Plain TWFE", est["twfe_static"]["coef"], est["twfe_static"]["lo"], est["twfe_static"]["hi"]),
    ]
    figures.forest(rows, Path("figures/estimators.png"), "Same data, four estimators")
    checks = [
        ("Primary (R = 100 m, night)", r["primary"]["avg_post"], *r["primary"]["avg_post_ci"]),
        (
            "Placebo: daytime outcome",
            *[r["placebo_daytime"][k] for k in ("avg_post",)],
            *r["placebo_daytime"]["avg_post_ci"],
        ),
        (
            "Placebo: non-late-night licences",
            r["placebo_non_late_night_licences"]["avg_post"],
            *r["placebo_non_late_night_licences"]["avg_post_ci"],
        ),
        (
            "Placebo: dates shifted -3 months",
            r["placebo_shifted_dates"]["avg_post"],
            *r["placebo_shifted_dates"]["avg_post_ci"],
        ),
    ]
    for k, lab in (
        ("window_-8_8", "Window -8..+8"),
        ("exclude_2025_04_cohort", "Excluding 2025-04 cohort"),
        ("coverage_90pct", "Sensor coverage >= 90%"),
        ("radius_250_notyet", "Radius 250 m (not-yet-treated)"),
    ):
        s = r["sensitivity"][k]
        checks.append((lab, s["avg_post"], *s["avg_post_ci"]))
    figures.forest(checks, Path("figures/robustness.png"), "Placebo and sensitivity checks")
    perm = r["permutation"]
    figures.permutation(perm["_draws"], perm["observed"], perm["p_two_sided"], Path("figures/permutation.png"))
    demo = simulate_demo()
    figures.twfe_demo(demo, Path("figures/twfe_demo.png"))
    fc = forecasting()
    se = r["primary"]["avg_post_se"]
    out = {
        "mde_log_points": round(2.8 * se, 4),
        "mde_pct": round((np.exp(2.8 * se) - 1) * 100, 1),
        "twfe_demo": demo,
        "forecast": fc,
    }
    Path("results/extra.json").write_text(json.dumps(jsonable(out), indent=1))
    subprocess.run([sys.executable, "-m", "latenight.render"], check=True)


if __name__ == "__main__":
    main()
