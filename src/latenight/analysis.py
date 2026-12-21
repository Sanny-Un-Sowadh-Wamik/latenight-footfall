"""Run every analysis in ANALYSIS_PLAN.md and write results/*.json, tables and figures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import estimators as E
from .exposure import late_night_openings, sensors
from .panel import (
    assign_treatment,
    build_estimation_frame,
    donut_interval,
    usable_sensors,
    weekly_panel,
)

OUT = Path("results")


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list | tuple):
        return [jsonable(x) for x in o]
    if isinstance(o, pd.DataFrame):
        return o.round(5).to_dict(orient="records")
    if isinstance(o, np.floating | float):
        return None if np.isnan(o) else round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    return o


def summary(res: dict) -> dict:
    return {
        k: res[k]
        for k in (
            "avg_post",
            "avg_post_se",
            "avg_post_ci",
            "avg_post_p",
            "pretrend_p",
            "pretrend_k",
            "n_treated",
            "n_control",
        )
        if k in res
    }


def run() -> dict:
    OUT.mkdir(exist_ok=True)
    panel = weekly_panel()
    eligible = usable_sensors(panel)
    sens = sensors()
    ev_late, ev_other = late_night_openings(True), late_night_openings(False)
    R = C.PRIMARY_RADIUS_M
    assign = assign_treatment(R, ev_late, sens, eligible)
    frame = build_estimation_frame(panel, assign, "y_night")
    results: dict = {
        "sample": {
            "usable_sensors": len(eligible),
            "status_counts": assign["status"].value_counts().to_dict(),
            "cohorts": assign[assign.status == "treated"]["cohort_month"].value_counts().sort_index().to_dict(),
            "rows": len(frame),
        }
    }

    # 1) primary
    prim = E.estimate(E.to_panel(frame))
    results["primary"] = {**summary(prim), "event_study": prim["event_study"]}
    prim["event_study"].to_csv(OUT / "event_study_primary.csv", index=False)
    results["primary"]["verdict_minimum_treated"] = (
        "descriptive only" if prim["n_treated"] < 10 else "inferential (>=10 treated sensors)"
    )

    # 2) estimator comparison on the same sample
    results["estimators"] = {
        "callaway_santanna_never": summary(prim),
        "callaway_santanna_notyet": summary(E.estimate(E.to_panel(frame), controls="notyet")),
        "imputation_bjs": E.imputation_static(frame),
        "twfe_static": E.twfe_static(frame),
    }

    # 3) placebos
    day = build_estimation_frame(panel, assign, "y_day")
    results["placebo_daytime"] = summary(E.estimate(E.to_panel(day)))
    assign_other = assign_treatment(R, ev_other, sens, eligible)
    results["placebo_non_late_night_licences"] = {
        "sample": assign_other["status"].value_counts().to_dict(),
        **summary(E.estimate(E.to_panel(build_estimation_frame(panel, assign_other, "y_night")))),
    }
    results["placebo_shifted_dates"] = shifted_placebo(panel, assign)
    results["permutation"] = permutation(E.to_panel(frame), prim["avg_post"])

    # 4) sensitivity
    sens_out = {}
    sens_out["radius_250_notyet"] = summary(
        E.estimate(
            E.to_panel(build_estimation_frame(panel, assign_treatment(250, ev_late, sens, eligible), "y_night")),
            controls="notyet",
        )
    )
    sens_out["window_-8_8"] = summary(E.estimate(E.to_panel(frame), window=C.SENSITIVITY_WINDOW_WEEKS))
    no_apr = frame[~(frame["cohort_month"] == "2025-04")]
    sens_out["exclude_2025_04_cohort"] = summary(E.estimate(E.to_panel(no_apr)))
    el90 = usable_sensors(panel, 0.90)
    f90 = build_estimation_frame(panel, assign_treatment(R, ev_late, sens, el90), "y_night")
    sens_out["coverage_90pct"] = summary(E.estimate(E.to_panel(f90)))
    results["sensitivity"] = sens_out
    results["leave_one_sensor_out"] = leave_one_out(frame)
    (OUT / "results.json").write_text(json.dumps(jsonable(results), indent=1))
    return results


def shifted_placebo(panel: pd.DataFrame, assign: pd.DataFrame) -> dict:
    """Fake treatment 3 months earlier, using only weeks before each treated sensor's real donut start."""
    a = assign.copy()
    ok = a["status"] == "treated"
    a.loc[ok, "cohort_month"] = [
        (pd.Timestamp(f"{m}-01") + pd.DateOffset(months=C.PLACEBO_SHIFT_MONTHS)).strftime("%Y-%m")
        for m in a.loc[ok, "cohort_month"]
    ]
    real = assign.set_index("sensor")["cohort_month"]
    fr = build_estimation_frame(panel, a, "y_night")
    cut = {}
    for s_, m in real[ok.to_numpy()].items():
        cut[s_] = donut_interval(m)[0]
    fr = fr[~fr["sensor"].map(cut).notna() | (fr["week"] < fr["sensor"].map(cut))]
    fr = fr[(fr["g"] == 0) | (fr["g"] > 0)].copy()
    # a shifted cohort needs a pre-period: drop sensors whose shifted cohort falls before the first week
    fr = fr[(fr["g"] == 0) | (fr["g"] >= 8)]
    p = E.to_panel(fr)
    if (p.g > 0).sum() < 3:
        return {"note": "too few treated sensors with a pre-period after shifting"}
    return summary(E.estimate(p, window=(-12, 8)))


def permutation(p: E.Panel, observed: float) -> dict:
    """Randomisation inference: shuffle (cohort, base) labels across sensors."""
    rng = np.random.default_rng(C.SEED)
    draws = []
    n = len(p.g)
    for _ in range(C.N_PERMUTATIONS):
        perm = rng.permutation(n)
        q = E.Panel(Y=p.Y, g=p.g[perm], base=p.base[perm], sensors=p.sensors)
        att = E._att_for_sample(q, np.arange(n), "never", C.EVENT_WINDOW_WEEKS)
        draws.append(E.aggregate(att, C.EVENT_WINDOW_WEEKS)[1])
    d = np.asarray(draws, float)
    d = d[~np.isnan(d)]
    return {
        "observed": observed,
        "draws": len(d),
        "p_two_sided": float(np.mean(np.abs(d) >= abs(observed))),
        "perm_mean": float(d.mean()),
        "perm_sd": float(d.std(ddof=1)),
        "_draws": d.tolist(),
    }


def leave_one_out(frame: pd.DataFrame) -> dict:
    treated = sorted(frame.loc[frame["g"] > 0, "sensor"].unique())
    vals = []
    for s in treated:
        res = E.estimate(E.to_panel(frame[frame["sensor"] != s]), n_boot=0)
        vals.append(res["avg_post"])
    v = np.asarray(vals, float)
    return {"n": len(v), "min": float(np.nanmin(v)), "max": float(np.nanmax(v)), "mean": float(np.nanmean(v))}


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: jsonable(v) for k, v in r.items() if k in ("sample", "estimators")}, indent=1))
    print(json.dumps(jsonable({"primary": {k: v for k, v in r["primary"].items() if k != "event_study"}}), indent=1))
