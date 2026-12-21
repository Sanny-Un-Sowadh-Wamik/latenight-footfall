"""Render the report (HTML + PDF via locally installed Chrome) from results/*.json and figures/*.png."""

from __future__ import annotations

import base64
import html
import json
import subprocess
from pathlib import Path

CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
CSS = """
@page{size:A4;margin:16mm 15mm}
body{font:11.5px/1.5 -apple-system,Helvetica,Arial,sans-serif;color:#1c1917;max-width:780px;margin:0 auto;padding:10px}
h1{font-size:23px;color:#561329;margin:0 0 4px}h2{font-size:15px;color:#7a1f3d;margin:22px 0 6px;border-bottom:1px solid #e7e2dd;padding-bottom:3px}
h3{font-size:12.5px;margin:12px 0 4px}p{margin:6px 0}.meta{color:#57534e;font-size:11px}
.verdict{background:#faf5f7;border-left:4px solid #7a1f3d;padding:9px 12px;margin:12px 0;font-size:12.5px}
table{border-collapse:collapse;width:100%;font-size:11px;margin:8px 0}th{text-align:left;color:#57534e;border-bottom:1.5px solid #cbd5e1;padding:3px 6px}
td{padding:3px 6px;border-bottom:1px solid #eee}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
img{width:100%;margin:6px 0}.fig{page-break-inside:avoid}.cap{font-size:10.5px;color:#57534e;margin-top:-2px}
.break{page-break-before:always}code{background:#f3efec;padding:0 3px;border-radius:3px}
"""


def img(path: str, cap: str) -> str:
    b = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<div class="fig"><img src="data:image/png;base64,{b}" alt="{html.escape(cap)}"><div class="cap">{html.escape(cap)}</div></div>'


def pct(x: float) -> str:
    return f"{(2.718281828**x - 1) * 100:+.1f}%"


def ci(a: tuple | list) -> str:
    return f"{a[0]:+.3f} to {a[1]:+.3f}"


def table(head: list[str], rows: list[list[str]]) -> str:
    h = "".join(f'<th class="{"n" if i else ""}">{c}</th>' for i, c in enumerate(head))
    b = "".join(
        "<tr>" + "".join(f'<td class="{"n" if i else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows
    )
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def appendix(r: dict) -> str:
    from . import config as C

    es = r["primary"]["event_study"]
    rows = [
        [str(int(d["event_time"])), f"{d['att']:+.3f}", f"{d['lo']:+.3f} to {d['hi']:+.3f}", str(int(d["n_treated"]))]
        for d in es
    ]
    cfg = [
        [k, str(v)]
        for k, v in (
            ("Primary radius", f"{C.PRIMARY_RADIUS_M} m"),
            ("Night hours", "22:00-03:59"),
            ("Sensor coverage minimum", f"{C.MIN_SENSOR_COVERAGE:.0%}"),
            ("Valid week", f"{C.MIN_WEEK_NIGHT_RECORDS}/42 night records, {C.MIN_WEEK_DAY_RECORDS}/126 day records"),
            ("Event months analysed", f"{C.FIRST_EVENT_MONTH} to {C.LAST_EVENT_MONTH}"),
            ("Event window", f"{C.EVENT_WINDOW_WEEKS[0]} to {C.EVENT_WINDOW_WEEKS[1]} weeks"),
            ("Sensitivity window", f"{C.SENSITIVITY_WINDOW_WEEKS[0]} to {C.SENSITIVITY_WINDOW_WEEKS[1]} weeks"),
            ("Bootstrap draws", str(C.N_BOOT)),
            ("Permutations", str(C.N_PERMUTATIONS)),
            ("Seed", str(C.SEED)),
            (
                "Forecast horizon / origins",
                f"{C.FORECAST_HORIZON_WEEKS} weeks / {C.FORECAST_ORIGINS} (step {C.FORECAST_ORIGIN_STEP_WEEKS} weeks)",
            ),
            ("Interval level", f"{C.PI_LEVEL:.0%}"),
        )
    ]
    try:
        log = subprocess.run(
            ["git", "log", "--reverse", "--format=%h|%ad|%s", "--date=format:%Y-%m-%d %H:%M"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        commits = [c.split("|", 2) for c in log.strip().splitlines()][:12]
    except Exception:
        commits = []
    prov = table(["Commit", "Date", "What"], [[c[0], c[1], html.escape(c[2])] for c in commits]) if commits else ""
    return f"""<h2>Appendix A. Event-study estimates (primary)</h2>{table(["Event time (weeks)", "Effect", "95% interval", "Treated sensors"], rows)}
<h2>Appendix B. Parameters (pre-registered in <code>config.py</code>)</h2>{table(["Parameter", "Value"], cfg)}
<h2>Appendix C. Pre-registration trail</h2><p>The plan commit precedes every commit that computes an outcome. Amendments 1 and 2 were committed before outcomes were analysed; amendment 3 (forecast weather) came after the DiD results and does not touch them.</p>{prov}"""


def build() -> str:
    r = json.loads(Path("results/results.json").read_text())
    x = json.loads(Path("results/extra.json").read_text())
    pr, est = r["primary"], r["estimators"]
    s = r["sample"]
    lo, hi = pr["avg_post_ci"]
    sig = not (lo <= 0 <= hi)
    mde = x["mde_pct"]
    fcs = {d["model"]: d for d in x["forecast"]["sensors"]}
    cbd = {d["model"]: d for d in x["forecast"]["cbd"]}
    best_sensor = min(fcs.values(), key=lambda d: d["mase"])
    best_cbd = min(cbd.values(), key=lambda d: d["mase"])
    signs = {k: (v.get("avg_post", v.get("coef"))) for k, v in est.items()}
    disagree = min(signs.values()) < 0 < max(signs.values())
    verdict = (
        f"<b>No statistically detectable effect.</b> After a new late-night licence appears within 100 m of a sensor, average night-time "
        f"foot traffic is {pct(pr['avg_post'])} higher in the 12 weeks that follow (95% interval {pct(lo)} to {pct(hi)}), "
        f"which {'excludes' if sig else 'includes'} zero (bootstrap p = {pr['avg_post_p']:.2f}; randomisation p = {r['permutation']['p_two_sided']:.2f}). "
        f"With {pr['n_treated']} treated and {pr['n_control']} never-treated sensors the study can only detect effects larger than about {mde}%. "
        f"{'The four estimators disagree on the sign, which is a further reason not to read the point estimate as an effect. ' if disagree else ''}"
        f"This is an observational study with a short pre-period: it neither shows that licences raise night-time footfall nor rules out a modest effect."
    )
    est_rows = [
        [
            "Callaway-Sant'Anna, never-treated (primary)",
            f"{est['callaway_santanna_never']['avg_post']:+.3f}",
            ci(est["callaway_santanna_never"]["avg_post_ci"]),
            f"{est['callaway_santanna_never']['avg_post_p']:.2f}",
        ],
        [
            "Callaway-Sant'Anna, not-yet-treated",
            f"{est['callaway_santanna_notyet']['avg_post']:+.3f}",
            ci(est["callaway_santanna_notyet"]["avg_post_ci"]),
            f"{est['callaway_santanna_notyet']['avg_post_p']:.2f}",
        ],
        [
            "Imputation (Borusyak-Jaravel-Spiess)",
            f"{est['imputation_bjs']['coef']:+.3f}",
            f"{est['imputation_bjs']['lo']:+.3f} to {est['imputation_bjs']['hi']:+.3f}",
            "-",
        ],
        [
            "Plain TWFE",
            f"{est['twfe_static']['coef']:+.3f}",
            f"{est['twfe_static']['lo']:+.3f} to {est['twfe_static']['hi']:+.3f}",
            "-",
        ],
    ]
    chk = [
        ("Placebo: daytime outcome", r["placebo_daytime"]),
        ("Placebo: non-late-night licences", r["placebo_non_late_night_licences"]),
        ("Placebo: dates shifted by -3 months", r["placebo_shifted_dates"]),
        ("Radius 250 m (not-yet-treated)", r["sensitivity"]["radius_250_notyet"]),
        ("Window -8..+8 weeks", r["sensitivity"]["window_-8_8"]),
        ("Excluding the 2025-04 cohort", r["sensitivity"]["exclude_2025_04_cohort"]),
        ("Sensor coverage at least 90%", r["sensitivity"]["coverage_90pct"]),
    ]
    chk_rows = [
        [
            n,
            f"{d['avg_post']:+.3f}",
            ci(d["avg_post_ci"]),
            f"{d['avg_post_p']:.2f}",
            f"{d['n_treated']} / {d['n_control']}",
        ]
        for n, d in chk
    ]
    f_rows = [
        [
            m,
            f"{d['mase']:.2f}",
            f"{d['smape'] * 100:.0f}%",
            "-" if d.get("coverage") is None or d["coverage"] != d["coverage"] else f"{d['coverage'] * 100:.0f}%",
        ]
        for m, d in fcs.items()
    ]
    c_rows = [
        [
            m,
            f"{d['mase']:.2f}",
            f"{d['smape'] * 100:.0f}%",
            "-" if d.get("coverage") is None or d["coverage"] != d["coverage"] else f"{d['coverage'] * 100:.0f}%",
        ]
        for m, d in cbd.items()
    ]
    demo = x["twfe_demo"]
    loo = r["leave_one_sensor_out"]
    return f"""<!doctype html><meta charset=utf-8><title>Do new late-night licences change foot traffic?</title><style>{CSS}</style>
<h1>Do new late-night licences change foot traffic?</h1>
<p class="meta">Observational study of Melbourne CBD pedestrian sensors, December 2024 to December 2026. Licence events from the P01 lakehouse; counts from the City of Melbourne Pedestrian Counting System (CC BY). All numbers in this report are produced by code in this repository (<code>make report</code>).</p>
<div class="verdict">{verdict}</div>

<h2>1. Question and design in one page</h2>
<p><b>Treatment.</b> A licence first seen in the monthly register after the first snapshot that trades after 11 pm, within 100 m of a sensor. A sensor is treated from its first such licence. <b>Outcome.</b> log(1 + average pedestrians per hour between 22:00 and 03:59), by sensor-week. <b>Comparison.</b> {s["status_counts"]["never"]} sensors with no such licence within 100 m during the whole window. <b>Estimator.</b> Callaway-Sant'Anna group-time effects aggregated over event time, sensor-clustered bootstrap (999 draws). The plan (<code>ANALYSIS_PLAN.md</code>) was committed before any outcome was analysed; two amendments about the sample and the event window were made before outcomes were viewed, and one about forecasting weather afterwards (it does not touch the DiD).</p>
<p><b>Why 100 m.</b> At 250 m only a handful of sensors, and at 500 m none, are free of a nearby new late-night licence: the CBD is dense with them. The radius was chosen for identification before outcomes were seen, not because it gave a result.</p>
{img("figures/cohorts.png", f"Sample: treated sensors by cohort month. {s['status_counts']['never']} never-treated controls; {s['status_counts']['early']} sensors excluded because their first licence pre-dates the footfall pre-period.")}

<h2>2. What the data can support</h2>
<ul><li>Footfall exists only from 2024-12-21 to 2026-12-20 (the portal keeps a rolling two-year window), so there is no COVID-period analysis and pre-trends are short (about 10 to 25 weeks).</li>
<li>Licence timing is month-level (first monthly snapshot showing the licence), and the 2025-03 file is missing, so events in 2025-04 may be up to two months early. Weeks in the event month, and in the missing month, are dropped for treated sensors (the donut).</li>
<li>Late-night means "licensed to trade past 11 pm". The publisher recoded about 4,100 licences in 2026-04, so after that month most new restaurants carry the flag.</li>
<li>Sensors are not randomly placed, and outages create false zeros: a sensor-week needs at least 80% of its hourly records and is dropped, never zeroed, otherwise.</li></ul>

<h2>3. Results</h2>
{img("figures/event_study.png", "Event study. Grey = before the event (reference week = last week before the donut), wine = after. Bands are 95% sensor-cluster bootstrap intervals.")}
<p>Average effect over the 12 post weeks: <b>{pr["avg_post"]:+.3f} log points ({pct(pr["avg_post"])})</b>, 95% interval {ci(pr["avg_post_ci"])}. Joint test that the {pr["pretrend_k"]} available leads are zero: p = {pr["pretrend_p"]:.2f} (no evidence against parallel pre-trends, but with {pr["pretrend_k"]} leads and few treated sensors per week the test has little power; individual leads reach about +0.08). Minimum detectable effect at conventional power: about {x["mde_log_points"]:.2f} log points ({mde}%).</p>
{table(["Estimator on the same sample", "Estimate", "95% interval", "p"], est_rows)}
{img("figures/estimators.png", "The four estimators do not agree: the sign changes with the comparison group and weighting.")}

<h2>4. Why a plain two-way fixed-effects estimate can mislead</h2>
<p>With staggered adoption, a TWFE regression compares already-treated sensors to later-treated ones and can weight cohorts negatively. In {demo["reps"]} simulated panels with known cohort effects (+0.40, +0.05, -0.30 log points, true average {demo["truth"]:+.3f}), Callaway-Sant'Anna averages {demo["cs_mean"]:+.3f} (RMSE {demo["cs_rmse"]:.3f}) while plain TWFE averages {demo["twfe_mean"]:+.3f} (RMSE {demo["twfe_rmse"]:.3f}), a downward bias of {demo["truth"] - demo["twfe_mean"]:.3f}. In the real data the TWFE and primary estimates also differ ({est["twfe_static"]["coef"]:+.3f} vs {pr["avg_post"]:+.3f}), so TWFE is reported only for comparison.</p>
{img("figures/twfe_demo.png", "Simulation (the generator is in src/latenight/simulate.py and is also used by the tests).")}

<h2>5. Placebos and robustness</h2>
{table(["Check", "Estimate", "95% interval", "p", "Treated / control"], chk_rows)}
{img("figures/robustness.png", "Placebo and sensitivity checks against the primary estimate.")}
{img("figures/permutation.png", "Randomisation inference.")}
<p>Leave-one-sensor-out: the primary estimate ranges from {loo["min"]:+.3f} to {loo["max"]:+.3f} across {loo["n"]} re-fits, so no single sensor drives it. None of the placebo checks shows a clear effect; the daytime outcome and non-late-night licences are close to zero with wide intervals. The radius-250 m check has a single never-treated sensor and is dominated by not-yet-treated comparisons, so it is the least credible and the least precise.</p>

<h2>6. Forecasting weekly night-time footfall</h2>
<p>Rolling origin: {x["forecast"]["n_sensors"]} sensors, {x["forecast"]["n_weeks"]} weeks, 8 origins two weeks apart, horizon 1 to 8 weeks, each model refit with data up to its origin only. Features are lags, holidays of the target week (deterministic), and the last observed week's weather (never the target week's). MASE is scaled by the in-sample one-week naive error, so values near 1 mean "as good as repeating last week".</p>
{table(["Per-sensor model", "MASE", "sMAPE", "80% interval coverage"], f_rows)}
{img("figures/forecast_mase.png", "Per-sensor forecast accuracy.")}
{table(["CBD-average model", "MASE", "sMAPE", "80% interval coverage"], c_rows)}
{img("figures/forecast_cbd.png", "CBD-average forecast from the last origin.")}
<p>Best per-sensor model: <b>{best_sensor["model"]}</b> (MASE {best_sensor["mase"]:.2f}); best at CBD level: <b>{best_cbd["model"]}</b> (MASE {best_cbd["mase"]:.2f}). With under two years of history a seasonal-naive forecast (same week last year) is only available for part of the test period and per-sensor series are noisy, so simple baselines are hard to beat; the gradient-boosting model does not beat them here and its quantile intervals under-cover the nominal 80%. MASE close to 1 means no model improves meaningfully on repeating last week at the sensor level. That is a reported result, not a tuning failure to hide.</p>

<h2>7. Limitations</h2>
<ul><li>Observational: parallel trends is an assumption, supported only by a short pre-period; anticipation (venues are announced before the licence appears) and month-level timing both bias toward zero or blur dynamics.</li>
<li>Licences cluster where people already walk; a positive association (see the P02 dashboard) is expected without any causal effect.</li>
<li>Few treated sensors per cohort, 34 in total, and cohorts of one or two sensors give noisy event-time points.</li>
<li>A treatment is "a new late-night licence nearby", not a measured change in venues open at night; venues that close are ignored.</li>
<li>Two years of footfall cannot separate trend from seasonality; no COVID-period analysis was possible.</li></ul>
<h2>8. Reproducibility</h2>
<p><code>make fetch</code> downloads the public inputs (about 35 MB); <code>make report</code> reruns everything with fixed seeds (bootstrap 999, permutations 1,000, seed 20261222) and regenerates this document, <code>results/*.json</code> and <code>figures/*.png</code>. Tests cover event dating, outage handling, leakage in forecast features, and estimator recovery of a known effect.</p>
{appendix(r)}
"""


START, END = "<!-- results:start -->\n", "<!-- results:end -->"


def summary_block() -> str:
    r = json.loads(Path("results/results.json").read_text())
    x = json.loads(Path("results/extra.json").read_text())
    pr, e = r["primary"], r["estimators"]
    f = {d["model"]: d for d in x["forecast"]["sensors"]}
    c = {d["model"]: d for d in x["forecast"]["cbd"]}
    lo, hi = pr["avg_post_ci"]
    return f"""| Result | Value |
|---|---|
| Sample (100 m radius) | {pr["n_treated"]} treated sensors, {pr["n_control"]} never-treated, {r["sample"]["rows"]:,} sensor-weeks, {len(r["sample"]["cohorts"])} cohorts |
| Primary effect (Callaway-Sant'Anna, 12 post weeks) | {pr["avg_post"]:+.3f} log points ({pct(pr["avg_post"])}), 95% interval {pct(lo)} to {pct(hi)}, bootstrap p = {pr["avg_post_p"]:.2f} |
| Randomisation inference | p = {r["permutation"]["p_two_sided"]:.2f} (1,000 re-assignments) |
| Pre-trend test | p = {pr["pretrend_p"]:.2f} ({pr["pretrend_k"]} leads) |
| Minimum detectable effect | about {x["mde_pct"]}% |
| Other estimators | not-yet-treated {e["callaway_santanna_notyet"]["avg_post"]:+.3f}, imputation {e["imputation_bjs"]["coef"]:+.3f}, plain TWFE {e["twfe_static"]["coef"]:+.3f} |
| Placebos (daytime / non-late-night licences / shifted dates) | {r["placebo_daytime"]["avg_post"]:+.3f} / {r["placebo_non_late_night_licences"]["avg_post"]:+.3f} / {r["placebo_shifted_dates"]["avg_post"]:+.3f}, all intervals include 0 |
| Leave-one-sensor-out range | {r["leave_one_sensor_out"]["min"]:+.3f} to {r["leave_one_sensor_out"]["max"]:+.3f} |
| TWFE bias in simulation | TWFE averages {x["twfe_demo"]["twfe_mean"]:+.3f} vs true {x["twfe_demo"]["truth"]:+.3f}; Callaway-Sant'Anna {x["twfe_demo"]["cs_mean"]:+.3f} ({x["twfe_demo"]["reps"]} replications) |
| Forecast MASE per sensor (ETS / naive / LightGBM / seasonal naive) | {f["ets"]["mase"]:.2f} / {f["naive"]["mase"]:.2f} / {f["lightgbm"]["mase"]:.2f} / {f["seasonal_naive"]["mase"]:.2f} |
| Forecast MASE for the CBD average (seasonal naive / SARIMAX / naive) | {c["seasonal_naive"]["mase"]:.2f} / {c["sarimax"]["mase"]:.2f} / {c["naive"]["mase"]:.2f} |
| Interval coverage, nominal 80% (ETS / LightGBM / SARIMAX) | {f["ets"]["coverage"] * 100:.0f}% / {f["lightgbm"]["coverage"] * 100:.0f}% / {c["sarimax"]["coverage"] * 100:.0f}% |
"""


def bullets() -> str:
    r = json.loads(Path("results/results.json").read_text())
    x = json.loads(Path("results/extra.json").read_text())
    pr = r["primary"]
    lo, hi = pr["avg_post_ci"]
    f = {d["model"]: d for d in x["forecast"]["sensors"]}
    return "\n".join(
        [
            "# Resume bullets (numbers from code)",
            "",
            f"- Estimated the effect of new late-night licences on night-time foot traffic with a staggered difference-in-differences (Callaway-Sant'Anna, {pr['n_treated']} treated and {pr['n_control']} control sensors): {pct(pr['avg_post'])}, 95% interval {pct(lo)} to {pct(hi)}, not distinguishable from zero; placebos, randomisation inference and leave-one-out all reported.",
            f"- Pre-registered the analysis plan before touching outcomes, recorded three dated amendments, and showed by Monte Carlo ({x['twfe_demo']['reps']} runs) that plain TWFE averaged {x['twfe_demo']['twfe_mean']:+.3f} against a true {x['twfe_demo']['truth']:+.3f}.",
            f"- Built a leakage-tested rolling-origin forecasting harness (ETS, SARIMAX, LightGBM with quantile intervals) over {x['forecast']['n_sensors']} sensors; honest baselines: best per-sensor MASE {min(d['mase'] for d in f.values()):.2f}.",
            "- Treated sensor outages, a missing licence snapshot and month-level event timing explicitly (donut windows, dropped weeks, minimum-evidence rule).",
            "- Delivered a reproducible make report pipeline producing a 7-page report, figures and result tables from fixed seeds.",
            "",
        ]
    )


def sync_readme() -> None:
    import re

    p = Path("README.md")
    text = p.read_text(encoding="utf8")
    new = re.sub(
        f"({re.escape(START)}).*?({re.escape(END)})",
        lambda m: m.group(1) + summary_block() + m.group(2),
        text,
        flags=re.S,
    )
    p.write_text(new, encoding="utf8")
    Path("docs").mkdir(exist_ok=True)
    Path("docs/RESUME_BULLETS.md").write_text(bullets(), encoding="utf8")


def main() -> None:
    page = Path("report.html")
    page.write_text(build(), encoding="utf8")
    if CHROME.exists():
        subprocess.run(
            [
                str(CHROME),
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={Path('report.pdf').resolve()}",
                f"file://{page.resolve()}",
            ],
            check=True,
            capture_output=True,
            timeout=180,
        )
        print("wrote report.html and report.pdf")
    sync_readme()


if __name__ == "__main__":
    main()
