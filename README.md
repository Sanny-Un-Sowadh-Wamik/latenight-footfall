# Do new late-night licences change foot traffic?

An observational study with honest uncertainty: do Melbourne CBD pedestrian sensors record different night-time foot traffic after a
new licence that allows trading past 11 pm appears nearby? Staggered difference-in-differences with an event-study plot, placebo and
randomisation checks, plus a rolling-origin forecasting component. Licence events come from the
[P01 lakehouse](https://github.com/Sanny-Un-Sowadh-Wamik/liquor-licence-lakehouse); footfall from the City of Melbourne Pedestrian Counting System.

> **Finding.** No statistically detectable effect. The point estimate is positive and small, the interval includes zero, the
> estimators disagree on the sign, and the study can only detect effects above about 10%. It neither shows that late-night licences
> raise night-time footfall nor rules out a modest effect. Read the [report](report.pdf) for the design and the limits.

## Results

<!-- results:start -->
| Result | Value |
|---|---|
| Sample (100 m radius) | 34 treated sensors, 21 never-treated, 5,388 sensor-weeks, 12 cohorts |
| Primary effect (Callaway-Sant'Anna, 12 post weeks) | +0.055 log points (+5.7%), 95% interval -0.5% to +13.1%, bootstrap p = 0.11 |
| Randomisation inference | p = 0.26 (1,000 re-assignments) |
| Pre-trend test | p = 0.42 (5 leads) |
| Minimum detectable effect | about 10.0% |
| Other estimators | not-yet-treated +0.045, imputation -0.014, plain TWFE -0.042 |
| Placebos (daytime / non-late-night licences / shifted dates) | -0.015 / -0.033 / -0.023, all intervals include 0 |
| Leave-one-sensor-out range | +0.042 to +0.065 |
| TWFE bias in simulation | TWFE averages +0.022 vs true +0.056; Callaway-Sant'Anna +0.058 (200 replications) |
| Forecast MASE per sensor (ETS / naive / LightGBM / seasonal naive) | 1.02 / 1.08 / 1.20 / 1.44 |
| Forecast MASE for the CBD average (seasonal naive / SARIMAX / naive) | 0.83 / 0.93 / 1.04 |
| Interval coverage, nominal 80% (ETS / LightGBM / SARIMAX) | 89% / 69% / 88% |
<!-- results:end -->

Everything in this table is read from `results/*.json` by `make report`; a test fails if the README drifts from them.

![Event study](figures/event_study.png)

## What makes it credible

- **Pre-registered.** [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md) was committed before any footfall value was analysed. Two amendments (sample
  counts, event window) were committed before outcomes were viewed; one (forecast weather) came after the DiD, is labelled as such and
  does not touch it. The git history is the audit trail (report appendix C).
- **Identification first.** The primary radius (100 m) was fixed because at 250 m and 500 m almost no sensor is free of a nearby new
  late-night licence, so a never-treated comparison group does not exist there.
- **Modern estimator, validated.** Callaway-Sant'Anna with a sensor-clustered bootstrap, tested against simulations with a known effect;
  plain TWFE is shown to be biased in the same simulation (200 replications).
- **Messy-data handling.** Sensor outages are missing weeks (never zeros); a missing licence snapshot and month-level timing are handled
  with a donut window; leakage in forecast features has unit tests.
- **Minimum-evidence rule.** With fewer than about 10 treated sensors the study would be labelled descriptive. It has 34.

## Run it

```bash
make setup      # uv sync
make fetch      # footfall (35 MB) and weather (public, CC BY)
make report     # analysis, forecasts, figures, report.html / report.pdf (about 3 minutes)
make test lint typecheck
```
Needs the P01 gold Parquet (`P01_GOLD_DIR`, built by the [lakehouse project](https://github.com/Sanny-Un-Sowadh-Wamik/liquor-licence-lakehouse)).

## Limitations

Two years of footfall only (portal rolling window), so short pre-trends and no COVID-period analysis; month-level licence timing and one
missing monthly snapshot; "late-night" mostly means "licensed past 11 pm" after the publisher's 2026-04 recode; sensors are not randomly
placed; 34 treated sensors in 12 cohorts; no causal claim is made.

## Next

Longer footfall history (a different source with a compatible licence), venue-level opening-hours data instead of licence events, and
a synthetic-control comparison for the largest cohorts.

Code: MIT. Data: see [DATA_SOURCES.md](DATA_SOURCES.md).
