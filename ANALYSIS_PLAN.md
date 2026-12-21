# Analysis plan (pre-registration)

Written and committed **before any footfall count value was analysed**. What was looked at beforehand: the licence events, sensor
locations, the number of hourly records per sensor (a data-quality check) and the exposure counts below. Parameters live in
`src/latenight/config.py`; any later change is recorded in the "Amendments" section with a date and the reason.

## Question
Is a new late-night licence near a pedestrian sensor followed by a change in night-time foot traffic at that sensor?
Secondary: how well can weekly night-time foot traffic be forecast?

## Data and what it can support
- Footfall: City of Melbourne hourly counts, **2024-12-21 to 2026-12-20 only** (the portal keeps a rolling two-year window).
  There is no earlier history on the portal, so a COVID-period analysis, multi-year seasonality and long pre-trends are impossible.
- Licences: P01 gold. **Treatment events** = licences first seen after the first snapshot (not left-censored, not a returning
  licence, not the 2022-11 re-issue wave) whose first version trades after 11 pm (`trades_after_11pm`). Note: since the publisher's
  2026-04 recode this flag covers most new restaurants (trading to 1am), so "late-night" mostly means "licensed to trade past 11 pm".
- Event month is the first monthly snapshot showing the licence. The true opening can be up to a month earlier. For events after an
  unobserved snapshot (2025-03 has no file) timing is uncertain by up to two months.

## Exposure counts seen before freezing the plan (no outcomes)
Window events 2025-03..2026-10: 1,252 of 2,865 late-night openings (1,555 earlier events cannot be analysed: no footfall before 2024-12).
86 of 134 active sensors have at least 80% of their hourly records. Within each radius:

| Radius | sensors with an event nearby | sensors with none (candidate never-treated) |
|---|---|---|
| 100 m | 55 | 31 |
| 250 m | 82 | 4 |
| 500 m | 86 | 0 |

**Consequence (decided now, for identification, not from outcomes):** the primary radius is **100 m**. At 250 m only 4 sensors are
never treated and at 500 m none, so those radii rely on not-yet-treated comparisons and are secondary. At 100 m the first events
cluster in 2025-04 (10 sensors), 2025-05 (9) and 2025-12 (10), plus 16 more sensors across 11 other months. The 2025-04 cohort is
partly an artefact of the missing 2025-03 file (timing uncertain), handled by the donut rule and a sensitivity analysis.

## Unit, outcome, sample
- Unit: sensor x ISO week (Monday start), complete weeks from 2024-12-23 to 2026-12-13.
- Primary outcome: log(1 + mean pedestrians per hour between 22:00 and 03:59). Control outcome: the same for the other 18 hours.
- A sensor-week is valid only with at least 34 of 42 night-hour records (101 of 126 day-hour records). Invalid weeks are missing, never
  zero. A week where the sensor's night and day totals are both exactly zero is also treated as an outage.
- Sensors must have at least 80% of the window's hourly records.

## Treatment and design
- A sensor is treated from its **first** event within R metres; treatment is absorbing. Cohort = event month.
- Donut: weeks in the event month, and for events following an unobserved snapshot also the unobserved month, are dropped for treated
  sensors; the post period starts the week after. This protects against month-resolution timing error.
- Estimators (all with sensor and week fixed effects, standard errors clustered by sensor):
  1. **Primary: Sun-Abraham** interaction-weighted event study (`pyfixest` `sunab`), never-treated sensors as controls, event window
     -8..+12 weeks (reference -1). Headline estimate = average post-period ATT, with a 95% CI.
  2. Imputation estimator (`did2s`, Gardner) as a robustness check; it also works with not-yet-treated controls.
  3. Plain two-way fixed effects (TWFE) for comparison; with staggered adoption it can put negative weight on some comparisons, so it
     is reported but not relied on.
- Pre-trend check: joint Wald test that the leads -8..-2 are zero; the event-study plot is shown whatever the result. The effect is
  called "causal" only if the pre-trend test does not reject and the placebo checks below pass; even then the assumption (parallel
  trends, no anticipation, month-level timing) is stated.
- **Minimum evidence rule:** if fewer than about 10 treated sensors survive the filters, results are labelled descriptive only.
- Multiple testing: one primary hypothesis (R = 100 m, night outcome, Sun-Abraham, average post ATT). Everything else is secondary
  and reported with its multiplicity; no result is selected after the fact.

## Placebo and robustness (all pre-specified)
1. Daytime outcome with the same treatment (expect no night-time-specific effect; new venues may still add daytime traffic).
2. Placebo treatment: new licences within 100 m that are **not** late-night, against sensors with none.
3. Shifted event dates: event month minus 3 months, estimated on pre-treatment data only (expect zero).
4. Randomisation inference: 1,000 random re-assignments of treatment months across eligible sensors (seed 20261222); report the share of
   draws with an effect at least as large as the observed one.
5. Sensitivity: radius 250 m (imputation estimator); window -4..+8; excluding the 2025-04 cohort; coverage threshold 90%;
   leave-one-sensor-out for the primary estimate (range reported).
Not possible and not attempted: COVID-period split (no data), event-date shifts beyond the available pre-period.

## Controls and context
Week fixed effects absorb weather, holidays and citywide shocks for the DiD. Daily temperature and rainfall (Open-Meteo archive, CC BY 4.0)
and Victorian public holidays (`holidays` package) enter the **forecasting** models as regressors.

## Forecasting component
- Targets: weekly mean night-time pedestrians per hour for (a) the CBD total (average over valid sensors) and (b) each sensor.
- Rolling-origin evaluation, 8 origins stepping 2 weeks back from the end, horizon 1-8 weeks, models fitted using data up to each origin only.
- Models: seasonal naive (52 weeks where available, else last value), naive, ETS (statsmodels), SARIMAX with Fourier terms plus holiday and
  weather regressors (CBD total only), gradient boosting (LightGBM) on lags and calendar/holiday/weather features, with 10%/90% quantile
  models for an 80% prediction interval.
- Metrics: MASE (scaled by the in-sample one-week naive error), sMAPE, and empirical coverage of the 80% intervals. No future information:
  features at an origin use only data up to that origin (a unit test checks this).

## Deliverables
`make report` builds the report (HTML and PDF, 6-10 pages), event-study and forecast figures and result tables from code; tests cover data
preparation (no leakage, correct event dating, outage handling).

## Amendments
**Amendment 1 (2026-12-22, before any outcome value was analysed).** The exposure table above counted sensors using raw hourly
record coverage and counted every sensor with any event within the radius. Building the panel with the pre-registered week-validity
rule (at least 80% of weeks valid) leaves 71 usable sensors, and sensors with an event within the radius *before* 2025-03 (16 at 100 m)
have no usable pre-period and are excluded from both groups (status `early`). The resulting primary sample is **34 treated and 21
never-treated sensors** (cohorts: 2025-04 4, 2025-05 5, 2025-06 3, 2025-07 1, 2025-08 1, 2025-09 4, 2025-11 1, 2025-12 7, 2026-01 1,
2026-02 3, 2026-07 2, 2026-10 2). This is above the 10-treated-sensor minimum. No design choice was changed; only the counts were
corrected. Outcome values (footfall levels or trends) had not been viewed.

**Amendment 2 (2026-12-22, before any outcome value was analysed).** The plan set the event window to -8..+12 weeks relative to the
first post week. With the donut (event month, plus the unobserved month after a missing snapshot) the weeks -8..-1 are partly or wholly
dropped for the 2025-04 and 2025-05 cohorts, so the pre-trend test would have almost no leads. Changes: (1) the estimation window is
**-16..+12 weeks** relative to the first post week; (2) the reference for each cohort is its **last pre-donut week** (its `base` week,
not week -1), and the event-study plot shows the donut as a gap; (3) the pre-trend test uses all available leads before the base week
within -16..; (4) the sensitivity window becomes -8..+8. Estimator detail: the primary estimator is the Callaway-Sant'Anna
group-time estimator with never-treated controls (aggregated to event time and to an average post effect, sensor-clustered bootstrap,
999 draws), because it handles missing sensor-weeks and varying bases transparently; Sun-Abraham via a saturated regression
is replaced by it (the brief allows either). The imputation estimator (did2s), not-yet-treated Callaway-Sant'Anna and TWFE remain as
robustness checks. Everything else is unchanged.

**Amendment 3 (2026-12-22, after the DiD results were computed; affects the forecasting component only, not the DiD).** Weather in a
forecast must be known at the forecast origin, so weather enters the forecasting models only as the **last observed week's** temperature
and rainfall (lagged), never as the realised value of the target week. Holidays are deterministic and known in advance. The DiD results were
not changed by this amendment. Also reported (not pre-specified, derived from the primary standard error): the minimum detectable effect.
