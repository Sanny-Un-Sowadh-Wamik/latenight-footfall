# Decisions

## ADR-001: Primary radius 100 m, chosen for identification (2026-12-22)
Exposure counts (before any outcome was looked at) showed that at 250 m 4 usable sensors and at 500 m none had no new late-night licence nearby.
A never-treated comparison group therefore exists only at 100 m. Recorded in ANALYSIS_PLAN.md before outcomes.

## ADR-002: Callaway-Sant'Anna instead of a saturated Sun-Abraham regression (2026-12-22)
pyfixest's saturated event study is beta and drops hundreds of collinear terms on this unbalanced panel; its `did2s` also failed with dropped singletons.
The group-time estimator is transparent, handles missing sensor-weeks and cohort-specific base weeks, and is validated against simulations (tests/test_estimators.py).
Imputation (BJS), not-yet-treated and TWFE are reported as comparisons. Amendment 2.

## ADR-003: Donut around the event month and the missing 2025-03 snapshot (2026-12-22)
Event month is the first monthly snapshot showing the licence, so the true opening is within that month, or earlier if the previous snapshot is missing.

## ADR-004: Honest reporting of weak results (2026-12-22)
Primary interval includes zero, estimators disagree, forecasts do not beat naive baselines per sensor, LightGBM intervals under-cover. The report states each as found.
LightGBM was tried with raw features, ratio features and a residual formulation (exploratory, 12-sensor check); none beat the baselines, and the
reported version is the regularised residual model.

## ADR-005: Weather enters forecasts only as last observed week (2026-12-22)
Realised future weather is not known at the origin; using it would leak. Holidays are deterministic. Amendment 3.
