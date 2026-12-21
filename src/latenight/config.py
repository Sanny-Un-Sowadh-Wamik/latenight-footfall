"""Pre-registered parameters. ANALYSIS_PLAN.md was committed before any outcome (footfall count) was analysed;
change a value here only together with a dated amendment in the plan."""

from __future__ import annotations

PRIMARY_RADIUS_M = 100
SECONDARY_RADII_M = (250, 500)
NIGHT_HOURS = (22, 23, 0, 1, 2, 3)
DAY_HOURS = tuple(h for h in range(24) if h not in NIGHT_HOURS)
MIN_SENSOR_COVERAGE = 0.80  # share of the 2-year window's hourly records a sensor must have
MIN_WEEK_NIGHT_RECORDS = 34  # of 42 night-hour records in a week (80%)
MIN_WEEK_DAY_RECORDS = 101  # of 126 day-hour records in a week (80%)
FIRST_EVENT_MONTH = "2025-03"  # earliest event with at least ~10 pre-weeks of footfall
LAST_EVENT_MONTH = "2026-10"  # latest event with at least ~8 post-weeks
DONUT_AFTER_GAP_MONTHS = (
    "2025-03",
    "2024-05",
)  # unobserved snapshot months: drop the gap month and the month after
EVENT_WINDOW_WEEKS = (-16, 12)  # amendment 2 (was -8..12)
SENSITIVITY_WINDOW_WEEKS = (-8, 8)  # amendment 2 (was -4..8)
N_BOOT = 999
PLACEBO_SHIFT_MONTHS = -3
N_PERMUTATIONS = 1000
SEED = 20261222
FORECAST_HORIZON_WEEKS = 8
FORECAST_ORIGINS = 8
FORECAST_ORIGIN_STEP_WEEKS = 2
PI_LEVEL = 0.8
WEATHER_POINT = (-37.8136, 144.9631)
