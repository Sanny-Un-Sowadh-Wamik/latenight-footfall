"""Data preparation: outage handling, event dating, treatment assignment, donut."""

from pathlib import Path

import numpy as np
import pandas as pd

from latenight import config as C
from latenight import panel as P


def hourly_csv(path: Path, sensor: int, weeks: dict[int, str]) -> list[tuple]:
    """weeks: {week_offset: 'full' | 'short' | 'zeros'}; returns rows (sensor, date, hour, count)."""
    rows = []
    start = pd.Timestamp(P.FIRST_WEEK)
    for off, kind in weeks.items():
        for d in range(7):
            day = start + pd.Timedelta(days=7 * off + d)
            for h in range(24):
                if kind == "short" and h in C.NIGHT_HOURS and d >= 2:
                    continue  # leaves 12 of 42 night records
                n = 0 if kind == "zeros" else (100 if h in C.NIGHT_HOURS else 300)
                rows.append((sensor, day.strftime("%Y-%m-%d"), h, n))
    return rows


def write(tmp_path: Path, rows: list[tuple]) -> Path:
    p = tmp_path / "ped.csv"
    p.write_text("location_id;sensing_date;hourday;pedestriancount\n" + "\n".join(";".join(map(str, r)) for r in rows))
    return p


def test_outage_and_short_weeks_are_missing_not_zero(tmp_path: Path):
    rows = hourly_csv(tmp_path, 1, {0: "full", 1: "short", 2: "zeros", 3: "full"})
    w = P.weekly_panel(write(tmp_path, rows)).set_index("week")["night_mean"]
    mon = [pd.Timestamp(P.FIRST_WEEK) + pd.Timedelta(days=7 * k) for k in range(4)]
    assert w[mon[0]] == 100 and w[mon[3]] == 100
    assert np.isnan(w[mon[1]]), "a week with too few night records must be missing"
    assert np.isnan(w[mon[2]]), "an all-zero week is an outage, not a quiet week"


def test_donut_covers_event_month_and_the_missing_snapshot_before_it():
    lo, hi = P.donut_interval("2025-04")
    assert lo == pd.Timestamp("2025-03-01") and hi == pd.Timestamp("2025-05-01")  # 2025-03 has no file
    lo, hi = P.donut_interval("2025-06")
    assert lo == pd.Timestamp("2025-06-01") and hi == pd.Timestamp("2025-07-01")


def test_estimation_frame_drops_donut_weeks_and_sets_cohort_and_base():
    weeks = pd.date_range(P.FIRST_WEEK, periods=40, freq="7D")
    panel = pd.DataFrame([{"sensor": s, "week": w, "y_night": 1.0, "y_day": 1.0} for s in (1, 2) for w in weeks])
    assign = pd.DataFrame(
        [
            {"sensor": 1, "cohort_month": "2025-06", "status": "treated"},
            {"sensor": 2, "cohort_month": None, "status": "never"},
        ]
    )
    df = P.build_estimation_frame(panel, assign, "y_night")
    t = df[df.sensor == 1]
    lo, hi = P.donut_interval("2025-06")
    assert not ((t.week >= lo) & (t.week < P.first_monday_on_or_after(hi))).any()
    g = int(t["g"].iloc[0])
    assert pd.Timestamp(P.FIRST_WEEK) + pd.Timedelta(weeks=g) == P.first_monday_on_or_after(hi)
    assert int(t["base"].iloc[0]) == int((lo - pd.Timestamp(P.FIRST_WEEK)).days // 7) - 1
    assert t.loc[t.wk < g, "treated_now"].eq(0).all() and t.loc[t.wk >= g, "treated_now"].eq(1).all()
    assert (df[df.sensor == 2]["g"] == 0).all()


def test_assignment_uses_first_event_and_excludes_early_and_late_treated():
    sens = pd.DataFrame(
        {"location_id": [1, 2, 3, 4], "latitude": [-37.8] * 4, "longitude": [144.96, 144.964, 144.98, 145.1]}
    )
    ev = pd.DataFrame(
        {
            "event_month": ["2025-06", "2025-02", "2026-12", "2025-09"],
            "latitude": [-37.8] * 4,
            "longitude": [144.96, 144.964, 144.98, 144.96],
        }
    )
    a = P.assign_treatment(100, ev, sens, {1, 2, 3, 4}).set_index("sensor")["status"].to_dict()
    # sensor 1: events at 2025-06 and 2025-09 -> first is 2025-06 (treated); sensor 2: 2025-02 -> early (no pre-period)
    assert a == {1: "treated", 2: "early", 3: "late", 4: "never"}
