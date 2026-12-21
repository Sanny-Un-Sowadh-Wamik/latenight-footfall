"""Sensor-week panel from the hourly counts, with outage handling and treatment timing."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import config as C
from .exposure import DATA, late_night_openings, sensors
from .geo import haversine_matrix

WINDOW_START, WINDOW_END = date(2024, 12, 21), date(2026, 12, 20)
FIRST_WEEK = date(2024, 12, 23)  # first Monday inside the window
LAST_WEEK = date(2026, 12, 14)  # last Monday whose Sunday is inside the window


def weekly_panel(path: Path = DATA / "ped_hourly.csv") -> pd.DataFrame:
    """One row per sensor-week with night/day means and validity flags.

    Weeks with too few hourly records are missing (never zero); a week with exactly zero night and day totals
    is treated as an outage.
    """
    night = ",".join(map(str, C.NIGHT_HOURS))
    df = duckdb.sql(f"""
      select cast(location_id as int) as sensor, date_trunc('week', cast(sensing_date as date))::date as week,
        count(*) filter (where hourday in ({night})) night_n,
        sum(pedestriancount) filter (where hourday in ({night})) night_sum,
        count(*) filter (where hourday not in ({night})) day_n,
        sum(pedestriancount) filter (where hourday not in ({night})) day_sum
      from read_csv('{path}', header=true, delim=';', auto_detect=true)
      where cast(sensing_date as date) between date '{FIRST_WEEK}' and date '{LAST_WEEK + timedelta(days=6)}'
      group by 1, 2""").df()
    df["week"] = pd.to_datetime(df["week"])
    ok_night = df["night_n"] >= C.MIN_WEEK_NIGHT_RECORDS
    ok_day = df["day_n"] >= C.MIN_WEEK_DAY_RECORDS
    outage = (df["night_sum"].fillna(0) == 0) & (df["day_sum"].fillna(0) == 0)
    df["night_mean"] = np.where(ok_night & ~outage, df["night_sum"] / df["night_n"], np.nan)
    df["day_mean"] = np.where(ok_day & ~outage, df["day_sum"] / df["day_n"], np.nan)
    df["y_night"] = np.log1p(df["night_mean"])
    df["y_day"] = np.log1p(df["day_mean"])
    return df


def usable_sensors(panel: pd.DataFrame, min_cov: float = C.MIN_SENSOR_COVERAGE) -> set[int]:
    n_weeks = int(((pd.Timestamp(LAST_WEEK) - pd.Timestamp(FIRST_WEEK)).days // 7) + 1)
    cov = panel.groupby("sensor")["night_mean"].apply(lambda s: s.notna().sum() / n_weeks)
    return set(cov[cov >= min_cov].index.astype(int))


def month_start(m: str) -> pd.Timestamp:
    return pd.Timestamp(f"{m}-01")


def next_month_start(m: str) -> pd.Timestamp:
    return month_start(m) + pd.offsets.MonthBegin(1)


def donut_interval(
    event_month: str, unobserved: tuple[str, ...] = C.DONUT_AFTER_GAP_MONTHS
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Weeks starting in [lo, hi) are dropped for a treated sensor. The post period starts at hi (first Monday on or
    after the first day of the month after the event month)."""
    lo = month_start(event_month)
    prev = (month_start(event_month) - pd.offsets.MonthBegin(1)).strftime("%Y-%m")
    if prev in unobserved:
        lo = month_start(prev)
    return lo, next_month_start(event_month)


def first_monday_on_or_after(ts: pd.Timestamp) -> pd.Timestamp:
    return ts + pd.Timedelta(days=(7 - ts.weekday()) % 7)


def assign_treatment(
    radius: float,
    events: pd.DataFrame,
    sens: pd.DataFrame,
    eligible: set[int],
    first_month: str = C.FIRST_EVENT_MONTH,
    last_month: str = C.LAST_EVENT_MONTH,
) -> pd.DataFrame:
    """Per sensor: first event month within `radius` (NaN if none in the whole pedestrian window).

    A sensor with any event within `radius` before `first_month` (but inside the footfall window) is excluded from
    both groups: its treatment started before it has a pre-period.
    """
    d = haversine_matrix(
        sens["latitude"].to_numpy(),
        sens["longitude"].to_numpy(),
        events["latitude"].to_numpy(),
        events["longitude"].to_numpy(),
    )
    near = d <= radius
    in_window = (events["event_month"] >= "2024-12").to_numpy()
    rows = []
    for i, sid in enumerate(sens["location_id"].astype(int)):
        if sid not in eligible:
            continue
        months = events.loc[near[i] & in_window, "event_month"]
        if months.empty:
            rows.append({"sensor": sid, "cohort_month": None, "status": "never"})
            continue
        first = months.min()
        if first < first_month:
            rows.append({"sensor": sid, "cohort_month": first, "status": "early"})
        elif first > last_month:
            rows.append({"sensor": sid, "cohort_month": first, "status": "late"})
        else:
            rows.append({"sensor": sid, "cohort_month": first, "status": "treated"})
    return pd.DataFrame(rows)


def build_estimation_frame(
    panel: pd.DataFrame, assign: pd.DataFrame, outcome: str = "y_night", donut: bool = True
) -> pd.DataFrame:
    """Merge treatment timing; drop donut weeks; compute integer week index and event time.

    Columns: sensor, week, wk (0..), y, g (cohort week index, 0 for never-treated), rel (event time, NaN if never).
    Sensors with status early/late are excluded.
    """
    keep = assign[assign["status"].isin(["never", "treated"])]
    df = panel.merge(keep, on="sensor", how="inner")
    df["wk"] = ((pd.to_datetime(df["week"]) - pd.Timestamp(FIRST_WEEK)).dt.days // 7).astype(int)
    df["y"] = df[outcome]
    g = np.zeros(len(df), dtype=int)
    base = np.full(len(df), -1, dtype=int)
    drop = np.zeros(len(df), dtype=bool)
    for m in df.loc[df["status"] == "treated", "cohort_month"].dropna().unique():
        idx = (df["cohort_month"] == m).to_numpy()
        lo, hi = donut_interval(m)
        post_start = first_monday_on_or_after(hi)
        g[idx] = int((post_start - pd.Timestamp(FIRST_WEEK)).days // 7)
        base[idx] = int((lo - pd.Timestamp(FIRST_WEEK)).days // 7) - 1  # last week before the donut
        if donut:
            drop |= idx & ((df["week"] >= lo) & (df["week"] < post_start)).to_numpy()
    df["g"] = g
    df["base"] = base
    df = df[~drop].copy()
    df["rel"] = np.where(df["g"] > 0, df["wk"] - df["g"], np.nan)
    df["treated_now"] = ((df["g"] > 0) & (df["wk"] >= df["g"])).astype(int)
    return df.dropna(subset=["y"]).reset_index(drop=True)


def load_all(radius: float = C.PRIMARY_RADIUS_M, outcome: str = "y_night") -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = weekly_panel()
    eligible = usable_sensors(panel)
    sens = sensors()
    ev = late_night_openings()
    assign = assign_treatment(radius, ev, sens, eligible)
    return build_estimation_frame(panel, assign, outcome), assign
