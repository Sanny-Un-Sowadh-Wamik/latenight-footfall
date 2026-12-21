"""Exposure side of the study only: which sensors have a new late-night licence nearby, and when.

This module never reads pedestrian counts (only the number of hourly records per sensor, a data-quality
check), so it can run before the analysis plan is frozen.
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .geo import haversine_matrix

GOLD = Path(
    os.environ.get("P01_GOLD_DIR", Path.home() / "dev/portfolio/p01-liquor-lakehouse/data/gold")
)
DATA = Path("data")
RADII = (100, 250, 500)


def late_night_openings(late: bool = True) -> pd.DataFrame:
    """New (not left-censored, not a return, not the 2022-11 re-issue) licences that trade after 11 pm
    in the version they first appear with."""
    q = f"""
    select e.licence_num, strftime(e.event_month,'%Y-%m') event_month, e.event_month::date as event_date,
           d.latitude, d.longitude, d.category
    from '{GOLD}/fact_licence_event.parquet' e
    asof join '{GOLD}/dim_licence.parquet' d on e.licence_num = d.licence_num and e.event_month >= d.valid_from
    where e.event_type = 'opened' and not e.left_censored and not e.is_reopen and not e.is_reissue_wave
      and coalesce(d.trades_after_11pm, false) = {str(late).lower()} and d.latitude is not null"""
    return duckdb.sql(q).df()


def sensors() -> pd.DataFrame:
    return duckdb.sql(f"""select location_id, sensor_description as sensor_name, latitude, longitude
        from read_csv('{DATA}/sensors.csv', header=true, auto_detect=true) where status='A'""").df()


def hourly_record_counts() -> pd.DataFrame:
    """Hourly records per sensor (data-quality only; no count values are read)."""
    return duckdb.sql(f"""select location_id, count(*) n_hours, min(sensing_date) first_day, max(sensing_date) last_day
        from read_csv('{DATA}/ped_hourly.csv', header=true, delim=';', auto_detect=true) group by 1""").df()


def exposure(first_event_month: str = "2025-03", last_event_month: str = "2026-10") -> dict:
    ev = late_night_openings()
    sen = sensors()
    rec = hourly_record_counts()
    d = haversine_matrix(
        sen["latitude"].to_numpy(),
        sen["longitude"].to_numpy(),
        ev["latitude"].to_numpy(),
        ev["longitude"].to_numpy(),
    )
    out: dict = {
        "events_total": len(ev),
        "events_in_window": int(
            ((ev.event_month >= first_event_month) & (ev.event_month <= last_event_month)).sum()
        ),
    }
    window_days = (pd.Timestamp("2026-12-20") - pd.Timestamp("2024-12-21")).days + 1
    expected = window_days * 24
    cov = rec.assign(coverage=rec["n_hours"] / expected).set_index("location_id")["coverage"]
    sen = sen.assign(coverage=sen["location_id"].map(cov).fillna(0.0))
    usable = sen["coverage"] >= 0.8
    out["sensors_active"], out["sensors_usable"] = len(sen), int(usable.sum())
    in_win = (
        (ev.event_month >= first_event_month) & (ev.event_month <= last_event_month)
    ).to_numpy()
    for r in RADII:
        near = d <= r
        treated_events = near & in_win[None, :]
        # sensors that have any late-night opening within 500 m during the whole sensor window
        contaminated = ((d <= 500) & (ev.event_month >= "2024-12").to_numpy()[None, :]).any(axis=1)
        treated = treated_events.any(axis=1) & usable.to_numpy()
        controls = (~contaminated) & usable.to_numpy()
        cohorts = {}
        for i in np.where(treated)[0]:
            first = ev.event_month[treated_events[i]].min()
            cohorts[first] = cohorts.get(first, 0) + 1
        out[f"R{r}"] = {
            "sensor_events": int(treated_events[usable.to_numpy()].sum()),
            "treated_sensors": int(treated.sum()),
            "control_sensors": int(controls.sum()),
            "cohorts": dict(sorted(cohorts.items())),
        }
    out["events_before_pedestrian_window"] = int((ev.event_month < "2025-03").sum())
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(exposure(), indent=1))
