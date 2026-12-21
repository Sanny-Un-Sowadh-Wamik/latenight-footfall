"""Daily Melbourne weather from the Open-Meteo archive API (CC BY 4.0, free for non-commercial use)."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from . import config as C

UA = "portfolio-latenight-footfall/0.1 (open-data portfolio project)"


def fetch(out: Path = Path("data/weather_daily.csv")) -> pd.DataFrame:
    if out.exists():
        return pd.read_csv(out, parse_dates=["date"])
    lat, lon = C.WEATHER_POINT
    q = urllib.parse.urlencode(
        {
            "latitude": lat,
            "longitude": lon,
            "start_date": "2024-12-16",
            "end_date": "2026-12-20",
            "daily": "temperature_2m_max,precipitation_sum",
            "timezone": "Australia/Melbourne",
        }
    )
    req = urllib.request.Request(f"https://archive-api.open-meteo.com/v1/archive?{q}", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)["daily"]
    df = pd.DataFrame(
        {"date": pd.to_datetime(d["time"]), "tmax": d["temperature_2m_max"], "rain": d["precipitation_sum"]}
    )
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    return df


def weekly(df: pd.DataFrame) -> pd.DataFrame:
    w = df.assign(week=df["date"].dt.to_period("W-SUN").dt.start_time)
    return w.groupby("week").agg(tmax=("tmax", "mean"), rain=("rain", "sum")).reset_index()
