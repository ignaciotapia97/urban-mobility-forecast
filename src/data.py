"""Data acquisition and preparation for NYC taxi demand forecasting.

The raw source is the NYC Taxi & Limousine Commission (TLC) Trip Record Data,
published as monthly Parquet files. This module downloads the files on demand
(caching them under ``data/raw/``), cleans the trip records, and aggregates them
into an hourly demand panel of ``(zone, hour) -> trip_count`` — the target series
we forecast.

Nothing here commits raw data to git; ``data/`` is git-ignored and rebuilt by
re-running these functions, so the project stays fully reproducible from source.

Typical usage
-------------
>>> from src import data
>>> panel = data.build_demand_panel(["2024-01", "2024-02", "2024-03"])
>>> zones = data.load_zone_lookup()
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import pandas as pd

# TLC publishes Parquet trip files and the zone lookup on this CloudFront host.
TLC_BASE = "https://d37ci6vzurychx.cloudfront.net"
TRIP_URL = TLC_BASE + "/trip-data/yellow_tripdata_{month}.parquet"
ZONE_URL = TLC_BASE + "/misc/taxi_zone_lookup.csv"

# Project-root-relative cache. data.py lives in <root>/src/, so root is parent.parent.
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

# Pickup datetime + pickup zone are all we need to count demand.
_PICKUP_TS = "tpep_pickup_datetime"
_PICKUP_ZONE = "PULocationID"

# Zone IDs 264 and 265 are TLC's "Unknown" / "N/A" placeholders, not real zones.
_UNKNOWN_ZONES = (264, 265)


def _download(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` once; reuse the cached copy on later calls."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 - trusted TLC host
    os.replace(tmp, dest)  # atomic: a partial download never looks complete
    return dest


def download_trip_file(month: str) -> Path:
    """Fetch one monthly yellow-taxi Parquet file (``month`` like ``"2024-01"``)."""
    return _download(TRIP_URL.format(month=month), RAW_DIR / f"yellow_tripdata_{month}.parquet")


def load_zone_lookup() -> pd.DataFrame:
    """Load the taxi-zone lookup table (zone id -> borough, zone name, service area)."""
    dest = _download(ZONE_URL, RAW_DIR / "taxi_zone_lookup.csv")
    zones = pd.read_csv(dest)
    zones.columns = [c.strip() for c in zones.columns]
    return zones


def load_trips(month: str) -> pd.DataFrame:
    """Load and clean one month of trips, keeping only pickup time and pickup zone.

    Cleaning removes records that fall outside the requested calendar month
    (the TLC files routinely contain a handful of stray timestamps from other
    periods) and drops the "Unknown" pickup zones.
    """
    path = download_trip_file(month)
    df = pd.read_parquet(path, columns=[_PICKUP_TS, _PICKUP_ZONE])
    df = df.rename(columns={_PICKUP_TS: "pickup", _PICKUP_ZONE: "zone"})

    df["pickup"] = pd.to_datetime(df["pickup"], errors="coerce")
    df = df.dropna(subset=["pickup", "zone"])

    period = pd.Period(month, freq="M")
    in_month = (df["pickup"] >= period.start_time) & (df["pickup"] <= period.end_time)
    df = df[in_month]

    df["zone"] = df["zone"].astype("int64")
    df = df[~df["zone"].isin(_UNKNOWN_ZONES)]
    return df.reset_index(drop=True)


def aggregate_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Count trips per ``(zone, hour)`` from a cleaned trip-level frame."""
    hourly = (
        df.assign(hour=df["pickup"].dt.floor("h"))
        .groupby(["zone", "hour"], observed=True)
        .size()
        .rename("demand")
        .reset_index()
    )
    return hourly


def _complete_grid(hourly: pd.DataFrame, zones: list[int]) -> pd.DataFrame:
    """Reindex to a dense ``zone x hour`` grid so quiet hours become explicit zeros.

    Forecasting models need a regular series: an hour with no trips is a real
    observation of zero demand, not a missing row. We build the full cartesian
    product of the kept zones and the observed hourly range and fill gaps with 0.
    """
    full_hours = pd.date_range(hourly["hour"].min(), hourly["hour"].max(), freq="h")
    grid = pd.MultiIndex.from_product([zones, full_hours], names=["zone", "hour"])
    dense = (
        hourly.set_index(["zone", "hour"])
        .reindex(grid, fill_value=0)
        .reset_index()
    )
    dense["demand"] = dense["demand"].astype("int64")
    return dense


def build_demand_panel(
    months: list[str],
    top_n_zones: int = 50,
    min_avg_hourly_demand: float | None = None,
) -> pd.DataFrame:
    """Build the hourly demand panel used for modeling.

    Parameters
    ----------
    months : list[str]
        Months to include, e.g. ``["2024-01", "2024-02", "2024-03"]``. They are
        loaded and aggregated one at a time to keep memory modest.
    top_n_zones : int
        Keep the ``top_n_zones`` busiest pickup zones (by total trips across all
        months). Focusing on zones with meaningful demand keeps the panel dense
        and the forecasting problem well-posed. Ignored if
        ``min_avg_hourly_demand`` is given.
    min_avg_hourly_demand : float, optional
        Alternative zone filter: keep zones whose mean demand over the observed
        hours is at least this value. Overrides ``top_n_zones`` when set.

    Returns
    -------
    pandas.DataFrame
        Columns ``[zone, hour, demand]`` on a dense, gap-filled grid, sorted by
        ``(zone, hour)``.
    """
    if not months:
        raise ValueError("`months` must contain at least one month string.")

    parts = [aggregate_hourly(load_trips(m)) for m in months]
    hourly = pd.concat(parts, ignore_index=True)
    # A trailing-edge pickup can land in the next month's first hour; collapse dups.
    hourly = hourly.groupby(["zone", "hour"], as_index=False, observed=True)["demand"].sum()

    totals = hourly.groupby("zone")["demand"].sum().sort_values(ascending=False)
    if min_avg_hourly_demand is not None:
        n_hours = hourly["hour"].nunique()
        keep = totals[(totals / n_hours) >= min_avg_hourly_demand].index.tolist()
    else:
        keep = totals.head(top_n_zones).index.tolist()

    hourly = hourly[hourly["zone"].isin(keep)]
    panel = _complete_grid(hourly, sorted(keep))
    return panel.sort_values(["zone", "hour"]).reset_index(drop=True)
