"""Feature engineering for hourly taxi-demand forecasting.

All features are derived from the dense ``[zone, hour, demand]`` panel produced by
:func:`src.data.build_demand_panel`. Three families are built:

* **Calendar** — hour, day of week, weekend flag, month, and US public holidays.
* **Cyclical** — sine/cosine encodings of hour-of-day and day-of-week so the model
  sees 23:00 and 00:00 (or Sun and Mon) as adjacent rather than far apart.
* **Lag & rolling** — per-zone autoregressive history (e.g. demand 1h / 24h / 168h
  ago) and trailing rolling means. These are the strongest predictors for demand.

Lag and rolling features are computed **within each zone** and only ever look
backward, so no information leaks from the future or across zones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import holidays as _holidays_pkg
except ImportError:  # pragma: no cover - holidays is a declared dependency
    _holidays_pkg = None

# Sensible defaults: recent autoregression, daily seasonality, weekly seasonality.
DEFAULT_LAGS = (1, 2, 3, 6, 24, 168)
DEFAULT_ROLLING = (3, 24, 168)


def add_calendar_features(df: pd.DataFrame, hour_col: str = "hour") -> pd.DataFrame:
    """Add plain calendar columns plus a US public-holiday flag."""
    out = df.copy()
    ts = out[hour_col]
    out["hour_of_day"] = ts.dt.hour
    out["day_of_week"] = ts.dt.dayofweek  # Monday=0
    out["is_weekend"] = (out["day_of_week"] >= 5).astype("int8")
    out["month"] = ts.dt.month
    out["day_of_month"] = ts.dt.day

    if _holidays_pkg is not None:
        years = sorted(ts.dt.year.unique().tolist())
        us = _holidays_pkg.UnitedStates(years=years)
        dates = ts.dt.normalize()
        out["is_holiday"] = dates.isin(pd.to_datetime(list(us.keys()))).astype("int8")
    else:  # graceful fallback if the optional package is missing
        out["is_holiday"] = np.int8(0)
    return out


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode hour-of-day and day-of-week as (sin, cos) pairs on the unit circle.

    Requires :func:`add_calendar_features` to have run first.
    """
    out = df.copy()
    out["hour_sin"] = np.sin(2 * np.pi * out["hour_of_day"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour_of_day"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7)
    return out


def add_lag_features(
    df: pd.DataFrame,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    target: str = "demand",
    group: str = "zone",
) -> pd.DataFrame:
    """Add per-zone lagged demand columns ``lag_{h}h`` for each ``h`` in ``lags``.

    The frame must be sorted by ``(group, hour)`` and have a gap-free hourly grid
    per zone (as produced by :func:`src.data.build_demand_panel`) so that a shift
    of ``h`` rows is exactly ``h`` hours.
    """
    out = df.copy()
    grouped = out.groupby(group, observed=True)[target]
    for h in lags:
        out[f"lag_{h}h"] = grouped.shift(h)
    return out


def add_rolling_features(
    df: pd.DataFrame,
    windows: tuple[int, ...] = DEFAULT_ROLLING,
    target: str = "demand",
    group: str = "zone",
) -> pd.DataFrame:
    """Add per-zone trailing rolling-mean columns ``roll_mean_{w}h``.

    Each window is shifted by one hour before averaging so the current hour's
    demand is never included — the feature uses only past observations.
    """
    out = df.copy()
    grouped = out.groupby(group, observed=True)[target]
    for w in windows:
        out[f"roll_mean_{w}h"] = (
            grouped.shift(1).rolling(window=w, min_periods=max(2, w // 2)).mean()
        )
    return out


def build_feature_frame(
    panel: pd.DataFrame,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    windows: tuple[int, ...] = DEFAULT_ROLLING,
    dropna: bool = True,
) -> pd.DataFrame:
    """Run the full pipeline: calendar -> cyclical -> lags -> rolling.

    With ``dropna=True`` the warm-up rows that lack a full lag/rolling history
    (the first week of each zone when the 168h lag is used) are dropped, leaving
    a clean modeling frame.
    """
    out = panel.sort_values(["zone", "hour"]).reset_index(drop=True)
    out = add_calendar_features(out)
    out = add_cyclical_features(out)
    out = add_lag_features(out, lags=lags)
    out = add_rolling_features(out, windows=windows)
    if dropna:
        feature_cols = [f"lag_{h}h" for h in lags] + [f"roll_mean_{w}h" for w in windows]
        out = out.dropna(subset=feature_cols).reset_index(drop=True)
    return out


def feature_columns(
    lags: tuple[int, ...] = DEFAULT_LAGS,
    windows: tuple[int, ...] = DEFAULT_ROLLING,
) -> list[str]:
    """Return the model input column names produced by :func:`build_feature_frame`."""
    calendar = [
        "hour_of_day",
        "day_of_week",
        "is_weekend",
        "month",
        "day_of_month",
        "is_holiday",
    ]
    cyclical = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
    lag = [f"lag_{h}h" for h in lags]
    roll = [f"roll_mean_{w}h" for w in windows]
    return ["zone", *calendar, *cyclical, *lag, *roll]


def time_split(
    df: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    hour_col: str = "hour",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train (``hour < cutoff``) and test (``hour >= cutoff``).

    A pure chronological split — no shuffling — so evaluation always forecasts
    a period strictly after everything the model trained on.
    """
    cutoff = pd.Timestamp(cutoff)
    train = df[df[hour_col] < cutoff].copy()
    test = df[df[hour_col] >= cutoff].copy()
    return train, test
