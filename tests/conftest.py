"""Shared fixtures: a small synthetic demand panel that needs no network access.

The real pipeline downloads ~150 MB of TLC Parquet, so the unit tests instead run
against a deterministic synthetic panel with the same schema and the same dense
``zone x hour`` structure. This keeps the test suite fast and offline while still
exercising the feature-engineering and evaluation logic on realistic shapes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_panel() -> pd.DataFrame:
    """A dense 3-zone, 3-week hourly panel with daily + weekly demand seasonality."""
    rng = np.random.default_rng(42)
    hours = pd.date_range("2024-01-01", periods=24 * 21, freq="h")  # 3 weeks
    zones = [100, 200, 300]
    frames = []
    for i, z in enumerate(zones):
        hod = hours.hour.to_numpy()
        dow = hours.dayofweek.to_numpy()
        # Morning + evening peaks, lighter on weekends, with a zone-level scale.
        daily = 20 + 15 * np.exp(-((hod - 8) ** 2) / 6) + 18 * np.exp(-((hod - 18) ** 2) / 6)
        weekly = np.where(dow >= 5, 0.7, 1.0)
        base = (daily * weekly) * (1.0 + 0.5 * i)
        demand = np.clip(base + rng.normal(0, 2, size=len(hours)), 0, None).round().astype("int64")
        frames.append(pd.DataFrame({"zone": z, "hour": hours, "demand": demand}))
    panel = pd.concat(frames, ignore_index=True)
    return panel.sort_values(["zone", "hour"]).reset_index(drop=True)
