"""Tests for the feature-engineering pipeline in ``src.features``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import features as ft


def test_calendar_features_values(synthetic_panel):
    out = ft.add_calendar_features(synthetic_panel)
    # 2024-01-01 is a Monday and a US federal holiday (New Year's Day).
    row = out.iloc[0]
    assert row["hour_of_day"] == 0
    assert row["day_of_week"] == 0
    assert row["is_weekend"] == 0
    assert row["is_holiday"] == 1


def test_weekend_flag(synthetic_panel):
    out = ft.add_calendar_features(synthetic_panel)
    # 2024-01-06 is a Saturday.
    sat = out[out["hour"] == pd.Timestamp("2024-01-06 12:00")]
    assert (sat["is_weekend"] == 1).all()


def test_cyclical_encoding_unit_circle(synthetic_panel):
    out = ft.add_cyclical_features(ft.add_calendar_features(synthetic_panel))
    # sin^2 + cos^2 == 1 for both hour and day-of-week encodings.
    assert np.allclose(out["hour_sin"] ** 2 + out["hour_cos"] ** 2, 1.0)
    assert np.allclose(out["dow_sin"] ** 2 + out["dow_cos"] ** 2, 1.0)


def test_lag_features_align_per_zone(synthetic_panel):
    out = ft.add_lag_features(synthetic_panel, lags=(1, 24))
    z = out[out["zone"] == 200].reset_index(drop=True)
    # lag_1h at position i equals demand at position i-1 within the same zone.
    assert z["lag_1h"].iloc[5] == z["demand"].iloc[4]
    assert z["lag_24h"].iloc[30] == z["demand"].iloc[6]
    # No leakage across the zone boundary: first row of a zone is NaN.
    assert np.isnan(z["lag_1h"].iloc[0])


def test_rolling_excludes_current_hour(synthetic_panel):
    out = ft.add_rolling_features(synthetic_panel, windows=(3,))
    z = out[out["zone"] == 100].reset_index(drop=True)
    # roll_mean_3h at i is the mean of demand[i-3:i] (shifted by 1, window 3).
    expected = z["demand"].iloc[2:5].mean()
    assert abs(z["roll_mean_3h"].iloc[5] - expected) < 1e-9


def test_build_feature_frame_drops_warmup_and_has_columns(synthetic_panel):
    feat = ft.build_feature_frame(synthetic_panel)
    cols = ft.feature_columns()
    assert set(cols).issubset(feat.columns)
    # With a 168h lag, each zone loses its first 168 rows to warm-up.
    n_zones = synthetic_panel["zone"].nunique()
    expected_rows = len(synthetic_panel) - 168 * n_zones
    assert len(feat) == expected_rows
    # No NaNs left in the model feature columns.
    assert not feat[[c for c in cols if c != "zone"]].isna().any().any()


def test_time_split_is_chronological(synthetic_panel):
    cutoff = "2024-01-15"
    train, test = ft.time_split(synthetic_panel, cutoff)
    assert train["hour"].max() < pd.Timestamp(cutoff)
    assert test["hour"].min() >= pd.Timestamp(cutoff)
    assert len(train) + len(test) == len(synthetic_panel)
