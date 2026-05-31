"""Tests for metrics and naive baselines in ``src.evaluate``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import evaluate as ev


def test_perfect_prediction_metrics():
    y = np.array([0, 5, 10, 20, 3])
    m = ev.regression_metrics(y, y)
    assert m["MAE"] == 0
    assert m["RMSE"] == 0
    assert m["sMAPE"] == 0
    assert m["R2"] == 1.0


def test_mae_and_rmse_known_values():
    y_true = np.array([2.0, 4.0, 6.0])
    y_pred = np.array([4.0, 4.0, 3.0])  # errors: 2, 0, 3
    assert ev.mae(y_true, y_pred) == (2 + 0 + 3) / 3
    assert ev.rmse(y_true, y_pred) == np.sqrt((4 + 0 + 9) / 3)


def test_smape_handles_all_zero_pair():
    # Both actual and predicted zero -> defined as 0 error, not NaN.
    assert ev.smape([0, 0], [0, 0]) == 0.0


def test_smape_is_bounded_0_200():
    rng = np.random.default_rng(0)
    yt = rng.integers(0, 50, 500).astype(float)
    yp = rng.integers(0, 50, 500).astype(float)
    val = ev.smape(yt, yp)
    assert 0.0 <= val <= 200.0


def test_r2_of_mean_predictor_is_zero():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert abs(ev.r2(y, np.full_like(y, y.mean()))) < 1e-12


def test_seasonal_naive_shifts_within_zone(synthetic_panel):
    daily = ev.seasonal_naive(synthetic_panel, season_hours=24)
    # First 24 hours of each zone have no "yesterday" -> NaN.
    first_zone = synthetic_panel[synthetic_panel["zone"] == 100]
    assert daily.loc[first_zone.index[:24]].isna().all()
    # Hour 24 of a zone should equal that zone's hour-0 demand.
    assert daily.loc[first_zone.index[24]] == first_zone["demand"].iloc[0]


def test_baseline_frame_adds_both_columns(synthetic_panel):
    out = ev.baseline_frame(synthetic_panel)
    assert {"naive_daily", "naive_weekly"}.issubset(out.columns)
    # Weekly naive needs a full week of warm-up.
    assert out["naive_weekly"].isna().sum() == 168 * synthetic_panel["zone"].nunique()


def test_compare_models_sorted_by_mae():
    y = np.array([10.0, 20.0, 30.0])
    results = {
        "good": (y, y + 1),       # MAE 1
        "bad": (y, y + 5),        # MAE 5
        "perfect": (y, y),        # MAE 0
    }
    table = ev.compare_models(results)
    assert list(table.index) == ["perfect", "good", "bad"]
    assert table.loc["perfect", "MAE"] == 0
