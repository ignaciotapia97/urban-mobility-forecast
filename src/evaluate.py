"""Evaluation metrics, naive baselines, and plotting helpers.

A forecast is only meaningful relative to a baseline, so this module pairs the
error metrics with the two baselines that matter for hourly demand:

* **Seasonal naive (daily)** — predict the same hour yesterday (24h ago).
* **Seasonal naive (weekly)** — predict the same hour last week (168h ago).

Beating a weekly-seasonal naive is the bar a demand model has to clear to be
worth deploying.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true, y_pred) -> float:
    """Mean absolute error."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true, y_pred) -> float:
    """Symmetric mean absolute percentage error (%), safe when actuals are zero.

    sMAPE is preferred over plain MAPE here because demand legitimately hits zero
    in quiet zone-hours, which would make MAPE divide by zero. Pairs where both
    actual and prediction are zero contribute 0 error.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.abs(y_true) + np.abs(y_pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(denom == 0, 0.0, 2.0 * np.abs(y_pred - y_true) / denom)
    return float(np.mean(terms) * 100)


def r2(y_true, y_pred) -> float:
    """Coefficient of determination (R^2)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Return all headline metrics in one dict: MAE, RMSE, sMAPE, R^2."""
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
        "R2": r2(y_true, y_pred),
    }


def seasonal_naive(
    panel: pd.DataFrame,
    season_hours: int = 168,
    target: str = "demand",
    group: str = "zone",
) -> pd.Series:
    """Seasonal-naive forecast: demand ``season_hours`` ago, within each zone.

    ``season_hours=24`` gives a daily-seasonal baseline; ``168`` a weekly one.
    Returns a Series aligned to ``panel``'s index (NaN during the warm-up).
    """
    return panel.groupby(group, observed=True)[target].shift(season_hours)


def baseline_frame(panel: pd.DataFrame, target: str = "demand") -> pd.DataFrame:
    """Attach daily- and weekly-seasonal naive forecasts to a copy of ``panel``."""
    out = panel.copy()
    out["naive_daily"] = seasonal_naive(out, 24, target=target)
    out["naive_weekly"] = seasonal_naive(out, 168, target=target)
    return out


def compare_models(results: dict[str, tuple], index_name: str = "model") -> pd.DataFrame:
    """Build a tidy metrics table from ``{name: (y_true, y_pred)}``.

    Rows are sorted by MAE ascending (best first).
    """
    rows = {name: regression_metrics(yt, yp) for name, (yt, yp) in results.items()}
    table = pd.DataFrame(rows).T
    table.index.name = index_name
    return table.sort_values("MAE")


# --------------------------------------------------------------------------- #
# Plotting helpers (imported lazily so the metrics work without matplotlib).
# --------------------------------------------------------------------------- #
def plot_actual_vs_pred(
    hours,
    y_true,
    y_pred,
    title: str = "Actual vs. predicted demand",
    ax=None,
):
    """Line plot of actual vs. predicted demand over time for one zone/window."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(13, 4))
    ax.plot(hours, y_true, label="Actual", linewidth=1.6, color="#1f3b57")
    ax.plot(hours, y_pred, label="Predicted", linewidth=1.4, color="#e07a3c", alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Trips per hour")
    ax.legend()
    ax.margins(x=0.01)
    return ax


def plot_feature_importance(names, importances, top: int = 20, ax=None):
    """Horizontal bar chart of the ``top`` most important features."""
    import matplotlib.pyplot as plt

    order = np.argsort(importances)[::-1][:top]
    names = np.asarray(names)[order][::-1]
    vals = np.asarray(importances)[order][::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(4, len(names) * 0.32)))
    ax.barh(names, vals, color="#3c7a5a")
    ax.set_title(f"Top {len(names)} feature importances")
    ax.set_xlabel("Importance (gain)")
    return ax
