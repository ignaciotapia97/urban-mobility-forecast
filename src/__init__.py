"""Urban Mobility Demand Forecasting — reusable source modules.

Submodules
----------
data      : download, clean, and aggregate NYC TLC trip data to zone x hour demand.
features  : calendar, cyclical, lag, and rolling-window feature engineering.
evaluate  : forecasting metrics, naive baselines, and plotting helpers.
"""

from . import data, features, evaluate  # noqa: F401

__all__ = ["data", "features", "evaluate"]
__version__ = "0.1.0"
