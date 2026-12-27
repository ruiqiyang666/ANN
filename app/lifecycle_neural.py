"""Compatibility facade for lifecycle history and network imports."""

import torch  # noqa: F401 -- initialize native libraries before NumPy/PyArrow
from inference.history import HISTORY_NAMES, history_features, HistoryState
from inference.lifetime import LifetimePredictor
from networks.lifetime import LifetimeNet

__all__ = ["HISTORY_NAMES", "history_features", "HistoryState", "LifetimePredictor", "LifetimeNet"]
