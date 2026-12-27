"""Compatibility facade for the original feature and inference imports."""

from domain.contract import (
    ROOT,
    CONTRACT,
    FIELDS,
    NUMERIC,
    STATES,
    ENERGIZED,
    FAULT_NAMES,
    REG_TARGETS,
)
from domain.features import feature_rows
from domain.risk import risk_level
from inference.baseline import classifier_prob, parameter_contributions, load_model, predict_window
from inference.stream import LivePredictor

__all__ = [
    "ROOT",
    "CONTRACT",
    "FIELDS",
    "NUMERIC",
    "STATES",
    "ENERGIZED",
    "FAULT_NAMES",
    "REG_TARGETS",
    "feature_rows",
    "risk_level",
    "classifier_prob",
    "parameter_contributions",
    "load_model",
    "predict_window",
    "LivePredictor",
]
