"""Shared input contract, process states and output names."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = json.loads((ROOT / "contract.json").read_text(encoding="utf-8"))
FIELDS = CONTRACT["fields"]
NUMERIC = [f["key"] for f in FIELDS if f["type"] == "number"]
STATES = CONTRACT["states"]
ENERGIZED = CONTRACT["energized_states"]
FAULT_NAMES = ["正常", "冷却水路受限", "载气泄漏", "送粉机构卡滞", "主气供给下降", "料斗压力损失"]
REG_TARGETS = ["y_rul_hours", "y_rul_pieces", "y_gun_health", "y_tank_health", "y_pressure_60s"]
