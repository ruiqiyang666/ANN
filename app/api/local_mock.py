"""Unified local-mock observer for running the full dashboard without external data or weights."""

from __future__ import annotations

from datetime import datetime, timedelta
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

from domain.real_contract import REAL_FIELDS
from inference.model_interface import (
    BEIJING_TZ,
    DualForecastPredictor,
    MockDualPredictor,
    UnconfiguredPredictor,
    environment_meta,
    load_predictor,
)

# Representative Booth2 instrument baselines in physical engineering units.
MOCK_BASELINES: dict[str, float] = {
    "Voltage": 54.6,
    "Current": 550.0,
    "Power": 30.0,
    "Argon": 45.0,
    "Nitrogen": 2.5,
    "Hydrogen": 0.0,
    "Feedrate_1": 10.1,
    "Feedrate_2": 0.0,
    "Press._Hopper_1": 218.0,
    "Press._Hopper_2": 0.0,
    "Weight_Hopper_1": 14.2,
    "Weight_Hopper_2": 8.6,
    "Disk_1": 32.0,
    "Disk_2": 0.0,
    "Feed_Factor_1": 1.0,
    "Feed_Factor_2": 0.0,
    "Stirrer_1": 45.0,
    "Stirrer_2": 0.0,
    "Station_1": 880.0,
    "Station_2": 0.0,
}


class LocalMockObserver:
    """Drop-in observer implementing the same snapshot/config contract as FieldObserver."""

    def __init__(self, predictor: DualForecastPredictor | None = None) -> None:
        self.lock = threading.Lock()
        self.cycle_id = os.getenv("PHASE2_REPLAY_CYCLE", "").strip() or "MOCK-L018"
        self.playing = True
        self.speed = float(os.getenv("PHASE2_REPLAY_SPEED", "1.0") or "1.0")
        adapter_spec = os.getenv("PHASE2_MODEL_ADAPTER", "mock").strip() or "mock"
        self.predictor = predictor if predictor is not None else load_predictor(adapter_spec)
        self.alt_predictors: dict[str, DualForecastPredictor] = {}
        if getattr(self.predictor, "model_name", "") == "PlasmaSurvNet v2.0":
            try:
                from inference.plasmasurvnet_adapter import PlasmaSurvNetV1Predictor

                self.alt_predictors["plasmasurvnet_v1"] = PlasmaSurvNetV1Predictor()
            except Exception:
                pass
        self.fallback = UnconfiguredPredictor()
        self._replay_rows: list[dict[str, Any]] | None = None
        self._replay_pos: int = 0
        self._last_advance: float = time.monotonic()
        self._maybe_load_replay_stream()

    def _maybe_load_replay_stream(self) -> None:
        cycle_dir = os.getenv("PHASE2_REPLAY_CYCLE_DIR", "").strip()
        if not cycle_dir:
            return
        x_path = Path(cycle_dir) / "X_10s.parquet"
        if not x_path.exists():
            return
        try:
            import pandas as pd

            df = pd.read_parquet(x_path).sort_values("timestamp").reset_index(drop=True)
            rows: list[dict[str, Any]] = []
            field_keys = [f["key"] for f in REAL_FIELDS]
            for idx, rec in enumerate(df.to_dict(orient="records")):
                ts_val = rec.get("timestamp")
                ts_iso = ts_val.isoformat() if hasattr(ts_val, "isoformat") else str(ts_val)
                row: dict[str, Any] = {"timestamp": ts_iso, "seq": idx, "_replay_idx": idx}
                h2 = float(rec.get("hopper_is_2") or 0.0) > 0.5
                active_map = {
                    ("Feedrate_2" if h2 else "Feedrate_1"): rec.get("active_feedrate"),
                    ("Press._Hopper_2" if h2 else "Press._Hopper_1"): rec.get("active_pressure"),
                    ("Disk_2" if h2 else "Disk_1"): rec.get("active_disk"),
                    ("Carrier_gas_2" if h2 else "Carrier_gas_1"): rec.get("active_carrier"),
                    ("Feed_Factor_2" if h2 else "Feed_Factor_1"): rec.get("active_factor"),
                    ("Stirrer_2" if h2 else "Stirrer_1"): rec.get("active_stirrer"),
                    ("Weight_Hopper_2" if h2 else "Weight_Hopper_1"): rec.get("active_weight"),
                }
                inactive_zero = {
                    ("Feedrate_1" if h2 else "Feedrate_2"),
                    ("Press._Hopper_1" if h2 else "Press._Hopper_2"),
                    ("Disk_1" if h2 else "Disk_2"),
                    ("Carrier_gas_1" if h2 else "Carrier_gas_2"),
                    ("Feed_Factor_1" if h2 else "Feed_Factor_2"),
                    ("Stirrer_1" if h2 else "Stirrer_2"),
                }
                for key in field_keys:
                    val = rec.get(key)
                    if (val is None or (isinstance(val, float) and not math.isfinite(val))) and key in active_map:
                        val = active_map[key]
                    if (val is None or (isinstance(val, float) and not math.isfinite(val))) and key in inactive_zero:
                        val = 0.0
                    if val is None or (isinstance(val, float) and not math.isfinite(val)):
                        row[key] = MOCK_BASELINES.get(key, 0.0)
                    else:
                        row[key] = round(float(val), 3)
                rows.append(row)
            if rows:
                self._replay_rows = rows
                self.cycle_id = os.getenv("PHASE2_REPLAY_CYCLE", "").strip() or Path(cycle_dir).name
                # Start ~3.2 hours before end of cycle by default so active countdown & alerts are immediately visible
                start_offset = os.getenv("PHASE2_REPLAY_START_OFFSET", "").strip()
                if start_offset:
                    self._replay_pos = max(60, min(len(rows) - 1, int(start_offset)))
                else:
                    self._replay_pos = max(60, len(rows) - 1150)
        except Exception:
            self._replay_rows = None

    @property
    def is_mock_model(self) -> bool:
        return isinstance(self.predictor, MockDualPredictor)

    @property
    def model_ready(self) -> bool:
        return not isinstance(self.predictor, UnconfiguredPredictor)

    def start(self) -> None:
        pass

    def close(self) -> None:
        pass

    def identity(self) -> dict[str, Any]:
        mode = "local_replay" if self._replay_rows else "local_mock"
        return environment_meta(
            mode,
            model_ready=self.model_ready,
            model_name=self.predictor.model_name,
            is_mock_model=self.is_mock_model,
        )

    def _row_at(self, ts: datetime) -> dict[str, float | str | int]:
        t = ts.timestamp()
        row: dict[str, float | str | int] = {
            "timestamp": ts.isoformat(),
            "seq": int(t),
        }
        for f in REAL_FIELDS:
            key = f["key"]
            base = MOCK_BASELINES.get(key, 10.0)
            if base == 0.0:
                val = 0.0
            elif key == "Voltage":
                val = round(base + 0.35 * math.sin(t / 15.0), 2)
            elif key == "Feedrate_1":
                val = round(base + 0.15 * math.cos(t / 12.0), 2)
            else:
                val = round(base * (1.0 + 0.005 * math.sin(t / 20.0 + len(key))), 2)
            row[key] = val
        return row

    def state(self) -> dict[str, Any]:
        now = datetime.now(BEIJING_TZ).replace(microsecond=0)
        return {
            "cycle": self.cycle_id,
            "timestamp": now.isoformat(),
            "playing": self.playing,
            "speed": self.speed,
            "cycles": [
                {
                    "cycle_id": self.cycle_id,
                    "observed_start": (now - timedelta(hours=4)).isoformat(),
                    "reviewed_event_at": None,
                    "pool_rows": 0,
                }
            ],
            "source": "本地模拟测试 · 非现场（双剩余工作时间接口）",
            "live_company": False,
        }

    def control(self, *, playing: bool | None = None, speed: float | None = None) -> dict[str, Any]:
        with self.lock:
            if playing is not None:
                self.playing = playing
            if speed is not None:
                self.speed = float(speed)
            return self.state()

    def config(self) -> dict[str, Any]:
        meta = self.identity()
        has_neural = bool(getattr(self.predictor, "supports_neural", False))
        return {
            "model_kind": "real28",
            "prediction_ready": self.model_ready,
            "booth2_display": True,
            "real28": {
                "version": "dual_working_min_v1",
                "period": f"Real Cycle Replay ({self.cycle_id})" if self._replay_rows else "Local Mock",
                "neural": has_neural,
                "algorithms": {
                    "voltage": getattr(self.predictor, "electrode_model_name", self.predictor.model_name),
                    "feed": getattr(self.predictor, "feed_model_name", self.predictor.model_name),
                },
            },
            "local_replay": True,
            "input_mode": "kepware_live",
            "instrument_fields": REAL_FIELDS,
            "fields": REAL_FIELDS,
            "local_model_ready": self.model_ready,
            **meta,
            "models": [
                {
                    "id": "booth2_display",
                    "label": f"{self.predictor.model_name} · 双剩余工作时间",
                    "label_en": f"{self.predictor.model_name} · Dual Working-Min",
                    "clock_unit": "working_min",
                },
                *[
                    {
                        "id": mid,
                        "label": pred.model_name,
                        "label_en": pred.model_name,
                        "desc": f"{getattr(pred, 'electrode_model_name', pred.model_name)} + {getattr(pred, 'feed_model_name', pred.model_name)}",
                        "desc_en": f"{getattr(pred, 'electrode_model_name', pred.model_name)} + {getattr(pred, 'feed_model_name', pred.model_name)}",
                        "group": "PlasmaSurvNet 系列",
                        "group_en": "PlasmaSurvNet family",
                        "selectable": True,
                        "clock_unit": "working_min",
                    }
                    for mid, pred in self.alt_predictors.items()
                ],
            ],
        }

    def snapshot(self, model: str = "booth2_display") -> dict[str, Any]:
        now = datetime.now(BEIJING_TZ).replace(microsecond=0)
        if self._replay_rows:
            with self.lock:
                elapsed = time.monotonic() - self._last_advance
                if self.playing and elapsed >= max(0.35, 1.0 / max(0.25, self.speed)):
                    step = max(1, int(round(elapsed * self.speed)))
                    self._replay_pos += step
                    if self._replay_pos >= len(self._replay_rows):
                        self._replay_pos = max(60, len(self._replay_rows) - 1150)
                    self._last_advance = time.monotonic()
                pos = self._replay_pos
                lo = max(0, pos - 59)
                rows = self._replay_rows[lo : pos + 1]
        else:
            rows = [self._row_at(now - timedelta(seconds=offset)) for offset in range(59, -1, -1)]
        latest = rows[-1]
        values = [
            {
                **f,
                "value": latest[f["key"]],
                "quality": "good",
                "received_at": now.isoformat(),
                "age_seconds": 0.0,
            }
            for f in REAL_FIELDS
        ]
        if model == "unconfigured" or not self.model_ready:
            inference = self.fallback.predict(
                cycle_id=self.cycle_id, as_of=now, recent_rows=rows
            ).to_inference_response()
        else:
            active_pred = self.alt_predictors.get(model, self.predictor)
            dual = active_pred.predict(cycle_id=self.cycle_id, as_of=now, recent_rows=rows)
            inference = dual.to_inference_response()
            v_min = dual.voltage.predicted_remaining_min or 0.0
            f_min = dual.feed.predicted_remaining_min or 0.0
            rul_h = round(v_min / 60.0, 2)
            base_outputs = {
                "rul_hours": rul_h,
                "voltage_remaining_min": v_min,
                "feed_remaining_min": f_min,
                "risk_by_type": {
                    "voltage": round(max(0.02, min(0.95, 1.0 - v_min / 360.0)), 3),
                    "feedrate": round(max(0.02, min(0.95, 1.0 - f_min / 360.0)), 3),
                },
                "alarm_by_type": {
                    "voltage": dual.voltage.alarm_triggered,
                    "feedrate": dual.feed.alarm_triggered,
                },
                "alarm_thresholds": {
                    "voltage": 0.58,
                    "feedrate": 0.58,
                },
                "latency_ms": 1.2,
            }
            if dual.outputs_extra:
                base_outputs.update(dual.outputs_extra)
            inference["outputs"] = base_outputs
            inference["timestamp"] = now.isoformat()
            if model == "active" or model in self.alt_predictors:
                inference["model_id"] = model
        window_rows = []
        n_rows = len(rows)
        for i, r in enumerate(rows):
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            if self._replay_rows:
                # Continuous 1s display timestamps so the 60s sparkline window never breaks on 10s parquet cadence
                clean["timestamp"] = (now - timedelta(seconds=n_rows - 1 - i)).isoformat()
            window_rows.append(clean)
        return {
            "source": "local_replay_stream" if self._replay_rows else "local_mock_stream",
            "connected": True,
            "generated_at": now.isoformat(),
            "model_id": inference["model_id"],
            "values": values,
            "window": {"rows": window_rows, "timestamp": now.isoformat()},
            "inference": inference,
            "gun_id": self.cycle_id,
            "local_replay": self.state(),
            "gun_counters": {},
            "observer": {"healthy": True, "thread_alive": True, "age_seconds": 0.0},
            **self.identity(),
        }
