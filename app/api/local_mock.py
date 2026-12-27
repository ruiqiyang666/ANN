"""Unified local-mock observer for running the full dashboard without external data or weights."""

from __future__ import annotations

from datetime import datetime, timedelta
import math
import os
import threading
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
        self.cycle_id = "MOCK-L018"
        self.playing = True
        self.speed = 1.0
        adapter_spec = os.getenv("PHASE2_MODEL_ADAPTER", "mock").strip() or "mock"
        self.predictor = predictor if predictor is not None else load_predictor(adapter_spec)
        self.fallback = UnconfiguredPredictor()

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
        return environment_meta(
            "local_mock",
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
        return {
            "model_kind": "real28",
            "prediction_ready": self.model_ready,
            "booth2_display": True,
            "real28": {
                "version": "dual_working_min_v1",
                "period": "Local Mock",
                "neural": False,
                "algorithms": {
                    "voltage": self.predictor.model_name,
                    "feed": self.predictor.model_name,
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
                    "label": "Booth2 电压与送粉 · 双剩余工作时间接口",
                    "label_en": "Booth2 Voltage & Feed · Dual Working-Min Interface",
                    "clock_unit": "working_min",
                }
            ],
        }

    def snapshot(self, model: str = "booth2_display") -> dict[str, Any]:
        now = datetime.now(BEIJING_TZ).replace(microsecond=0)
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
            dual = self.predictor.predict(cycle_id=self.cycle_id, as_of=now, recent_rows=rows)
            inference = dual.to_inference_response()
            v_min = dual.voltage.predicted_remaining_min or 0.0
            f_min = dual.feed.predicted_remaining_min or 0.0
            rul_h = round(v_min / 60.0, 2)
            inference["outputs"] = {
                "rul_hours": rul_h,
                "rul_p10": round(max(0.1, rul_h * 0.78), 2),
                "rul_p90": round(rul_h * 1.22, 2),
                "pressure_energized_hours": round(f_min / 60.0, 2),
                "pressure_energized_status": "research",
                "risk_by_type": {
                    "voltage": round(max(0.02, min(0.95, 1.0 - v_min / 360.0)), 3),
                    "feedrate": round(max(0.02, min(0.95, 1.0 - f_min / 360.0)), 3),
                    "hopper_pressure": 0.08,
                },
                "alarm_by_type": {
                    "voltage": dual.voltage.alarm_triggered,
                    "feedrate": dual.feed.alarm_triggered,
                    "hopper_pressure": False,
                },
                "alarm_thresholds": {
                    "voltage": 0.58,
                    "feedrate": 0.58,
                    "hopper_pressure": 0.75,
                },
                "latency_ms": 1.2,
            }
            inference["timestamp"] = now.isoformat()
            if model == "active":
                inference["model_id"] = "active"
        return {
            "source": "local_mock_stream",
            "connected": True,
            "generated_at": now.isoformat(),
            "model_id": inference["model_id"],
            "values": values,
            "window": {"rows": rows, "timestamp": now.isoformat()},
            "inference": inference,
            "gun_id": self.cycle_id,
            "local_replay": self.state(),
            "gun_counters": {},
            "observer": {"healthy": True, "thread_alive": True, "age_seconds": 0.0},
            **self.identity(),
        }
