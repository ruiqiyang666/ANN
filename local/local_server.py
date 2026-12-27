"""Local development & testing server for the Phase2 Dashboard.

Reuses the unified ``../app`` codebase (including Overview, Realtime ANN,
Data Center, Training Workbench, AI Chat, and optional Account/Permission auth)
and runs on loopback only (127.0.0.1:18925).

Modes (controlled via ``PHASE2_LOCAL_MODE``):
- ``mock`` (default): Zero-dependency mode with realistic 28-channel synthetic
  sensor readings, launch-animation remaining-time gauge outputs, and
  :class:`MockDualPredictor` returning dual working-minute forecasts (voltage & feed).
- ``auth``: Set ``PHASE2_AUTH_ENABLED=1`` (with ``argon2-cffi`` installed) to
  enable the full role-based login and account permission system locally.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import math
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
LOCAL_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = LOCAL_DIR / ".runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(LOCAL_DIR))

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from api.application import create_app
from domain.real_contract import REAL_FIELDS
from inference.model_interface import (
    BEIJING_TZ,
    MockDualPredictor,
    UnconfiguredPredictor,
)

MODE = (os.getenv("PHASE2_LOCAL_MODE") or "mock").strip().lower()
HOST = os.getenv("PHASE2_LOCAL_HOST") or "127.0.0.1"
PORT = int(os.getenv("PHASE2_LOCAL_PORT") or "18925")

# Representative baseline values for the 28 Booth2 instrument channels in mock mode.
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
    "Weight_Hopper_1": 1420.0,
    "Weight_Hopper_2": 860.0,
    "Disk_1": 32.0,
    "Disk_2": 0.0,
    "Feed_Factor_1": 1.0,
    "Feed_Factor_2": 0.0,
    "Stirrer_1": 45.0,
    "Stirrer_2": 0.0,
    "Station_1": 880.0,
    "Station_2": 0.0,
}


class MockStream:
    """Zero-dependency 28-channel sensor & dual-forecast mock stream."""

    def __init__(self) -> None:
        self.cycle_id = "MOCK-L018"
        self.playing = True
        self.speed = 1.0
        self.predictor = MockDualPredictor()
        self.fallback = UnconfiguredPredictor()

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

    def state(self) -> dict:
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
            "source": "Local Mock · dual working-min contract",
            "live_company": False,
        }

    def snapshot(self, model: str = "booth2_display") -> dict:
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
        if model == "unconfigured":
            inference = self.fallback.predict(
                cycle_id=self.cycle_id, as_of=now, recent_rows=rows
            ).to_inference_response()
        else:
            dual = self.predictor.predict(cycle_id=self.cycle_id, as_of=now, recent_rows=rows)
            inference = dual.to_inference_response()
            # Also populate outputs for the launch-animation remaining-time gauge & overview cards.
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
        }


stream = MockStream()
app = FastAPI(title="Phase2 Dashboard (Local Testing)", docs_url=None, redoc_url=None)


class Control(BaseModel):
    cycle: str | None = None
    fraction: float = 0.9
    playing: bool | None = None
    speed: float | None = None


@app.middleware("http")
async def local_only(req, call_next):
    host = req.headers.get("host", "").split(":")[0]
    if host not in ("127.0.0.1", "localhost", "testserver"):
        return JSONResponse({"detail": "Loopback only"}, status_code=403)
    if req.method == "POST" and not req.url.path.startswith("/auth/"):
        if req.headers.get("x-phase2-request") != "1":
            return JSONResponse({"detail": "Local request header required"}, status_code=403)
        origin = req.headers.get("origin")
        if origin and origin != "http://" + req.headers.get("host", ""):
            return JSONResponse({"detail": "Origin mismatch"}, status_code=403)
    response = await call_next(req)
    response.headers["Cache-Control"] = "no-store" if req.url.path.startswith("/api") else "no-cache"
    return response


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "mode": f"local_{MODE}",
        "ready": True,
        "model_ready": True,
        "company_connected": False,
        "auth_enabled": os.environ.get("PHASE2_AUTH_ENABLED") == "1",
        "contract_version": "dual_working_min_v1",
    }


if os.environ.get("PHASE2_AUTH_ENABLED") != "1":
    @app.get("/auth/health")
    def auth_health():
        return {"status": "ok", "authentication": False, "local_only": True}


@app.get("/api/local/state")
def local_state():
    return stream.state()


@app.post("/api/local/control")
def local_control(d: Control):
    if d.playing is not None:
        stream.playing = d.playing
    if d.speed is not None:
        if d.speed not in (1, 5, 10, 30):
            raise HTTPException(422, "Invalid replay speed")
        stream.speed = float(d.speed)
    return stream.state()


@app.get("/api/real/field-snapshot")
def field_snapshot(model: str = "booth2_display"):
    if model not in ("active", "booth2_display", "unconfigured"):
        raise HTTPException(422, "Unknown model")
    return stream.snapshot(model)


@app.get("/api/simulation/config")
def simulation_config():
    return {
        "model_kind": "real28",
        "prediction_ready": True,
        "booth2_display": True,
        "real28": {
            "version": "dual_working_min_v1",
            "period": "Local Mock",
            "neural": False,
            "algorithms": {"voltage": "DualForecastPredictor", "feed": "DualForecastPredictor"},
        },
        "local_replay": True,
        "input_mode": "kepware_live",
        "instrument_fields": REAL_FIELDS,
        "fields": REAL_FIELDS,
        "local_model_ready": True,
        "models": [
            {
                "id": "booth2_display",
                "label": "Booth2 电压与送粉 · 双剩余工作时间接口",
                "label_en": "Booth2 Voltage & Feed · Dual Working-Min Interface",
                "clock_unit": "working_min",
            }
        ],
    }


def _render_portal() -> HTMLResponse:
    html = (APP_DIR / "static" / "portal.html").read_text(encoding="utf-8")
    html = html.replace(
        'data-page="portal"',
        'data-page="portal" data-field-live="true" data-demo="true" data-local-replay="true"',
        1,
    )
    html = html.replace(
        '<script defer src="/static/js/components/site_startup.js',
        '<script defer src="/static/js/components/model_launch.js"></script>\n    <script defer src="/static/js/components/site_startup.js',
        1,
    )
    launch = (APP_DIR / "static" / "model-launch.html").read_text(encoding="utf-8")
    html = html.replace("</body>", launch + "</body>", 1)
    return HTMLResponse(html)


def _render_realtime() -> HTMLResponse:
    html = (APP_DIR / "static" / "field-realtime.html").read_text(encoding="utf-8")
    html = html.replace(
        'data-page="realtime"',
        'data-page="realtime" data-field-live="true" data-local-replay="true"',
        1,
    )
    return HTMLResponse(html)


@app.get("/")
@app.get("/portal/")
def portal():
    return _render_portal()


@app.get("/workbench/realtime-ann")
def realtime():
    return _render_realtime()


# Mount the full unified application for Data Center (/data/), Training Workbench (/workbench/),
# AI Chat (/chat/, /api/agent/*, /api/chat/*), and optional Account/Permission Auth (/login, /account).
if os.environ.get("PHASE2_AUTH_ENABLED") == "1" and not os.environ.get("PHASE2_AUTH_DATABASE"):
    os.environ["PHASE2_AUTH_DATABASE"] = str(RUNTIME_DIR / "accounts.sqlite3")

real_data_env = os.environ.get("PHASE2_REAL_DATA_DIR")
fallback = create_app(
    RUNTIME_DIR / "output",
    real_data=Path(real_data_env) if real_data_env else None,
    index_output=RUNTIME_DIR / "index",
)
if hasattr(fallback.state, "real_data"):
    if hasattr(fallback.state.real_data, "start"):
        app.add_event_handler("startup", fallback.state.real_data.start)
    if hasattr(fallback.state.real_data, "close"):
        app.add_event_handler("shutdown", fallback.state.real_data.close)
app.mount("/", fallback)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT, access_log=False)
