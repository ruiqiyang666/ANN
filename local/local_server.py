"""Local development & testing server for the Phase2 Dashboard.

Reuses the unified ``../app`` codebase and runs on loopback only (127.0.0.1:18925).

Modes (controlled via ``PHASE2_LOCAL_MODE``):
- ``mock`` (default): Zero-dependency mode with realistic 28-channel synthetic
  sensor readings and :class:`MockDualPredictor` returning dual working-minute
  forecasts (voltage & feed). Requires no dataset or model weights.
- ``replay``: Historical replay mode using local Parquet/bundle paths supplied
  via ``PHASE2_LOCAL_DATA_DIR``, ``PHASE2_REAL28_BUNDLE``, and
  ``PHASE2_RICKY_MODEL_DIR``.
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
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(LOCAL_DIR))

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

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
            inference = self.fallback.predict(cycle_id=self.cycle_id, as_of=now, recent_rows=rows).to_inference_response()
        else:
            inference = self.predictor.predict(cycle_id=self.cycle_id, as_of=now, recent_rows=rows).to_inference_response()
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
    if req.method == "POST":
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
        "contract_version": "dual_working_min_v1",
    }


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


@app.get("/api/agent/briefing")
def agent_briefing():
    return {
        "available": False,
        "reason": "本地 Mock 测试模式未启用历史简报索引",
        "mode": f"local_{MODE}",
    }


@app.get("/api/simulation/config")
def simulation_config():
    return {
        "model_kind": "real28",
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


def _render_page(name: str) -> HTMLResponse:
    html = (APP_DIR / "static" / name).read_text(encoding="utf-8")
    if name == "portal.html":
        html = html.replace(
            'data-page="portal"',
            'data-page="portal" data-field-live="true" data-demo="true" data-local-replay="true"',
            1,
        )
    elif name == "field-realtime.html":
        html = html.replace(
            'data-page="realtime"',
            'data-page="realtime" data-field-live="true" data-local-replay="true"',
            1,
        )
    return HTMLResponse(html)


@app.get("/")
@app.get("/portal/")
def portal():
    return _render_page("portal.html")


@app.get("/workbench/realtime-ann")
def realtime():
    return _render_page("field-realtime.html")


app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT, access_log=False)
