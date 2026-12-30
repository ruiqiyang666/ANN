"""Isolated local simulation sessions. Each response is one atomic inference snapshot."""

from dataclasses import dataclass, field
import threading
import time
import uuid
from fastapi import HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from domain.contract import NUMERIC, FIELDS, STATES
from domain.real_contract import REAL_FIELDS
from domain.features import feature_rows
from domain.synthetic_stream import SimulationProfile, SimulatedStream


MODEL_ID = r"^[a-z][a-z0-9_]{0,31}$"  # built-in ids and the ids of mounted model bundles


class SimulationRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_id: str = Field(default="active", pattern=MODEL_ID)


class AdvanceRequest(SimulationRequest):
    expected_seq: int = Field(ge=0)
    steps: int = Field(default=1, ge=0, le=60)


@dataclass
class Session:
    stream: SimulatedStream
    touched: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)


class SimulationService:
    def __init__(self, runtime, real_monitor=None):
        self.runtime = runtime
        self.real_monitor = real_monitor
        self.profile = None
        self.sessions = {}
        self.lock = threading.RLock()

    def create(self, model_id="active"):
        with self.lock:
            now = time.monotonic()
            self.sessions = {key: value for key, value in self.sessions.items() if now - value.touched < 1800}
            if len(self.sessions) >= 16:
                raise HTTPException(429, "模拟会话数量已达上限，请稍后重试")
            if self.profile is None and not self.runtime.readiness()["ready"]:
                self.profile = SimulationProfile.code_defaults()
            if self.profile is None:
                measured = None
                if self.real_monitor is not None:
                    try:
                        measured = self.real_monitor.snapshot()["inputs"]
                    except HTTPException:
                        pass  # Model artifacts alone are sufficient for simulation.
                source = next(g for g in self.runtime.manifest()["guns"] if g.get("split") == "train")
                self.profile = SimulationProfile(self.runtime.gun_frame(source["gun_id"]), self.runtime.model(), measured)
            session_id = uuid.uuid4().hex
            session = Session(SimulatedStream(self.profile))
            session.stream.append(60)
            self.sessions[session_id] = session
        return self.snapshot(session_id, session, model_id)

    def advance(self, session_id, expected_seq, steps=1, model_id="active"):
        with self.lock:
            session = self.sessions.get(session_id)
        if session is None or time.monotonic() - session.touched >= 1800:
            raise HTTPException(404, "模拟会话已过期，请重新生成")
        with session.lock:
            if expected_seq != session.stream.seq:
                raise HTTPException(409, "采样序号已变化，请重新生成")
            session.touched = time.monotonic()
            session.stream.append(steps)
            return self.snapshot(session_id, session, model_id)

    def remove(self, session_id):
        with self.lock:
            self.sessions.pop(session_id, None)

    def current(self, session_id, model_id="active"):
        with self.lock:
            session = self.sessions.get(session_id)
        if session is None or time.monotonic() - session.touched >= 1800:
            raise HTTPException(404, "模拟会话已过期，请重新生成")
        with session.lock:
            session.touched = time.monotonic()
            return self.snapshot(session_id, session, model_id)

    def snapshot(self, session_id, session, model_id):
        frame = session.stream.frame()
        can_predict = self.runtime.readiness()["ready"] and self.profile.basis != "code_defaults"
        prediction = self.runtime.predict(frame, model_id, trace=True) if can_predict else dict(
            status="model_unavailable", outputs=None, neural=None,
            prediction_ready=False, reason="模拟采样运行中，等待模型接入",
        )
        current = frame.iloc[-1]
        features = feature_rows(frame, [len(frame) - 1])[0] if can_predict else None
        baseline = self.runtime.model() if can_predict else None
        sid = STATES.index(current.operation_state)
        def rows(view):
            return [dict(row, timestamp=row["timestamp"].isoformat()) for row in view.to_dict("records")]
        prediction.update(
            session_id=session_id, data_source="simulated", simulation_basis=self.profile.basis,
            prediction_ready=can_predict, seq=int(current.seq),
            timestamp=current.timestamp.isoformat(),
            inputs={f["key"]: float(current[f["key"]]) if f["type"] == "number" else str(current[f["key"]]) for f in FIELDS},
            window=rows(frame.iloc[-60:]), instrument=session.stream.instrument_snapshot(session_id),
            features=[dict(key=key, current=float(features[j]), mean=float(features[19+j]),
                std=float(features[38+j]), slope=float(features[57+j]),
                baseline=float(baseline["normal_mean"][sid,j]), baseline_std=float(baseline["normal_std"][sid,j]),
                z=float((features[j]-baseline["normal_mean"][sid,j])/max(baseline["normal_std"][sid,j],1e-6))) for j,key in enumerate(NUMERIC)] if can_predict else [],
        )
        if prediction.get("neural"):
            prediction["neural"]["sample_id"] = f"{session_id}:{current.seq}:{model_id}"
        return prediction


class Real28Sessions:
    """HTTP errors for the recorded-replay provider; same surface as SimulationService."""

    def __init__(self, replay):
        self.replay = replay

    def _call(self, method, *args):
        try:
            return method(*args)
        except KeyError as cause:
            raise HTTPException(404, str(cause.args[0]))
        except ValueError as cause:
            raise HTTPException(409, str(cause))
        except OverflowError as cause:
            raise HTTPException(429, str(cause))

    def create(self, model_id="active"):
        return self._call(self.replay.create, model_id)

    def advance(self, session_id, expected_seq, steps=1, model_id="active"):
        return self._call(self.replay.advance, session_id, expected_seq, steps, model_id)

    def current(self, session_id, model_id="active"):
        return self._call(self.replay.current, session_id, model_id)

    def remove(self, session_id):
        self.replay.remove(session_id)


def register_simulation_routes(app, runtime):
    # The real 28-input replay replaces the code-generated stream entirely: its model
    # was fit on recorded readings and must never be fed synthetic values.
    replay = getattr(app.state, "real28", None)
    service = Real28Sessions(replay) if replay is not None else SimulationService(runtime, app.state.real_monitor)
    app.state.simulation = service

    @app.get("/api/simulation/config")
    def configuration():
        local_mock = getattr(app.state, "local_mock", None)
        if local_mock is not None:
            return local_mock.config()
        from inference.model_interface import environment_meta
        observer = getattr(app.state, "field_observer", None)
        booth2 = getattr(observer, "booth2", None)
        if observer is not None and getattr(booth2, "adapter_runner", None) is not None:
            adapter = booth2.adapter
            alt_adapters = getattr(booth2, "alt_adapters", {}) or {}
            mode = getattr(app.state, "runtime_mode", "company")
            meta = environment_meta(
                mode,
                model_ready=True,
                model_name=getattr(adapter, "model_name", "PlasmaSurvNet v2.0"),
                is_mock_model=False,
            )
            models = [
                {
                    "id": "booth2_display",
                    "label": f"{adapter.model_name} · 双剩余工作时间",
                    "label_en": f"{adapter.model_name} · Dual Working-Min",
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
                    for mid, pred in alt_adapters.items()
                ],
            ]
            return dict(
                model_kind="real28",
                prediction_ready=True,
                booth2_display=True,
                real28={
                    "version": "dual_working_min_v1",
                    "period": "Company Live (Kepware)",
                    "neural": bool(getattr(adapter, "supports_neural", False)),
                    "algorithms": {
                        "voltage": getattr(adapter, "electrode_model_name", adapter.model_name),
                        "feed": getattr(adapter, "feed_model_name", adapter.model_name),
                    },
                },
                fields=REAL_FIELDS,
                instrument_fields=REAL_FIELDS,
                states=STATES,
                simulation_ready=False,
                models=models,
                **meta,
            )
        if replay is not None:
            extra = {"booth2_display": True} if getattr(booth2, "enabled", False) else {}
            mode = getattr(app.state, "runtime_mode", "company" if observer is not None else "local_replay")
            meta = environment_meta(mode, model_ready=True, model_name="booth2_live" if extra else "real28")
            return dict(
                fields=FIELDS, instrument_fields=REAL_FIELDS, states=STATES,
                simulation_ready=True, lifetime=None, validation=None, **meta, **extra, **replay.config(),
            )
        ready = runtime.readiness()["ready"]
        meta = environment_meta(getattr(app.state, "runtime_mode", "local_replay"), model_ready=ready, model_name="simulated21" if ready else "unconfigured")
        return dict(
            fields=FIELDS, instrument_fields=REAL_FIELDS, states=STATES,
            simulation_ready=True, prediction_ready=ready, **meta,
            model_kind="simulated21" if ready else None,
            neural=runtime.neural.summary() if ready and runtime.neural.ready() else None,
            lifetime=runtime.read("neural/lifetime_summary.json") if ready else None,
            validation=runtime.read("验证结果.json") if ready else None,
        )

    @app.post("/api/simulation/sessions")
    def create_session(body: SimulationRequest):
        return service.create(body.model_id)

    @app.post("/api/simulation/sessions/{session_id}/advance")
    def advance_session(session_id: str, body: AdvanceRequest):
        return service.advance(session_id, body.expected_seq, body.steps, body.model_id)

    @app.get("/api/simulation/sessions/{session_id}")
    def current_session(session_id: str, model_id: str = Query(default="active", pattern=MODEL_ID)):
        return service.current(session_id, model_id)

    @app.delete("/api/simulation/sessions/{session_id}")
    def remove_session(session_id: str):
        service.remove(session_id)
        return {"status": "closed"}
