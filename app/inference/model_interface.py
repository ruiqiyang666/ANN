"""Standard model integration contract for the Phase2 Dashboard.

The dashboard stays decoupled from training code, datasets, and model weights.
Any algorithm implementation (e.g. V7 / V7.2 / V7.3 / future V8) only needs to
implement :class:`DualForecastPredictor` and return :class:`DualForecastResult`
(or its JSON-serializable dict via :meth:`DualForecastResult.to_board_payload`).

Primary dual outputs (both measured in energized working minutes):
1. ``voltage``: Remaining energized working minutes until the next low-voltage
   product starts (effective spray mean voltage < 51 V).
2. ``feed``: Remaining energized working minutes until the next out-of-range
   feed-rate product starts (active hopper mean feed rate < 9.1 or > 11.1 g/min).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone, timedelta
import importlib
import logging
import math
import os
import threading
import time
from typing import Any, Literal, Protocol, runtime_checkable

BEIJING_TZ = timezone(timedelta(hours=8))

ClockUnit = Literal["working_min", "calendar_min"]
ForecastStatus = Literal[
    "ok",
    "ready",
    "unpowered",
    "idle",
    "waiting_samples",
    "waiting_history",
    "history_delayed",
    "waiting_cycle",
    "paused_stale",
    "model_unavailable",
    "offline",
    "stalled",
    "error",
]

VOLTAGE_TARGET = "next_single_low_voltage_product_start"
FEED_TARGET = "next_single_feed_outside_product_start"
DEFAULT_WARNING_WINDOW_MIN = 150.0


@dataclass(frozen=True)
class ChannelForecast:
    """Single-channel remaining-time forecast (voltage or feed)."""

    prediction_target: str
    predicted_remaining_min: float | None
    clock_unit: ClockUnit = "working_min"
    status: ForecastStatus = "ready"
    processing_eligible: bool = True
    alarm_triggered: bool = False
    alarm_latched: bool = False
    first_alarm_at: str | None = None
    notification_id: str | None = None
    published_failures: int = 0
    warning_threshold_min: float = DEFAULT_WARNING_WINDOW_MIN
    predicted_alarm_offset_min: float | None = None
    model_id: str = "unconfigured"
    model_version: str = "unconfigured"
    # Optional wall-clock estimates (applicable only when clock_unit == "calendar_min")
    predicted_product_start: str | None = None
    suggested_notification_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if payload["predicted_alarm_offset_min"] is None and self.predicted_remaining_min is not None:
            payload["predicted_alarm_offset_min"] = round(
                self.predicted_remaining_min - self.warning_threshold_min, 2
            )
        return payload


@dataclass(frozen=True)
class DualForecastResult:
    """Normalized dual remaining-time payload consumed by the dashboard UI."""

    status: ForecastStatus
    cycle_id: str
    last_processing_at: str
    requested_as_of: str
    voltage: ChannelForecast
    feed: ChannelForecast
    data_mode: str = "external_inputs"
    model_status: str = "research_display"
    data_age_seconds: float = 0.0
    stale: bool = False
    model_id: str = "booth2_display"
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    neural: dict[str, Any] | None = None
    outputs_extra: dict[str, Any] = field(default_factory=dict)

    def to_inference_response(self) -> dict[str, Any]:
        """Convert to the ``inference`` object expected by ``/api/real/field-snapshot``."""
        board = {
            "cycle_id": self.cycle_id,
            "last_processing_at": self.last_processing_at,
            "requested_as_of": self.requested_as_of,
            "data_mode": self.data_mode,
            "model_status": self.model_status,
            "data_age_seconds": self.data_age_seconds,
            "stale": self.stale,
            "clock_unit": self.voltage.clock_unit,
            "voltage": self.voltage.to_dict(),
            "feed": self.feed.to_dict(),
            **self.extra,
        }
        return {
            "model_id": self.model_id,
            "status": self.status,
            "reason": self.reason or ("模型预测正常" if self.status == "ok" else self.status),
            "outputs": None,
            "neural": self.neural,
            "features": [],
            "booth2": board,
        }


@runtime_checkable
class DualForecastPredictor(Protocol):
    """Protocol implemented by any model adapter plugged into the dashboard."""

    @property
    def model_name(self) -> str: ...

    def predict(
        self,
        *,
        cycle_id: str,
        as_of: datetime,
        recent_rows: list[dict[str, Any]],
        completed_products: list[dict[str, Any]] | None = None,
    ) -> DualForecastResult: ...


class UnconfiguredPredictor:
    """Safe fallback when no external model weights are mounted."""

    model_name = "unconfigured"

    def predict(
        self,
        *,
        cycle_id: str,
        as_of: datetime,
        recent_rows: list[dict[str, Any]],
        completed_products: list[dict[str, Any]] | None = None,
    ) -> DualForecastResult:
        iso = as_of.astimezone(BEIJING_TZ).isoformat()
        empty_v = ChannelForecast(
            prediction_target=VOLTAGE_TARGET,
            predicted_remaining_min=None,
            status="model_unavailable",
            processing_eligible=False,
            model_id="unconfigured",
            model_version="none",
        )
        empty_f = ChannelForecast(
            prediction_target=FEED_TARGET,
            predicted_remaining_min=None,
            status="model_unavailable",
            processing_eligible=False,
            model_id="unconfigured",
            model_version="none",
        )
        return DualForecastResult(
            status="model_unavailable",
            cycle_id=cycle_id,
            last_processing_at=iso,
            requested_as_of=iso,
            voltage=empty_v,
            feed=empty_f,
            reason="待模型接入（未挂载外部权重）",
        )


class MockDualPredictor:
    """Deterministic zero-dependency mock predictor for local UI development & QA."""

    model_name = "mock_dual_working_min_v1"

    def __init__(self, *, base_voltage_min: float = 215.0, base_feed_min: float = 165.0) -> None:
        self._base_voltage_min = base_voltage_min
        self._base_feed_min = base_feed_min
        self._first_feed_alarm: str | None = None

    def predict(
        self,
        *,
        cycle_id: str,
        as_of: datetime,
        recent_rows: list[dict[str, Any]],
        completed_products: list[dict[str, Any]] | None = None,
    ) -> DualForecastResult:
        now_bj = as_of.astimezone(BEIJING_TZ)
        iso = now_bj.isoformat()
        phase = (now_bj.timestamp() % 3600.0) / 60.0  # smooth 0..60 min wave
        v_rem = max(15.0, round(self._base_voltage_min - phase * 0.8 + 4.0 * math.sin(phase / 5.0), 1))
        f_rem = max(10.0, round(self._base_feed_min - phase * 0.6 + 3.0 * math.cos(phase / 4.0), 1))
        v_alert = v_rem <= DEFAULT_WARNING_WINDOW_MIN
        f_alert = f_rem <= DEFAULT_WARNING_WINDOW_MIN
        if f_alert and self._first_feed_alarm is None:
            self._first_feed_alarm = iso

        voltage = ChannelForecast(
            prediction_target=VOLTAGE_TARGET,
            predicted_remaining_min=v_rem,
            clock_unit="working_min",
            status="ready",
            processing_eligible=True,
            alarm_triggered=v_alert,
            alarm_latched=v_alert,
            first_alarm_at=iso if v_alert else None,
            notification_id=f"MOCK-V-{cycle_id}" if v_alert else None,
            published_failures=0,
            model_id="mock_voltage_v72_compat",
            model_version="mock-v7.2-contract",
        )
        feed = ChannelForecast(
            prediction_target=FEED_TARGET,
            predicted_remaining_min=f_rem,
            clock_unit="working_min",
            status="ready",
            processing_eligible=True,
            alarm_triggered=f_alert,
            alarm_latched=f_alert,
            first_alarm_at=self._first_feed_alarm if f_alert else None,
            notification_id=f"MOCK-F-{cycle_id}" if f_alert else None,
            published_failures=0,
            model_id="mock_feed_v7_compat",
            model_version="mock-v7-contract",
        )
        return DualForecastResult(
            status="ok",
            cycle_id=cycle_id,
            last_processing_at=iso,
            requested_as_of=iso,
            voltage=voltage,
            feed=feed,
            data_mode="external_inputs",
            model_status="research_display",
            reason="本地模拟接口演示（未挂载生产权重）",
        )


def load_predictor(spec: str | None = None) -> DualForecastPredictor:
    """Resolve a predictor adapter by name or ``module.path:ClassName``.

    Supported built-in values:
    - ``"unconfigured"`` (or empty): safe fallback showing "待模型接入"
    - ``"mock"``: zero-dependency :class:`MockDualPredictor`
    - ``"pkg.mod:ClassName"``: dynamically imports and instantiates an external
      :class:`DualForecastPredictor` adapter (e.g. V7.2 / V8).
    """
    chosen = (spec if spec is not None else os.getenv("PHASE2_MODEL_ADAPTER", "")).strip()
    if not chosen or chosen.lower() == "unconfigured":
        return UnconfiguredPredictor()
    if chosen.lower() == "mock":
        v_env = os.getenv("PHASE2_MOCK_VOLTAGE_MIN", "").strip()
        f_env = os.getenv("PHASE2_MOCK_FEED_MIN", "").strip()
        kwargs: dict[str, float] = {}
        if v_env:
            kwargs["base_voltage_min"] = float(v_env)
        if f_env:
            kwargs["base_feed_min"] = float(f_env)
        return MockDualPredictor(**kwargs)
    if ":" not in chosen:
        raise ValueError(f"Invalid PHASE2_MODEL_ADAPTER '{chosen}'; expected 'mock', 'unconfigured', or 'module:Class'")
    mod_name, cls_name = chosen.split(":", 1)
    module = importlib.import_module(mod_name)
    factory = getattr(module, cls_name)
    instance = factory()
    if not isinstance(instance, DualForecastPredictor):
        raise TypeError(f"{chosen} does not implement DualForecastPredictor")
    return instance


class IsolatedPredictorRunner:
    """Non-blocking background runner with timeout guard & circuit breaker for any predictor.

    Ensures slow or failing external model adapters (e.g. PyTorch / V7.2 / V8)
    never block FastAPI request handling or stall dashboard telemetry.
    """

    def __init__(
        self,
        predictor: DualForecastPredictor,
        *,
        timeout_seconds: float | None = None,
        min_interval_seconds: float | None = None,
    ) -> None:
        self.predictor = predictor
        self.timeout_seconds = float(
            timeout_seconds
            if timeout_seconds is not None
            else os.getenv("PHASE2_MODEL_TIMEOUT_SECONDS", "5.0")
        )
        self.min_interval_seconds = float(
            min_interval_seconds
            if min_interval_seconds is not None
            else os.getenv("PHASE2_MODEL_INTERVAL_SECONDS", "1.0")
        )
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="phase2-model"
        )
        self._future = None
        self._submitted_at: float = 0.0
        self._next_run_at: float = 0.0
        self._last_response: dict[str, Any] | None = None
        self._last_latency_ms: float | None = None
        self._timeouts: int = 0
        self._errors: int = 0

    def _run_once(
        self,
        cycle_id: str,
        as_of: datetime,
        recent_rows: list[dict[str, Any]],
        completed_products: list[dict[str, Any]] | None,
    ) -> tuple[dict[str, Any], float]:
        started = time.perf_counter()
        result = self.predictor.predict(
            cycle_id=cycle_id,
            as_of=as_of,
            recent_rows=recent_rows,
            completed_products=completed_products,
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return result.to_inference_response(), latency_ms

    def _harvest_locked(self, now: float) -> None:
        if self._future is None:
            return
        if self._future.done():
            try:
                response, latency_ms = self._future.result()
                self._last_response = response
                self._last_latency_ms = latency_ms
            except Exception:
                logging.getLogger(__name__).exception("Isolated model adapter failed")
                self._errors += 1
                self._last_response = {
                    "model_id": "booth2_display",
                    "status": "error",
                    "reason": "模型适配器推理异常，已触发保护",
                    "outputs": None,
                    "neural": None,
                    "features": [],
                }
            finally:
                self._future = None
                self._next_run_at = now + self.min_interval_seconds
            return

        if now - self._submitted_at > self.timeout_seconds:
            logging.getLogger(__name__).warning(
                "Model adapter '%s' exceeded %.2fs timeout; recycling worker",
                self.predictor.model_name,
                self.timeout_seconds,
            )
            self._timeouts += 1
            self._future.cancel()
            self._future = None
            if self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="phase2-model")
            self._next_run_at = now + max(self.min_interval_seconds, 2.0)
            self._last_response = {
                "model_id": "booth2_display",
                "status": "error",
                "reason": f"模型推理超时（>{self.timeout_seconds:.1f}s），已触发保护",
                "outputs": None,
                "neural": None,
                "features": [],
            }

    def evaluate(
        self,
        *,
        cycle_id: str,
        as_of: datetime,
        recent_rows: list[dict[str, Any]],
        completed_products: list[dict[str, Any]] | None = None,
        cold_wait_seconds: float = 0.05,
    ) -> dict[str, Any]:
        """Return latest response without blocking the event loop beyond ``cold_wait_seconds``."""
        future_to_wait = None
        with self._lock:
            now = time.monotonic()
            self._harvest_locked(now)
            if self._future is None and now >= self._next_run_at:
                if self._executor is None:
                    self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="phase2-model")
                self._submitted_at = now
                self._future = self._executor.submit(
                    self._run_once, cycle_id, as_of, list(recent_rows), completed_products
                )
                if self._last_response is None and cold_wait_seconds > 0:
                    future_to_wait = self._future

        if future_to_wait is not None:
            try:
                future_to_wait.result(timeout=min(cold_wait_seconds, self.timeout_seconds))
            except (FutureTimeout, Exception):
                pass
            with self._lock:
                self._harvest_locked(time.monotonic())

        with self._lock:
            if self._last_response is not None:
                return dict(self._last_response)
            return {
                "model_id": "booth2_display",
                "status": "waiting_history",
                "reason": "模型正在后台计算首帧预测",
                "outputs": None,
                "neural": None,
                "features": [],
            }

    def diagnostics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "model_name": self.predictor.model_name,
                "timeout_seconds": self.timeout_seconds,
                "min_interval_seconds": self.min_interval_seconds,
                "in_flight": self._future is not None,
                "last_latency_ms": self._last_latency_ms,
                "timeouts": self._timeouts,
                "errors": self._errors,
            }

    def close(self) -> None:
        with self._lock:
            if self._future is not None:
                self._future.cancel()
                self._future = None
            if self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=True)
                self._executor = None


def environment_meta(
    mode: str,
    *,
    model_ready: bool,
    model_name: str = "unconfigured",
    is_mock_model: bool = False,
) -> dict[str, Any]:
    """Unified environment & model identity badges shared by backend and UI."""
    env_map = {
        "company": {
            "id": "company",
            "live_company": True,
            "zh": "公司现场 · 只读",
            "en": "Company live · Read-only",
            "tone": "live",
        },
        "local_replay": {
            "id": "local_replay",
            "live_company": False,
            "zh": "本地历史回放 · 非现场",
            "en": "Local replay · Offline",
            "tone": "local",
        },
        "local_mock": {
            "id": "local_mock",
            "live_company": False,
            "zh": "本地模拟测试 · 非现场",
            "en": "Local mock · Not live",
            "tone": "mock",
        },
    }
    env_badge = env_map.get(mode, env_map["local_mock"])
    if is_mock_model:
        model_badge = {
            "status": "mock",
            "ready": True,
            "real_weights": False,
            "name": model_name,
            "zh": "演示模拟接口（未接生产权重）",
            "en": "Mock interface (no prod weights)",
        }
    elif model_ready:
        model_badge = {
            "status": "ready",
            "ready": True,
            "real_weights": True,
            "name": model_name,
            "zh": f"已接入模型 · {model_name}",
            "en": f"Model active · {model_name}",
        }
    else:
        model_badge = {
            "status": "unconfigured",
            "ready": False,
            "real_weights": False,
            "name": "unconfigured",
            "zh": "待模型接入",
            "en": "Awaiting model",
        }
    return {"environment": env_badge, "model": model_badge}

