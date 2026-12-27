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

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone, timedelta
import math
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
            "neural": None,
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
