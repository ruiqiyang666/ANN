"""Domain-organized tool registry with parallel execution, visual extraction, and session-context capture."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from api.agent.tools import AgentTools
from api.agent.visuals import extract_visual

TOOL_DOMAINS: dict[str, str] = {
    # Live dual-forecast & site equipment
    "get_dual_forecast_status": "live",
    "get_live_status": "live",
    "get_equipment_status": "live",
    "get_instrument_snapshot": "live",
    # Historical data center & analysis
    "get_data_coverage": "history",
    "get_day_summary": "history",
    "get_parameter_trend": "history",
    "get_parameter_statistics": "history",
    "compare_periods": "history",
    "rank_parameter_days": "history",
    "compare_event_context": "history",
    "find_threshold_events": "history",
    "get_data_quality": "history",
    "get_threshold_rules": "history",
    "find_gun_change_candidates": "history",
    "get_gun_usage_periods": "history",
    "get_gun_change_records": "history",
    # Offline SOP / FMEA knowledge & checklists
    "search_knowledge_base": "knowledge",
    "draft_inspection_checklist": "knowledge",
    # System health & Shadow / audit operations
    "get_system_health_and_diagnostics": "ops",
    "get_alarm_and_shadow_summary": "ops",
    "get_model_benchmarks": "ops",
}


@dataclass
class ToolResult:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    elapsed: float
    domain: str
    visual: dict[str, Any] | None

    @property
    def ok(self) -> bool:
        return isinstance(self.result, dict) and "error" not in self.result


class ToolRegistry:
    """Clean facade over all registered domain tools with parallel execution and context tracking."""

    def __init__(self, app):
        self._app = app
        self._backend = AgentTools(app)

    @property
    def backend(self) -> AgentTools:
        return self._backend

    def specs(self, context: dict[str, Any]) -> list[dict[str, Any]]:
        return self._backend.specs(context)

    def catalog(self, context: dict[str, Any]) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {"live": [], "history": [], "knowledge": [], "ops": []}
        for s in self.specs(context):
            name = s["function"]["name"]
            dom = TOOL_DOMAINS.get(name, "ops")
            grouped.setdefault(dom, []).append(name)
        return grouped

    def execute_one(self, name: str, arguments: dict[str, Any], context: dict[str, Any]) -> ToolResult:
        args = arguments if isinstance(arguments, dict) else {}
        t0 = time.monotonic()
        res = self._backend.call(name, args, context)
        elapsed = round(time.monotonic() - t0, 2)
        vis = extract_visual(name, res)
        return ToolResult(
            name=name,
            arguments=args,
            result=res,
            elapsed=elapsed,
            domain=TOOL_DOMAINS.get(name, "ops"),
            visual=vis,
        )

    def execute_batch(
        self,
        calls: list[dict[str, Any]],
        context: dict[str, Any],
        *,
        max_workers: int = 4,
    ) -> list[ToolResult]:
        """Run 1+ tool calls cleanly (in parallel threads when multiple calls are issued)."""
        if not calls:
            return []
        if len(calls) == 1:
            c = calls[0]
            return [self.execute_one(c["name"], c.get("arguments") or {}, context)]

        def _run(c: dict[str, Any]) -> ToolResult:
            return self.execute_one(c["name"], c.get("arguments") or {}, context)

        with ThreadPoolExecutor(max_workers=min(max_workers, len(calls))) as pool:
            return list(pool.map(_run, calls))

    @staticmethod
    def extract_session_context(results: list[ToolResult]) -> dict[str, Any]:
        """Capture structured metadata from successful tool calls for multi-turn follow-up memory."""
        ctx: dict[str, Any] = {}
        for tr in results:
            if not tr.ok:
                continue
            ctx["last_tool"] = tr.name
            args = tr.arguments
            if args.get("start") and args.get("end"):
                ctx["last_start"] = str(args["start"])
                ctx["last_end"] = str(args["end"])
            elif isinstance(tr.result.get("range"), dict):
                r = tr.result["range"]
                if r.get("start") and r.get("end"):
                    ctx["last_start"] = str(r["start"])
                    ctx["last_end"] = str(r["end"])
            fields = args.get("fields")
            if isinstance(fields, list) and fields:
                ctx["last_fields"] = [str(f) for f in fields[:6]]
            elif isinstance(args.get("field"), str) and args["field"] != "all":
                ctx["last_fields"] = [args["field"]]
            if tr.name == "get_dual_forecast_status":
                e_al = bool((tr.result.get("electrode") or {}).get("alert_active"))
                f_al = bool((tr.result.get("feed") or {}).get("alert_active"))
                ctx["last_alert_channel"] = (
                    "both" if (e_al and f_al) else "voltage" if e_al else "feed" if f_al else "normal"
                )
        return ctx

    @staticmethod
    def call_signature(name: str, arguments: dict[str, Any]) -> str:
        return json.dumps([name, arguments if isinstance(arguments, dict) else {}], sort_keys=True, ensure_ascii=False)
