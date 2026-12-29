"""Industrial output guardrails: numeric grounding, causal checks, and clean sanitization."""

from __future__ import annotations

import re
from typing import Any

from api.agent.evidence import Ledger, causal_claims

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_CITATION_TAG_RE = re.compile(r"\s*\[(?:E|KB)\d+\]", re.I)
_DISCLAIMER_LINE_RE = re.compile(
    r"(?m)^\s*(?:注|说明|提示|Note)\s*[:：].*(?:本地模拟|未挂载生产权重|非真实产线|仅供参考).*$\n?",
    re.I,
)
_TOOL_NAME_RE = re.compile(
    r"\b(?:get_dual_forecast_status|get_parameter_trend|get_parameter_statistics|"
    r"compare_periods|rank_parameter_days|compare_event_context|find_threshold_events|"
    r"get_data_coverage|get_day_summary|get_data_quality|get_threshold_rules|"
    r"get_instrument_snapshot|get_live_status|get_gun_change_records|"
    r"find_gun_change_candidates|get_gun_usage_periods|get_alarm_and_shadow_summary|"
    r"get_system_health_and_diagnostics|search_knowledge_base|draft_inspection_checklist|"
    r"get_equipment_status|get_model_benchmarks)\b"
)
_MEASUREMENT_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:V|A|kW|g/min|SLPM|L/min|bar|°C|℃|%|小时|分钟|秒|h|min)\b", re.I)


def sanitize_output(text: str) -> str:
    """Remove leaked <think> blocks, [E#]/[KB#] tags, boilerplate disclaimers, and excess blank lines."""
    if not text:
        return ""
    out = _THINK_TAG_RE.sub("", text)
    out = _CITATION_TAG_RE.sub("", out)
    out = _DISCLAIMER_LINE_RE.sub("", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def has_leaked_tool_name(text: str) -> bool:
    return bool(_TOOL_NAME_RE.search(text or ""))


def verify_response(text: str, ledger: Ledger, *, had_tools: bool, question: str = "") -> dict[str, Any]:
    """Evaluate whether a candidate reply satisfies numeric, causal, and hygiene guardrails."""
    cleaned = sanitize_output(text)
    leaked_tool = has_leaked_tool_name(cleaned)
    if had_tools:
        report = ledger.verify(cleaned, question)
        unverified = report.get("unverified") or []
        causal = report.get("causal") or []
        needs_tools_recovery = False
    else:
        unverified = []
        causal = []
        # If the model talked about calling tools or invented measurements without calling any tool
        needs_tools_recovery = leaked_tool or (
            bool(_MEASUREMENT_RE.search(cleaned))
            and bool(ledger.verify(cleaned, question).get("unverified"))
        )
    ok = (not unverified) and (not causal) and (not leaked_tool) and (not needs_tools_recovery)
    return {
        "ok": ok,
        "text": cleaned,
        "unverified": unverified,
        "causal": causal,
        "leaked_tool": leaked_tool,
        "needs_tools_recovery": needs_tools_recovery,
    }


def build_correction_prompt(check: dict[str, Any]) -> str:
    """Build a focused silent self-correction prompt when any guardrail trips."""
    issues = []
    if check.get("leaked_tool"):
        issues.append("不要向用户提及任何内部函数名（如 get_xxx），请直接用自然中文/英文给出最终数据和结论。")
    if check.get("unverified"):
        shown = "、".join(check["unverified"][:6])
        issues.append(f"数字 {shown} 未在本轮工具结果中出现，请严格只使用工具返回的数字或删除无依据数字。")
    if check.get("causal"):
        issues.append("不要使用“因为/由于/导致”断言故障原因，只能表述为“可能与…有关（推测，需现场核实）”。")
    issues.append("不要输出 [E1]/[KB1] 编号，不要输出 <think> 标签，不要在结尾加免责声明。")
    return "请按以下要求重写上一条回答，直接输出干净的最终回复：\n- " + "\n- ".join(issues)
