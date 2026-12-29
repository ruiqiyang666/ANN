"""Extract compact, program-verified inline visual cards from agent tool outputs.

Zero extra LLM calls: visuals are derived directly from structured tool results
so Vega can render Gemini-style dual forecast cards, SVG trend sparklines, and
period comparison cards alongside concise prose.
"""

from __future__ import annotations

import math
from typing import Any

from domain.real_contract import REAL_FIELDS

_FIELDS = {f["key"]: f for f in REAL_FIELDS}


def _num(v: Any) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
        return float(v)
    return None


def extract_visual(tool_name: str, result: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a compact visual descriptor for supported tool outputs, else None."""
    if not isinstance(result, dict) or "error" in result:
        return None

    if tool_name in ("get_dual_forecast_status", "draft_inspection_checklist"):
        elec = result.get("electrode") or {}
        feed = result.get("feed") or {}
        e_h = _num(elec.get("remaining_hours"))
        f_h = _num(feed.get("remaining_hours"))
        if e_h is None and f_h is None:
            return None
        return {
            "kind": "dual_forecast",
            "model_name": result.get("model_name"),
            "timestamp": str(result.get("timestamp") or "")[:19].replace("T", " "),
            "electrode": {
                "hours": round(e_h, 1) if e_h is not None else None,
                "minutes": _num(elec.get("remaining_working_min")),
                "risk_pct": _num(elec.get("risk_150m_pct")),
                "interval_hours": elec.get("interval_25_75_hours"),
                "alert": bool(elec.get("alert_active")),
            },
            "feed": {
                "hours": round(f_h, 1) if f_h is not None else None,
                "minutes": _num(feed.get("remaining_working_min")),
                "risk_pct": _num(feed.get("risk_150m_pct")),
                "alert": bool(feed.get("alert_active")),
            },
        }

    if tool_name == "get_parameter_trend":
        buckets = result.get("buckets") or []
        stats = result.get("stats") or {}
        if not buckets or not isinstance(stats, dict):
            return None
        series = []
        bucket_times = [str(b.get("start") or "") for b in buckets]
        for key, st in list(stats.items())[:2]:
            if key not in _FIELDS:
                continue
            pts = []
            for b in buckets:
                val = b.get(key)
                if isinstance(val, list) and val and _num(val[0]) is not None:
                    pts.append(round(float(val[0]), 3))
                elif _num(val) is not None:
                    pts.append(round(float(val), 3))
                else:
                    pts.append(None)
            valid_idx = [i for i, p in enumerate(pts) if p is not None]
            if len(valid_idx) < 2:
                continue
            lo, hi = valid_idx[0], valid_idx[-1]
            trimmed_pts = pts[lo : hi + 1]
            trimmed_times = bucket_times[lo : hi + 1]
            series.append(
                {
                    "field": key,
                    "label": _FIELDS[key]["name"],
                    "unit": _FIELDS[key]["unit"],
                    "points": trimmed_pts,
                    "times": trimmed_times,
                    "mean": _num(st.get("mean")),
                    "min": _num(st.get("min")),
                    "max": _num(st.get("max")),
                }
            )
        if not series:
            return None
        links = result.get("links") or []
        return {
            "kind": "trend_spark",
            "start": str(result.get("start") or "")[:16].replace("T", " "),
            "end": str(result.get("end") or "")[:16].replace("T", " "),
            "series": series,
            "link": links[0] if links else None,
        }

    if tool_name == "compare_periods":
        changes = result.get("changes") or {}
        if not isinstance(changes, dict) or not changes:
            return None
        rows = []
        for key, item in list(changes.items())[:4]:
            if not isinstance(item, dict):
                continue
            cur = _num(item.get("mean"))
            base = _num(item.get("baseline_mean"))
            if cur is None and base is None:
                continue
            rows.append(
                {
                    "field": key,
                    "label": _FIELDS.get(key, {}).get("name", key),
                    "unit": item.get("unit") or _FIELDS.get(key, {}).get("unit", ""),
                    "current": round(cur, 2) if cur is not None else None,
                    "baseline": round(base, 2) if base is not None else None,
                    "diff": _num(item.get("difference")),
                    "pct": _num(item.get("percent_change")),
                }
            )
        if not rows:
            return None
        return {
            "kind": "period_compare",
            "current_range": f"{str(result.get('start') or '')[5:16]} ~ {str(result.get('end') or '')[5:16]}".replace("T", " "),
            "baseline_range": f"{str(result.get('baseline_start') or '')[5:16]} ~ {str(result.get('baseline_end') or '')[5:16]}".replace("T", " "),
            "rows": rows,
        }

    return None
