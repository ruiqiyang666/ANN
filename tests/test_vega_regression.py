"""Automated quality guardrails for frontend CSS layers, agent modules, and live Vega AI.

Usage:
  python -B tests/test_vega_regression.py                             # Fast static + unit checks
  python -B tests/test_vega_regression.py --live http://127.0.0.1:18925  # + 16-question live AI suite
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import types
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
STATIC_DIR = APP_DIR / "static"
CSS_DIR = STATIC_DIR / "css"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


LEAKED_TOOLS = (
    "get_dual_forecast_status",
    "get_parameter_trend",
    "compare_periods",
    "search_knowledge_base",
    "draft_inspection_checklist",
    "get_system_health_and_diagnostics",
    "get_alarm_and_shadow_summary",
    "get_live_status",
    "get_data_coverage",
    "get_day_summary",
    "find_threshold_events",
)

FORBIDDEN_DISCLAIMERS = (
    "本地模拟接口演示",
    "未挂载生产权重",
    "非真实产线数据",
)

DEAD_ASSETS = (
    "real-data.css",
    "site-startup.css",
    "real_trend.js",
    "workbench-life.js",
    "pressure_time.js",
)


def _brace_balance(text: str) -> int:
    s = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    s = re.sub(r'"(?:\\.|[^"\\])*"', '""', s)
    s = re.sub(r"'(?:\\.|[^'\\])*'", "''", s)
    return s.count("{") - s.count("}")


def test_static_frontend_integrity():
    from domain.portal_assets import PortalAssets

    # 1. CSS files: balanced braces, @layer present, zero @import, zero stale ?v=2026
    css_files = sorted(CSS_DIR.glob("*.css"))
    assert len(css_files) >= 25, f"Expected >= 25 CSS files, got {len(css_files)}"
    for f in css_files:
        txt = f.read_text(encoding="utf-8")
        assert _brace_balance(txt) == 0, f"Unbalanced braces in {f.name}"
        assert "@layer" in txt, f"Missing @layer declaration/wrapper in {f.name}"
        assert "@import" not in txt, f"Forbidden @import in {f.name}"
        assert "?v=2026" not in txt, f"Stale ?v=2026 cache-buster in {f.name}"

    # 2. HTML files: layers.css loaded first, all /static/ refs exist, zero dead asset refs
    html_files = sorted(STATIC_DIR.glob("*.html"))
    for h in html_files:
        txt = h.read_text(encoding="utf-8")
        assert "?v=2026" not in txt, f"Stale ?v=2026 in {h.name}"
        for dead in DEAD_ASSETS:
            assert dead not in txt, f"Dead asset {dead} referenced in {h.name}"
        stylesheets = re.findall(r'<link\b(?=[^>]*\brel="stylesheet")(?=[^>]*\bhref="(/static/[^"]+)")[^>]*>', txt)
        if stylesheets:
            assert stylesheets[0] == "/static/css/layers.css", (
                f"{h.name} must load /static/css/layers.css first, got {stylesheets[0]}"
            )
            assert stylesheets.count("/static/css/ds-system.css") <= 1, (
                f"Duplicate ds-system.css in {h.name}"
            )
        for ref in re.findall(r'(?:src|href)="(/static/[^"?#]+)"', txt):
            if "/portal-assets/" in ref:
                continue
            target = STATIC_DIR / ref.removeprefix("/static/")
            assert target.is_file(), f"Missing static asset {ref} referenced in {h.name}"

    # 3. PortalAssets bundling produces valid layered CSS
    assets = PortalAssets(APP_DIR)
    portal_html = (STATIC_DIR / "portal.html").read_text(encoding="utf-8")
    rendered = assets.render(portal_html)
    css_bundles = [k for k in assets.bundles if k.endswith(".css")]
    assert len(css_bundles) == 1, f"Expected 1 portal CSS bundle, got {css_bundles}"
    bundled_css = assets.bundles[css_bundles[0]].decode("utf-8")
    assert bundled_css.lstrip().startswith("/*") and "@layer reset, tokens, base, layout, pages, components, overrides;" in bundled_css[:300]
    assert _brace_balance(bundled_css) == 0, "Bundled portal CSS has unbalanced braces"
    assert "/static/portal-assets/" in rendered
    print("PASS: Static frontend & CSS @layer integrity")


def test_agent_unit_contracts():
    from api.agent.intent_router import route_initial_query
    from api.agent.prompts import build_system_prompt, default_diagnose_prompt
    from api.agent.prewarm import AlertDiagnosisCache, alert_signature
    from api.agent.visuals import extract_visual
    from api.agent.evidence import system_facts

    fake_app = types.SimpleNamespace(
        state=types.SimpleNamespace(
            real_data=types.SimpleNamespace(manifest={"start": "2026-08-15 00:00:00", "end": "2026-11-01 23:59:59"}),
            field_observer=None,
            history=None,
        )
    )

    # 1. Prompts contain no legacy GRU-16 or stale unintegrated-model text
    sys_zh, _ = build_system_prompt(fake_app, {"scope": "real", "data_view": {}}, "zh")
    sys_en, _ = build_system_prompt(fake_app, {"scope": "real", "data_view": {}}, "en")
    assert "GRU-16" not in sys_zh
    assert "28 参数实测数据尚未接入" not in sys_zh
    assert "Respond in English." in sys_en
    assert "3 条简短中文要点" in default_diagnose_prompt("zh")
    assert "3 concise engineering bullets" in default_diagnose_prompt("en")

    # 2. Intent router precision
    should_live = [
        "模型输出是什么",
        "告诉我模型的实时输出是什么",
        "现在电极还能用多久",
        "当前送粉正常吗",
        "现在有没有触发预警",
        "What is the current model output?",
        "remaining electrode life",
    ]
    for q in should_live:
        r = route_initial_query(fake_app, q)
        assert r and r["name"] == "get_dual_forecast_status", f"Expected live route for {q!r}, got {r}"

    should_not_live = [
        "看看8月15日15点到16点喷枪电压和电流趋势",
        "对比8月15日和8月16日的喷枪电压",
        "你好",
    ]
    for q in should_not_live:
        r = route_initial_query(fake_app, q)
        assert r is None, f"Should NOT force live route for {q!r}, got {r}"

    kb_r = route_initial_query(fake_app, "送粉波动大怎么排查")
    assert kb_r and kb_r["name"] == "search_knowledge_base", f"Expected KB route, got {kb_r}"
    trl_r = route_initial_query(fake_app, "什么是TRL 4报警流程")
    assert trl_r and trl_r["name"] == "search_knowledge_base", f"Expected KB route, got {trl_r}"

    cov_r = route_initial_query(fake_app, "历史实测数据覆盖了哪些日期")
    assert cov_r and cov_r["name"] == "get_data_coverage", f"Expected coverage route, got {cov_r}"
    hlt_r = route_initial_query(fake_app, "查一下当前系统采集、数据索引和模型运行健康状态")
    assert hlt_r and hlt_r["name"] == "get_system_health_and_diagnostics", f"Expected health route, got {hlt_r}"

    # 3. AlertDiagnosisCache bucketing & TTL
    sig = alert_signature({"electrode": {"alert_active": False, "remaining_hours": 3.5}, "feed": {"alert_active": True, "remaining_hours": 2.1}})
    assert sig[0] == "feed"
    cache = AlertDiagnosisCache(fake_app, None, None, "qwen3:8b", ttl_seconds=60.0)
    cache.put((sig, "zh", "qwen3:8b"), text="ok", visuals=[], tools=[], model="qwen3:8b")
    assert cache.get((sig, "zh", "qwen3:8b"))["text"] == "ok"

    # 4. Visuals extraction & evidence system constants
    vis = extract_visual(
        "get_dual_forecast_status",
        {"electrode": {"remaining_hours": 3.4, "alert_active": False}, "feed": {"remaining_hours": 2.1, "alert_active": True}},
    )
    assert vis and vis["kind"] == "dual_forecast" and vis["electrode"]["hours"] == 3.4 and vis["feed"]["alert"] is True
    sf_vals = {f.get("value") for f in system_facts()}
    for val in (51.0, 9.1, 11.1, 150, 2.5, 33):
        assert val in sf_vals, f"Missing system constant {val} in evidence.system_facts()"

    # 5. New modular app/agent/ engine contracts (provider, SQLite SessionStore, guardrails)
    from agent.provider import OllamaProvider, OpenAICompatProvider
    from agent.memory import SessionStore
    from agent.guardrails import sanitize_output, has_leaked_tool_name

    oai = OpenAICompatProvider("http://127.0.0.1:8000", "qwen3-32b")
    assert oai.kind == "openai_compat" and "tools" in oai.capabilities("qwen3-32b")
    oll = OllamaProvider("http://127.0.0.1:11434", "qwen3:8b")
    assert oll.kind == "ollama"

    store = SessionStore(":memory:")
    sid = store.append_turn(
        "sess_test_001",
        "owner_a",
        user_text="看看8月15日电压",
        assistant_text="平均 51.0 V",
        tool_context={"last_start": "2026-08-15 15:00", "last_end": "2026-08-15 16:00", "last_fields": ["Voltage"]},
    )
    assert sid == "sess_test_001"
    assert store.get_session(sid, "owner_b") is None  # strict per-owner isolation
    loaded = store.get_session(sid, "owner_a")
    assert loaded and len(loaded["messages"]) == 2
    hint = store.format_memory_hint(sid, "owner_a")
    assert "2026-08-15 15:00" in hint and "Voltage" in hint
    assert store.delete_session(sid, "owner_a") is True

    cleaned = sanitize_output("<think>secret</think>电压 54 V [E1] [KB2]\n注：此为本地模拟接口演示，非真实产线数据。")
    assert "<think>" not in cleaned and "[E1]" not in cleaned and "本地模拟接口演示" not in cleaned
    assert has_leaked_tool_name("请调用 get_dual_forecast_status 获取") is True

    print("PASS: Agent module unit contracts (prompts, router, cache, visuals, evidence, app/agent core)")


def _post_ndjson(base_url: str, path: str, payload: dict, timeout: int = 120) -> list[dict]:
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Origin": base_url.rstrip("/"),
            "X-Phase2-Request": "1",
        },
    )
    events = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"HTTP {resp.status} for {path}"
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if line:
                events.append(json.loads(line))
    return events


def _assert_clean_reply(label: str, events: list[dict], expect_visual: str | None = None):
    types_seen = [e.get("type") for e in events]
    errors = [e for e in events if e.get("type") == "error"]
    assert not errors, f"[{label}] Got errors: {errors}"
    assert "done" in types_seen, f"[{label}] Missing done event: {types_seen}"
    assert "retract" not in types_seen and "revise" not in types_seen, (
        f"[{label}] UI flash event emitted: {types_seen}"
    )
    text = "".join(e.get("text", "") for e in events if e.get("type") == "token").strip()
    assert len(text) >= 6, f"[{label}] Empty or too-short reply: {text!r}"
    assert "未能从当前工具结果中生成有效回复" not in text, f"[{label}] Hit empty fallback reply: {text!r}"
    for tool in LEAKED_TOOLS:
        assert tool not in text, f"[{label}] Leaked internal tool name {tool!r} in: {text!r}"
    assert not re.search(r"\[(?:E|KB)\d+\]", text), f"[{label}] Leaked citation tag in: {text!r}"
    assert "<think>" not in text and "</think>" not in text, f"[{label}] Leaked <think> in: {text!r}"
    for phrase in FORBIDDEN_DISCLAIMERS:
        assert phrase not in text, f"[{label}] Leaked boilerplate disclaimer {phrase!r} in: {text!r}"
    vis_types = [e["visual"]["kind"] for e in events if e.get("type") == "visual" and isinstance(e.get("visual"), dict)]
    assert len(vis_types) == len(set(vis_types)), f"[{label}] Duplicate visual cards emitted: {vis_types}"
    if expect_visual:
        assert expect_visual in vis_types, f"[{label}] Expected visual {expect_visual!r}, got {vis_types}"
    return text, vis_types


def test_live_vega_regression(base_url: str):
    # 0. Check status & KB endpoints first
    with urllib.request.urlopen(base_url.rstrip("/") + "/api/agent/status", timeout=15) as r:
        st = json.loads(r.read().decode("utf-8"))
    assert st.get("connected"), f"Local Ollama not connected on {base_url}: {st}"
    assert st.get("kb_count", 0) >= 7
    with urllib.request.urlopen(base_url.rstrip("/") + "/api/agent/kb", timeout=15) as r:
        kb = json.loads(r.read().decode("utf-8"))
    assert kb.get("offline") is True and kb.get("count", 0) >= 7

    # 1. One-click diagnose endpoint
    diag_events = _post_ndjson(base_url, "/api/agent/diagnose", {"channel": "auto", "language": "zh"})
    txt, vis = _assert_clean_reply("diagnose:auto", diag_events, expect_visual="dual_forecast")
    print(f"  [PASS] diagnose:auto | visuals={vis} | {txt[:60].replace(chr(10), ' ')}")

    # 2. 15 colloquial chat queries covering every capability
    cases = [
        ("greeting", "你好，你是谁", "zh", None),
        ("live_model_output", "告诉我模型的实时输出是什么", "zh", "dual_forecast"),
        ("live_electrode", "现在电极还能用多久", "zh", "dual_forecast"),
        ("live_feed", "当前送粉正常吗，有没有预警", "zh", "dual_forecast"),
        ("live_en", "What is the current dual forecast status?", "en", "dual_forecast"),
        ("coverage", "历史实测数据覆盖了哪些日期，一共有多少小时", "zh", None),
        ("day_summary", "总结一下2026年8月15日的运行情况", "zh", None),
        ("trend_dual", "看看2026年8月15日15点到16点喷枪电压和电流的趋势", "zh", "trend_spark"),
        ("compare_periods", "对比2026年8月15日15点到16点和8月16日15点到16点的喷枪电压", "zh", "period_compare"),
        ("threshold_rules", "喷枪电压和送粉速率的报警阈值分别是多少", "zh", None),
        ("kb_feed_fmea", "送粉速率波动大现场怎么排查", "zh", None),
        ("kb_trl4", "TRL 4 阶段报警处理流程是什么", "zh", None),
        ("system_health", "查一下当前系统采集、数据索引和模型运行健康状态", "zh", None),
        ("shadow_summary", "查一下最近的报警和 Shadow 人工反馈统计", "zh", None),
        ("concept_dual", "双剩余带电时间分别预测什么，和日历时间有什么区别", "zh", None),
    ]

    for label, prompt, lang, expect_vis in cases:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "context": {"page": "chat"},
            "model": "auto",
            "think": False,
            "language": lang,
        }
        evs = _post_ndjson(base_url, "/api/agent/chat", payload)
        reply, vis_types = _assert_clean_reply(label, evs, expect_visual=expect_vis)
        preview = reply[:65].replace("\n", " ")
        print(f"  [PASS] {label:18s} | visuals={vis_types} | {preview}")

    # 3. True multi-turn SQLite session continuity test (Turn 1 -> Turn 2 follow-up + CRUD)
    turn1_events = _post_ndjson(
        base_url,
        "/api/agent/chat",
        {
            "messages": [{"role": "user", "content": "看看2026年8月15日15点到16点喷枪电压趋势"}],
            "context": {"page": "chat"},
            "model": "auto",
            "think": False,
            "language": "zh",
        },
    )
    t1_txt, t1_vis = _assert_clean_reply("multiturn:t1", turn1_events, expect_visual="trend_spark")
    done1 = [e for e in turn1_events if e.get("type") == "done"][-1]
    sid = done1.get("session_id")
    assert sid, f"Expected server session_id in done event: {done1}"

    turn2_events = _post_ndjson(
        base_url,
        "/api/agent/chat",
        {
            "session_id": sid,
            "messages": [
                {"role": "user", "content": "看看2026年8月15日15点到16点喷枪电压趋势"},
                {"role": "assistant", "content": t1_txt},
                {"role": "user", "content": "那同一时段的喷枪电流呢？"},
            ],
            "context": {"page": "chat"},
            "model": "auto",
            "think": False,
            "language": "zh",
        },
    )
    t2_txt, t2_vis = _assert_clean_reply("multiturn:t2_followup", turn2_events)
    print(f"  [PASS] multiturn:followup | sid={sid} | visuals={t2_vis} | {t2_txt[:60].replace(chr(10), ' ')}")

    # Verify session persisted & deletable via REST
    with urllib.request.urlopen(base_url.rstrip("/") + f"/api/agent/sessions/{sid}", timeout=10) as r:
        sess = json.loads(r.read().decode("utf-8"))
    assert len(sess.get("messages", [])) == 4, f"Expected 4 stored turns, got {len(sess.get('messages', []))}"
    del_req = urllib.request.Request(
        base_url.rstrip("/") + f"/api/agent/sessions/{sid}",
        method="DELETE",
        headers={"Origin": base_url.rstrip("/"), "X-Phase2-Request": "1"},
    )
    with urllib.request.urlopen(del_req, timeout=10) as r:
        assert json.loads(r.read().decode("utf-8")).get("deleted") is True

    # 4. Verify unified /api/agent/briefing/note no longer 503s on local model
    bn_req = urllib.request.Request(
        base_url.rstrip("/") + "/api/agent/briefing/note",
        data=json.dumps({"language": "zh"}).encode("utf-8"),
        headers={"Content-Type": "application/json", "Origin": base_url.rstrip("/"), "X-Phase2-Request": "1"},
    )
    with urllib.request.urlopen(bn_req, timeout=60) as r:
        assert r.status == 200
        bn = json.loads(r.read().decode("utf-8"))
        assert bn.get("model"), f"Expected active local model in briefing note: {bn}"
    print(f"  [PASS] briefing:note      | model={bn.get('model')}")

    print(f"PASS: Live Vega regression ({len(cases) + 4} prompts/flows, 0 errors, 0 leaks, 0 flashes)")


def main():
    parser = argparse.ArgumentParser(description="Vega & Frontend Route A regression suite")
    parser.add_argument("--live", default="", help="Optional base URL (e.g. http://127.0.0.1:18925) for live AI checks")
    args = parser.parse_args()

    test_static_frontend_integrity()
    test_agent_unit_contracts()
    if args.live:
        test_live_vega_regression(args.live)


if __name__ == "__main__":
    main()
