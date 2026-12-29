"""Backend contract, SSE streaming, isolated timeout guard, storage bounds, and RBAC tests."""

from datetime import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "app"))
sys.path.insert(0, str(REPO_ROOT / "local"))

from fastapi.testclient import TestClient

from api.application import create_app
from domain.real_data import RealDataStore
from inference.model_interface import (
    BEIJING_TZ,
    FEED_TARGET,
    VOLTAGE_TARGET,
    DualForecastPredictor,
    IsolatedPredictorRunner,
    MockDualPredictor,
    UnconfiguredPredictor,
    environment_meta,
    load_predictor,
)
import local_server


class _SlowPredictor:
    model_name = "slow_test_adapter"

    def predict(self, *, cycle_id, as_of, recent_rows, completed_products=None):
        time.sleep(1.5)
        return MockDualPredictor().predict(cycle_id=cycle_id, as_of=as_of, recent_rows=recent_rows)


class _BrokenPredictor:
    model_name = "broken_test_adapter"

    def predict(self, *, cycle_id, as_of, recent_rows, completed_products=None):
        raise RuntimeError("simulated model crash")


def test_predictor_protocol_and_loader() -> None:
    now = datetime(2026, 12, 27, 23, 30, 0, tzinfo=BEIJING_TZ)

    for spec, expected_type in [
        ("mock", MockDualPredictor),
        ("unconfigured", UnconfiguredPredictor),
        ("inference.model_interface:MockDualPredictor", MockDualPredictor),
    ]:
        loaded = load_predictor(spec)
        assert isinstance(loaded, expected_type)
        assert isinstance(loaded, DualForecastPredictor)

    mock = load_predictor("mock")
    res = mock.predict(cycle_id="L018", as_of=now, recent_rows=[]).to_inference_response()
    assert res["status"] == "ok"
    board = res["booth2"]
    assert board["clock_unit"] == "working_min"
    assert board["voltage"]["prediction_target"] == VOLTAGE_TARGET
    assert board["voltage"]["predicted_remaining_min"] > 0
    assert board["feed"]["prediction_target"] == FEED_TARGET
    assert board["feed"]["predicted_remaining_min"] > 0

    fallback = load_predictor("unconfigured").predict(
        cycle_id="L018", as_of=now, recent_rows=[]
    ).to_inference_response()
    assert fallback["status"] == "model_unavailable"
    assert fallback["booth2"]["voltage"]["predicted_remaining_min"] is None
    assert fallback["booth2"]["feed"]["predicted_remaining_min"] is None

    meta = environment_meta("local_mock", model_ready=True, model_name="mock", is_mock_model=True)
    assert meta["environment"]["live_company"] is False
    assert meta["model"]["real_weights"] is False


def test_isolated_runner_timeout_and_crash_protection() -> None:
    now = datetime(2026, 12, 27, 23, 50, 0, tzinfo=BEIJING_TZ)

    # 1. Fast adapter returns ok quickly
    fast = IsolatedPredictorRunner(MockDualPredictor(), timeout_seconds=1.0, min_interval_seconds=0.1)
    try:
        res = fast.evaluate(cycle_id="L018", as_of=now, recent_rows=[], cold_wait_seconds=0.5)
        assert res["status"] == "ok"
        assert fast.diagnostics()["last_latency_ms"] is not None
    finally:
        fast.close()

    # 2. Slow adapter never blocks caller and triggers timeout guard
    slow = IsolatedPredictorRunner(_SlowPredictor(), timeout_seconds=0.15, min_interval_seconds=0.1)
    try:
        t0 = time.monotonic()
        first = slow.evaluate(cycle_id="L018", as_of=now, recent_rows=[], cold_wait_seconds=0.02)
        assert time.monotonic() - t0 < 0.25
        assert first["status"] == "waiting_history"
        time.sleep(0.22)
        timed_out = slow.evaluate(cycle_id="L018", as_of=now, recent_rows=[], cold_wait_seconds=0.0)
        assert timed_out["status"] == "error"
        assert "超时" in timed_out["reason"]
        assert slow.diagnostics()["timeouts"] >= 1
    finally:
        slow.close()

    # 3. Crashing adapter is contained cleanly
    broken = IsolatedPredictorRunner(_BrokenPredictor(), timeout_seconds=1.0, min_interval_seconds=0.1)
    try:
        res = broken.evaluate(cycle_id="L018", as_of=now, recent_rows=[], cold_wait_seconds=0.3)
        assert res["status"] == "error"
        assert broken.diagnostics()["errors"] >= 1
    finally:
        broken.close()


def test_index_storage_bounds_and_pruning() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "real_data"
        (cache / "old_fingerprint_1").mkdir(parents=True)
        (cache / "old_fingerprint_1" / "stale.bin").write_bytes(b"x" * 4096)
        (cache / "active_fingerprint").mkdir(parents=True)
        (cache / "active_fingerprint" / "keep.bin").write_bytes(b"y" * 2048)

        store = RealDataStore(source=None, cache=cache)
        info_before = store.storage_info()
        assert info_before["files"] == 2
        assert info_before["limit_mb"] >= 64.0
        assert info_before["over_budget"] is False

        removed = store.prune_stale_cache("active_fingerprint")
        assert removed == 1
        assert not (cache / "old_fingerprint_1").exists()
        assert (cache / "active_fingerprint" / "keep.bin").exists()
        assert store.storage_info()["files"] == 1


def test_unified_local_mock_routes_and_sse_stream() -> None:
    client = TestClient(local_server.app, base_url="http://127.0.0.1:18925")

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["mode"] == "local_mock"
    assert body["company_connected"] is False
    assert body["contract_version"] == "dual_working_min_v1"
    assert body["environment"]["id"] == "local_mock"
    assert body["model"]["real_weights"] is False
    assert set(body["subsystems"].keys()) == {"collector", "data_index", "model", "auth"}
    assert "storage" in body["subsystems"]["data_index"]

    site_status = client.get("/api/site/status")
    assert site_status.status_code == 200
    assert site_status.json()["available"] is False

    briefing = client.get("/api/agent/briefing")
    assert briefing.status_code == 200
    assert "ready" in briefing.json()

    cfg = client.get("/api/simulation/config")
    assert cfg.status_code == 200
    cfg_data = cfg.json()
    assert cfg_data["model_kind"] == "real28"
    assert cfg_data["prediction_ready"] is True
    assert cfg_data["booth2_display"] is True
    assert cfg_data["environment"]["id"] == "local_mock"

    # SSE stream verification
    with client.stream(
        "GET", "/api/real/stream?model=booth2_display&interval=0.5&max_events=2"
    ) as stream_resp:
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers.get("content-type", "")
        raw_lines = [line for line in stream_resp.iter_lines() if line]
    data_events = [json.loads(line[6:]) for line in raw_lines if line.startswith("data: ")]
    assert len(data_events) == 2
    assert len(data_events[0]["values"]) == 28
    assert data_events[0]["inference"]["booth2"]["clock_unit"] == "working_min"

    snap = client.get("/api/real/field-snapshot?model=booth2_display")
    assert snap.status_code == 200
    data = snap.json()
    assert data["connected"] is True
    assert len(data["values"]) == 28
    assert data["inference"]["status"] == "ok"
    assert data["inference"]["booth2"]["clock_unit"] == "working_min"
    assert data["inference"]["outputs"]["rul_hours"] > 0

    unconf = client.get("/api/real/field-snapshot?model=unconfigured")
    assert unconf.status_code == 200
    assert unconf.json()["inference"]["status"] == "model_unavailable"

    for page in ["/", "/workbench/realtime-ann", "/data/", "/workbench/", "/chat/"]:
        resp = client.get(page)
        assert resp.status_code == 200, f"{page} returned {resp.status_code}"
    portal_html = client.get("/").text
    assert 'id="modelLaunch"' in portal_html
    assert 'id="equipmentEtaSpark"' in portal_html
    assert 'id="overviewAiDiagnose"' in portal_html
    assert 'pressure_time.js' not in portal_html
    assert '?v=2026' not in portal_html
    realtime_html = client.get("/workbench/realtime-ann").text
    assert 'pressure_time.js' not in realtime_html
    assert '?h=' in realtime_html

    # Structured audit log & TRL 4 Shadow feedback endpoints
    rec = client.post(
        "/api/audit/shadow",
        headers={"X-Phase2-Request": "1"},
        json={
            "channel": "feed",
            "decision": "accepted",
            "cycle_id": "MOCK-L018",
            "predicted_hours": 2.4,
            "model_version": "mock-v7-contract",
            "note": "Operator confirmed feed check",
        },
    )
    assert rec.status_code == 200
    assert rec.json()["entry"]["decision"] == "accepted"
    assert rec.json()["summary"]["shadow_by_decision"]["accepted"] >= 1

    ev = client.get("/api/audit/events?limit=10")
    assert ev.status_code == 200
    assert any(r["category"] == "shadow_feedback" for r in ev.json()["rows"])

    exp_jsonl = client.get("/api/audit/export?kind=shadow&format=jsonl")
    assert exp_jsonl.status_code == 200 and "Operator confirmed feed check" in exp_jsonl.text
    exp_csv = client.get("/api/audit/export?kind=shadow&format=csv")
    assert exp_csv.status_code == 200 and "cycle_id,channel,decision" in exp_csv.text

    # Offline AI Knowledge Base, expanded tool registry, and one-click /api/agent/diagnose
    kb_resp = client.get("/api/agent/kb?q=送粉排查")
    assert kb_resp.status_code == 200
    kb_data = kb_resp.json()
    assert kb_data["offline"] is True and kb_data["count"] >= 1
    assert any(e["kb_id"] == "KB3" for e in kb_data["entries"])

    agent_st = client.get("/api/agent/status")
    assert agent_st.status_code == 200
    st_json = agent_st.json()
    for tool_name in (
        "get_dual_forecast_status",
        "get_model_benchmarks",
        "get_alarm_and_shadow_summary",
        "get_system_health_and_diagnostics",
        "search_knowledge_base",
        "draft_inspection_checklist",
    ):
        assert tool_name in st_json["tools"], f"Missing tool {tool_name}"
    assert st_json["kb_count"] >= 7

    diag = client.post(
        "/api/agent/diagnose",
        headers={"X-Phase2-Request": "1"},
        json={"channel": "auto", "language": "zh"},
    )
    assert diag.status_code == 200
    diag_events = [json.loads(line) for line in diag.text.splitlines() if line.strip()]
    assert any(e.get("type") == "done" for e in diag_events)
    assert any(e.get("type") == "visual" and e.get("visual", {}).get("kind") == "dual_forecast" for e in diag_events)
    diag_text = "".join(e.get("text", "") for e in diag_events if e.get("type") == "token")
    assert "电极" in diag_text or "送粉" in diag_text

    # Verify visual extraction for trend sparklines & period comparisons
    from api.agent.visuals import extract_visual

    trend_vis = extract_visual(
        "get_parameter_trend",
        {
            "start": "2026-10-20T08:00:00",
            "end": "2026-10-20T10:00:00",
            "stats": {"Voltage": {"mean": 54.2, "min": 53.1, "max": 55.0}},
            "buckets": [{"Voltage": [54.5, 54.0, 55.0]}, {"Voltage": [54.1, 53.8, 54.4]}, {"Voltage": [53.9, 53.1, 54.2]}],
        },
    )
    assert trend_vis and trend_vis["kind"] == "trend_spark" and len(trend_vis["series"][0]["points"]) == 3
    cmp_vis = extract_visual(
        "compare_periods",
        {
            "start": "2026-10-20T08:00:00",
            "end": "2026-10-20T09:00:00",
            "baseline_start": "2026-10-19T08:00:00",
            "baseline_end": "2026-10-19T09:00:00",
            "changes": {"Voltage": {"unit": "V", "mean": 54.0, "baseline_mean": 54.8, "difference": -0.8, "percent_change": -1.46}},
        },
    )
    assert cmp_vis and cmp_vis["kind"] == "period_compare" and cmp_vis["rows"][0]["diff"] == -0.8


def test_optional_rbac_auth_guard() -> None:
    try:
        import argon2  # noqa: F401
    except ImportError:
        print("SKIP RBAC test (argon2-cffi not installed in this Python env)")
        return

    with tempfile.TemporaryDirectory() as tmp:
        prev_enabled = os.environ.get("PHASE2_AUTH_ENABLED")
        prev_db = os.environ.get("PHASE2_AUTH_DATABASE")
        try:
            os.environ["PHASE2_AUTH_ENABLED"] = "1"
            os.environ["PHASE2_AUTH_DATABASE"] = str(Path(tmp) / "accounts.sqlite3")
            auth_app = create_app(Path(tmp) / "out", suite=True, runtime_mode="local_mock")
            client = TestClient(auth_app, base_url="http://127.0.0.1:18925")
            assert client.get("/auth/health").status_code == 200
            assert client.get("/api/real/field-snapshot").status_code == 401
            assert client.get("/api/real/stream").status_code == 401
            assert client.get("/api/agent/kb").status_code == 401
            assert client.post("/api/agent/diagnose", headers={"X-Phase2-Request": "1"}, json={}).status_code in (401, 403)
            assert client.get("/api/audit/events").status_code in (401, 403)
            assert client.post("/api/audit/shadow", headers={"X-Phase2-Request": "1"}, json={"decision": "accepted"}).status_code in (401, 403)
            root_resp = client.get("/", follow_redirects=False)
            assert root_resp.status_code in (302, 303, 307)
            assert "/login" in root_resp.headers.get("location", "")
            print("RBAC AUTH TEST PASSED")
        finally:
            if prev_enabled is None:
                os.environ.pop("PHASE2_AUTH_ENABLED", None)
            else:
                os.environ["PHASE2_AUTH_ENABLED"] = prev_enabled
            if prev_db is None:
                os.environ.pop("PHASE2_AUTH_DATABASE", None)
            else:
                os.environ["PHASE2_AUTH_DATABASE"] = prev_db


if __name__ == "__main__":
    test_predictor_protocol_and_loader()
    test_isolated_runner_timeout_and_crash_protection()
    test_index_storage_bounds_and_pruning()
    test_unified_local_mock_routes_and_sse_stream()
    test_optional_rbac_auth_guard()
    print("ALL BACKEND & SSE TESTS PASSED")
