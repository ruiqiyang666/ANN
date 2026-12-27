"""Stage 1 contract, unified-app, and RBAC tests for the Phase2 Dashboard."""

from datetime import datetime
import os
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "app"))
sys.path.insert(0, str(REPO_ROOT / "local"))

from fastapi.testclient import TestClient

from api.application import create_app
from inference.model_interface import (
    BEIJING_TZ,
    FEED_TARGET,
    VOLTAGE_TARGET,
    DualForecastPredictor,
    MockDualPredictor,
    UnconfiguredPredictor,
    environment_meta,
    load_predictor,
)
import local_server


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


def test_unified_local_mock_routes_zero_404_503() -> None:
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
    assert 'id="modelLaunch"' in client.get("/").text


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
    test_unified_local_mock_routes_zero_404_503()
    test_optional_rbac_auth_guard()
    print("ALL STAGE 1 TESTS PASSED")
