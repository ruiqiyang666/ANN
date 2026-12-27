"""Contract and local-server tests for the Phase2 Dashboard (no external data/weights)."""

from datetime import datetime
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "app"))
sys.path.insert(0, str(REPO_ROOT / "local"))

from fastapi.testclient import TestClient

from inference.model_interface import (
    BEIJING_TZ,
    FEED_TARGET,
    VOLTAGE_TARGET,
    DualForecastPredictor,
    MockDualPredictor,
    UnconfiguredPredictor,
)
import local_server


def test_predictor_protocol_and_payloads() -> None:
    now = datetime(2026, 12, 27, 21, 30, 0, tzinfo=BEIJING_TZ)

    mock = MockDualPredictor()
    assert isinstance(mock, DualForecastPredictor)
    res = mock.predict(cycle_id="L018", as_of=now, recent_rows=[]).to_inference_response()
    assert res["status"] == "ok"
    board = res["booth2"]
    assert board["clock_unit"] == "working_min"
    assert board["voltage"]["prediction_target"] == VOLTAGE_TARGET
    assert board["voltage"]["clock_unit"] == "working_min"
    assert board["voltage"]["predicted_remaining_min"] > 0
    assert board["feed"]["prediction_target"] == FEED_TARGET
    assert board["feed"]["clock_unit"] == "working_min"
    assert board["feed"]["predicted_remaining_min"] > 0

    unconfigured = UnconfiguredPredictor()
    assert isinstance(unconfigured, DualForecastPredictor)
    fallback = unconfigured.predict(cycle_id="L018", as_of=now, recent_rows=[]).to_inference_response()
    assert fallback["status"] == "model_unavailable"
    assert fallback["booth2"]["voltage"]["predicted_remaining_min"] is None
    assert fallback["booth2"]["feed"]["predicted_remaining_min"] is None


def test_local_server_mock_endpoints() -> None:
    client = TestClient(local_server.app, base_url="http://127.0.0.1:18925")

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["company_connected"] is False
    assert body["contract_version"] == "dual_working_min_v1"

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

    portal = client.get("/")
    assert portal.status_code == 200
    assert 'id="modelLaunch"' in portal.text
    assert client.get("/workbench/realtime-ann").status_code == 200
    assert client.get("/data/").status_code == 200
    assert client.get("/workbench/").status_code == 200
    assert client.get("/chat/").status_code == 200


if __name__ == "__main__":
    test_predictor_protocol_and_payloads()
    test_local_server_mock_endpoints()
    print("ALL DASHBOARD CONTRACT TESTS PASSED")
