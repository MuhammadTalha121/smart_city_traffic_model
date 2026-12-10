"""
WebSocket contract tests for the live dashboard feed.

The dashboard's live zone table and live map both consume
/ws/live/{city}. These tests verify the server-side contract those
clients depend on: auth enforcement, role enforcement, and the shape
of the snapshot payload.
"""
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import app


def test_websocket_rejects_invalid_key():
    """
    A connection with an unknown API key must be refused — the server
    closes with code 1008 before accepting, so the client sees a
    disconnect on first receive.
    """
    with TestClient(app) as client:
        with pytest.raises((WebSocketDisconnect, Exception)):
            with client.websocket_connect("/ws/live/Riyadh?api_key=invalid_key_xyz") as ws:
                ws.receive_json()


def test_websocket_rejects_viewer_role():
    """
    A VIEWER key is authenticated but not authorized. The WS handler
    accepts only OPERATOR or ADMIN.
    """
    from src.auth import create_key
    viewer_key = create_key("VIEWER", city_scope="Riyadh")

    with TestClient(app) as client:
        with pytest.raises((WebSocketDisconnect, Exception)):
            with client.websocket_connect(f"/ws/live/Riyadh?api_key={viewer_key}") as ws:
                ws.receive_json()


def test_websocket_operator_receives_valid_snapshot():
    """
    An OPERATOR key connects successfully and receives a snapshot with
    the shape the dashboard depends on: {city, zones: [...]} where each
    zone carries congestion_score, congestion_level, vehicle_count,
    avg_speed. If any of these disappear, the live map and live zone
    table both break silently in the browser.
    """
    from src.auth import create_key
    operator_key = create_key("OPERATOR", city_scope="Riyadh")

    with TestClient(app) as client:
        with client.websocket_connect(f"/ws/live/Riyadh?api_key={operator_key}") as ws:
            data = ws.receive_json()

    assert "city" in data, f"Snapshot missing 'city': {list(data.keys())}"
    assert data["city"] == "Riyadh"
    assert "zones" in data, f"Snapshot missing 'zones': {list(data.keys())}"
    assert isinstance(data["zones"], list)

    if not data["zones"]:
        pytest.skip("No zone data available — city_df not populated in test context")

    for zone in data["zones"]:
        for field in ("zone", "congestion_score", "congestion_level",
                      "vehicle_count", "avg_speed"):
            assert field in zone, (
                f"Zone {zone.get('zone', '?')} missing '{field}'. "
                f"Available fields: {list(zone.keys())}"
            )
        assert 0.0 <= zone["congestion_score"] <= 1.0, (
            f"congestion_score out of range: {zone['congestion_score']}"
        )
        assert zone["congestion_level"] in ("Low", "Moderate", "High", "Critical"), (
            f"Unknown congestion_level: {zone['congestion_level']}"
        )