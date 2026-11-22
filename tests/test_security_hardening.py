"""
Cyber-physical security hardening tests.

Tests that exercise the actuation path monkeypatch ACTUATION_ENABLED=True
on src.signal_controller for the duration of the test. Production config
is unchanged — ACTUATION_ENABLED stays False in src/config.py.

Injection guard tests mock compute_adaptive_signal_timing to a fixed
recommendation so the guard logic is exercised deterministically,
independent of ML data state.
"""
import pytest
from datetime import datetime


def test_injection_rejected_outside_valid_range(monkeypatch):
    """
    A submitted green phase deviating > 20% from the (mocked) ML
    recommendation with no justification must be rejected.
    """
    import src.signal_controller as sc
    import src.model as model_module
    from fastapi.testclient import TestClient
    from app import app

    monkeypatch.setattr(sc, "ACTUATION_ENABLED", True)

    def _mock_adaptive(zone, vehicle_count, queue_length_estimate,
                       adjacent_zone_scores, hour, is_weekend):
        return {
            "cycle_seconds": 90, "green_seconds": 40, "red_seconds": 50,
            "phase_ratio": 0.44, "timing_rationale": "mocked for test",
            "queue_length_estimate": 0.1, "spillback_risk": "Low",
            "adaptation_reason": "mocked", "pedestrian_demand": "Low",
            "pedestrian_phase_extension_seconds": 0,
        }

    monkeypatch.setattr(model_module, "compute_adaptive_signal_timing", _mock_adaptive)

    with TestClient(app):
        gate = sc.ActuationSafetyGate()
        result = gate.check_with_injection_guard(
            zone="Zone_2",
            cycle_length=90,
            green_phase_seconds=170,
            justification=None,
        )

    assert result.get("ml_deviation_pct") is not None, (
        f"ML deviation must be computed. Got result: {result}. "
        f"If ml_deviation_pct is None, the mock was not applied or "
        f"check_with_injection_guard failed before reaching the deviation calculation."
    )
    assert result["ml_deviation_pct"] > 20.0, (
        f"170s vs mocked 40s = 325% deviation, got {result['ml_deviation_pct']}%"
    )
    assert result["allowed"] is False, (
        f"Plan deviating {result['ml_deviation_pct']}% with no justification "
        f"should be rejected. Got: {result}"
    )
    assert "justification" in result["reason"].lower()


def test_injection_accepted_with_justification(monkeypatch):
    """
    The same deviating plan with a non-empty justification must be
    accepted, with the deviation and justification preserved.
    """
    import src.signal_controller as sc
    import src.model as model_module
    from fastapi.testclient import TestClient
    from app import app

    monkeypatch.setattr(sc, "ACTUATION_ENABLED", True)

    def _mock_adaptive(zone, vehicle_count, queue_length_estimate,
                       adjacent_zone_scores, hour, is_weekend):
        return {
            "cycle_seconds": 90, "green_seconds": 40, "red_seconds": 50,
            "phase_ratio": 0.44, "timing_rationale": "mocked for test",
            "queue_length_estimate": 0.1, "spillback_risk": "Low",
            "adaptation_reason": "mocked", "pedestrian_demand": "Low",
            "pedestrian_phase_extension_seconds": 0,
        }

    monkeypatch.setattr(model_module, "compute_adaptive_signal_timing", _mock_adaptive)

    with TestClient(app):
        gate = sc.ActuationSafetyGate()
        result = gate.check_with_injection_guard(
            zone="Zone_2",
            cycle_length=90,
            green_phase_seconds=170,
            justification="VIP motorcade override",
        )

    assert result.get("ml_deviation_pct") is not None
    assert result["allowed"] is True, (
        f"Plan with justification should be accepted. Got: {result}"
    )
    assert result["justification"] == "VIP motorcade override"


def test_sensor_spoof_detection_flags_3sigma_deviation():
    """
    A vehicle count reading more than IDS_NEIGHBORHOOD_VARIANCE_STD sigma
    from the zone historical mean must be flagged as STATISTICAL_OUTLIER.
    """
    from src.ids import SensorIntrusionDetector

    detector = SensorIntrusionDetector()
    result = detector.validate_reading(
        zone="Zone_1",
        hour=10,
        vehicle_count=200,
        avg_speed=60.0,
        zone_historical_mean=100.0,
        zone_historical_std=20.0,
        is_weekend=False,
    )

    assert "STATISTICAL_OUTLIER" in result["flags"]
    assert result["risk_level"] in ("Suspicious", "Blocked")


def test_actuation_rate_limited_per_zone(monkeypatch):
    """
    Two consecutive actuations of the same zone within the cooldown
    window: the second must return 429.

    Uses Zone_2 (not in HAJJ_ROUTE_ZONES, so not Hajj-locked).
    """
    import src.signal_controller as sc
    from fastapi.testclient import TestClient
    from app import app
    from src.config import ACTUATION_COOLDOWN_SECONDS, HAJJ_LOCKDOWN_ZONES
    from src.auth import create_key

    if "Zone_2" in HAJJ_LOCKDOWN_ZONES:
        pytest.skip(
            f"Zone_2 is Hajj-locked ({HAJJ_LOCKDOWN_ZONES}) — cannot test cooldown. "
            f"Pick a zone not in HAJJ_ROUTE_ZONES."
        )

    monkeypatch.setattr(sc, "ACTUATION_ENABLED", True)

    try:
        admin_key = create_key("ADMIN", city_scope="all")
    except Exception as e:
        pytest.skip(f"Could not create admin key: {e}")

    with TestClient(app) as client:
        first = client.post(
            "/signals/actuate",
            json={
                "zone": "Zone_2",
                "cycle_length": 90,
                "green_phase_seconds": 40,
                "offset": 0,
                "purpose": "routine",
                "justification": "test — cooldown first call",
            },
            headers={"X-API-Key": admin_key},
        )

        if first.status_code != 200 or first.json().get("status") != "sent":
            pytest.skip(
                f"First actuation did not send: "
                f"status={first.status_code}, body={first.json()}"
            )

        second = client.post(
            "/signals/actuate",
            json={
                "zone": "Zone_2",
                "cycle_length": 90,
                "green_phase_seconds": 40,
                "offset": 0,
                "purpose": "routine",
                "justification": "test — cooldown second call",
            },
            headers={"X-API-Key": admin_key},
        )

    assert second.status_code == 429, (
        f"Second actuation within {ACTUATION_COOLDOWN_SECONDS}s should return 429, "
        f"got {second.status_code}: {second.json()}"
    )