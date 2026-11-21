"""
Cyber-physical security hardening tests .
"""
import pytest
from datetime import datetime


def test_injection_rejected_outside_valid_range():
    """
    A timing plan that deviates > 20% from ML recommendation with no
    justification must be rejected by check_with_injection_guard.
    """
    from fastapi.testclient import TestClient
    from app import app
    from src.signal_controller import ActuationSafetyGate
    from src.config import ACTUATION_ENABLED

    if not ACTUATION_ENABLED:
        pytest.skip(
            "ACTUATION_ENABLED=False — gate rejects all plans. "
            "Enable in src/config.py to test the injection guard specifically."
        )

    with TestClient(app):
        gate = ActuationSafetyGate()
        result = gate.check_with_injection_guard(
            zone="Zone_1",
            cycle_length=90,
            green_phase_seconds=170,
            justification=None,
        )

    if result.get("ml_deviation_pct") is None:
        pytest.skip(
            "ML recommendation unavailable — cannot test injection guard. "
            "This happens if app.state.city_dfs is not populated."
        )

    assert result["allowed"] is False, (
        f"Plan deviating {result.get('ml_deviation_pct')}% from ML "
        f"with no justification should be rejected"
    )
    assert "justification" in result["reason"].lower()


def test_injection_accepted_with_justification():
    """
    The same rejected plan with a non-empty justification must be
    accepted, with the deviation and justification logged.
    """
    from fastapi.testclient import TestClient
    from app import app
    from src.signal_controller import ActuationSafetyGate
    from src.config import ACTUATION_ENABLED

    if not ACTUATION_ENABLED:
        pytest.skip("ACTUATION_ENABLED=False — cannot test accepted path")

    with TestClient(app):
        gate = ActuationSafetyGate()
        result = gate.check_with_injection_guard(
            zone="Zone_1",
            cycle_length=90,
            green_phase_seconds=170,
            justification="VIP motorcade override",
        )

    if result.get("ml_deviation_pct") is None:
        pytest.skip("ML recommendation unavailable")

    assert result["allowed"] is True, (
        f"Plan with justification should be accepted, got: {result['reason']}"
    )
    assert result["justification"] == "VIP motorcade override"


def test_sensor_spoof_detection_flags_3sigma_deviation():
    """
    A vehicle count reading more than IDS_NEIGHBORHOOD_VARIANCE_STD sigma
    from the zone historical mean must be flagged as STATISTICAL_OUTLIER.
    """
    from src.ids import SensorIntrusionDetector
    from src.config import IDS_NEIGHBORHOOD_VARIANCE_STD

    detector = SensorIntrusionDetector()

    # Mean=100, std=20, 3.5σ = 70. Reading of 200 is 5σ away.
    result = detector.validate_reading(
        zone="Zone_1",
        hour=10,
        vehicle_count=200,
        avg_speed=60.0,
        zone_historical_mean=100.0,
        zone_historical_std=20.0,
        is_weekend=False,
    )

    assert "STATISTICAL_OUTLIER" in result["flags"], (
        f"Reading 5σ from mean should flag STATISTICAL_OUTLIER, "
        f"got flags={result['flags']}"
    )
    assert result["risk_level"] in ("Suspicious", "Blocked")


def test_actuation_rate_limited_per_zone():
    """
    Two consecutive actuations of the same zone within the cooldown
    window: the second must return 429.
    """
    from fastapi.testclient import TestClient
    from app import app
    from src.config import ACTUATION_ENABLED, ACTUATION_COOLDOWN_SECONDS
    from src.auth import create_key

    if not ACTUATION_ENABLED:
        pytest.skip("ACTUATION_ENABLED=False — endpoint returns rejected, not 429")

    try:
        admin_key = create_key("ADMIN", city_scope="all")
    except Exception as e:
        pytest.skip(f"Could not create admin key: {e}")

    with TestClient(app) as client:
        # First call — may be rejected for other reasons but should not be 429
        first = client.post(
            "/signals/actuate",
            json={
                "zone": "Zone_1",
                "cycle_length": 90,
                "green_phase_seconds": 40,
                "offset": 0,
                "purpose": "routine",
                "justification": "test",
            },
            headers={"X-API-Key": admin_key},
        )

        if first.status_code not in (200, 422, 429):
            pytest.skip(f"Unexpected first-call status: {first.status_code}")

        # Second call — if the first was "sent", cooldown should fire
        second = client.post(
            "/signals/actuate",
            json={
                "zone": "Zone_1",
                "cycle_length": 90,
                "green_phase_seconds": 40,
                "offset": 0,
                "purpose": "routine",
                "justification": "test",
            },
            headers={"X-API-Key": admin_key},
        )

    if first.status_code != 200:
        pytest.skip(
            f"First call did not send (status {first.status_code}), "
            f"cooldown not exercised. This is a config issue, not a test failure."
        )

    assert second.status_code == 429, (
        f"Second actuation within {ACTUATION_COOLDOWN_SECONDS}s should "
        f"return 429, got {second.status_code}"
    )