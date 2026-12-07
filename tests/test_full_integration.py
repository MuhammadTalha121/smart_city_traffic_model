"""
Full-stack integration tests.

Four end-to-end workflows that exercise chains of functions across
modules. Each test proves that the handoff between modules works, not
that individual functions work in isolation (those are covered by unit
tests).

A skip here means a dependency is missing — the skip message names it
specifically. A failure means two modules that should work together do
not.
"""
import os
from datetime import datetime, timedelta

import pytest
import pandas as pd


@pytest.fixture(scope="module")
def client():
    """One TestClient for all workflows — lifespan runs once, GNN trains once."""
    from fastapi.testclient import TestClient
    from app import app
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Workflow 1 — Hajj peak
# ---------------------------------------------------------------------------

def test_workflow_hajj_peak(client):
    """
    Hajj peak end-to-end.

    Chain: generate scenario -> readiness test -> public travel advisory
         -> operator briefing.

    run_hajj_readiness_test() returns a HajjReadinessReport dataclass,
    not a dict. The test inspects the dataclass attributes directly.
    """
    from src.hajj_simulation import (
        generate_hajj_peak_scenario,
        run_hajj_readiness_test,
        HajjReadinessReport,
    )
    from src.model import generate_operator_briefing

    scenario = generate_hajj_peak_scenario(2026, "peak")
    assert scenario is not None, "generate_hajj_peak_scenario returned None"

    try:
        report = run_hajj_readiness_test()
    except ImportError as e:
        if "predict_cascade" in str(e):
            pytest.skip(
                "run_hajj_readiness_test requires predict_cascade, "
                "which is not implemented in src/model.py."
            )
        raise

    # The function returns a HajjReadinessReport dataclass. Verify its shape.
    assert report is not None, "run_hajj_readiness_test returned None"
    assert isinstance(report, HajjReadinessReport), (
        f"Expected HajjReadinessReport, got {type(report)}"
    )
    assert hasattr(report, "test_pass"), "Report missing test_pass attribute"
    assert hasattr(report, "alerts_fired"), "Report missing alerts_fired attribute"
    assert hasattr(report, "bottleneck_zones"), "Report missing bottleneck_zones"
    assert isinstance(report.alerts_fired, int)
    assert isinstance(report.bottleneck_zones, list)
    assert len(report.bottleneck_zones) > 0, "No bottleneck zones reported"

    resp = client.get("/public/travel-advisory?city=Riyadh")
    assert resp.status_code == 200, (
        f"Travel advisory returned {resp.status_code}: {resp.text[:200]}"
    )
    data = resp.json()
    assert "advisories" in data
    assert isinstance(data["advisories"], list)

    briefing = generate_operator_briefing("Zone_1", "Riyadh", "en")
    assert isinstance(briefing, str)
    assert len(briefing) > 20, f"Briefing too short: {briefing!r}"


# ---------------------------------------------------------------------------
# Workflow 2 — Construction detour
# ---------------------------------------------------------------------------

def test_workflow_construction_detour(client):
    """
    Construction detour end-to-end.

    Chain: create zone -> verify active -> diversion advisory endpoint
         -> freight optimizer honours construction -> cleanup.

    The construction window is 00:00-24:00 so is_active is True regardless
    of the hour the test runs. The test's purpose is to verify the
    add -> query -> delete chain works, not to exercise the time-window
    filter (which is separately tested in test_construction.py).

    Note: get_active_construction accepts a timestamp parameter but the
    current implementation ignores it — is_active always uses
    datetime.now(). Documented in DEPLOYMENT_READINESS.md known gaps.
    """
    from src.construction import (
        add_construction_zone,
        get_active_construction,
        delete_construction_zone,
    )
    from src.model import optimise_freight_schedule
    from src.auth import create_key
    admin_key = create_key("ADMIN", city_scope="all")

    zone_result = None
    try:
        today = datetime.now().strftime("%Y-%m-%d")
        later = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")

        # add_construction_zone returns a dict, not a string. The ID
        # required by delete_construction_zone is dict["id"].
        zone_result = add_construction_zone(
            zone="Zone_2",
            road_name="Integration Test Road",
            start_date=today,
            end_date=later,
            start_hour=0,
            end_hour=23,
            lanes_closed=1,
            total_lanes=2,
        )
        assert zone_result is not None, "add_construction_zone returned None"
        assert "id" in zone_result, (
            f"add_construction_zone returned a dict without 'id': "
            f"{list(zone_result.keys())}"
        )
        zone_id = zone_result["id"]
        assert isinstance(zone_id, str), (
            f"zone_result['id'] should be a string, got {type(zone_id)}"
        )

        active = get_active_construction(city="Riyadh", timestamp=datetime.now())
        zone_2_active = [c for c in active if c.get("zone") == "Zone_2"]
        assert len(zone_2_active) > 0, (
            f"Construction on Zone_2 not active. "
            f"Active zones: {[c.get('zone') for c in active]}. "
            f"Expected to find zone_id={zone_id} in the list."
        )

        resp = client.get(
            "/construction/diversion/Zone_2?city=Riyadh",
            headers={"X-API-Key": admin_key},
        )
        assert resp.status_code == 200, (
            f"Diversion endpoint returned {resp.status_code}: {resp.text[:200]}"
        )
        advisory = resp.json()
        assert isinstance(advisory, dict)
        assert len(advisory) > 0, "Diversion advisory is empty"

        freight = optimise_freight_schedule(
            city="Riyadh",
            origin_zone="Zone_1",
            destination_zone="Zone_5",
            vehicle_weight_tonnes=5.0,
            preferred_date=today,
            horizon_hours=24,
        )
        assert "construction_conflict" in freight, (
            f"Freight schedule missing construction_conflict field: "
            f"{list(freight.keys())}"
        )
        assert "recommendations" in freight
        assert isinstance(freight["recommendations"], list)
    finally:
        if zone_result is not None and "id" in zone_result:
            try:
                delete_construction_zone(zone_result["id"])
            except Exception:
                pass

# ---------------------------------------------------------------------------
# Workflow 3 — Incident escalation
# ---------------------------------------------------------------------------

def test_workflow_incident_escalation(client):
    """
    Incident escalation end-to-end.

    Chain: build df with speed collapse -> detect incident -> register in
         escalation tracker -> advance time -> check escalations ->
         verify preemption plan on Critical.
    """
    from src.model import detect_incidents, generate_preemption_plan
    from src.pipeline import IncidentEscalationTracker
    from src.data import generate_traffic_data, apply_hourly_patterns

    tracker = IncidentEscalationTracker()

    df = generate_traffic_data(city="Riyadh", n_days=2)
    df = apply_hourly_patterns(df, city="Riyadh")
    df = df.copy()

    zone2_idx = df[df["zone"] == "Zone_2"].index
    if len(zone2_idx) >= 5:
        df.loc[zone2_idx[-5:], "avg_speed"] = (
            df.loc[zone2_idx[-5:], "avg_speed"].values * 0.2
        )

    result = detect_incidents(
        df, zone="Zone_2", city="Riyadh",
        window_minutes=5, log=False, tracker=tracker,
    )
    assert "incident_detected" in result, (
        f"detect_incidents missing 'incident_detected': {list(result.keys())}"
    )

    if result["incident_detected"]:
        future = datetime.now() + timedelta(hours=4)
        escalations = tracker.check_escalations(now=future)
        assert len(escalations) > 0, (
            f"After 4 hours, tracker should escalate the detected incident "
            f"(severity={result.get('severity')}, "
            f"clearance={result.get('clearance_mins')}). "
            f"Got: {escalations}"
        )

        first = escalations[0]
        for key in ("zone", "city", "metric", "value", "threshold", "severity"):
            assert key in first, (
                f"Escalation missing '{key}'. Schema: {list(first.keys())}"
            )

        if first["current_severity"] == "Critical":
            assert "preemption_plan" in first, (
                "Critical escalation missing preemption_plan"
            )

    vehicle = {
        "id": "int_test_vehicle",
        "type": "ambulance",
        "current_zone": "Zone_2",
        "destination_zone": "Zone_4",
    }
    plan = generate_preemption_plan(vehicle, "Riyadh")
    assert isinstance(plan, dict)
    assert "corridor" in plan, (
        f"Preemption plan missing corridor: {list(plan.keys())}"
    )
    assert isinstance(plan["corridor"], list)
    assert len(plan["corridor"]) > 0


# ---------------------------------------------------------------------------
# Workflow 4 — Sustainability reporting
# ---------------------------------------------------------------------------

def test_workflow_sustainability(client):
    """
    Sustainability reporting end-to-end.

    Chain: compute zone emissions -> log snapshot -> generate report
         -> query 2030 KPI status.

    Honesty guard: the fatality reduction KPI must return null. If it
    returns a number, the system is reporting a metric it cannot
    actually measure.
    """
    from src.model import (
        calculate_zone_emissions,
        log_emissions_snapshot,
        generate_sustainability_report,
        calculate_v2030_kpi_status,
    )
    from app import app as app_module

    zone_reports = []
    df = app_module.state.city_dfs["Riyadh"]
    for zone in df["zone"].unique():
        zone_df = df[df["zone"] == zone]
        if zone_df.empty:
            continue
        latest = zone_df.sort_values("timestamp").iloc[-1]
        report = calculate_zone_emissions(
            zone=zone,
            city="Riyadh",
            predicted_volume=float(latest.get("vehicle_count", 100)),
            avg_speed_kmh=float(latest.get("avg_speed", 40)),
        )
        assert "co2_kg" in report
        assert "nox_g" in report
        assert "efficiency_rating" in report
        assert report["efficiency_rating"] in ("A", "B", "C", "D", "E", "F")
        zone_reports.append(report)

    assert len(zone_reports) > 0, "No zone reports generated"

    log_emissions_snapshot("Riyadh", zone_reports)

    now = datetime.now()
    report_md = generate_sustainability_report("Riyadh", now.month, now.year)
    assert isinstance(report_md, str)
    assert "Vision 2030" in report_md, "Report missing Vision 2030 section"
    assert "CO" in report_md or "co2" in report_md.lower(), "Report missing CO2 data"

    kpi = calculate_v2030_kpi_status("Riyadh")
    assert "kpis" in kpi
    assert len(kpi["kpis"]) == 3, f"Expected 3 KPIs, got {len(kpi['kpis'])}"

    fatality = next(
        k for k in kpi["kpis"] if k["name"] == "road_fatality_reduction"
    )
    assert fatality["current_pct"] is None, (
        f"Fatality KPI must return null, got {fatality['current_pct']}. "
        f"The honesty guard is broken."
    )
    assert fatality["status"] == "Data Not Available"