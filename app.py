from __future__ import annotations
import os
import csv
import json
from typing import Optional
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np


import torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda x: x

from src.cache import init_cache, cached

from sklearn.metrics import mean_absolute_error

from src.construction import generate_diversion_advisory

from src.signal_controller import SIGNAL_COMMANDS_LOG_PATH

from apscheduler.schedulers.base import STATE_RUNNING

from src.signal_controller import NTCIPStubController, schedule_confirmation

from src.training import start_session, end_session

from src.gnn_model import (
    build_zone_graph, train_gnn, predict_gnn,
    reshape_to_graph_snapshots
)


from fastapi import UploadFile, File, Form, Body
import tempfile
from src.calibration import (
    load_real_counts,
    compute_calibration_error,
    compute_calibration_factors,
    save_calibration_factors,
    load_calibration_factors,
    generate_calibration_report,
)
from src.config import (CALIBRATION_FACTORS_PATH, ACTUATION_COOLDOWN_SECONDS, CACHE_TTL_PREDICT,
    CACHE_TTL_INCIDENTS,
    CACHE_TTL_WEATHER_NOWCAST,
    PARKING_CAPACITY_ZONES, MARKETPLACE_EXPORTS_LOG)
from src.signal_controller import NTCIPStubController, schedule_confirmation

from src.cache import init_cache, cached

from src.simulator import apply_scenario, run_scenario

from src.gtfs_rt_export import generate_gtfs_rt_feed


from src.edge_simulation import EdgeCabinetSimulator
from src.model import (WEATHER_ENCODING, ROAD_ENCODING, ZONE_ENCODING,
                        DAY_ENCODING, estimate_noise_level, predict_parking_occupancy,
                        generate_dynamic_reroute, calculate_zone_emissions, log_emissions_snapshot,
                        generate_operator_briefing, predict_pedestrian_crossing_demand, recommend_toll_rate,
                        fuse_sensor_readings)
from src.reporter import generate_weekly_report
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI, Request, HTTPException, Depends, Query
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

from src.reporter import generate_api_doc_package

from src.datex_export import generate_datex_payload, generate_csv_data, generate_geojson_payload


from src.siri_export import (
    to_siri_vehicle_activity, to_siri_estimated_timetable, build_siri_service_delivery,
)

from fastapi import WebSocket, WebSocketDisconnect
import asyncio
import time
from src.queue_worker import TelemetryQueue


from fastapi.templating import Jinja2Templates


from fastapi.responses import Response

from src.config import (HAJJ_DATES, SAUDI_CITIES, VSL_HIGHWAY_ZONES, IDS_MAX_SPEED_KMPH, NOISE_BASE_DB,
                         NOISE_THRESHOLDS, ZONE_ADJACENCY, PRIORITY_VEHICLE_SPEED_KMPH, TELEMETRY_QUEUE_MAX_SIZE,
                        TELEMETRY_BATCH_SIZE,
                        TELEMETRY_FLUSH_INTERVAL_S, PARKING_HUBS, LATENCY_SLA_THRESHOLD_MS, METRICS_ENDPOINT,
                        DRT_ELIGIBLE_ZONES, DRT_SHUTTLE_CAPACITY, DRT_MAX_WAIT_MINS, MAX_DATA_AGE_SECONDS,
                        EMISSIONS_ROUTING_WEIGHT)

from src.drt import DRTAllocator

from src.data import (generate_traffic_data, apply_hourly_patterns, add_lag_features,
                       get_active_events, apply_event_multipliers, detect_lineage_faults,
                       add_cross_zone_lag_features)
from src.model import (
    train_xgboost, prepare_features, predict_single, congestion_level,
    detect_anomalies, forecast_congestion, explain_prediction,
    log_prediction, get_intervention, compute_accident_risk,
    compute_signal_timing, compute_emissions, estimate_response_time,
    get_delivery_windows, compute_prediction_interval,
    compute_speed_degradation_index, compute_pedestrian_risk,
    compute_last_mile_index, compute_pavement_wear_index,
    compute_cooperative_route, predict_ev_charger_demand, compute_vsl_limit,
    recommend_tidal_flow, compute_crosswalk_timing, compute_thermal_risk,
    compute_thermal_risk, compute_thermal_risk, calculate_egress_plan,
    generate_vms_message, calculate_pareto_routes, estimate_air_quality,
    validate_freight_entry, calculate_evacuation_routes, train_xgboost_quantile, predict_with_confidence,
    validate_vms_message, detect_incidents,
        estimate_incident_clearance_time,
        INCIDENTS_LOG_PATH,
        _SEVERITY_ORDER,  compute_multimodal_index, compute_adaptive_signal_timing,
        optimize_corridor_timing, optimise_signal_via_simulation, generate_maintenance_schedule,    
    optimise_signal_via_simulation, predict_with_uncertainty,
)
from src.ids import SensorIntrusionDetector 


from src.ledger import ViolationLedger, verify_ledger_chain, LedgerIntegrityError
from src.config import VIOLATION_LEDGER_PATH, SLA_TREND_WINDOW_DAYS

from src.adapters import get_adapter, GreenWavePlanner, GreenWavePlanner, is_data_stale, FleetTelematicsAdapter
from src.pipeline import run_pipeline, compute_drift_score, check_thresholds, deliver_webhook_alert, log_alert
from src.pipeline import run_pipeline, compute_drift_score, log_api_usage, build_key_registry, validate_prediction_input, compute_sla_metrics
from src.pipeline import read_predictions_log, compute_sla_trend, check_sla_breach_alerts

from src.auth import validate_key, create_key, deactivate_key, rotate_key, init_auth_db

from sklearn.model_selection import train_test_split


from src.data_marketplace import DataMarketplaceExport

load_dotenv()

DAILY_QUOTA_LIMIT = int(os.getenv("DAILY_QUOTA_LIMIT", "10000"))

WEBHOOK_URL = os.getenv("WEBHOOK_URL", "")

API_KEY         = os.getenv("API_KEY")
ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:8501,http://localhost:3000",
).split(",")

limiter        = Limiter(key_func=get_remote_address)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
scheduler      = BackgroundScheduler()

VALID_SOURCES = ["weather", "osm", "mock", "micromobility", 'pedestrian','real']


# â”€â”€ Quota configuration â”€â”€
DAILY_QUOTA_LIMIT = int(os.getenv("DAILY_QUOTA_LIMIT", "10000"))
QUOTA_EXEMPT_ENDPOINTS = ["/health", "/sla/current"]




class CorridorOptimizeRequest(BaseModel):
    city: str = Field("Riyadh")
    route: List[str] = Field(..., description="Ordered list of zones in the corridor")
    vehicle_speed_kmph: float = Field(..., gt=0, description="Target speed for green wave (km/h)")


class SignalActuateRequest(BaseModel):
    zone: str = Field(..., description="Target zone, e.g. Zone_1")
    cycle_length: float = Field(..., gt=0, description="Total cycle length in seconds")
    green_phase_seconds: float = Field(..., gt=0, description="Green phase duration in seconds")
    offset: float = Field(0.0, description="Phase offset in seconds")
    purpose: str = Field(
        "routine",
        description="Command purpose â€” 'routine' or 'emergency_preemption'; "
                     "determines escalation severity if confirmation fails (PROMPT 122).",
    )
    justification: Optional[str] = None


import portalocker

def _write_usage_log(log_data: dict) -> None:
    from src.training import training_log_path
    log_path = training_log_path("usage_log.csv")
    row = pd.DataFrame([log_data])
    write_header = not os.path.exists(log_path)
    
    with open(log_path, "a", encoding="utf-8") as f:
        portalocker.lock(f, portalocker.LOCK_EX)
        row.to_csv(f, header=write_header, index=False)
        portalocker.unlock(f)


def get_today_usage_for_key(key_hash: str) -> int:
    """
    Count how many requests this API key (first 8 chars) has made today.
    """
    log_path = "usage_log.csv"
    if not os.path.exists(log_path):
        return 0

    try:
        df = pd.read_csv(log_path)
    except Exception:
        return 0

    if "timestamp" not in df.columns or "api_key_hash" not in df.columns:
        return 0

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    today = datetime.now().date()
    today_mask = df["timestamp"].dt.date == today
    key_mask = df["api_key_hash"] == key_hash
    return int(df[today_mask & key_mask].shape[0])

def _get_registry() -> Dict[str, Dict]:
    try:
        return app.state.key_registry
    except AttributeError:
        return {}


        

def require_api_key(key: str = Depends(api_key_header)) -> Dict:
    """
    Validate X-API-Key. Returns {key, role, city_scope}.
    Checks: auth.db, then API_KEY env, then legacy API_KEYS env.
    """
    if not key:
        raise HTTPException(status_code=401, detail="Missing API key")
    
    # 1. Try auth.db (new keys)
    auth_info = validate_key(key)
    if auth_info:
        return {
            'key': key,
            'role': auth_info['role'],          # already uppercase (ADMIN, OPERATOR, READ_ONLY)
            'city_scope': auth_info['city_scope']
        }
    
    # 2. Fallback to single API_KEY from .env
    if key == API_KEY:
        return {
            'key': key,
            'role': 'ADMIN',                    # â† uppercase
            'city_scope': '*'
        }
    
    # 3. Legacy multi-tenant support (API_KEYS env var)
    api_keys_env = os.getenv("API_KEYS", "")
    if api_keys_env:
        for entry in api_keys_env.split(","):
            entry = entry.strip()
            if not entry:
                continue
            parts = entry.split(":")
            if len(parts) >= 3:
                k, city, role = parts[0], parts[1], parts[2]
                if key == k:
                    return {
                        'key': key,
                        'role': role.upper(),   # â† uppercase
                        'city_scope': city
                    }
    
    raise HTTPException(status_code=401, detail="Invalid or missing API key")



def role_required(allowed_roles: List[str]):
    def _check(auth: Dict = Depends(require_api_key)):
        # Compare uppercase
        if auth['role'].upper() not in [r.upper() for r in allowed_roles]:
            raise HTTPException(status_code=403, detail=f"Role '{auth['role']}' not allowed. Required: {allowed_roles}")
        return auth
    return _check





def require_admin(auth: Dict = Depends(require_api_key)) -> Dict:
    """Extend require_api_key with admin role enforcement."""
    if auth['role'].upper() != 'ADMIN':
        raise HTTPException(status_code=403, detail='This endpoint requires admin role.')
    return auth

def _assert_city_permitted(auth: Dict, requested_city: str) -> None:
    """Raise 403 if key city scope does not cover requested_city."""
    city_scope = auth.get('city') or auth.get('city_scope', '*')
    # Treat both '*' and 'all' as wildcards
    if city_scope in ('*', 'all'):
        return
    if city_scope.lower() != requested_city.lower():
        raise HTTPException(
            status_code=403,
            detail=f"API key is scoped to '{city_scope}' â€” cannot access '{requested_city}'.",
        )

def _scheduled_pipeline():
    """Run nightly pipeline and print outcome to console."""
    print(f"[Scheduler] Running nightly pipeline at {datetime.now()}")
    result = run_pipeline(city="Riyadh")
    print(f"[Scheduler] Pipeline complete â€” drift: {result['drift_score']}, retrained: {result['retrained']}")


def _get_active_schedule(city: str) -> dict:
    """
    Determine the currently active traffic schedule for a city.

    Checks today's date against HAJJ_DATES for the current year,
    then falls back to Ramadan (if flagged), then standard Saudi or
    standard schedule.

    Returns a dict with keys: schedule, next_event, days_until.
    """
    today    = date.today()
    year     = today.year
    schedule = "standard"
    next_event   = None
    days_until   = None

    # --- Check Hajj ---
    if year in HAJJ_DATES:
        hajj_start = date.fromisoformat(HAJJ_DATES[year]['start'])
        hajj_end   = date.fromisoformat(HAJJ_DATES[year]['end'])

        if hajj_start <= today <= hajj_end:
            day_offset  = (today - hajj_start).days
            if day_offset <= 1:
                phase = 'inbound'
            elif day_offset <= 3:
                phase = 'peak'
            else:
                phase = 'outbound'
            schedule   = f'hajj_{phase}'
            next_event = 'Hajj ends'
            days_until = (hajj_end - today).days
        elif today < hajj_start:
            next_event = 'Hajj begins'
            days_until = (hajj_start - today).days

    # --- Saudi vs standard base ---
    if schedule == "standard" and city in SAUDI_CITIES:
        schedule = "saudi"

    # --- Check next year Hajj if current year Hajj has passed ---
    if next_event is None and (year + 1) in HAJJ_DATES:
        next_year_start = date.fromisoformat(HAJJ_DATES[year + 1]['start'])
        next_event      = 'Hajj begins'
        days_until      = (next_year_start - today).days

        # --- Recurring Events ---
    from src.data import get_active_events
    active_events = get_active_events(city, today)

    return {
        "schedule"     : schedule,
        "next_event"   : next_event,
        "days_until"   : days_until,
        "active_events": [
            {
                "name"       : ev["name"],
                "multiplier" : ev["multiplier"],
                "peak_hours" : ev["peak_hours"],
            }
            for ev in active_events
        ],
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Train model on Riyadh, generate data for all cities, start scheduler."""
    init_auth_db()
    app.state.key_registry = build_key_registry()


    city_dfs = {}
    for city in ["Riyadh", "NEOM", "Dubai", "Karachi"]:
        df = generate_traffic_data(city=city)
        df = apply_hourly_patterns(df, city=city)
        df = apply_event_multipliers(df, city=city)
        df = add_lag_features(df)
        df = add_cross_zone_lag_features(df)

        city_dfs[city] = df

    # Train on Riyadh as primary model
    X, y, feature_cols = prepare_features(city_dfs["Riyadh"])
    model, _, _        = train_xgboost(X, y)
    quantile_models = train_xgboost_quantile(X, y)
    app.state.quantile_models = quantile_models
    app.state.df           = city_dfs["Riyadh"]   # default city for existing endpoints
    app.state.city_dfs     = city_dfs
    app.state.model        = model
    app.state.feature_cols = feature_cols
    app.state.digital_twins = {}
    app.state.last_drt_allocation = {}
    app.state.training_session = None

    zone_graph = build_zone_graph(ZONE_ADJACENCY)
    app.state.zone_graph = zone_graph
    try:
    # Reuse the same X, y from above (already prepared)
        X_np = X.values
        y_np = y.values
        num_zones = len(ZONE_ENCODING)
        X_reshaped, y_reshaped = reshape_to_graph_snapshots(X_np, y_np, num_zones)
        zone_graph = build_zone_graph(ZONE_ADJACENCY)
        gnn_model = train_gnn(X_reshaped, y_reshaped, zone_graph, epochs=50)
        app.state.zone_graph = zone_graph

        # Compute held-out MAE for comparison
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        # XGBoost MAE
        xgb_pred = model.predict(X_test)
        xgb_mae = mean_absolute_error(y_test, xgb_pred)

        # GNN MAE
        X_test_np = X_test.values
        y_test_np = y_test.values
        X_test_reshaped, y_test_reshaped = reshape_to_graph_snapshots(
            X_test_np, y_test_np, num_zones
        )
        gnn_pred_reshaped = predict_gnn(gnn_model, X_test_reshaped, zone_graph)
        gnn_pred_flat = gnn_pred_reshaped.flatten()
        y_test_flat = y_test_reshaped.flatten()
        gnn_mae = mean_absolute_error(y_test_flat, gnn_pred_flat)

        app.state.gnn_model = gnn_model
        app.state.gnn_mae = gnn_mae
        app.state.xgb_mae = xgb_mae
        app.state.gnn_vs_xgboost_delta = round(gnn_mae - xgb_mae, 4)  # positive = GNN worse

        print(f"[GNN] Trained. XGB MAE: {xgb_mae:.4f}, GNN MAE: {gnn_mae:.4f}, delta: {app.state.gnn_vs_xgboost_delta:.4f}")
    except Exception as e:
        print(f"[GNN] Training failed: {e}")
        app.state.gnn_model = None
        app.state.gnn_mae = None
        app.state.xgb_mae = None
        app.state.gnn_vs_xgboost_delta = None




    app.state.data_source  = "mock"
    app.state.data_source_fetched_at = datetime.now()
    app.state.last_retrain = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    app.state.last_drt_allocation = {}
    app.state.training_session = None
    

    scheduler.add_job(_scheduled_pipeline, "cron", hour=3, minute=0)

        # Deduplication cache for alerts: key -> last_sent_timestamp
    app.state._last_alert_sent = {}
    from src.pipeline import IncidentEscalationTracker
    app.state.escalation_tracker = IncidentEscalationTracker()

    def _scheduled_alerts():
        from src.pipeline import check_incident_alerts

        for city, city_df in app.state.city_dfs.items():
            # --- Congestion alerts ---
            congestion_alerts = check_thresholds(city_df, city=city)

            # --- Incident alerts ---
            incident_alerts = check_incident_alerts(city_df, city=city)

            # --- Combine and deduplicate ---
            all_alerts = congestion_alerts + incident_alerts
            fresh_alerts = []

            tracker = getattr(app.state, "escalation_tracker", None)
            if tracker is not None:
                all_alerts.extend(tracker.check_escalations())

            for alert in all_alerts:
                alert_type = alert.get("alert_type", "congestion")
                severity = alert.get("severity", alert.get("metric", "Unknown"))
                key = f"{alert_type}:{city}:{alert['zone']}:{severity}"
                last_sent = app.state._last_alert_sent.get(key)
                now = datetime.now(timezone.utc)

                if last_sent is None or (now - last_sent).total_seconds() > 900:
                    app.state._last_alert_sent[key] = now
                    fresh_alerts.append(alert)

            # --- Log and deliver ---
            if fresh_alerts:
                log_alert(fresh_alerts)

                # Build combined payload for webhook
                payload = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "city": city,
                    "congestion_alerts": [
                        a for a in fresh_alerts if a.get("alert_type") != "incident"
                    ],
                    "incident_alerts": [
                        a for a in fresh_alerts if a.get("alert_type") == "incident"
                    ],
                }
                deliver_webhook_alert(payload["congestion_alerts"] + payload["incident_alerts"], WEBHOOK_URL)
                print(f"[Alert] {len(fresh_alerts)} alert(s) fired for {city} "
                      f"({len(payload['congestion_alerts'])} congestion, "
                      f"{len(payload['incident_alerts'])} incident)")
                

        

        # --- SLA breach alerts (separate loop, no dedup needed) ---
        sla_alerts = check_sla_breach_alerts(days=1)
        if sla_alerts:
            log_alert(sla_alerts)
            deliver_webhook_alert(sla_alerts, WEBHOOK_URL)
            print(f"[Alert] {len(sla_alerts)} SLA breach alert(s) fired")

    scheduler.add_job(_scheduled_alerts, "interval", minutes=15)
    print("[Scheduler] Alert threshold monitoring scheduled every 15 minutes")

    def _scheduled_nowcast_vsl_check():
        now = datetime.now(timezone.utc)
        for city in app.state.city_dfs.keys():
            try:
                nowcast_df = get_adapter("weather").fetch_nowcast(city)
            except Exception as e:
                print(f"[Nowcast] fetch failed for {city}: {e}")
                continue
            if nowcast_df.empty:
                continue

            peak = nowcast_df.loc[nowcast_df['sandstorm_risk_pct'].idxmax()]
            risk = float(peak['sandstorm_risk_pct'])
            if risk <= 60:
                continue

            key = f"nowcast_vsl:{city}"
            last_sent = app.state._last_alert_sent.get(key)
            if last_sent and (now - last_sent).total_seconds() <= 900:
                continue
            app.state._last_alert_sent[key] = now

            df = app.state.city_dfs.get(city, app.state.df)
            vsl_zones = []
            for zone in VSL_HIGHWAY_ZONES:
                zone_df   = df[df["zone"] == zone]
                avg_speed = float(zone_df["avg_speed"].iloc[-1]) if not zone_df.empty else 65.0
                vsl = compute_vsl_limit(
                    weather="sandstorm",
                    visibility_m=float(peak['visibility']),
                    avg_speed_kmph=avg_speed,
                )
                vsl_zones.append({"zone": zone, **vsl})

            payload = {
                "timestamp"          : now.isoformat(),
                "city"               : city,
                "alert_type"         : "proactive_vsl",
                "sandstorm_risk_pct" : risk,
                "forecast_time"      : peak['forecast_time'],
                "vsl_zones"          : vsl_zones,
            }
            log_alert([payload])
            deliver_webhook_alert([payload], WEBHOOK_URL)
            print(f"[Nowcast] {risk}% sandstorm risk for {city} "
                f"({peak['hours_ahead']}h out) â€” proactive VSL triggered")
            

    scheduler.add_job(_scheduled_nowcast_vsl_check, "interval", minutes=15)
    print("[Scheduler] Sandstorm nowcast VSL check scheduled every 15 minutes") 

    scheduler.add_job(
    lambda: generate_weekly_report(city='Riyadh'),
    'cron', day_of_week='mon', hour=6, minute=0
)
    
    def _scheduled_preemption_check():
        from src.adapters import EmergencyVehicleFeed
        from src.model import generate_preemption_plan
        feed = EmergencyVehicleFeed()
        for city in app.state.city_dfs.keys():
            vehicles = feed.get_active_emergency_vehicles(city)
            if vehicles:
                for v in vehicles:
                    plan = generate_preemption_plan(v, city)
                    print(f"[Preemption] {city}: vehicle {v['id']} corridor {plan['corridor']}")

    scheduler.add_job(_scheduled_preemption_check, "interval", seconds=30)
    print("[Scheduler] Emergency vehicle preemption check scheduled every 30 seconds")

    def _scheduled_muroor_sync():
        from src.adapters import MuroorAdapter
        from src.model import detect_incidents
        adapter = MuroorAdapter()
        if not hasattr(app.state, "last_muroor_sync"):
            app.state.last_muroor_sync = {}

        for city, city_df in app.state.city_dfs.items():
            police_incidents = adapter.fetch_police_incidents(city)
            app.state.last_muroor_sync[city] = datetime.now().isoformat()

            if police_incidents:
                for pi in police_incidents:
                    zone = pi.get("zone")
                    if zone:
                        result = detect_incidents(
                            city_df, zone, city=city,
                            police_incidents=police_incidents, log=False,
                        )
                        if result["incident_detected"]:
                            print(
                                f"[Muroor] {city}/{zone}: "
                                f"{result['severity']} ({result['source']})"
                            )

    scheduler.add_job(_scheduled_muroor_sync, "interval", minutes=5)
    print("[Scheduler] Muroor sync scheduled every 5 minutes")


    def _scheduled_maintenance_rescheduler():
        from src.model import check_and_reschedule_maintenance
        for city in app.state.city_dfs.keys():
            try:
                rescheduled = check_and_reschedule_maintenance(city)
                if rescheduled:
                    print(f"[Maintenance] Rescheduled {len(rescheduled)} events for {city}")
            except Exception as e:
                print(f"[Maintenance] Error for {city}: {e}")

    scheduler.add_job(_scheduled_maintenance_rescheduler, "interval", minutes=15)
    print("[Scheduler] Maintenance rescheduler scheduled every 15 minutes")

    
    # Inside lifespan, after adding all jobs
    if scheduler.state != STATE_RUNNING:
        scheduler.start()
        print("[Scheduler] Nightly retraining scheduled at 03:00")
    else:
        print("[Scheduler] Already running, skipping start")

    telemetry_queue = TelemetryQueue()
    # Define a state getter that returns the needed attributes
    def _get_state():
        return app.state
    
    # Initialize Redis cache
    telemetry_queue.start_worker(_get_state)
    # Initialize Redis cache
    await init_cache()
    app.state.telemetry_queue = telemetry_queue

        # ===== Edge cabinet simulators =====
    from src.edge_simulation import EdgeCabinetSimulator
    edge_cabinets = {}
    for zone, neighbors in ZONE_ADJACENCY.items():
        edge_cabinets[zone] = EdgeCabinetSimulator(zone, neighbors)
    app.state.edge_cabinets = edge_cabinets

    yield

    if scheduler.state == STATE_RUNNING:
        scheduler.shutdown()

import os as _os
templates = Jinja2Templates(
    directory=_os.path.join(_os.path.dirname(__file__), "templates")
)



app = FastAPI(
    title       = "Smart City Traffic Intelligence API",
    description = (
        "Production-ready traffic prediction and control API for Saudi Vision 2030 smart cities.\n\n"
        "**Cities supported:** Riyadh, Jeddah, Mecca, Medina, Dammam, NEOM, Dubai, Karachi.\n\n"
        "**Authentication:** Send the `X-API-Key` header with every protected request.\n\n"
        "**Roles:** READ_ONLY, OPERATOR, ADMIN, AGENCY.\n\n"
        "**Saudi-specific features:** Hajj mode, Ramadan schedule, Friday prayer windows, "
        "sandstorm protocols, Vision 2030 KPI tracking."
    ),
    version     = "6.0.0",
    lifespan    = lifespan,
    contact = {
        "name" : "Muhammad Talha",
        "url"  : "https://github.com/MuhammadTalha121/smart_city_traffic_model",
    },
    
    docs_url    = "/docs",
    redoc_url   = "/redoc",
    openapi_url = "/openapi.json",
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


@app.exception_handler(LedgerIntegrityError)
async def ledger_integrity_error_handler(request: Request, exc: LedgerIntegrityError):
    """
    PROMPT 068 â€” ALERT step of the break-recovery procedure. Surfaces a
    frozen ledger as a clear, structured HTTP 503 instead of a generic
    500, so the failure (and the exact first_break_at_row to investigate)
    is visible in the API response rather than swallowed by a citation
    write that silently failed.
    """
    return JSONResponse(
        status_code=503,
        content={
            "error"  : "LEDGER_CHAIN_BROKEN",
            "message": str(exc),
            "report" : exc.report,
        },
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ALLOWED_ORIGINS,
    allow_credentials = True,
    allow_methods     = ["GET", "POST"],
    allow_headers     = ["*"],
)

# Add security scheme for OpenAPI docs
# app.security_schemes = {
#     "apiKey": {
#         "type": "apiKey",
#         "in": "header",
#         "name": "X-API-Key",
#     }
# }



# ===== Prometheus Metrics =====
from prometheus_client import REGISTRY

def _counter(name, doc, labels):
    try:
        return Counter(name, doc, labels)
    except ValueError:
        return REGISTRY._names_to_collectors[name]

def _histogram(name, doc, labels, buckets=None):
    try:
        return Histogram(name, doc, labels, **({"buckets": buckets} if buckets else {}))
    except ValueError:
        return REGISTRY._names_to_collectors[name]

def _gauge(name, doc):
    try:
        return Gauge(name, doc)
    except ValueError:
        return REGISTRY._names_to_collectors[name]

REQUEST_COUNT     = _counter('api_requests_total', 'Total API requests', ['endpoint', 'method', 'status_code'])
REQUEST_LATENCY   = _histogram('api_request_duration_seconds', 'API request latency in seconds', ['endpoint'], buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0])
DRIFT_SCORE_GAUGE = _gauge('model_drift_score', 'Current model drift score')
QUEUE_DEPTH_GAUGE = _gauge('telemetry_queue_depth', 'Current telemetry queue depth')




@app.middleware("http")
async def usage_logging_middleware(request: Request, call_next):
    """
    Log every request to usage_log.csv and enforce daily perâ€‘key quota.
    """
    import time

    raw_key  = request.headers.get("X-API-Key", "anonymous")
    key_hash = raw_key[:8] if raw_key != "anonymous" else "anonymous"
    endpoint = request.url.path
    method   = request.method
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # â”€â”€ Quota check (skip for exempt endpoints and anonymous) â”€â”€
    if endpoint not in QUOTA_EXEMPT_ENDPOINTS and raw_key != "anonymous":
        today_usage = get_today_usage_for_key(key_hash)
        if today_usage >= DAILY_QUOTA_LIMIT:
            # Log the blocked request (status 429) before returning
            _write_usage_log({
                "timestamp": timestamp,
                "endpoint": endpoint,
                "method": method,
                "api_key_hash": key_hash,
                "response_code": 429,
                "response_time_ms": 0,  # no processing time
            })

            # Calculate seconds until midnight
            now = datetime.now()
            seconds_until_midnight = (
                (24 - now.hour - 1) * 3600 +
                (60 - now.minute - 1) * 60 +
                (60 - now.second)
            )
            return JSONResponse(
                status_code=429,
                content={
                    "error": "DAILY_QUOTA_EXCEEDED",
                    "message": f"Daily quota of {DAILY_QUOTA_LIMIT} requests exceeded.",
                    "retry_after": "tomorrow 00:00",
                    "key_prefix": key_hash,
                    "calls_today": today_usage,
                },
                headers={"Retry-After": str(seconds_until_midnight)}
            )

    # â”€â”€ Process request â”€â”€
    start = time.monotonic()
    response = await call_next(request)
    duration = round((time.monotonic() - start) * 1000, 1)

    # â”€â”€ Log the successful (or other) request â”€â”€
    _write_usage_log({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "endpoint": endpoint,
        "method": method,
        "api_key_hash": key_hash,
        "response_code": response.status_code,
        "response_time_ms": duration,
    })

    return response



@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    endpoint = request.url.path
    method = request.method

    start = time.time()
    response = await call_next(request)
    duration = time.time() - start

    REQUEST_COUNT.labels(endpoint=endpoint, method=method, status_code=response.status_code).inc()
    REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)

    return response


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    city:            str   = Field("Riyadh")
    zone:            str   = Field("Zone_1")
    hour:            int   = Field(..., ge=0, le=23)
    vehicle_count:   float = Field(..., gt=0)
    avg_speed:       float = Field(..., gt=0)
    weather:         str   = Field("clear")
    road_type:       str   = Field("arterial")
    rush_hour:       int   = Field(0, ge=0, le=1)
    is_weekend:      int   = Field(0, ge=0, le=1)
    is_late_night:   int   = Field(0, ge=0, le=1)
    event:           int   = Field(0, ge=0, le=1)
    hour_multiplier: float = Field(1.0, gt=0)
    hajj_mode:       bool  = Field(False, description="Set True during Hajj season to activate mass-gathering traffic model")
    school_holiday: bool = Field(False, description="Set True during school holiday periods to apply term-break demand pattern")


class BatchPredictRequest(BaseModel):
    predictions: list[PredictRequest] = Field(..., max_length=20)


# ---------------------------------------------------------------------------
# Public endpoints â€” no auth required
# ---------------------------------------------------------------------------

@app.get("/", tags=["info"])
def root():
    return {
        "service"     : "Smart City Traffic Intelligence API",
        "version"     : "6.0.0",
        "status"      : "operational",
        "data_source" : app.state.data_source,
        "docs"        : "/docs",
    }


@app.get("/health", tags=["info"])
def health():
    """Health check â€” no authentication required."""
    return {"status": "healthy"}


@app.get("/dashboard", response_class=HTMLResponse, tags=["info"])
def dashboard():
    """Serve the operations dashboard. No authentication required."""
    dashboard_path = os.path.join(os.path.dirname(__file__), "dashboard.html")
    if not os.path.exists(dashboard_path):
        raise HTTPException(status_code=404, detail="dashboard.html not found at repo root.")
    with open(dashboard_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


# ---------------------------------------------------------------------------
# Schedule endpoint â€” authenticated
# ---------------------------------------------------------------------------

@app.get("/schedule/active", tags=["schedule"])
def schedule_active(
    city: str = "Riyadh",
    auth: Dict = Depends(require_api_key),
):
    """
    Return the currently active traffic schedule for a city.

    Auto-detects Hajj based on today's date vs HAJJ_DATES.
    Returns schedule name, next major event, and days until that event.
    """
    result = _get_active_schedule(city)
    result["city"] = city
    return result


# ---------------------------------------------------------------------------
# Data source endpoints â€” authenticated
# ---------------------------------------------------------------------------

@app.get("/data/source", tags=["data"])
def get_data_source(auth: Dict = Depends(require_api_key)):
    """Return the currently active data source."""
    return {
        "active_source": app.state.data_source,
        "available"    : VALID_SOURCES,
        "description"  : {
            "weather": "Open-Meteo live weather API â€” no key required",
            "osm"    : "OpenStreetMap Overpass API â€” road network data",
            "mock"   : "Deterministic IoT sensor simulation â€” always available",
        }
    }


@app.post("/data/source", tags=["data"])
def set_data_source(
    request: Request,
    source:  str = "mock",
    city:    str = "Riyadh",
    auth: Dict = Depends(require_admin),
):
    """Switch the active data source and fetch a sample from it."""
    if source not in VALID_SOURCES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid source '{source}'. Choose from: {VALID_SOURCES}"
        )
    try:
        adapter   = get_adapter(source)
        sample_df = adapter.fetch(city)
        app.state.data_source = source
        app.state.data_source_fetched_at = (
            sample_df['fetched_at'].iloc[0]
            if 'fetched_at' in sample_df.columns and not sample_df.empty
            else datetime.now()
        )


        return {
            "active_source": source,
            "city"         : city,
            "rows_fetched" : len(sample_df),
            "columns"      : list(sample_df.columns),
            "sample"       : sample_df.head(3).to_dict(orient="records"),
        }
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Adapter fetch failed: {str(e)}")


# ---------------------------------------------------------------------------
# Pipeline endpoints â€” authenticated
# ---------------------------------------------------------------------------

@app.get("/pipeline/status", tags=["pipeline"])
def pipeline_status(auth: Dict = Depends(require_admin)):
    """Return current drift score, last retrain timestamp, and GNN vs XGBoost delta."""
    drift_score    = compute_drift_score()
    DRIFT_SCORE_GAUGE.set(drift_score)
    next_scheduled = "03:00 daily"

    gnn_delta = getattr(app.state, "gnn_vs_xgboost_delta", None)
    gnn_mae = getattr(app.state, "gnn_mae", None)
    xgb_mae = getattr(app.state, "xgb_mae", None)

    return {
        "drift_score"         : drift_score,
        "drift_threshold"     : 1.3,
        "needs_retrain"       : drift_score >= 1.3,
        "last_retrain"        : app.state.last_retrain,
        "next_scheduled"      : next_scheduled,
        "gnn_vs_xgboost_delta": gnn_delta,
        "xgb_mae"             : xgb_mae,
        "gnn_mae"             : gnn_mae,
    }


@app.post("/pipeline/trigger", tags=["pipeline"])
def pipeline_trigger(auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN']))):
    print(f"[Pipeline] Manual trigger at {datetime.now()}")
    result = run_pipeline(city="Riyadh")

    if result["promoted"]:
        app.state.last_retrain = result["timestamp"]

    return result





@app.get("/calibration/status", tags=["calibration"])
def calibration_status(auth: Dict = Depends(require_admin)):
    """Return last calibration run metrics and whether factors are active. Admin only."""
    factors = load_calibration_factors(CALIBRATION_FACTORS_PATH)
    if factors is None:
        return {
            "calibrated": False,
            "factors_path": CALIBRATION_FACTORS_PATH,
            "message": "No calibration factors found. POST /calibration/upload to calibrate.",
        }
    return {
        "calibrated": True,
        "computed_at": factors.get("computed_at"),
        "zones": factors.get("zones", 0),
        "total_entries": factors.get("total_entries", 0),
        "metrics": factors.get("metrics", {}),
        "factors": factors.get("factors", {}),
    }


@app.post("/calibration/upload", tags=["calibration"])
@limiter.limit("10/minute")
def calibration_upload(
    request: Request,
    file: UploadFile = File(...),
    city: str = Form("Riyadh"),
    auth: Dict = Depends(require_admin),
):
    """
    Upload a real traffic-count CSV (columns: zone, hour, vehicle_count) and
    compute calibration factors against the city's synthetic data. Admin only.
    """
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=422, detail="File must be a CSV")

    synthetic_df = app.state.city_dfs.get(city)
    if synthetic_df is None:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    content = file.file.read()
    tmp = tempfile.NamedTemporaryFile(mode="wb", suffix=".csv", delete=False)
    try:
        tmp.write(content)
        tmp.close()
        real_df = load_real_counts(tmp.name)

        error_metrics = compute_calibration_error(synthetic_df, real_df)
        factors = compute_calibration_factors(synthetic_df, real_df)
        factors["metrics"] = error_metrics
        factors["city"] = city
        save_calibration_factors(factors, CALIBRATION_FACTORS_PATH)

        report_path = f"reports/calibration_report_{city.lower()}.md"
        generate_calibration_report(synthetic_df, real_df, report_path)

        return {
            "status": "success",
            "city": city,
            "metrics": error_metrics,
            "factors_saved": True,
            "report_path": report_path,
        }
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        os.remove(tmp.name)






# ---------------------------------------------------------------------------
# Prediction endpoints â€” authenticated
# ---------------------------------------------------------------------------
# @cached(expire=CACHE_TTL_PREDICT)
@app.post("/predict", tags=["prediction"])
@limiter.limit("60/minute")
def predict(
    request: Request,
    payload: PredictRequest,
    probabilistic: bool = Query(
        False,
        description=(
            "If true, include P10/P50/P90 quantile fields and uncertainty_level "
            "in the response. Default false preserves the existing response schema."
        ),
    ),
    auth: Dict = Depends(require_api_key),
):
    """
    Single zone prediction with SHAP explanation. 60 req/min per IP.

    Set hajj_mode=true during Hajj season to activate mass-gathering
    traffic patterns with three phases: inbound, peak, outbound.
    """
    _assert_city_permitted(auth, payload.city)

    active_source = app.state.data_source
    fetched_at    = getattr(app.state, "data_source_fetched_at", None)
    if is_data_stale(active_source, fetched_at):
        age_seconds = (datetime.now() - fetched_at).total_seconds()
        raise HTTPException(
            status_code=503,
            detail={
                "error"          : "STALE_DATA_FEED",
                "message"        : f"Active data source '{active_source}' has not refreshed within its staleness threshold.",
                "data_source"    : active_source,
                "age_seconds"    : round(age_seconds, 1),
                "max_age_seconds": MAX_DATA_AGE_SECONDS.get(active_source),
            },
        )

    p          = payload.model_dump()
    validation = validate_prediction_input(p)
    if not validation["valid"]:
        raise HTTPException(
            status_code=422,
            detail={"message": "Input validation failed.", "errors": validation["errors"]},
        )

    p      = payload.model_dump()


    # â”€â”€  IDS validation â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    _ids_detector = SensorIntrusionDetector()

    _zone_df = app.state.df[app.state.df["zone"] == p["zone"]] \
               if "zone" in app.state.df.columns else app.state.df

    _zone_mean = float(_zone_df["vehicle_count"].mean()) \
                 if not _zone_df.empty else 150.0
    _zone_std  = float(_zone_df["vehicle_count"].std()) \
                 if not _zone_df.empty and len(_zone_df) > 1 else 50.0

    _ids_result = _ids_detector.validate_reading(
        zone                 = p["zone"],
        hour                 = p["hour"],
        vehicle_count        = p["vehicle_count"],
        avg_speed            = p["avg_speed"],
        zone_historical_mean = _zone_mean,
        zone_historical_std  = _zone_std,
        is_weekend           = p["is_weekend"],
    )

    if _ids_result["risk_level"] != "Clean":
        _log_ids_event(_ids_result, p)

    if _ids_result["risk_level"] == "Blocked":
        raise HTTPException(
            status_code=422,
            detail={
                "error":      "IDS_BLOCKED",
                "message":    "Sensor reading blocked: physically impossible values detected.",
                "ids_report": _ids_result,
            },
        )
    # â”€â”€ end IDS â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


    active_events = get_active_events(p["city"])
    event_mult = 1.0
    for ev in active_events:
        if p["hour"] in ev.get('peak_hours', []):
            event_mult *= ev['multiplier']
    adjusted_vehicle_count = min(p["vehicle_count"] * event_mult, 500)

    result = predict_single(
        city            = p["city"],
        zone            = p["zone"],
        hour            = p["hour"],
        vehicle_count   = adjusted_vehicle_count,
        avg_speed       = p["avg_speed"],
        weather         = p["weather"],
        road_type       = p["road_type"],
        rush_hour       = p["rush_hour"],
        is_weekend      = p["is_weekend"],
        is_late_night   = p["is_late_night"],
        event           = p["event"],
        hour_multiplier = p["hour_multiplier"],
    )

    # Annotate active events in response
    result["active_events"] = [
        {"name": ev["name"], "multiplier": ev["multiplier"], "peak_hours": ev["peak_hours"]}
        for ev in active_events
    ]

    # Annotate active schedule in response
    schedule_info        = _get_active_schedule(p["city"])
    result["schedule"]   = schedule_info["schedule"]
    result["hajj_mode"]  = p["hajj_mode"]
    result["school_holiday_mode"] = p["school_holiday"]

    from src.config import ZONE_ADJACENCY
    _city_df   = app.state.city_dfs.get(p["city"], app.state.df)
    _neighbors = [n for n in ZONE_ADJACENCY.get(p["zone"], []) if n in _city_df["zone"].unique()]

    if _neighbors:
        _neighbor_latest = (
            _city_df[_city_df["zone"].isin(_neighbors)]
            .sort_values("timestamp")
            .groupby("zone")
            .last()
        )
        _adj_cong = float(_neighbor_latest["congestion_score"].mean())
        _adj_vol  = float(_neighbor_latest["vehicle_count"].mean())
    else:
        # No adjacency data available â€” neutral fallback, same convention
        # as add_cross_zone_lag_features()'s fillna (own value, not 0).
        _adj_cong = result["congestion_score"]
        _adj_vol  = p["vehicle_count"]

    row = {
        "vehicle_count"        : p["vehicle_count"],
        "avg_speed"            : p["avg_speed"],
        "hour"                 : p["hour"],
        "rush_hour"            : p["rush_hour"],
        "is_weekend"           : p["is_weekend"],
        "is_late_night"        : p["is_late_night"],
        "event"                : p["event"],
        "hour_multiplier"      : p["hour_multiplier"],
        "weather"              : WEATHER_ENCODING.get(p["weather"], 0),
        "road_type"            : ROAD_ENCODING.get(p["road_type"], 0),
        "zone"                 : ZONE_ENCODING.get(p["zone"], 0),
        "day_of_week"          : DAY_ENCODING.get(datetime.now().strftime("%A"), 0),
        "vehicle_count_lag_1h" : p["vehicle_count"],
        "vehicle_count_lag_2h" : p["vehicle_count"],
        "congestion_lag_1h"    : 0.0,
        "rolling_mean_3h"      : p["vehicle_count"],
        "rolling_std_3h"       : 0.0,
        "adjacent_congestion_lag_1h"    : _adj_cong,
        "adjacent_vehicle_count_lag_1h" : _adj_vol,
        "adjacent_congestion_lag_2h"    : _adj_cong,
        "adjacent_vehicle_count_lag_2h" : _adj_vol,
    }

    X_row       = pd.DataFrame([row])[app.state.feature_cols]
    explanation = explain_prediction(app.state.model, X_row, app.state.feature_cols)

    prediction_interval = compute_prediction_interval(
        model        = app.state.model,
        X_row        = X_row,
        feature_cols = app.state.feature_cols,
        df           = app.state.city_dfs.get(p["city"], app.state.df),
        zone         = p["zone"],
        n_bootstrap  = 50,
    )


    result["prediction_interval"] = prediction_interval
    result["explanation"]   = explanation["top_factors"]
    result["plain_english"] = explanation["plain_english"]

    confidence = predict_with_confidence(app.state.quantile_models, X_row)
    result["confidence"] = {
        "confidence_low"  : confidence["confidence_low"],
        "confidence_high" : confidence["confidence_high"],
        "confidence_level": confidence["confidence_level"],
    }


    # â”€â”€ opt-in probabilistic fields â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if probabilistic:
        result["probabilistic"] = predict_with_uncertainty(
            quantile_models = app.state.quantile_models,
            X_row           = X_row,
            zone            = p["zone"],
            city            = p["city"],
            horizon_hours   = 1,
        )
    # â”€â”€ end probabilistic â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€



    result["intervention"] = get_intervention(
        zone               = p["zone"],
        hour               = p["hour"],
        congestion_level_str = result["congestion_level"],
    )

    result["accident_risk"] = compute_accident_risk(
        congestion_score = result["congestion_score"],
        weather          = p["weather"],
        hour             = p["hour"],
        is_weekend       = p["is_weekend"],
        rush_hour        = p["rush_hour"],
    )

    result["signal_timing"] = compute_signal_timing(
        congestion_score = result["congestion_score"],
        vehicle_count    = p["vehicle_count"],
        hour             = p["hour"],
        is_weekend       = p["is_weekend"],
    )

    result["emissions"] = compute_emissions(
        congestion_level_str = result["congestion_level"],
        vehicle_count        = p["vehicle_count"],
    )

    sdi = compute_speed_degradation_index(
        avg_speed = p["avg_speed"],
        road_type = p["road_type"],
        weather   = p["weather"],
    )
    result["sdi"] = sdi

    pedestrian_risk        = compute_pedestrian_risk(
        vehicle_count = p["vehicle_count"],
        avg_speed     = p["avg_speed"],
        hour          = p["hour"],
        weather       = p["weather"],
        road_type     = p["road_type"],
    )
    result["pedestrian_risk"] = pedestrian_risk
    result["input_warnings"] = validation["warnings"]

    result["noise_estimate"] = estimate_noise_level(
        vehicle_count = p["vehicle_count"],
        avg_speed     = p["avg_speed"],
        road_type     = p["road_type"],
        hour          = p["hour"],
    )

    # â”€â”€ Multi-modal mobility index (PROMPT 101) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    try:
        mm_df    = get_adapter("micromobility").fetch(p["city"])
        mm_row   = mm_df[mm_df["zone"] == p["zone"]]
        scooters = int(mm_row["active_scooters"].values[0]) if not mm_row.empty else 0
        bikes    = int(mm_row["active_bikes"].values[0])    if not mm_row.empty else 0
    except Exception:
        scooters, bikes = 0, 0

    last_mile_idx = compute_last_mile_index(
        p["vehicle_count"], scooters, bikes, result["congestion_level"], p["zone"]
    )
    drt_available = p["zone"] in DRT_ELIGIBLE_ZONES

    multimodal = compute_multimodal_index(
        zone                      = p["zone"],
        vehicle_congestion_score  = result["congestion_score"],
        last_mile_index           = last_mile_idx,
        drt_available             = drt_available,
        pedestrian_risk_score     = pedestrian_risk["pedestrian_risk_score"],
    )
    result["mobility_index"] = multimodal
    result["mobility_score"] = multimodal["mobility_score"]
    # â”€â”€ end multi-modal index â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    log_prediction(result, explanation, interval_width=prediction_interval["confidence_width"],
                   data_source=app.state.data_source)
    
    if _ids_result["risk_level"] == "Suspicious":
        result["ids_warning"] = {
            "flags":      _ids_result["flags"],
            "risk_level": _ids_result["risk_level"],
            "message":    "Sensor reading accepted with anomaly flags. Verify sensor hardware.",
        }
    return result


@app.post("/predict/batch", tags=["prediction"])
@limiter.limit("20/minute")
def predict_batch(
    request: Request,
    payload: BatchPredictRequest,
    auth: Dict = Depends(require_api_key),
):
    """Batch prediction for up to 20 zones. 20 req/min per IP."""
    _assert_city_permitted(auth, payload.city)

    results = []
    for item in payload.predictions:
        p = item.model_dump()
        results.append(predict_single(
            city            = p["city"],
            zone            = p["zone"],
            hour            = p["hour"],
            vehicle_count   = p["vehicle_count"],
            avg_speed       = p["avg_speed"],
            weather         = p["weather"],
            road_type       = p["road_type"],
            rush_hour       = p["rush_hour"],
            is_weekend      = p["is_weekend"],
            is_late_night   = p["is_late_night"],
            event           = p["event"],
            hour_multiplier = p["hour_multiplier"],
        ))
    return {"city": payload.predictions[0].city, "results": results}



@app.get("/predict/gnn", tags=["prediction"])
@limiter.limit("20/minute")
def predict_gnn_endpoint(
    request: Request,
    city: str = "Riyadh",
    hour: Optional[int] = None,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Get GNNâ€‘based predictions for all zones simultaneously.

    If hour is not provided, uses the current hour from the city DataFrame.
    Returns predictions for all zones, plus a comparison delta vs XGBoost
    for the same input (using the XGBoost model's prediction on the same
    feature row).

    Falls back to XGBoost if GNN is not available.

    Rate limit: 20 req/min. Role: OPERATOR or ADMIN.
    """
    _assert_city_permitted(auth, city)

    # Get the city DataFrame
    df = app.state.city_dfs.get(city)
    if df is None:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    # Determine hour: if not provided, use the most recent hour in the data
    if hour is None:
        hour = int(df["hour"].iloc[-1]) if not df.empty else 0
    else:
        if not (0 <= hour <= 23):
            raise HTTPException(status_code=422, detail="hour must be between 0 and 23.")

    # Filter to the given hour (take the most recent row per zone for that hour)
    hour_df = df[df["hour"] == hour]
    if hour_df.empty:
        # Fallback: use the latest available data
        hour_df = df.groupby("zone").last().reset_index()
        hour = int(hour_df["hour"].iloc[0]) if not hour_df.empty else 0

    # Prepare a single-row feature matrix for XGBoost (same as /predict)
    # We'll build rows for all zones and predict with both models.
    zones = sorted(hour_df["zone"].unique())
    rows = []
    for zone in zones:
        zone_row = hour_df[hour_df["zone"] == zone]
        if zone_row.empty:
            continue
        latest = zone_row.iloc[-1]
        p = latest.to_dict()
        # Create the feature dict as in the /predict endpoint
        row = {
            "vehicle_count"        : p["vehicle_count"],
            "avg_speed"            : p["avg_speed"],
            "hour"                 : hour,
            "rush_hour"            : p.get("rush_hour", 0),
            "is_weekend"           : p.get("is_weekend", 0),
            "is_late_night"        : p.get("is_late_night", 0),
            "event"                : p.get("event", 0),
            "hour_multiplier"      : p.get("hour_multiplier", 1.0),
            "weather"              : WEATHER_ENCODING.get(p.get("weather", "clear"), 0),
            "road_type"            : ROAD_ENCODING.get(p.get("road_type", "arterial"), 0),
            "zone"                 : ZONE_ENCODING.get(zone, 0),
            "day_of_week"          : DAY_ENCODING.get(datetime.now().strftime("%A"), 0),
            "vehicle_count_lag_1h" : p.get("vehicle_count_lag_1h", p["vehicle_count"]),
            "vehicle_count_lag_2h" : p.get("vehicle_count_lag_2h", p["vehicle_count"]),
            "congestion_lag_1h"    : p.get("congestion_lag_1h", 0.0),
            "rolling_mean_3h"      : p.get("rolling_mean_3h", p["vehicle_count"]),
            "rolling_std_3h"       : p.get("rolling_std_3h", 0.0),
            "adjacent_congestion_lag_1h": p.get("adjacent_congestion_lag_1h", p.get("congestion_score", 0.0)),
            "adjacent_vehicle_count_lag_1h": p.get("adjacent_vehicle_count_lag_1h", p["vehicle_count"]),
            "adjacent_congestion_lag_2h": p.get("adjacent_congestion_lag_2h", p.get("congestion_score", 0.0)),
            "adjacent_vehicle_count_lag_2h": p.get("adjacent_vehicle_count_lag_2h", p["vehicle_count"]),
        }
        rows.append((zone, row))

    if not rows:
        raise HTTPException(status_code=404, detail="No data found for the specified hour.")

    # Build X_rows DataFrame for XGBoost
    X_rows = pd.DataFrame([r for _, r in rows])[app.state.feature_cols]

    # XGBoost predictions (all zones)
    xgb_preds = app.state.model.predict(X_rows)

    # GNN predictions (if available)
    gnn_available = app.state.gnn_model is not None
    if gnn_available:
        # For GNN, we need to reshape the entire X_rows into a single snapshot
        # Since we have one row per zone for a single hour, we can reshape accordingly.
        # We'll need to ensure the zones are in the order expected by the graph (sorted).
        # We'll create a feature matrix of shape (1, num_zones, num_features)
        num_zones = len(ZONE_ENCODING)
        # Reorder rows to match zone indices (sorted)
        sorted_zones = sorted(ZONE_ENCODING, key=ZONE_ENCODING.get)
        # Map zone name to encoded index
        zone_to_idx = {z: ZONE_ENCODING[z] for z in sorted_zones}
        # Build a feature matrix for all zones, filling missing with zeros (or we could use current values)
        # We have rows only for zones present in the data; for missing zones, fill with zeros.
        X_snapshot = np.zeros((1, num_zones, len(app.state.feature_cols)))
        for zone, row in rows:
            idx = zone_to_idx[zone]
            # row dict contains the features; we need to align with feature_cols order
            feature_values = [row[col] for col in app.state.feature_cols]
            X_snapshot[0, idx, :] = feature_values
        # Run GNN prediction
        gnn_preds_reshaped = predict_gnn(app.state.gnn_model, X_snapshot, app.state.zone_graph)
        gnn_preds = gnn_preds_reshaped.flatten()
    else:
        gnn_preds = [None] * len(rows)

    # Build response
    result_zones = []
    for i, (zone, row) in enumerate(rows):
        xgb_score = float(xgb_preds[i])
        gnn_score = float(gnn_preds[i]) if gnn_available else None
        delta = gnn_score - xgb_score if gnn_available else None
        result_zones.append({
            "zone": zone,
            "xgb_congestion_score": round(xgb_score, 4),
            "gnn_congestion_score": round(gnn_score, 4) if gnn_available else None,
            "delta_gnn_vs_xgb": round(delta, 4) if gnn_available else None,
        })

    return {
        "city": city,
        "hour": hour,
        "gnn_available": gnn_available,
        "zones": result_zones,
        "gnn_vs_xgboost_delta_mae": app.state.gnn_vs_xgboost_delta if gnn_available else None,
    }



# ---------------------------------------------------------------------------
# Monitoring endpoints â€” authenticated
# ---------------------------------------------------------------------------

@app.get("/anomalies", tags=["monitoring"])
@limiter.limit("20/minute")
def anomalies(
    request: Request,
    city:    str = "Riyadh",
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """Current anomalies across all zones. 20 req/min per IP."""
    _assert_city_permitted(auth, city)
    df         = app.state.city_dfs.get(city, app.state.df)
    anomaly_df = detect_anomalies(df)
    flagged    = anomaly_df[anomaly_df["anomaly_flag"] == 1].to_dict(orient="records")
    return {
        "city"           : city,
        "total_anomalies": len(flagged),
        "anomalies"      : flagged,
    }


@app.get("/interventions/active", tags=["monitoring"])
@limiter.limit("20/minute")
def interventions_active(
    request: Request,
    city:    str = "Riyadh",
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    All zones currently at High or Critical congestion with intervention
    recommendations. Sorted Critical first. 20 req/min per IP.
    """
    from src.model import congestion_level as cl

    df      = app.state.city_dfs.get(city, app.state.df)
    zones   = df["zone"].unique()
    results = []

    for zone in zones:
        zone_df = df[df["zone"] == zone]
        latest  = zone_df.sort_values("timestamp").iloc[-1]
        score   = float(latest["congestion_score"])
        hour    = int(latest["hour"])
        weather = str(latest["weather"])
        level   = cl(score)

        if level in ("High", "Critical"):
            intervention = get_intervention(
                zone                = zone,
                hour                = hour,
                congestion_level_str= level,
            )
            results.append({
                "zone"            : zone,
                "hour"            : hour,
                "weather"         : weather,
                "congestion_score": round(score, 4),
                "congestion_level": level,
                "intervention"    : intervention,
            })

    priority = {"Critical": 0, "High": 1}
    results.sort(key=lambda x: priority.get(x["congestion_level"], 2))

    return {
        "city"               : city,
        "total_interventions": len(results),
        "interventions"      : results,
    }




@app.post("/scenarios/run")
@limiter.limit("10/minute")
async def scenarios_run(
    request: Request,
    body: dict = Body(...),
    user: dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    city        = body.get("city")
    scenario    = body.get("scenario", {})
    hours_ahead = body.get("hours_ahead", 3)

    if not city:
        raise HTTPException(status_code=422, detail="city is required")

    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found")

    try:
        result = run_scenario(city, scenario, hours_ahead)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return result





@app.get("/scenarios/history", tags=["scenarios"])
@limiter.limit("20/minute")
def scenarios_history(
    request: Request,
    city: str = "Riyadh",
    limit: int = 20,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """Recent scenario runs from scenarios_log.csv, newest first."""
    from src.simulator import SCENARIOS_LOG_PATH

    if not os.path.exists(SCENARIOS_LOG_PATH):
        return {"city": city, "count": 0, "scenarios": []}

    log_df = pd.read_csv(SCENARIOS_LOG_PATH)
    if "city" in log_df.columns:
        log_df = log_df[log_df["city"] == city]
    if "timestamp" in log_df.columns:
        log_df["timestamp"] = pd.to_datetime(log_df["timestamp"], errors="coerce")
        log_df = log_df.sort_values("timestamp", ascending=False)

    log_df = log_df.head(limit)

    records = log_df.to_dict(orient="records")
    for r in records:
        if hasattr(r.get("timestamp"), "isoformat"):
            r["timestamp"] = r["timestamp"].isoformat()
        if isinstance(r.get("scenario_summary"), str):
            try:
                r["scenario_summary"] = json.loads(r["scenario_summary"])
            except (ValueError, TypeError):
                pass

    return {"city": city, "count": len(records), "scenarios": records}


@app.post("/scenarios/compare", tags=["scenarios"])
@limiter.limit("10/minute")
def scenarios_compare(
    request: Request,
    body: dict = Body(...),
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """Run two scenarios and recommend the less damaging one."""
    city        = body.get("city")
    scenario_a  = body.get("scenario_a")
    scenario_b  = body.get("scenario_b")
    hours_ahead = body.get("hours_ahead", 3)

    if not city or city not in app.state.city_dfs:
        raise HTTPException(status_code=422, detail="Valid city is required")
    if not isinstance(scenario_a, dict) or not isinstance(scenario_b, dict):
        raise HTTPException(status_code=422, detail="scenario_a and scenario_b must be objects")

    result_a = run_scenario(city, scenario_a, hours_ahead)
    result_b = run_scenario(city, scenario_b, hours_ahead)

    delta_a = result_a["impact_delta"].get(result_a["worst_impact_zone"], 0.0)
    delta_b = result_b["impact_delta"].get(result_b["worst_impact_zone"], 0.0)

    closures_a = len(scenario_a.get("zone_closures", []))
    closures_b = len(scenario_b.get("zone_closures", []))

    if abs(delta_a - delta_b) <= 0.05:
        if closures_a != closures_b:
            preferred = "scenario_a" if closures_a < closures_b else "scenario_b"
            reason = f"Deltas within 0.05 of each other â€” preferred fewer zone closures ({min(closures_a, closures_b)})."
        else:
            preferred = "scenario_a"
            reason = "Deltas and closure counts equivalent â€” defaulted to scenario_a."
    elif delta_a < delta_b:
        preferred = "scenario_a"
        reason = f"Lower maximum delta ({delta_a:.2f} vs {delta_b:.2f}) â€” less severe worst-case impact."
    else:
        preferred = "scenario_b"
        reason = f"Lower maximum delta ({delta_b:.2f} vs {delta_a:.2f}) â€” less severe worst-case impact."

    return {
        "city": city,
        "hours_ahead": hours_ahead,
        "scenario_a": {
            "worst_impact_zone": result_a["worst_impact_zone"],
            "max_delta": delta_a,
            "recommendation": result_a["recommendation"],
        },
        "scenario_b": {
            "worst_impact_zone": result_b["worst_impact_zone"],
            "max_delta": delta_b,
            "recommendation": result_b["recommendation"],
        },
        "preferred_scenario": preferred,
        "reason": reason,
    }






@app.get("/safety/hotspots", tags=["safety"])
@limiter.limit("20/minute")
def safety_hotspots(
    request: Request,
    city:    str = "Riyadh",
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    All zones ranked by current accident risk score, highest first.
    Includes primary risk factor for each zone. 20 req/min per IP.
    """
    df      = app.state.city_dfs.get(city, app.state.df)
    zones   = df["zone"].unique()
    results = []

    for zone in zones:
        zone_df = df[df["zone"] == zone]
        latest  = zone_df.sort_values("timestamp").iloc[-1]
        score   = float(latest["congestion_score"])
        hour    = int(latest["hour"])
        weather = str(latest["weather"])
        is_wknd = int(latest.get("is_weekend", 0))
        rush    = int(latest.get("rush_hour", 0))

        risk = compute_accident_risk(
            congestion_score = score,
            weather          = weather,
            hour             = hour,
            is_weekend       = is_wknd,
            rush_hour        = rush,
        )
        results.append({
            "zone"            : zone,
            "hour"            : hour,
            "weather"         : weather,
            "congestion_score": round(score, 4),
            **risk,
        })

    results.sort(key=lambda x: x["risk_score"], reverse=True)

    return {
        "city"        : city,
        "total_zones" : len(results),
        "hotspots"    : results,
    }


@app.get("/signals/recommended", tags=["signals"])
@limiter.limit("20/minute")
def signals_recommended(
    request: Request,
    city:    str = "Riyadh",
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Recommended adaptive signal timing for all zones right now,
    sorted by congestion_score descending. 20 req/min per IP.
    """
    df      = app.state.city_dfs.get(city, app.state.df)
    zones   = df["zone"].unique()
    results = []

    for zone in zones:
        zone_df = df[df["zone"] == zone]
        latest  = zone_df.sort_values("timestamp").iloc[-1]
        score   = float(latest["congestion_score"])
        hour    = int(latest["hour"])
        is_wknd = int(latest.get("is_weekend", 0))
        vehicles = float(latest.get("vehicle_count", 0))

        timing = compute_signal_timing(
            congestion_score = score,
            vehicle_count    = vehicles,
            hour             = hour,
            is_weekend       = is_wknd,
        )
        results.append({
            "zone"            : zone,
            "hour"            : hour,
            "congestion_score": round(score, 4),
            "signal_timing"   : timing,
        })

    results.sort(key=lambda x: x["congestion_score"], reverse=True)

    return {
        "city"       : city,
        "total_zones": len(results),
        "signals"    : results,
    }





@cached(expire=60)
@app.get("/signals/adaptive", tags=["signals"])
@limiter.limit("20/minute")
def signals_adaptive(
    request: Request,
    city: str = "Riyadh",
    use_simulation: bool = False,
    sim_duration_minutes: int = 30,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    PROMPT 107/124 â€” Adaptive signal timing with optional simulation-in-the-loop optimisation.
    
    If use_simulation=True, evaluates candidate timing plans via SUMO simulation.
    Falls back to heuristic if SUMO unavailable.
    """
    _assert_city_permitted(auth, city)

    df = app.state.city_dfs.get(city)
    if df is None:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    from src.config import ROAD_CAPACITY_VPH, ZONE_ADJACENCY

    results = []
    for zone in df["zone"].unique():
        zone_df = df[df["zone"] == zone]
        if zone_df.empty:
            continue

        latest = zone_df.sort_values("timestamp").iloc[-1]
        hour = int(latest.get("hour", 0))
        is_weekend = int(latest.get("is_weekend", 0))
        vehicle_count = float(latest.get("vehicle_count", 1.0))
        congestion_score = float(latest.get("congestion_score", 0.0))
        road_type = str(latest.get("road_type", "arterial"))

        # If simulation requested, use simulation-in-the-loop optimisation
        if use_simulation:
            optimised = optimise_signal_via_simulation(
                zone=zone,
                city=city,
                sim_duration_minutes=sim_duration_minutes,
            )
            timing = optimised.get("recommended_plan")
            engine = optimised.get("engine", "heuristic")
            if timing:
                # Convert to standard format
                timing = {
                    "cycle_seconds": timing["cycle_length"],
                    "green_seconds": timing["green_phase_seconds"],
                    "red_seconds": timing["cycle_length"] - timing["green_phase_seconds"],
                    "phase_ratio": round(timing["green_phase_seconds"] / timing["cycle_length"], 2),
                    "timing_rationale": f"Simulation-optimised ({engine} engine)",
                    "queue_length_estimate": 0.0,
                    "spillback_risk": "Unknown",
                    "adaptation_reason": "Simulation-in-the-loop optimisation",
                }
            else:
                # Fallback to adaptive timing
                timing = compute_adaptive_signal_timing(
                    zone=zone,
                    vehicle_count=vehicle_count,
                    queue_length_estimate=0.5,
                    adjacent_zone_scores={},
                    hour=hour,
                    is_weekend=is_weekend,
                )
                engine = "fallback"
        else:
            # Standard adaptive timing (PROMPT 107)
            capacity = ROAD_CAPACITY_VPH.get(road_type, 1600)
            queue_estimate = min(vehicle_count / max(capacity, 1.0), 2.0)

            adj_scores = {}
            for neighbor in ZONE_ADJACENCY.get(zone, []):
                nr = df[df["zone"] == neighbor]
                if not nr.empty:
                    adj_scores[neighbor] = float(nr.iloc[-1]["congestion_score"])

            timing = compute_adaptive_signal_timing(
                zone=zone,
                vehicle_count=vehicle_count,
                queue_length_estimate=queue_estimate,
                adjacent_zone_scores=adj_scores,
                hour=hour,
                is_weekend=is_weekend,
            )
            engine = "adaptive"

        results.append({
            "zone": zone,
            "hour": hour,
            "congestion_score": round(congestion_score, 4),
            "engine": engine,
            "signal_timing": timing,
        })

    results.sort(key=lambda x: x["congestion_score"], reverse=True)

    return {
        "city": city,
        "use_simulation": use_simulation,
        "sim_duration_minutes": sim_duration_minutes if use_simulation else None,
        "total_zones": len(results),
        "signals": results,
    }



@app.get("/briefing/{zone}", tags=["briefing"])
@limiter.limit("20/minute")
def get_briefing(
    request: Request,
    zone: str,
    city: str = "Riyadh",
    language: str = "en",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Generate a plain-language operator briefing for a zone.
    Supports English ('en') and Arabic ('ar').
    Role: OPERATOR or ADMIN.
    """
    _assert_city_permitted(auth, city)

    if language not in ("en", "ar"):
        raise HTTPException(status_code=422, detail="language must be 'en' or 'ar'.")

    try:
        briefing = generate_operator_briefing(zone, city, language)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return {
        "zone": zone,
        "city": city,
        "language": language,
        "briefing": briefing,
        "generated_at": datetime.now().isoformat(),
    }



@app.get("/briefing/shap/{zone}", tags=["briefing"])
@limiter.limit("20/minute")
def get_briefing_shap(
    request: Request,
    zone: str,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    PROMPT 163 â€” SHAP breakdown with Arabic feature labels.

    Returns the top contributing factors for the zone's latest prediction,
    with both the English business label and the Arabic translation.
    Fields with untranslated=True indicate a missing label in
    SHAP_FEATURE_NAMES_AR â€” a data gap, not an error.
    Role: OPERATOR or ADMIN.
    """
    from src.model import explain_prediction_arabic
    from src.model import WEATHER_ENCODING, ROAD_ENCODING, ZONE_ENCODING, DAY_ENCODING
    from datetime import date
    import pandas as pd

    _assert_city_permitted(auth, city)

    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")
    df = app.state.city_dfs[city]
    zone_df = df[df["zone"] == zone].sort_values("timestamp")
    if zone_df.empty:
        raise HTTPException(status_code=404, detail=f"Zone '{zone}' not found in {city}.")

    latest   = zone_df.iloc[-1]
    features = app.state.feature_cols

    row = {
        "vehicle_count":                 latest["vehicle_count"],
        "avg_speed":                     latest["avg_speed"],
        "hour":                          int(latest["hour"]),
        "rush_hour":                     int(latest.get("rush_hour", 0)),
        "is_weekend":                    int(latest.get("is_weekend", 0)),
        "is_late_night":                 int(latest.get("is_late_night", 0)),
        "event":                         int(latest.get("event", 0)),
        "hour_multiplier":               latest.get("hour_multiplier", 1.0),
        "weather":                       WEATHER_ENCODING.get(str(latest["weather"]), 0),
        "road_type":                     ROAD_ENCODING.get(str(latest.get("road_type", "arterial")), 0),
        "zone":                          ZONE_ENCODING.get(zone, 0),
        "day_of_week":                   DAY_ENCODING.get(date.today().strftime("%A"), 0),
        "vehicle_count_lag_1h":          latest.get("vehicle_count_lag_1h", latest["vehicle_count"]),
        "vehicle_count_lag_2h":          latest.get("vehicle_count_lag_2h", latest["vehicle_count"]),
        "congestion_lag_1h":             latest.get("congestion_lag_1h", 0.0),
        "rolling_mean_3h":               latest.get("rolling_mean_3h", latest["vehicle_count"]),
        "rolling_std_3h":                latest.get("rolling_std_3h", 0.0),
        "adjacent_congestion_lag_1h":    latest.get("adjacent_congestion_lag_1h", latest.get("congestion_score", 0.0)),
        "adjacent_vehicle_count_lag_1h": latest.get("adjacent_vehicle_count_lag_1h", latest["vehicle_count"]),
        "adjacent_congestion_lag_2h":    latest.get("adjacent_congestion_lag_2h", latest.get("congestion_score", 0.0)),
        "adjacent_vehicle_count_lag_2h": latest.get("adjacent_vehicle_count_lag_2h", latest["vehicle_count"]),
    }
    X_row = pd.DataFrame([row])[features]

    result = explain_prediction_arabic(app.state.model, X_row, features)
    result["zone"]         = zone
    result["city"]         = city
    result["generated_at"] = datetime.now().isoformat()
    return result






@app.post("/signals/corridor-optimize", tags=["signals"])
@limiter.limit("10/minute")
def corridor_optimize(
    request: Request,
    payload: CorridorOptimizeRequest,
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    PROMPT 108 â€” Compute phase offsets for a corridor to create a green wave.
    Validates adjacency of consecutive zones. Returns per-zone offsets,
    total travel time, and expected throughput improvement. Rate limit: 10/min.
    """
    _assert_city_permitted(auth, payload.city)

    if len(payload.route) < 2:
        raise HTTPException(status_code=422, detail="Route must contain at least 2 zones.")

    df = app.state.city_dfs.get(payload.city)
    if df is None:
        raise HTTPException(status_code=404, detail=f"City '{payload.city}' not found.")

    try:
        result = optimize_corridor_timing(
            route=payload.route,
            city_df=df,
            vehicle_speed_kmph=payload.vehicle_speed_kmph,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    result["city"] = payload.city
    return result




@app.post("/signals/actuate", tags=["signals"])
def signals_actuate(
    payload: SignalActuateRequest,
    auth: Dict = Depends(require_admin),
):
    """
     â€” Send a signal timing plan to a traffic controller via
    the NTCIP stub interface. ADMIN role only. Gated by ACTUATION_ENABLED
    and per-zone cooldown; every attempt (sent/rejected/error) is logged
    to signal_commands_log.csv. On a successful send, schedules a
    confirmation check 30s later that verifies the plan was
    actually applied and escalates an alert if it was not.
    """
    if not hasattr(app.state, "_last_actuation_time"):
        app.state._last_actuation_time = {}

    now = datetime.now()
    last = app.state._last_actuation_time.get(payload.zone)
    if last is not None and (now - last).total_seconds() < ACTUATION_COOLDOWN_SECONDS:
        remaining = ACTUATION_COOLDOWN_SECONDS - (now - last).total_seconds()
        raise HTTPException(
            status_code=429,
            detail=f"Actuation cooldown active for {payload.zone} â€” retry in {remaining:.0f}s.",
        )

    controller = NTCIPStubController()
    result = controller.send_timing_plan(
        zone=payload.zone,
        cycle_length=payload.cycle_length,
        green_phase_seconds=payload.green_phase_seconds,
        offset=payload.offset,
        justification=payload.justification,
    )

    if result["status"] == "sent":
        app.state._last_actuation_time[payload.zone] = now
        expected_plan = {
            "cycle_length": payload.cycle_length,
            "green_phase_seconds": payload.green_phase_seconds,
            "offset": payload.offset,
            "purpose": payload.purpose,
            "city": "Riyadh",
        }
        schedule_confirmation(result["command_id"], payload.zone, expected_plan)

    return result




import math

def _clean_nan(obj):
    """Recursively replace NaN with None for JSON serialization."""
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_nan(v) for v in obj]
    return obj


@app.get("/signals/actuation-log", tags=["signals"])
@limiter.limit("20/minute")
def actuation_log(
    request: Request,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """Return last 50 actuation commands with confirmation status."""
    log_path = SIGNAL_COMMANDS_LOG_PATH
    if not os.path.exists(log_path):
        return {"total": 0, "commands": []}

    try:
        df = pd.read_csv(log_path)
        # Sort descending by timestamp (newest first)
        df = df.sort_values("timestamp", ascending=False).head(50)
        records = df.to_dict(orient="records")
        # Clean NaN values
        cleaned = _clean_nan(records)
        return {"total": len(cleaned), "commands": cleaned}
    except Exception as e:
        # Graceful fallback: return empty list with error message
        return {"total": 0, "commands": [], "error": str(e)}





class SignalOptimiseRequest(BaseModel):
    city: str = Field("Riyadh")
    zone: str = Field("Zone_1")
    candidate_plans: Optional[List[dict]] = Field(None, description="List of candidate timing plans")
    sim_duration_minutes: int = Field(30, ge=5, le=120)


@app.post("/signals/optimise", tags=["signals"])
@limiter.limit("10/minute")
def signals_optimise(
    request: Request,
    payload: SignalOptimiseRequest,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    PROMPT 124 â€” Optimise signal timing using simulation-in-the-loop.
    Returns the best candidate plan based on simulation results.
    """
    _assert_city_permitted(auth, payload.city)

    df = app.state.city_dfs.get(payload.city)
    if df is None:
        raise HTTPException(status_code=404, detail=f"City '{payload.city}' not found.")

    if payload.zone not in df["zone"].unique():
        raise HTTPException(status_code=422, detail=f"Zone '{payload.zone}' not found in city '{payload.city}'.")

    result = optimise_signal_via_simulation(
        zone=payload.zone,
        city=payload.city,
        candidate_plans=payload.candidate_plans,
        sim_duration_minutes=payload.sim_duration_minutes,
    )

    return {
        "city": payload.city,
        "zone": payload.zone,
        "recommended_plan": result.get("recommended_plan"),
        "engine": result.get("engine"),
        "sim_duration_minutes": payload.sim_duration_minutes,
        "ranking": result.get("ranking", []),
        "error": result.get("error"),
    }


# ---------------------------------------------------------------------------
# Tidal flow control endpoints â€” authenticated
# ---------------------------------------------------------------------------

from src.config import TIDAL_ELIGIBLE_ZONES

@app.get("/control/tidal-reversals", tags=["control"])
def tidal_reversals(
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """Tidal flow lane reversal recommendations for eligible zones at current demand."""
    df              = app.state.df[app.state.df["city"] == city]
    recommendations = []

    for zone in TIDAL_ELIGIBLE_ZONES:
        zone_df = df[df["zone"] == zone].sort_values("timestamp")
        if zone_df.empty:
            continue
        latest = zone_df.iloc[-1]
        result = recommend_tidal_flow(
            zone          = zone,
            hour          = int(latest["hour"]),
            vehicle_count = float(latest["vehicle_count"]),
        )
        if result["recommended"]:
            recommendations.append(result)

    return {
        "city"                  : city,
        "total_recommendations" : len(recommendations),
        "recommendations"       : recommendations,
    }





@app.get("/emissions/summary", tags=["emissions"])
@limiter.limit("20/minute")
def emissions_summary(
    request: Request,
    city:    str = "Riyadh",
    auth: Dict = Depends(require_api_key),
):
    """
    Aggregated CO2 and fuel summary from the predictions log.
    Reads predictions_log.csv and returns totals, peak hour, peak zone.
    """
    import os

    log_path = "predictions_log.csv"
    if not os.path.exists(log_path):
        return {
            "city"                  : city,
            "total_co2_tonnes"      : 0.0,
            "peak_emission_hour"    : None,
            "peak_emission_zone"    : None,
            "period_days"           : 0,
            "note"                  : "No predictions logged yet.",
        }

    log_df = read_predictions_log(log_path)
    if log_df.empty or "congestion_score" not in log_df.columns:
        return {
            "city"              : city,
            "total_co2_tonnes"  : 0.0,
            "peak_emission_hour": None,
            "peak_emission_zone": None,
            "period_days"       : 0,
        }

    if "city" in log_df.columns:
        log_df = log_df[log_df["city"] == city]

    if log_df.empty:
        return {"city": city, "total_co2_tonnes": 0.0, "peak_emission_hour": None,
                "peak_emission_zone": None, "period_days": 0}

    # Compute co2_kg per logged row using stored level and a default vehicle count
    from src.config import FUEL_CONSUMPTION_LPH, CO2_KG_PER_LITRE

    def _row_co2(row):
        level = row.get("congestion_level", "Low")
        rate  = FUEL_CONSUMPTION_LPH.get(level, FUEL_CONSUMPTION_LPH["Low"])
        return rate * (150 / 100) * CO2_KG_PER_LITRE  # use avg 150 vehicles as default

    log_df["_co2_kg"] = log_df.apply(_row_co2, axis=1)

    total_co2_kg     = log_df["_co2_kg"].sum()
    total_co2_tonnes = round(total_co2_kg / 1000, 6)

    peak_hour = None
    peak_zone = None
    if "hour" in log_df.columns:
        peak_hour = int(log_df.groupby("hour")["_co2_kg"].sum().idxmax())
    if "zone" in log_df.columns:
        peak_zone = str(log_df.groupby("zone")["_co2_kg"].sum().idxmax())

    period_days = 0
    if "timestamp" in log_df.columns:
        try:
            timestamps  = pd.to_datetime(log_df["timestamp"])
            period_days = max(1, (timestamps.max() - timestamps.min()).days)
        except Exception:
            period_days = 1

    return {
        "city"              : city,
        "total_co2_tonnes"  : total_co2_tonnes,
        "peak_emission_hour": peak_hour,
        "peak_emission_zone": peak_zone,
        "period_days"       : period_days,
    }




@app.get("/emissions/zone-report", tags=["emissions"])
@limiter.limit("20/minute")
def zone_emissions_report(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Return per-zone COâ‚‚ and NOx emissions for the last hour.

    Uses the latest congestion score and vehicle count from the city DataFrame,
    applies fleet composition, and calculates efficiency rating.
    Role: OPERATOR or ADMIN. Rate limit: 20 req/min.
    """
    _assert_city_permitted(auth, city)

    df = app.state.city_dfs.get(city, app.state.df)
    if df is None:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    # Get the latest row per zone
    latest = df.sort_values("timestamp").groupby("zone").last().reset_index()

    results = []
    for _, row in latest.iterrows():
        zone = str(row["zone"])
        volume = float(row.get("vehicle_count", 0))
        speed = float(row.get("avg_speed", 60))
        # Default distance: 1 km per vehicle
        emissions = calculate_zone_emissions(
            zone=zone,
            city=city,
            predicted_volume=volume,
            avg_speed_kmh=speed,
            distance_km=1.0,
        )
        results.append(emissions)

    # Sort by COâ‚‚ descending (worst first)
    results.sort(key=lambda x: x["co2_kg"], reverse=True)

    try:
        log_emissions_snapshot(city, results)
    except Exception as e:
        print(f"[Emissions] Logging failed: {e}")

    # Add summary
    total_co2 = sum(r["co2_kg"] for r in results)
    avg_efficiency = max(set(r["efficiency_rating"] for r in results), key=lambda x: sum(1 for r in results if r["efficiency_rating"] == x))

    return {
        "city": city,
        "timestamp": datetime.now().isoformat(),
        "total_co2_kg": round(total_co2, 2),
        "avg_efficiency_rating": avg_efficiency,
        "zones": results,
    }






@app.get("/reports/pdpl-audit", tags=["reports"])
def pdpl_audit_report(
    auth: Dict = Depends(require_admin),
):
    """
    Generate a PDPL compliance audit report (Markdown).
    ADMIN only. Returns the report as a downloadable file.
    """
    from src.model import generate_pdpl_audit_report
    from datetime import datetime

    try:
        report_md = generate_pdpl_audit_report()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Report generation failed: {e}")

    os.makedirs("reports", exist_ok=True)
    out_path = f"reports/pdpl_audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    return FileResponse(
        path=out_path,
        media_type="text/markdown",
        filename="PDPL_COMPLIANCE_REPORT.md",
    )











@app.get("/cities/compare", tags=["multi-city"])
@limiter.limit("20/minute")
def cities_compare(
    request: Request,
    auth: Dict = Depends(require_api_key),
):
    """
    Current traffic snapshot for all configured cities.

    Returns avg_congestion_score, most congested zone, peak hour,
    total anomalies, and avg_risk_score per city.
    Sorted by avg_congestion_score descending.
    """
    from src.model import congestion_level as cl, compute_accident_risk

    results = []

    for city, df in app.state.city_dfs.items():
        avg_congestion = round(float(df["congestion_score"].mean()), 4)

        zone_means  = df.groupby("zone")["congestion_score"].mean()
        max_zone    = str(zone_means.idxmax())

        hour_means  = df.groupby("hour")["congestion_score"].mean()
        peak_hour   = int(hour_means.idxmax())

        anomaly_df      = detect_anomalies(df)
        total_anomalies = int((anomaly_df["anomaly_flag"] == 1).sum())

        # Sample risk score from the latest row of the worst zone
        worst_df  = df[df["zone"] == max_zone].sort_values("timestamp")
        latest    = worst_df.iloc[-1]
        risk      = compute_accident_risk(
            congestion_score = float(latest["congestion_score"]),
            weather          = str(latest["weather"]),
            hour             = int(latest["hour"]),
            is_weekend       = int(latest.get("is_weekend", 0)),
            rush_hour        = int(latest.get("rush_hour", 0)),
        )

        results.append({
            "city"               : city,
            "avg_congestion_score": avg_congestion,
            "max_zone"           : max_zone,
            "peak_hour"          : peak_hour,
            "total_anomalies"    : total_anomalies,
            "avg_risk_score"     : risk["risk_score"],
        })

    results.sort(key=lambda x: x["avg_congestion_score"], reverse=True)

    return {
        "cities"      : results,
        "total_cities": len(results),
    }


@app.get("/forecast", tags=["forecasting"])
@limiter.limit("20/minute")
def forecast(
    request: Request,
    city:    str = "Riyadh",
    zone:    str = "Zone_1",
    auth: Dict = Depends(require_api_key),
):
    """1h / 2h / 3h congestion forecast with confidence intervals."""
    _assert_city_permitted(auth, city)
    city_df   = app.state.city_dfs.get(city, app.state.df)
    df        = city_df[city_df["zone"] == zone]
    forecasts = forecast_congestion(df, zone=zone, hours_ahead=[1, 2, 3])
    return {"city": city, "zone": zone, "forecasts": forecasts}


@cached(expire=CACHE_TTL_WEATHER_NOWCAST)
@app.get("/weather/nowcast", tags=["weather"])
def weather_nowcast(
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    _assert_city_permitted(auth, city)
    nowcast_df = get_adapter("weather").fetch_nowcast(city)
    max_risk = float(nowcast_df['sandstorm_risk_pct'].max()) if not nowcast_df.empty else 0.0
    return {
        "city"                  : city,
        "max_sandstorm_risk_pct": max_risk,
        "forecast"              : nowcast_df.to_dict(orient="records"),
    }


@app.get("/weather/road-conditions", tags=["weather"])
@limiter.limit("20/minute")
def road_conditions(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """Road surface conditions per zone from RWIS sensors (PROMPT 129)."""
    from src.adapters import RWISAdapter
    from src.config import CITY_PROFILES, RWIS_ENDPOINT

    _assert_city_permitted(auth, city)

    city_profile = CITY_PROFILES.get(city)
    if city_profile is None:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    zones = [f"Zone_{i}" for i in range(1, city_profile["zones"] + 1)]
    conditions = RWISAdapter().fetch_all_zones(zones)

    return {
        "city": city,
        "zones": conditions,
        "source": "rwis_real" if RWIS_ENDPOINT else "rwis_mock",
    }



@app.get("/emergency/response-time", tags=["safety"])
@limiter.limit("20/minute")
def emergency_response_time(
    request: Request,
    city:        str = "Riyadh",
    target_zone: str = "Zone_1",
    auth:        Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Estimate emergency vehicle response time from all stations to a target zone.

    Uses current congestion level for that zone to compute effective speed,
    calculates travel time from each configured station.
    Flags responses exceeding the WHO 8-minute threshold. 20 req/min per IP.
    """
    from src.config import EMERGENCY_STATIONS

    df      = app.state.city_dfs.get(city, app.state.df)
    zone_df = df[df["zone"] == target_zone]

    if zone_df.empty:
        current_level = "Low"
    else:
        from src.model import congestion_level as cl
        latest_score  = float(zone_df["congestion_score"].iloc[-1])
        current_level = cl(latest_score)

    stations  = EMERGENCY_STATIONS.get(city, EMERGENCY_STATIONS.get("Riyadh", {}))
    estimates = []

    for station_name, station_info in stations.items():
        result                 = estimate_response_time(
            origin_zone      = station_info["zone"],
            target_zone      = target_zone,
            congestion_level = current_level,
            city             = city,
        )
        result["station_name"] = station_name
        estimates.append(result)

    estimates.sort(key=lambda x: x["estimated_minutes"])

    return {
        "city"                      : city,
        "target_zone"               : target_zone,
        "current_congestion_level"  : current_level,
        "fastest_estimated_minutes" : estimates[0]["estimated_minutes"] if estimates else None,
        "who_threshold_mins"        : 8,
        "estimates"                 : estimates,
    }


@app.get("/emergency/preemption-status", tags=["emergency"])
@limiter.limit("30/minute")
def emergency_preemption_status(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """Active emergency vehicles and their pre-emption plans (PROMPT 130)."""
    from src.adapters import EmergencyVehicleFeed
    from src.model import generate_preemption_plan

    _assert_city_permitted(auth, city)

    vehicles = EmergencyVehicleFeed().get_active_emergency_vehicles(city)
    plans    = [generate_preemption_plan(v, city) for v in vehicles]

    return {
        "city"            : city,
        "active_vehicles" : len(vehicles),
        "preemption_plans": plans,
    }



@app.get("/freight/windows", tags=["freight"])
@limiter.limit("20/minute")
def freight_windows(
    request: Request,
    city:    str = "Riyadh",
    zone:    str = "Zone_1",
    auth: Dict = Depends(require_api_key),
):
    """
    Recommend optimal delivery windows for freight vehicles in a zone.

    Returns hours with low congestion outside restricted and prayer windows.
    Logistics companies use this to schedule deliveries without adding to
    peak congestion. 20 req/min per IP.
    """
    df     = app.state.city_dfs.get(city, app.state.df)
    result = get_delivery_windows(city=city, zone=zone, df=df)

    return {
        "city"                : city,
        "zone"                : zone,
        "recommended_windows" : result["recommended_windows"],
        "avoid_hours"         : result["avoid_hours"],
        "best_hour"           : result["best_hour"],
        "rationale"           : result["rationale"],
    }



@app.get("/freight/fleet-status", tags=["freight"])
@limiter.limit("20/minute")
def fleet_status(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Return live fleet telematics positions for all vehicles in the city.
    Role: OPERATOR or ADMIN. Rate limit: 20 req/min.
    """
    _assert_city_permitted(auth, city)

    adapter = FleetTelematicsAdapter()
    vehicles = adapter.fetch_positions(city)

    # Add a derived field: if status is stalled, highlight
    for v in vehicles:
        v["alert"] = v["status"] == "stalled"

    return {
        "city": city,
        "timestamp": datetime.now().isoformat(),
        "total_vehicles": len(vehicles),
        "vehicles": vehicles,
    }


@app.post("/freight/reroute/{vehicle_id}", tags=["freight"])
@limiter.limit("10/minute")
def freight_reroute(
    request: Request,
    vehicle_id: str,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Generate a dynamic reroute for a specific vehicle avoiding active
    construction and incidents.
    """
    _assert_city_permitted(auth, city)

    # Build congestion map from latest city data
    df = app.state.city_dfs.get(city, app.state.df)
    latest = df.sort_values("timestamp").groupby("zone").last().reset_index()
    congestion_map = {str(row["zone"]): float(row["congestion_score"]) for _, row in latest.iterrows()}

    # Get active construction zones
    from src.construction import get_active_construction
    construction_zones = [z["zone"] for z in get_active_construction(city)]

    # Get active incident zones
    from src.model import detect_incidents
    zones = df["zone"].unique()
    incident_zones = []
    for zone in zones:
        result = detect_incidents(df, zone, city=city, log=False)
        if result["incident_detected"]:
            incident_zones.append(zone)

    try:
        reroute = generate_dynamic_reroute(
            vehicle_id=vehicle_id,
            city=city,
            congestion_map=congestion_map,
            active_construction_zones=construction_zones,
            active_incident_zones=incident_zones,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return reroute



@app.get("/history/patterns", tags=["history"])
@limiter.limit("20/minute")
def history_patterns(
    request: Request,
    city:    str = "Riyadh",
    zone:    str = None,
    weather: str = None,
    days:    int = 30,
    auth: Dict = Depends(require_api_key),
):
    """
    Query historical congestion patterns from the predictions audit log.

    Filters by city, zone (optional), weather condition (optional),
    and number of days back. Returns avg congestion, peak hour,
    weather breakdown, and hourly averages. 20 req/min per IP.
    """
    log_path = "predictions_log.csv"

    if not os.path.exists(log_path):
        return {
            "city"               : city,
            "period_days"        : days,
            "total_records"      : 0,
            "avg_congestion_score": None,
            "peak_hour"          : None,
            "peak_congestion"    : None,
            "weather_breakdown"  : {},
            "hourly_averages"    : {},
            "note"               : "No predictions logged yet.",
        }

    log_df = read_predictions_log(log_path)

    if "timestamp" in log_df.columns:
        log_df["timestamp"] = pd.to_datetime(log_df["timestamp"], errors="coerce")
        cutoff  = pd.Timestamp.now() - pd.Timedelta(days=days)
        log_df  = log_df[log_df["timestamp"] >= cutoff]

    if "city" in log_df.columns:
        log_df = log_df[log_df["city"] == city]
    if zone and "zone" in log_df.columns:
        log_df = log_df[log_df["zone"] == zone]
    if weather and "weather" in log_df.columns:
        log_df = log_df[log_df["weather"] == weather]

    if log_df.empty:
        return {
            "city"               : city,
            "period_days"        : days,
            "total_records"      : 0,
            "avg_congestion_score": None,
            "peak_hour"          : None,
            "peak_congestion"    : None,
            "weather_breakdown"  : {},
            "hourly_averages"    : {},
        }

    avg_score = round(float(log_df["congestion_score"].mean()), 4)

    hourly_avg   = {}
    peak_hour    = None
    peak_cong    = None
    if "hour" in log_df.columns:
        ha        = log_df.groupby("hour")["congestion_score"].mean()
        hourly_avg = {int(h): round(float(v), 4) for h, v in ha.items()}
        peak_hour  = int(ha.idxmax())
        peak_cong  = round(float(ha.max()), 4)

    weather_breakdown = {}
    if "weather" in log_df.columns:
        wb = log_df.groupby("weather")["congestion_score"].mean()
        weather_breakdown = {w: round(float(v), 4) for w, v in wb.items()}

    return {
        "city"               : city,
        "zone"               : zone,
        "weather_filter"     : weather,
        "period_days"        : days,
        "total_records"      : len(log_df),
        "avg_congestion_score": avg_score,
        "peak_hour"          : peak_hour,
        "peak_congestion"    : peak_cong,
        "weather_breakdown"  : weather_breakdown,
        "hourly_averages"    : hourly_avg,
    }


@app.get("/history/trend", tags=["history"])
@limiter.limit("20/minute")
def history_trend(
    request: Request,
    city:    str = "Riyadh",
    zone:    str = "Zone_1",
    days:    int = 7,
    auth:    Dict = Depends(require_api_key),
):
    """
    Daily average congestion trend for the past N days.

    Returns dates, daily averages, and trend direction
    (improving / worsening / stable). 20 req/min per IP.
    """
    log_path = "predictions_log.csv"

    if not os.path.exists(log_path):
        return {
            "city"       : city,
            "zone"       : zone,
            "period_days": days,
            "dates"      : [],
            "avg_scores" : [],
            "trend"      : "stable",
            "note"       : "No predictions logged yet.",
        }

    log_df = read_predictions_log(log_path)

    if "timestamp" in log_df.columns:
        log_df["timestamp"] = pd.to_datetime(log_df["timestamp"], errors="coerce")
        cutoff  = pd.Timestamp.now() - pd.Timedelta(days=days)
        log_df  = log_df[log_df["timestamp"] >= cutoff]

    if "city" in log_df.columns:
        log_df = log_df[log_df["city"] == city]
    if "zone" in log_df.columns:
        log_df = log_df[log_df["zone"] == zone]

    if log_df.empty or "timestamp" not in log_df.columns:
        return {
            "city"       : city,
            "zone"       : zone,
            "period_days": days,
            "dates"      : [],
            "avg_scores" : [],
            "trend"      : "stable",
        }

    log_df["date"] = log_df["timestamp"].dt.date
    daily          = log_df.groupby("date")["congestion_score"].mean().sort_index()

    dates      = [str(d) for d in daily.index]
    avg_scores = [round(float(v), 4) for v in daily.values]

    trend = "stable"
    if len(avg_scores) >= 3:
        first_half  = sum(avg_scores[:len(avg_scores)//2]) / max(len(avg_scores)//2, 1)
        second_half = sum(avg_scores[len(avg_scores)//2:]) / max(len(avg_scores) - len(avg_scores)//2, 1)
        delta       = second_half - first_half
        if delta > 0.02:
            trend = "worsening"
        elif delta < -0.02:
            trend = "improving"

    return {
        "city"       : city,
        "zone"       : zone,
        "period_days": days,
        "dates"      : dates,
        "avg_scores" : avg_scores,
        "trend"      : trend,
    }


@app.get("/alerts/history", tags=["monitoring"])
@limiter.limit("20/minute")
def alerts_history(
    request: Request,
    city:    str = "Riyadh",
    hours:   int = 24,
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Return all alerts triggered in the past N hours from the alerts log.

    Reads alerts_log.csv, filters by city and time window.
    Returns total count and full alert list sorted newest first.
    20 req/min per IP.
    """
    log_path = "alerts_log.csv"

    if not os.path.exists(log_path):
        return {
            "city"        : city,
            "hours"       : hours,
            "total_alerts": 0,
            "alerts"      : [],
            "note"        : "No alerts logged yet.",
        }

    log_df = pd.read_csv(log_path)

    if "timestamp" in log_df.columns:
        log_df["timestamp"] = pd.to_datetime(log_df["timestamp"], errors="coerce")
        cutoff = pd.Timestamp.now() - pd.Timedelta(hours=hours)
        log_df = log_df[log_df["timestamp"] >= cutoff]

    if "city" in log_df.columns:
        log_df = log_df[log_df["city"] == city]

    log_df = log_df.sort_values("timestamp", ascending=False)

    return {
        "city"        : city,
        "hours"       : hours,
        "total_alerts": len(log_df),
        "alerts"      : log_df.to_dict(orient="records"),
    }



@app.get("/roads/service-level", tags=["roads"])
@limiter.limit("20/minute")
def roads_service_level(
    request: Request,
    city:    str = "Riyadh",
    auth:    Dict = Depends(require_api_key),
):
    """
    Return HCM Level of Service (Aâ€“F) and SDI for all zones.

    Uses the latest avg_speed and road_type per zone from the city DataFrame.
    Sorted by SDI descending (worst service level first).
    20 req/min per IP.
    """
    df      = app.state.city_dfs.get(city, app.state.df)
    results = []

    for zone in df['zone'].unique():
        zone_df = df[df['zone'] == zone]
        if zone_df.empty:
            continue
        latest    = zone_df.iloc[-1]
        avg_speed = float(latest.get('avg_speed', 65))
        road_type = str(latest.get('road_type', 'arterial'))
        weather   = str(latest.get('weather', 'clear'))
        vehicle_count = float(latest.get('vehicle_count', 100.0))

        sdi_result = compute_speed_degradation_index(avg_speed, road_type, weather, vehicle_count)
        results.append({
            'zone'             : zone,
            'road_type'        : road_type,
            'weather'          : weather,
            **sdi_result,
        })

    results.sort(key=lambda x: x['sdi'], reverse=True)

    return {
        'city'   : city,
        'zones'  : results,
    }



@app.get("/vsl/active-limits", tags=["safety"])
def vsl_active_limits(
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Recommend variable speed limits for highway zones based on
    current visibility conditions from WeatherAdapter.
 
    Falls back to clear/10000m visibility if the weather API
    is unreachable.
    """
    _assert_city_permitted(auth, city)
 
    try:
        weather_df   = get_adapter("weather").fetch(city)
        weather      = str(weather_df["weather"].iloc[0])
        visibility_m = float(weather_df["visibility"].iloc[0])
    except Exception:
        weather, visibility_m = "clear", 10000.0
 
    df = app.state.city_dfs.get(city, app.state.df)
 
    results = []
    for zone in VSL_HIGHWAY_ZONES:
        zone_df   = df[df["zone"] == zone]
        avg_speed = float(zone_df["avg_speed"].iloc[-1]) if not zone_df.empty else 65.0
 
        vsl = compute_vsl_limit(
            weather        = weather,
            visibility_m   = visibility_m,
            avg_speed_kmph = avg_speed,
        )
 
        results.append({
            "zone": zone,
            **vsl,
        })
 
    return {
        "city"           : city,
        "current_weather": weather,
        "visibility_m"   : round(visibility_m, 1),
        "zones"          : results,
    }




@app.get("/safety/pedestrian", tags=["safety"])
@limiter.limit("20/minute")
def safety_pedestrian(
    request: Request,
    city:    str = "Riyadh",
    auth:    Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Return all zones ranked by pedestrian risk score, worst first.

    Zones where pedestrian_risk_score > 0.60 are flagged as requiring
    intervention. Uses latest observation per zone. 20 req/min per IP.
    """
    df      = app.state.city_dfs.get(city, app.state.df)
    results = []

    for zone in df['zone'].unique():
        zone_df = df[df['zone'] == zone]
        if zone_df.empty:
            continue

        latest = zone_df.iloc[-1]

        risk = compute_pedestrian_risk(
            vehicle_count = float(latest.get('vehicle_count', 100)),
            avg_speed     = float(latest.get('avg_speed', 65)),
            hour          = int(latest.get('hour', 12)),
            weather       = str(latest.get('weather', 'clear')),
            road_type     = str(latest.get('road_type', 'arterial')),
        )

        results.append({
            'zone'                  : zone,
            'pedestrian_risk_score' : risk['pedestrian_risk_score'],
            'risk_category'         : risk['risk_category'],
            'primary_hazard'        : risk['primary_hazard'],
            'intervention_required' : risk['pedestrian_risk_score'] > 0.60,
        })

    results.sort(key=lambda x: x['pedestrian_risk_score'], reverse=True)

    return {
        'city'   : city,
        'zones'  : results,
    }




@app.get("/safety/school-zones", tags=["safety"])
@limiter.limit("20/minute")
def school_zones_status(
    request: Request,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Return all school zones with their configured restrictions and
    whether each is currently active.
    Role: OPERATOR or ADMIN. Rate limit: 20 req/min.
    """
    from src.config import SCHOOL_ZONES, SCHOOL_ZONE_SPEED_LIMIT_KMPH
    from src.construction import get_active_school_restrictions

    active = {s["zone"]: s for s in get_active_school_restrictions()}

    zones = []
    for school in SCHOOL_ZONES:
        z = school["zone"]
        zones.append({
            "zone": z,
            "name": school["name"],
            "arrival_time": school["arrival_time"],
            "departure_time": school["departure_time"],
            "speed_limit_kmph": SCHOOL_ZONE_SPEED_LIMIT_KMPH,
            "active": z in active,
            "active_window": active.get(z, {}).get("active_window"),
        })

    return {
        "total": len(zones),
        "active_count": len(active),
        "zones": zones,
    }




@app.post("/reports/api-docs", dependencies=[Depends(require_admin)])
async def generate_api_docs():
    """
    Generate a self-contained HTML government API documentation package.
    Requires ADMIN role.
    Returns the HTML file as a download.
    """
    try:
        output_path = generate_api_doc_package(output_dir="reports")
        return FileResponse(
            output_path,
            media_type="text/html",
            filename="api_documentation.html"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Documentation generation failed: {str(e)}")






@app.get("/analytics/usage", tags=["analytics"])
@limiter.limit("20/minute")
def analytics_usage(
    request: Request,
    days:    int = 30,
    auth:    Dict = Depends(require_admin),
):
    """
    API usage summary for the past N days from usage_log.csv.

    Returns total calls, calls by endpoint, calls by day,
    average response time, and top endpoint. 20 req/min per IP.
    """
    log_path = "usage_log.csv"

    if not os.path.exists(log_path):
        return {
            "period_days"       : days,
            "total_calls"       : 0,
            "calls_by_endpoint" : {},
            "calls_by_day"      : {},
            "avg_response_time_ms": None,
            "top_endpoint"      : None,
        }

    log_df = pd.read_csv(log_path)

    if "timestamp" in log_df.columns:
        log_df["timestamp"] = pd.to_datetime(log_df["timestamp"], errors="coerce")
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=days)
        log_df = log_df[log_df["timestamp"] >= cutoff]

    if log_df.empty:
        return {
            "period_days"         : days,
            "total_calls"         : 0,
            "calls_by_endpoint"   : {},
            "calls_by_day"        : {},
            "avg_response_time_ms": None,
            "top_endpoint"        : None,
        }

    calls_by_endpoint = log_df["endpoint"].value_counts().to_dict()
    top_endpoint      = max(calls_by_endpoint, key=calls_by_endpoint.get)

    calls_by_day = {}
    if "timestamp" in log_df.columns:
        log_df["date"] = log_df["timestamp"].dt.date
        calls_by_day   = {str(k): int(v) for k, v in log_df.groupby("date").size().items()}

    avg_rt = None
    if "response_time_ms" in log_df.columns:
        avg_rt = round(float(log_df["response_time_ms"].mean()), 1)

    return {
        "period_days"         : days,
        "total_calls"         : len(log_df),
        "calls_by_endpoint"   : {k: int(v) for k, v in calls_by_endpoint.items()},
        "calls_by_day"        : calls_by_day,
        "avg_response_time_ms": avg_rt,
        "top_endpoint"        : top_endpoint,
    }


@app.get("/analytics/quota", tags=["analytics"])
@limiter.limit("20/minute")
def analytics_quota(
    request: Request,
    auth: Dict = Depends(require_admin),
):
    """
    Today's API call count versus the daily quota limit.

    Warns when usage exceeds 80% of quota. 20 req/min per IP.
    """
    log_path = "usage_log.csv"
    today    = datetime.now().date()

    calls_today = 0
    if os.path.exists(log_path):
        log_df = pd.read_csv(log_path)
        if "timestamp" in log_df.columns:
            log_df["timestamp"] = pd.to_datetime(log_df["timestamp"], errors="coerce")
            calls_today = int((log_df["timestamp"].dt.date == today).sum())

    pct_used = round((calls_today / DAILY_QUOTA_LIMIT) * 100, 1)

    return {
        "date"             : str(today),
        "calls_today"      : calls_today,
        "daily_limit"      : DAILY_QUOTA_LIMIT,
        "pct_used"         : pct_used,
        "quota_warning"    : pct_used >= 80.0,
        "quota_exceeded"   : calls_today >= DAILY_QUOTA_LIMIT,
    }



@app.get("/analytics/city-comparison", tags=["analytics"])
@limiter.limit("20/minute")
def city_comparison(
    request: Request,
    days: int = 7,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Multi-city KPI comparison across all configured cities.
    Returns avg congestion, peak hour, incident rate, emissions,
    and maintenance urgency for each city.
    Role: OPERATOR or ADMIN. Rate limit: 20 req/min.
    """
    from src.model import compute_city_comparison

    try:
        result = compute_city_comparison(days=days)
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))

    return result







class ABTestStartRequest(BaseModel):
    name: str = Field(..., description="Human-readable test name")
    strategy_a: str = Field("current adaptive timing", description="Description of strategy A")
    strategy_b: str = Field("simulation-optimised", description="Description of strategy B")
    zones_a: List[str] = Field(..., description="Zones assigned to strategy A")
    zones_b: List[str] = Field(..., description="Zones assigned to strategy B")
    duration_hours: int = Field(24, ge=1, le=168, description="Test duration in hours")


@app.post("/experiments/signal-ab/start", tags=["experiments"])
@limiter.limit("10/minute")
def start_signal_ab_test(
    request: Request,
    payload: ABTestStartRequest,
    auth: Dict = Depends(require_admin),
):
    """
    Create a new A/B test between two signal timing strategies.
    ADMIN only.
    """
    from src.ab_testing import start_ab_test
    try:
        test_id = start_ab_test(
            name=payload.name,
            strategy_a=payload.strategy_a,
            strategy_b=payload.strategy_b,
            zones_a=payload.zones_a,
            zones_b=payload.zones_b,
            duration_hours=payload.duration_hours,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"status": "created", "test_id": test_id}


@app.get("/experiments/signal-ab", tags=["experiments"])
@limiter.limit("20/minute")
def list_signal_ab_tests(
    request: Request,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """List all registered A/B tests."""
    from src.ab_testing import list_ab_tests
    tests = list_ab_tests()
    return {"total": len(tests), "tests": tests}


@app.get("/experiments/signal-ab/{test_id}/results", tags=["experiments"])
@limiter.limit("20/minute")
def get_signal_ab_results(
    request: Request,
    test_id: str,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Evaluate an A/B test using the current city data.
    Returns metrics for A and B, the winner, and rationale.
    """
    from src.ab_testing import evaluate_ab_test

    df = app.state.city_dfs.get(city, app.state.df)
    if df is None:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    try:
        result = evaluate_ab_test(test_id, df)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return result









@app.get("/sla/report", tags=["sla"])
def sla_report(
    days: int  = 30,
    auth: Dict = Depends(require_admin),
):
    """Full SLA compliance report. Admin only. Now includes trend + breach_alerts."""
    metrics = compute_sla_metrics(days=days)
    metrics["trend"] = compute_sla_trend(window_days=SLA_TREND_WINDOW_DAYS)
    metrics["breach_alerts"] = check_sla_breach_alerts(days=days)
    return metrics


@app.get("/sla/current", tags=["sla"])
def sla_current():
    """
    Last 24-hour SLA metrics. Public â€” no authentication required.

    Used for public status page.
    """
    return compute_sla_metrics(days=1)



@app.get("/data/quality", tags=["monitoring"])
def data_quality(
    city:  str = "Riyadh",
    hours: int = 24,
    auth:  Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Summarise input quality flags from the predictions audit log, plus
    upstream lineage faults (PROMPT 087) detected on the active data
    source's current traffic DataFrame.
    """
    _assert_city_permitted(auth, city)

    active_source  = app.state.data_source
    lineage_df     = app.state.city_dfs.get(city, app.state.df)
    lineage_result = detect_lineage_faults(lineage_df, active_source)

    log_path = "predictions_log.csv"

    if not os.path.exists(log_path):
        return {
            "city": city, "hours": hours,
            "total_predictions": 0, "flagged_predictions": 0,
            "flag_rate_pct": 0.0, "common_warnings": [],
            "active_source"  : active_source,
            "lineage_faults" : lineage_result,
            "message": "No predictions logged yet.",
        }

    log_df = read_predictions_log(log_path)
    if "city" in log_df.columns:
        log_df = log_df[log_df["city"] == city]

    if "timestamp" in log_df.columns:
        log_df["timestamp"] = pd.to_datetime(log_df["timestamp"], errors="coerce")
        cutoff = pd.Timestamp.now() - pd.Timedelta(hours=hours)
        log_df = log_df[log_df["timestamp"] >= cutoff]

    total = len(log_df)
    if total == 0:
        return {
            "city": city, "hours": hours,
            "total_predictions": 0, "flagged_predictions": 0,
            "flag_rate_pct": 0.0, "common_warnings": [],
            "active_source"  : active_source,
            "lineage_faults" : lineage_result,
        }

    warning_counts: dict = {}
    flagged = 0
    for _, row in log_df.iterrows():
        result = validate_prediction_input(row.to_dict())
        if result["warnings"] or not result["valid"]:
            flagged += 1
        for w in result["warnings"]:
            warning_counts[w] = warning_counts.get(w, 0) + 1

    common_warnings = [
        {"warning": k, "count": v}
        for k, v in sorted(warning_counts.items(), key=lambda x: -x[1])[:5]
    ]

    return {
        "city"               : city,
        "hours"              : hours,
        "total_predictions"  : total,
        "flagged_predictions": flagged,
        "flag_rate_pct"      : round(flagged / total * 100, 2),
        "common_warnings"    : common_warnings,
        "active_source"      : active_source,
        "lineage_faults"     : lineage_result,
    }


@app.post('/reports/weekly', tags=['reports'])
def reports_weekly(
    city: str  = 'Riyadh',
    auth: Dict = Depends(require_admin),
):
    """Generate and return weekly HTML performance report. Admin only."""
    output_path = f'weekly_report_{city.lower()}.html'
    generate_weekly_report(city=city, output_path=output_path)
    return FileResponse(
        path         = output_path,
        media_type   = 'text/html',
        filename     = f'traffic_report_{city.lower()}_weekly.html',
    )



@app.get('/reports/latest', tags=['reports'])
def reports_latest(
    city: str = 'Riyadh',
    auth: Dict = Depends(require_admin),
):
    """Generate and return the latest weekly PDF report. Admin only. Local file only."""
    from src.reporter import generate_weekly_report_pdf

    output_path = f'reports/weekly_report_{city.lower()}.pdf'
    generate_weekly_report_pdf(city=city, output_path=output_path)
    return FileResponse(
        path=output_path,
        media_type='application/pdf',
        filename=f'traffic_report_{city.lower()}_weekly.pdf',
    )


from src.model import generate_sustainability_report


@app.get("/reports/sustainability", tags=["reports"])
def sustainability_report(
    city: str = "Riyadh",
    month: int = None,
    year: int = None,
    auth: Dict = Depends(require_admin),
):
    """
    Generate a monthly Vision 2030 sustainability report (Markdown).
    Defaults to the current month/year. ADMIN only.
    Returns the report as a downloadable file.
    """
    from datetime import datetime
    now = datetime.now()
    month = month or now.month
    year = year or now.year

    if not (1 <= month <= 12):
        raise HTTPException(status_code=422, detail="month must be between 1 and 12.")

    report_md = generate_sustainability_report(city, month, year)

    os.makedirs("reports", exist_ok=True)
    out_path = f"reports/sustainability_{city.lower()}_{year}_{month:02d}.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    return FileResponse(
        path=out_path,
        media_type="text/markdown",
        filename=f"sustainability_{city.lower()}_{year}_{month:02d}.md",
    )



@app.get("/reports/city-comparison", tags=["reports"])
def city_comparison_report(
    days: int = 7,
    auth: Dict = Depends(require_admin),
):
    """
    Generate a Markdown city comparison report. ADMIN only.
    """
    from src.model import compute_city_comparison
    from datetime import datetime

    try:
        result = compute_city_comparison(days=days)
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))

    lines = [
        "# Multi-City Traffic Comparison Report",
        f"**Generated:** {result['generated_at']}",
        f"**Period:** last {result['period_days']} days",
        "",
        "## Summary",
        "",
        "| City | Avg Congestion | Peak Hour | Incidents | Incident Rate (per 1000 veh) | COâ‚‚ (kg/100 veh) | Maintenance Urgency |",
        "|------|----------------|-----------|-----------|------------------------------|------------------|---------------------|",
    ]

    for c in result["cities"]:
        lines.append(
            f"| {c['city']} | {c['avg_congestion_score']:.4f} | "
            f"{c['peak_hour']:02d}:00 | {c['incident_count']} | "
            f"{c['incident_rate_per_1000_vehicles']:.4f} | "
            f"{c['emissions_co2_kg_per_100_vehicles']:.2f} | "
            f"{c['maintenance_urgency_score']:.1f} |"
        )

    lines.extend([
        "",
        "## Vision 2030 Alignment",
        "",
        "This report supports Vision 2030 city planning by providing "
        "side-by-side comparisons of congestion, safety, emissions, and "
        "infrastructure urgency across Saudi cities.",
    ])

    report_md = "\n".join(lines)

    os.makedirs("reports", exist_ok=True)
    out_path = f"reports/city_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    return FileResponse(
        path=out_path,
        media_type="text/markdown",
        filename="city_comparison_report.md",
    )











@app.get("/export/datex", tags=["export"])
@limiter.limit("20/minute")
def export_datex(
    request: Request,
    city: str = "Riyadh",
    format: str = "json",
    auth: Dict = Depends(require_api_key),
):
    """
    Export traffic data in a DATEX IIâ€‘shaped JSON structure.

    This is a minimal translation layer to demonstrate interoperability
    with systems expecting DATEX II (CEN/ISO standard for traffic data
    exchange). It covers:
      - MeasuredDataPublication: perâ€‘zone traffic flow, speed, congestion,
        and COâ‚‚ emissions.
      - SituationPublication: active anomalies (incidents/hotspots).

    This is NOT a full DATEX II implementation; many fields (vehicle type,
    measurement site type, detailed geometry, etc.) are not mapped due to
    data limitations. Use this as a proof of interoperability.

    Query parameters:
      - city: Riyadh (default) or other configured city.
      - format: only 'json' is supported; 'xml' may be added later.

    Authentication required (X-API-Key header).
    Rate limit: 20 requests per minute.
    """
    if format.lower() != "json":
        # For now, only JSON is supported; we could return 400 or a note.
        # We'll return the JSON with a warning.
        pass

    payload = generate_datex_payload(city)
    # If format is xml, we could convert using xmltodict, but we'll keep as JSON.
    return payload





from src.datex_export import generate_geojson_payload
from fastapi import Query, HTTPException

@app.get("/export/geojson", tags=["export"])
@limiter.limit("20/minute")
def export_geojson(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(require_api_key),
):
    """
    Export traffic data as a GeoJSON FeatureCollection.

    Each zone is a Point feature with properties:
      - zone, congestion_score, congestion_level,
        vehicle_count, avg_speed, co2_kg_per_hour, timestamp.

    This is directly loadable into QGIS, ArcGIS, Leaflet, Google Maps,
    and other GIS platforms. No conversion needed.

    Authentication required (X-API-Key header).
    Rate limit: 20 requests per minute.
    """
    payload = generate_geojson_payload(city)
    return JSONResponse(content=payload, media_type="application/geo+json")



@app.get("/export/csv", tags=["export"])
@limiter.limit("10/minute")
def export_csv(
    request: Request,
    city: Optional[str] = None,
    zone: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    include_anomalies: bool = False,
    auth: Dict = Depends(require_api_key),
):
    """
    Export historical traffic data as CSV for offline analytics.

    Query parameters:
      - city: filter by city name (e.g., Riyadh)
      - zone: filter by zone name (e.g., Zone_1)
      - start_date: ISO date (YYYY-MM-DD) â€“ inclusive
      - end_date: ISO date (YYYY-MM-DD) â€“ inclusive
      - include_anomalies: if true, adds an anomaly_flag column (1=anomalous)

    Returns a CSV file download.

    Authentication required (X-API-Key header).
    Rate limit: 10 requests per minute.
    """
    from datetime import datetime

    from io import StringIO

    df = generate_csv_data(city, zone, start_date, end_date, include_anomalies)

    # Force-add FIRST, before any empty check
    if include_anomalies and 'anomaly_flag' not in df.columns:
        df = df.copy()
        df['anomaly_flag'] = 0

    # Only 404 if genuinely no data AND no anomaly header was requested
    if df.empty and not include_anomalies:
        raise HTTPException(status_code=404, detail="No data found for the given filters.")

    output = StringIO()
    df.to_csv(output, index=False)
    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={
            "Content-Disposition": (
                f"attachment; filename=traffic_data_"
                f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            )
        }
    )



@app.get("/export/siri", tags=["export"])
@limiter.limit("20/minute")
def export_siri(
    request: Request,
    city: str = "Riyadh",
    include_vehicles: bool = True,
    include_timetable: bool = True,
    auth: Dict = Depends(require_api_key),
):
    """
    SIRI-shaped export (SIRI-VM VehicleActivity + SIRI-ET EstimatedTimetableDelivery).
    Not a full SIRI implementation â€” see src/siri_export.py module docstring for scope.
    """
    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")
    _assert_city_permitted(auth, city)

    vehicle_activities = []
    if include_vehicles:
        cached = getattr(app.state, "last_drt_allocation", {}).get(city, {})
        for trip in cached.get("trips", []):
            vehicle_activities.append(to_siri_vehicle_activity(trip))

    estimated_journeys = []
    if include_timetable:
        df = app.state.city_dfs[city]
        for zone in sorted(df["zone"].unique()):
            zone_rows = df[df["zone"] == zone].sort_values("timestamp")
            if zone_rows.empty:
                continue
            latest = zone_rows.iloc[-1]
            timing = compute_signal_timing(
                congestion_score=float(latest["congestion_score"]),
                vehicle_count=float(latest.get("vehicle_count", 0)),
                hour=int(latest["hour"]),
                is_weekend=int(latest.get("is_weekend", 0)),
            )
            estimated_journeys.append(to_siri_estimated_timetable(zone, timing))

    return build_siri_service_delivery(
        vehicle_activities, estimated_journeys, producer_ref=f"SmartCityTraffic-{city}",
    )





@app.get("/export/gtfs-rt", tags=["export"])
@limiter.limit("20/minute")
def export_gtfs_rt(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(require_api_key),
):
    """
    GTFS-RT shaped export â€” VehiclePositions (from DRT) + TripUpdates
    (from +1h congestion forecast). Not GTFS-RT compliant; see gapNote
    in the response (JSON, not protobuf; no GTFS Static companion feed).
    """
    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")
    return generate_gtfs_rt_feed(city)



# â”€â”€ Agency Data Sharing Gateway (PROMPT 131) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
from src.agency_gateway import validate_agency_token, log_agency_access, assert_agency_city_permitted
from fastapi.security import APIKeyHeader as _AgencyKeyHeader

_agency_key_header = _AgencyKeyHeader(name="X-Agency-Token", auto_error=False)


def _get_agency_token(request: Request) -> str:
    return request.headers.get("X-Agency-Token", "")


@app.get("/agency/traffic-status", tags=["agency"])
@limiter.limit("60/minute")
def agency_traffic_status(
    request: Request,
    city: str = "Riyadh",
    credentials: Dict = Depends(validate_agency_token),
):
    """Simplified zone-level traffic status for government agencies (PROMPT 131)."""
    assert_agency_city_permitted(credentials, city)
    log_agency_access(_get_agency_token(request), "/agency/traffic-status", city)

    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    df = app.state.city_dfs[city]
    zones = []
    for zone in sorted(df["zone"].unique()):
        latest = df[df["zone"] == zone].sort_values("timestamp").iloc[-1]
        score  = float(latest["congestion_score"])
        if score >= 0.8:
            status = "Incident"
        elif score >= 0.6:
            status = "Congested"
        elif score >= 0.4:
            status = "Slow"
        else:
            status = "Normal"
        zones.append({"zone": zone, "status": status, "congestion_score": round(score, 3)})

    return {"city": city, "generated_at": __import__('datetime').datetime.now().isoformat(), "zones": zones}


@app.get("/agency/incidents", tags=["agency"])
@limiter.limit("60/minute")
def agency_incidents(
    request: Request,
    city: str = "Riyadh",
    credentials: Dict = Depends(validate_agency_token),
):
    """Active incidents for Traffic Police integration (PROMPT 131)."""
    assert_agency_city_permitted(credentials, city)
    log_agency_access(_get_agency_token(request), "/agency/incidents", city)

    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    from src.model import detect_anomalies
    df      = app.state.city_dfs[city]
    model   = getattr(app.state, "models", {}).get(city)
    anomalies = detect_anomalies(df, model) if model else []

    incidents = [
        {
            "zone"              : a.get("zone"),
            "severity"          : a.get("severity", "unknown"),
            "congestion_score"  : a.get("congestion_score"),
            "clearance_estimate": a.get("clearance_estimate", "unknown"),
        }
        for a in anomalies
    ]
    return {"city": city, "active_incidents": len(incidents), "incidents": incidents}


@app.get("/agency/export/gtfs-rt", tags=["agency"])
@limiter.limit("60/minute")
def agency_export_gtfs_rt(
    request: Request,
    city: str = "Riyadh",
    credentials: Dict = Depends(validate_agency_token),
):
    """GTFS-RT feed for Public Transport Authority (PROMPT 131)."""
    assert_agency_city_permitted(credentials, city)
    log_agency_access(_get_agency_token(request), "/agency/export/gtfs-rt", city)

    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")
    return generate_gtfs_rt_feed(city)


@app.get("/agency/export/siri", tags=["agency"])
@limiter.limit("60/minute")
def agency_export_siri(
    request: Request,
    city: str = "Riyadh",
    credentials: Dict = Depends(validate_agency_token),
):
    """SIRI feed for Public Transport Authority (PROMPT 131)."""
    assert_agency_city_permitted(credentials, city)
    log_agency_access(_get_agency_token(request), "/agency/export/siri", city)

    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")
    return build_siri_service_delivery([], [], producer_ref=f"AgencyGateway-{city}")


@app.get("/agency/export/datex-ii", tags=["agency"])
@limiter.limit("60/minute")
def agency_export_datex_ii(
    request: Request,
    city: str = "Riyadh",
    credentials: Dict = Depends(validate_agency_token),
):
    """DATEX II export for agency interoperability (PROMPT 131)."""
    assert_agency_city_permitted(credentials, city)
    log_agency_access(_get_agency_token(request), "/agency/export/datex-ii", city)

    return generate_datex_payload(city)


@app.get("/agency/response-time", tags=["agency"])
@limiter.limit("60/minute")
def agency_response_time(
    request: Request,
    city: str = "Riyadh",
    destination_zone: str = "Zone_1",
    credentials: Dict = Depends(validate_agency_token),
):
    """Estimated emergency response time to a zone (PROMPT 131)."""
    assert_agency_city_permitted(credentials, city)
    log_agency_access(_get_agency_token(request), "/agency/response-time", city)

    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    df     = app.state.city_dfs[city]
    zones  = df[df["zone"] == destination_zone]
    if zones.empty:
        raise HTTPException(status_code=404, detail=f"Zone '{destination_zone}' not found.")

    latest = zones.sort_values("timestamp").iloc[-1]
    score  = float(latest["congestion_score"])
    base_minutes   = 8.0
    delay_minutes  = round(score * 12.0, 1)
    total_minutes  = round(base_minutes + delay_minutes, 1)

    return {
        "city"                    : city,
        "destination_zone"        : destination_zone,
        "base_response_time_min"  : base_minutes,
        "congestion_delay_min"    : delay_minutes,
        "estimated_total_min"     : total_minutes,
        "congestion_score"        : round(score, 3),
    }


@app.get("/agency/muroor-status", tags=["agency"])
@limiter.limit("30/minute")
def muroor_status(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """Last Muroor sync status and police-confirmed incident count (PROMPT 132)."""
    from src.adapters import MuroorAdapter
    _assert_city_permitted(auth, city)

    incidents = MuroorAdapter().fetch_police_incidents(city)
    last_sync = getattr(app.state, "last_muroor_sync", {}).get(city, "never")

    return {
        "city"                    : city,
        "last_sync"               : last_sync,
        "police_confirmed_incidents": len(incidents),
        "incidents"               : incidents,
    }




# â”€â”€ Data Marketplace Export â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


@app.post("/marketplace/export-request", tags=["marketplace"])
@limiter.limit("10/minute")
def marketplace_export_request(
    request: Request,
    city: str = "Riyadh",
    date_from: str = "2026-01-01",
    date_to: str = "2026-01-31",
    granularity_minutes: int = 15,
    credentials: Dict = Depends(validate_agency_token),
):
    """Request an anonymised historical export (AGENCY role, PDPL-validated)."""
    assert_agency_city_permitted(credentials, city)
    log_agency_access(_get_agency_token(request), "/marketplace/export-request", city)

    exporter = DataMarketplaceExport()
    result = exporter.generate_anonymised_export(
        city=city,
        date_from=date_from,
        date_to=date_to,
        granularity_minutes=granularity_minutes,
    )
    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])
    return result


@app.get("/marketplace/export/{request_id}", tags=["marketplace"])
@limiter.limit("20/minute")
def marketplace_download_export(
    request: Request,
    request_id: str,
    credentials: Dict = Depends(validate_agency_token),
):
    """Return the file path of a previously generated export."""
    token = _get_agency_token(request)
    log_agency_access(token, "/marketplace/export", "all")

    for line in open(MARKETPLACE_EXPORTS_LOG, encoding="utf-8"):
        if request_id in line:
            parts = line.strip().split(",")
            return {"request_id": request_id, "path": parts[-1]}

    raise HTTPException(status_code=404, detail=f"Export '{request_id}' not found.")








# â”€â”€ Vision 2030 KPI Dashboard (PROMPT 161) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


@app.get("/kpi/vision-2030", tags=["kpi"])
@limiter.limit("20/minute")
def kpi_vision_2030(
    request: Request,
    city: str = "Riyadh",
    _=Depends(require_api_key),
    credentials: Dict = Depends(require_api_key),
):
    if credentials.get("role") != "ADMIN":
        raise HTTPException(status_code=403, detail="ADMIN role required.")
    """Vision 2030 KPI status for a city. ADMIN-authenticated."""
    from src.model import calculate_v2030_kpi_status
    return calculate_v2030_kpi_status(city=city)






# â”€â”€ Citizen Traveller Information API â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


@app.get("/public/traffic-status", tags=["public"])
@limiter.limit("10/minute")
def public_traffic_status(
    request: Request,
    city: str = "Riyadh",
    lang: str = "en",
):
    """
    Zone-level traffic status for citizens. No authentication required (PROMPT 133).
    Returns Normal / Slow / Congested / Incident per zone.
    Rate limit: 10 req/min per IP.
    """
    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    STATUS_AR = {
        "Normal"   : "Ø·Ø¨ÙŠØ¹ÙŠ",
        "Slow"     : "Ø¨Ø·ÙŠØ¡",
        "Congested": "Ù…ÙƒØªØ¸",
        "Incident" : "Ø­Ø§Ø¯Ø«",
    }

    df    = app.state.city_dfs[city]
    zones = []
    for zone in sorted(df["zone"].unique()):
        latest = df[df["zone"] == zone].sort_values("timestamp").iloc[-1]
        score  = float(latest["congestion_score"])
        if score >= 0.8:
            status = "Incident"
        elif score >= 0.6:
            status = "Congested"
        elif score >= 0.4:
            status = "Slow"
        else:
            status = "Normal"

        entry = {"zone": zone, "status": status, "congestion_score": round(score, 3)}
        if lang == "ar":
            entry["status_ar"] = STATUS_AR.get(status, status)
        zones.append(entry)

    return {
        "city"        : city,
        "generated_at": datetime.now().isoformat(),
        "lang"        : lang,
        "zones"       : zones,
    }


@app.get("/public/incidents", tags=["public"])
@limiter.limit("10/minute")
def public_incidents(
    request: Request,
    city: str = "Riyadh",
    lang: str = "en",
):
    """
    Active incidents for citizens â€” operational details omitted (PROMPT 133).
    No authentication required. Rate limit: 10 req/min per IP.
    """
    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    df    = app.state.city_dfs[city]
    zones = df["zone"].unique() if "zone" in df.columns else []

    public_incidents_list = []
    for zone in zones:
        result = detect_incidents(df, zone=zone, city=city, log=False)
        if result["incident_detected"]:
            # Omit: speed_drop_pct, volume_change_pct, confidence, recommended_action (operational)
            public_incidents_list.append({
                "zone"             : result["zone"],
                "severity"         : result["severity"],
                "clearance_mins"   : result["clearance_mins"],
                "timestamp"        : result["timestamp"],
            })

    public_incidents_list.sort(
        key=lambda x: _SEVERITY_ORDER.get(x.get("severity", "Minor"), 0),
        reverse=True,
    )

    return {
        "city"           : city,
        "total_incidents": len(public_incidents_list),
        "incidents"      : public_incidents_list,
        "timestamp"      : datetime.now().isoformat(),
    }


@app.get("/public/travel-advisory", tags=["public"])
@limiter.limit("10/minute")
def public_travel_advisory(
    request: Request,
    city: str = "Riyadh",
    lang: str = "en",
):
    """
    Travel advisories for citizens â€” sandstorm, prayer window, event impacts (PROMPT 133).
    No authentication required. Rate limit: 10 req/min per IP.
    """
    from src.config import FRIDAY_PRAYER_HOURS

    advisories = []
    now        = datetime.now()

    # Prayer window advisory
    if now.weekday() == 4 and now.hour in FRIDAY_PRAYER_HOURS:
        advisories.append({
            "type"             : "prayer_window",
            "message"          : "Friday prayer in progress. Expect road closures near mosques.",
            "message_ar"       : "ØµÙ„Ø§Ø© Ø§Ù„Ø¬Ù…Ø¹Ø© Ø¬Ø§Ø±ÙŠØ©. ØªÙˆÙ‚Ø¹ Ø¥ØºÙ„Ø§Ù‚ Ø§Ù„Ø·Ø±Ù‚ Ø¨Ø§Ù„Ù‚Ø±Ø¨ Ù…Ù† Ø§Ù„Ù…Ø³Ø§Ø¬Ø¯.",
            "recommended_action": "Delay travel by 30 minutes.",
        })

    # Sandstorm advisory via nowcast
    try:
        nowcast_df = get_adapter("weather").fetch_nowcast(city)
        if not nowcast_df.empty:
            peak_risk = float(nowcast_df["sandstorm_risk_pct"].max())
            if peak_risk >= 60:
                advisories.append({
                    "type"              : "sandstorm_warning",
                    "sandstorm_risk_pct": peak_risk,
                    "message"           : f"Sandstorm risk {peak_risk:.0f}%. Reduce speed and increase following distance.",
                    "message_ar"        : f"Ø®Ø·Ø± Ø§Ù„Ø¹Ø§ØµÙØ© Ø§Ù„Ø±Ù…Ù„ÙŠØ© {peak_risk:.0f}Ùª. Ù‚Ù„Ù„ Ø§Ù„Ø³Ø±Ø¹Ø© ÙˆØ²Ø¯ Ù…Ø³Ø§ÙØ© Ø§Ù„Ø£Ù…Ø§Ù†.",
                    "recommended_action": "Avoid travel if risk exceeds 80%.",
                })
    except Exception:
        pass

        # Heat stress advisory (PROMPT 166) â€” summer months only, High or Extreme
    try:
        from src.config import HEAT_STRESS_MONTHS, HEAT_STRESS_ASSUMED_HUMIDITY_PCT
        from src.model import calculate_heat_stress_index
        if now.month in HEAT_STRESS_MONTHS:
            weather_df = get_adapter("weather").fetch(city)
            wr = weather_df.iloc[0]
            temp_c   = float(wr.get("temperature", wr.get("temperature_2m", 0.0)))
            hum_pct  = float(wr.get("humidity",
                              wr.get("relative_humidity",
                              wr.get("relative_humidity_2m",
                              HEAT_STRESS_ASSUMED_HUMIDITY_PCT))))
            wind_kmh = float(wr.get("wind_speed", wr.get("wind_speed_10m", 0.0)))
            hs = calculate_heat_stress_index(temp_c, hum_pct, wind_kmh)
            if hs["risk_level"] in ("High", "Extreme"):
                advisories.append({
                    "type"              : "heat_stress",
                    "wbgt_c"            : hs["wbgt_c"],
                    "risk_level"        : hs["risk_level"],
                    "message"           : (
                        f"Heat stress {hs['risk_level']} (WBGT {hs['wbgt_c']}Â°C). "
                        f"{hs['recommended_action']}"
                    ),
                    "message_ar"        : (
                        f"Ø¥Ø¬Ù‡Ø§Ø¯ Ø­Ø±Ø§Ø±ÙŠ {hs['risk_level']} (WBGT {hs['wbgt_c']}Â°C). "
                        f"{hs['recommended_action']}"
                    ),
                    "recommended_action": hs["recommended_action"],
                })
    except Exception:
        pass

    # High congestion advisory
    if city in app.state.city_dfs:
        df = app.state.city_dfs[city]
        congested_zones = []
        for zone in df["zone"].unique():
            latest = df[df["zone"] == zone].sort_values("timestamp").iloc[-1]
            if float(latest["congestion_score"]) >= 0.7:
                congested_zones.append(zone)
        if congested_zones:
            advisories.append({
                "type"              : "congestion_advisory",
                "affected_zones"    : congested_zones,
                "message"           : f"Heavy traffic in {', '.join(congested_zones)}. Consider alternate routes.",
                "message_ar"        : f"Ø­Ø±ÙƒØ© Ù…Ø±ÙˆØ± ÙƒØ«ÙŠÙØ© ÙÙŠ {', '.join(congested_zones)}. ÙŠÙÙ†ØµØ­ Ø¨Ø³Ù„ÙˆÙƒ Ø·Ø±Ù‚ Ø¨Ø¯ÙŠÙ„Ø©.",
                "recommended_action": "Use alternate routes or delay travel.",
            })

    return {
        "city"        : city,
        "generated_at": now.isoformat(),
        "lang"        : lang,
        "advisories"  : advisories,
        "advisory_count": len(advisories),
    }


@app.get("/public/route-status", tags=["public"])
@limiter.limit("10/minute")
def public_route_status(
    request: Request,
    from_zone: str = "Zone_1",
    to_zone: str   = "Zone_5",
    city: str      = "Riyadh",
    lang: str      = "en",
):
    """
    Estimated travel time between two zones for citizens (PROMPT 133).
    No authentication required. Rate limit: 10 req/min per IP.
    """
    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    from src.config import ZONE_ADJACENCY
    all_zones = set(ZONE_ADJACENCY.keys())

    if from_zone not in all_zones:
        raise HTTPException(status_code=400, detail=f"Unknown zone '{from_zone}'.")
    if to_zone not in all_zones:
        raise HTTPException(status_code=400, detail=f"Unknown zone '{to_zone}'.")
    if from_zone == to_zone:
        return {
            "city": city, "from_zone": from_zone, "to_zone": to_zone,
            "reachable": True, "estimated_minutes": 0.0,
            "congestion_level": "Normal", "hops": 0, "path": [from_zone],
        }

    route = _estimate_route_travel_time(from_zone, to_zone, city)
    return {"city": city, "from_zone": from_zone, "to_zone": to_zone, **route}





@app.get("/public/journey-plan", tags=["public"])
@limiter.limit("10/minute")
def public_journey_plan(
    request: Request,
    from_zone: str = "Zone_1",
    to_zone: str = "Zone_5",
    city: str = "Riyadh",
    lang: str = "en",
):
    """
    PROMPT 164 â€” Inter-modal journey planner for citizens.

    Computes available modes (car, walk, transit, park-and-ride) between
    origin and destination zones. Transit legs are approximate because
    GTFS static schedules are not integrated; see each leg's 'precision'
    and 'assumption' fields.

    No authentication required. Rate limit: 10 req/min per IP.
    """
    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    from src.model import plan_journey
    try:
        result = plan_journey(
            origin_zone=from_zone,
            destination_zone=to_zone,
            city=city,
            departure_time=datetime.now(),
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    result["lang"] = lang
    return result





@app.get("/public/weather", tags=["public"])
@limiter.limit("10/minute")
def public_weather(
    request: Request,
    city: str = "Riyadh",
    lang: str = "en",
):
    """
    Simplified current weather and 3-hour sandstorm nowcast for citizens (PROMPT 133).
    No authentication required. Rate limit: 10 req/min per IP.
    """
    try:
        weather_df = get_adapter("weather").fetch(city)
        current    = weather_df.iloc[0]
        weather_summary = {
            "condition"   : str(current["weather"]),
            "temperature_c": float(current["temperature"]),
            "wind_speed_kmh": float(current["wind_speed"]),
            "visibility_m" : float(current["visibility"]),
            "source"       : str(current["source"]),
        }
    except Exception:
        weather_summary = {
            "condition"    : "clear",
            "temperature_c": 35.0,
            "wind_speed_kmh": 10.0,
            "visibility_m" : 10000.0,
            "source"       : "fallback",
        }

    try:
        nowcast_df  = get_adapter("weather").fetch_nowcast(city)
        peak_risk   = float(nowcast_df["sandstorm_risk_pct"].max()) if not nowcast_df.empty else 0.0
        safe_to_drive = peak_risk < 60
    except Exception:
        peak_risk     = 0.0
        safe_to_drive = True

    return {
        "city"                 : city,
        "generated_at"         : datetime.now().isoformat(),
        "lang"                 : lang,
        "current_weather"      : weather_summary,
        "sandstorm_risk_pct"   : peak_risk,
        "safe_to_drive"        : safe_to_drive,
        "driving_advisory"     : "Conditions are safe." if safe_to_drive else "Sandstorm risk. Drive with caution.",
        "driving_advisory_ar"  : "Ø§Ù„Ø£Ø­ÙˆØ§Ù„ Ø¢Ù…Ù†Ø©." if safe_to_drive else "Ø®Ø·Ø± Ø¹Ø§ØµÙØ© Ø±Ù…Ù„ÙŠØ©. ØªØ­Ù„ÙŽÙ‘ Ø¨Ø§Ù„Ø­Ø°Ø±.",
    }




@app.get("/public/heat-stress-advisory", tags=["public"])
@limiter.limit("10/minute")
def public_heat_stress_advisory(
    request: Request,
    city: str = "Riyadh",
    lang: str = "en",
):
    """
    Heat stress risk for pedestrians and outdoor workers.

    Computes WBGT from current weather (temperature + humidity + wind)
    and classifies risk per Saudi labour thresholds. WBGT uses the
    indoor approximation â€” see src.model.calculate_heat_stress_index
    docstring for full limitations.

    No authentication required. Rate limit: 10 req/min per IP.
    """
    from src.model import calculate_heat_stress_index
    from src.config import (
        HEAT_STRESS_MONTHS,
        HEAT_STRESS_ASSUMED_HUMIDITY_PCT,
    )

    current_month = datetime.now().month
    in_summer     = current_month in HEAT_STRESS_MONTHS

    try:
        weather_df = get_adapter("weather").fetch(city)
        row        = weather_df.iloc[0]
        temp_c       = float(row.get("temperature", row.get("temperature_2m", 0.0)))
        humidity_pct = float(row.get(
            "humidity",
            row.get("relative_humidity", row.get("relative_humidity_2m",
                HEAT_STRESS_ASSUMED_HUMIDITY_PCT)),
        ))
        wind_speed   = float(row.get("wind_speed", row.get("wind_speed_10m", 0.0)))
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Weather data unavailable: {e}")

    result = calculate_heat_stress_index(temp_c, humidity_pct, wind_speed)
    result["city"]             = city
    result["in_summer_season"] = in_summer
    result["lang"]             = lang
    return result








from src.config import ZONE_DISTANCES_KM, FRIDAY_PRAYER_HOURS

@app.get("/public/parking-guidance", tags=["public"])
@limiter.limit("10/minute")
def public_parking_guidance(
    request: Request,
    target_zone: Optional[str] = None,
    city: str = "Riyadh",
    lang: str = "en",
):
    """
    Provide parking guidance for citizens.

    Returns zones with predicted occupancy < 80%, sorted by walking distance
    from the target_zone (or from city centre if not provided).
    Includes prayerâ€‘time warning if guidance overlaps Friday prayer.
    No authentication required. Rate limit: 10 req/min per IP.
    """
    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    df = app.state.city_dfs[city]
    now = datetime.now()

    # 1. Get all garages and their current/forecast occupancy
    garages = []
    for zone, capacity in PARKING_CAPACITY_ZONES.items():
        # Use latest congestion score to estimate current fill rate
        zone_data = df[df["zone"] == zone]
        if zone_data.empty:
            congestion = 0.3  # fallback
        else:
            latest = zone_data.sort_values("timestamp").iloc[-1]
            congestion = float(latest["congestion_score"])

        # Simulate current fill rate: 0.3 + congestion * 0.6, capped at 0.95
        current_fill = min(0.3 + congestion * 0.6, 0.95)

        # Predict next hour occupancy (simplified)
        # We'll use the existing predict_parking_occupancy if garage_id exists,
        # but since we have perâ€‘zone capacity, we can compute directly.
        # For simplicity, we use a heuristic: occupancy increases with congestion.
        # We'll produce a 1h forecast based on historical hourly patterns.
        hour = now.hour
        # Hourly pattern: morning peak, evening peak, night low
        if 7 <= hour <= 9:
            hour_factor = 1.2
        elif 17 <= hour <= 19:
            hour_factor = 1.3
        elif 22 <= hour or hour <= 5:
            hour_factor = 0.7
        else:
            hour_factor = 1.0

        # Forecast occupancy = current_fill + congestion * hour_factor * 0.1
        forecast_fill = min(current_fill + congestion * hour_factor * 0.1, 1.0)

        available = max(0, int(capacity * (1 - forecast_fill)))
        garages.append({
            "zone": zone,
            "capacity": capacity,
            "current_occupancy_pct": round(current_fill * 100, 1),
            "forecast_occupancy_pct_1h": round(forecast_fill * 100, 1),
            "available_spaces": available,
            "congestion_score": round(congestion, 3),
        })

    # 2. Filter to those with forecast occupancy < 80%
    available_garages = [g for g in garages if g["forecast_occupancy_pct_1h"] < 80]

    # 3. Sort by walking distance from target_zone (or city centre)
    if target_zone and target_zone in PARKING_CAPACITY_ZONES:
        # Compute distances from target_zone to all other zones using ZONE_DISTANCES_KM
        def distance_to_target(zone):
            key = tuple(sorted([target_zone, zone]))
            return ZONE_DISTANCES_KM.get(key, 5.0)  # fallback 5 km
        available_garages.sort(key=lambda g: distance_to_target(g["zone"]))
    else:
        # Default: sort by available spaces descending
        available_garages.sort(key=lambda g: g["available_spaces"], reverse=True)

    # 4. Prayerâ€‘time warning
    prayer_warning = False
    if now.weekday() == 4 and now.hour in FRIDAY_PRAYER_HOURS:
        prayer_warning = True

    # 5. Build response
    response = {
        "city": city,
        "target_zone": target_zone,
        "generated_at": now.isoformat(),
        "lang": lang,
        "prayer_warning": prayer_warning,
        "total_garages": len(available_garages),
        "garages": available_garages,
    }
    if prayer_warning:
        response["prayer_message"] = (
            "Friday prayer in progress. Parking near mosques may be limited."
            if lang == "en"
            else "ØµÙ„Ø§Ø© Ø§Ù„Ø¬Ù…Ø¹Ø© Ø¬Ø§Ø±ÙŠØ©. Ù‚Ø¯ ØªÙƒÙˆÙ† Ù…ÙˆØ§Ù‚Ù Ø§Ù„Ø³ÙŠØ§Ø±Ø§Øª Ø¨Ø§Ù„Ù‚Ø±Ø¨ Ù…Ù† Ø§Ù„Ù…Ø³Ø§Ø¬Ø¯ Ù…Ø­Ø¯ÙˆØ¯Ø©."
        )
    return response



@app.get("/portal", response_class=HTMLResponse, tags=["public"])
@limiter.limit("30/minute")
def citizen_portal(request: Request):
    """Bilingual citizen traffic portal â€” Arabic/English (PROMPT 134)."""
    return templates.TemplateResponse(
    request=request,
    name="public_portal.html",
)



@app.get("/mobility/last-mile", tags=["mobility"])
def last_mile_efficiency(
    city: str  = "Riyadh",
    auth: Dict = Depends(require_api_key),
):
    """
    Return last-mile modal shift index per zone.

    Fetches live micro-mobility counts from MockMicroMobilityAdapter,
    computes last_mile_index per zone, and returns an interpretation.
    Only zones in LAST_MILE_TRANSFER_ZONES receive the congestion bonus.
    """
    from src.config import LAST_MILE_TRANSFER_ZONES
    _assert_city_permitted(auth, city)

    adapter = get_adapter("micromobility")
    mm_df   = adapter.fetch(city)

    df      = app.state.city_dfs.get(city, app.state.df)
    latest  = (
        df.sort_values("timestamp")
          .groupby("zone")
          .last()
          .reset_index()
    )

    results = []
    for _, row in latest.iterrows():
        zone  = str(row["zone"])
        score = float(row.get("congestion_score", 0.0))
        level = congestion_level(score)
        vc    = float(row.get("vehicle_count", 1.0))

        mm_row = mm_df[mm_df["zone"] == zone]
        scooters = int(mm_row["active_scooters"].values[0]) if not mm_row.empty else 0
        bikes    = int(mm_row["active_bikes"].values[0])    if not mm_row.empty else 0

        index = compute_last_mile_index(vc, scooters, bikes, level, zone)

        if   index >= 0.6: interpretation = "Good modal shift"
        elif index >= 0.3: interpretation = "Partial modal shift"
        else:              interpretation = "Low modal shift"

        results.append({
            "zone"            : zone,
            "last_mile_index" : index,
            "interpretation"  : interpretation,
            "active_scooters" : scooters,
            "active_bikes"    : bikes,
            "vehicle_count"   : round(vc, 0),
            "congestion_level": level,
            "transfer_zone"   : zone in LAST_MILE_TRANSFER_ZONES,
        })

    results.sort(key=lambda x: -x["last_mile_index"])

    return {
        "city"   : city,
        "zones"  : results,
        "summary": {
            "transfer_zones"            : LAST_MILE_TRANSFER_ZONES,
            "avg_last_mile_index"       : round(
                sum(r["last_mile_index"] for r in results) / max(len(results), 1), 4
            ),
        },
    }



@app.get("/mobility/multimodal-status", tags=["mobility"])
@limiter.limit("20/minute")
def multimodal_status(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Return the multi-modal mobility index for every zone in a city.

    Combines current vehicle congestion, last-mile micro-mobility
    availability, DRT service eligibility, and pedestrian safety into a
    single mobility_score per zone (see compute_multimodal_index()).
    Zones sorted worst-first (lowest mobility_score first) so operators
    see the most mobility-constrained zones immediately.
    Role: OPERATOR or ADMIN. Rate limit: 20 req/min.
    """
    _assert_city_permitted(auth, city)

    df     = app.state.city_dfs.get(city, app.state.df)
    latest = df.sort_values("timestamp").groupby("zone").last().reset_index()

    try:
        mm_df = get_adapter("micromobility").fetch(city)
    except Exception:
        mm_df = pd.DataFrame(columns=["zone", "active_scooters", "active_bikes"])

    results = []
    for _, row in latest.iterrows():
        zone  = str(row["zone"])
        vc    = float(row.get("vehicle_count", 100.0))
        score = float(row.get("congestion_score", 0.0))
        level = congestion_level(score)

        mm_row   = mm_df[mm_df["zone"] == zone] if "zone" in mm_df.columns else mm_df.iloc[0:0]
        scooters = int(mm_row["active_scooters"].values[0]) if not mm_row.empty else 0
        bikes    = int(mm_row["active_bikes"].values[0])    if not mm_row.empty else 0
        last_mile_idx = compute_last_mile_index(vc, scooters, bikes, level, zone)

        drt_available = zone in DRT_ELIGIBLE_ZONES

        ped_risk = compute_pedestrian_risk(
            vehicle_count = vc,
            avg_speed     = float(row.get("avg_speed", 60.0)),
            hour          = int(row.get("hour", 12)),
            weather       = str(row.get("weather", "clear")),
            road_type     = str(row.get("road_type", "arterial")),
        )["pedestrian_risk_score"]

        multimodal = compute_multimodal_index(
            zone                     = zone,
            vehicle_congestion_score = score,
            last_mile_index          = last_mile_idx,
            drt_available            = drt_available,
            pedestrian_risk_score    = ped_risk,
        )
        results.append(multimodal)

    results.sort(key=lambda x: x["mobility_score"])

    return {
        "city"   : city,
        "zones"  : results,
        "summary": {
            "avg_mobility_score": round(
                sum(r["mobility_score"] for r in results) / max(len(results), 1), 4
            ),
            "crisis_zones": [r["zone"] for r in results if r["mobility_level"] == "Crisis"],
        },
    }





@app.get("/mobility/pedestrian-flow", tags=["mobility"])
@limiter.limit("20/minute")
def pedestrian_flow(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Return current pedestrian flow estimates for all zones in a city.

    Uses MockPedestrianFlowAdapter to simulate flow counts calibrated to
    Saudi behavioral patterns: prayer-time egress spikes, Riyadh Season
    evening peaks, and near-zero flow during sandstorms.
    Role: OPERATOR or ADMIN. Rate limit: 20 req/min.
    """
    _assert_city_permitted(auth, city)

    adapter = get_adapter("pedestrian")
    flow_df = adapter.fetch(city)

    results = flow_df.to_dict(orient="records")

    return {
        "city" : city,
        "hour" : datetime.now().hour,
        "zones": results,
    }



@app.get("/infrastructure/maintenance-priority", tags=["infrastructure"])
def maintenance_priority(
    city: str  = "Riyadh",
    auth: Dict = Depends(require_api_key),
):
    """
    Rank all zones by predicted pavement wear index.

    Fetches current temperature from WeatherAdapter, computes wear index
    per zone using latest congestion scores, returns zones sorted
    worst-first with maintenance priority and estimated intervention window.
    """
    _assert_city_permitted(auth, city)

    try:
        weather_df  = get_adapter("weather").fetch(city)
        temperature = float(weather_df["temperature"].iloc[0])
    except Exception:
        temperature = 38.0

    df     = app.state.city_dfs.get(city, app.state.df)
    latest = (
        df.sort_values("timestamp")
          .groupby("zone")
          .last()
          .reset_index()
    )

    results = []
    for _, row in latest.iterrows():
        zone   = str(row["zone"])
        vc     = float(row.get("vehicle_count", 100.0))
        cs     = float(row.get("congestion_score", 0.0))

        wear = compute_pavement_wear_index(
            vehicle_count       = vc,
            congestion_score    = cs,
            temperature_celsius = temperature,
        )
        wear["zone"] = zone
        results.append(wear)

    results.sort(key=lambda x: -x["wear_index"])

    return {
        "city"              : city,
        "temperature_celsius": round(temperature, 1),
        "zones_ranked"      : results,
        "data_source"       : "WeatherAdapter + live congestion",
    }




from src.model import generate_maintenance_schedule

@app.get("/maintenance/schedule", tags=["infrastructure"])
@limiter.limit("20/minute")
def maintenance_schedule(
    request: Request,
    city: str = "Riyadh",
    horizon_days: int = 7,
    auth: Dict = Depends(role_required(["ADMIN"])),
):
    """
    Return maintenance recommendations for all zones sorted by urgency.
    Role: ADMIN.
    """
    _assert_city_permitted(auth, city)

    try:
        result = generate_maintenance_schedule(
            city=city,
            planning_horizon_days=horizon_days
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate schedule: {str(e)}")





class CooperativeRouteRequest(BaseModel):
    city             : str   = "Riyadh"
    origin_zone      : str   = Field(..., json_schema_extra={"example": "Zone_1"})
    destination_zone : str   = Field(..., json_schema_extra={"example": "Zone_4"})
    penetration_rate : float = Field(0.30, ge=0.01, le=1.0)



@app.post("/v2x/cooperative-route", tags=["v2x"])
def cooperative_route(
    body: CooperativeRouteRequest,
    auth: Dict = Depends(require_api_key),
):
    """
    Simulate V2X cooperative routing between two zones.

    Builds a congestion_map from the latest zone scores in app.state,
    then runs weighted Dijkstra at the requested penetration_rate and
    compares it against selfish (near-zero cooperation) routing.
    """
    _assert_city_permitted(auth, body.city)

    df     = app.state.city_dfs.get(body.city, app.state.df)
    latest = (
        df.sort_values("timestamp")
          .groupby("zone")
          .last()
          .reset_index()
    )

    congestion_map = {
        str(row["zone"]): float(row.get("congestion_score", 0.1))
        for _, row in latest.iterrows()
    }

    if body.origin_zone not in congestion_map:
        raise HTTPException(status_code=422, detail=f"Unknown origin_zone: {body.origin_zone}")
    if body.destination_zone not in congestion_map:
        raise HTTPException(status_code=422, detail=f"Unknown destination_zone: {body.destination_zone}")

    result = compute_cooperative_route(
        origin_zone      = body.origin_zone,
        destination_zone = body.destination_zone,
        congestion_map   = congestion_map,
        penetration_rate = body.penetration_rate,
    )

    return {
        "city"            : body.city,
        "penetration_rate": body.penetration_rate,
        **result,
    }



@app.get("/v2x/spat/{zone}", tags=["v2x"])
@limiter.limit("30/minute")
def v2x_spat(
    request: Request,
    zone: str,
    city: str = "Riyadh",
):
    """
    Return the current SPaT (Signal Phase and Timing) message for a zone.

    No authentication required â€” V2X messages are public broadcasts by design,
    exactly as they would be over DSRC/C-V2X radio.

    This is a stub. Real broadcast requires RSU hardware and CITC spectrum
    allocation.
    """
    from src.signal_controller import SPaTBroadcaster

    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    broadcaster = SPaTBroadcaster()
    phase_info = broadcaster.get_current_phase_for_zone(zone)

    message = broadcaster.broadcast_spat(
        zone=zone,
        current_phase=phase_info["current_phase"],
        time_remaining_s=phase_info["time_remaining_s"],
    )

    return {
        "city": city,
        "message": message,
    }




def _estimate_route_travel_time(from_zone: str, to_zone: str, city: str) -> dict:
    """
    Estimate travel time between two zones using ZONE_ADJACENCY BFS
    and current congestion scores (PROMPT 133).
    """
    from collections import deque
    from src.config import ZONE_ADJACENCY

    df = app.state.city_dfs.get(city, app.state.df)

    # BFS to find shortest hop path
    queue    = deque([[from_zone]])
    visited  = {from_zone}
    path     = None

    while queue:
        current_path = queue.popleft()
        current_zone = current_path[-1]
        if current_zone == to_zone:
            path = current_path
            break
        for neighbour in ZONE_ADJACENCY.get(current_zone, []):
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append(current_path + [neighbour])

    if path is None:
        return {
            "reachable"          : False,
            "estimated_minutes"  : None,
            "congestion_level"   : "Unknown",
            "hops"               : None,
            "path"               : [],
        }

    # Base: 8 min per zone hop; congestion adds delay
    base_minutes = 8
    total_minutes = 0.0
    worst_score   = 0.0

    for zone in path[1:]:  # skip origin zone
        zone_df = df[df["zone"] == zone]
        if not zone_df.empty:
            score = float(zone_df.sort_values("timestamp").iloc[-1]["congestion_score"])
        else:
            score = 0.3
        worst_score    = max(worst_score, score)
        total_minutes += base_minutes + (score * 10.0)

    if worst_score >= 0.8:
        congestion_level = "Incident"
    elif worst_score >= 0.6:
        congestion_level = "Congested"
    elif worst_score >= 0.4:
        congestion_level = "Slow"
    else:
        congestion_level = "Normal"

    return {
        "reachable"         : True,
        "estimated_minutes" : round(total_minutes, 1),
        "congestion_level"  : congestion_level,
        "hops"              : len(path) - 1,
        "path"              : path,
    }





@app.get('/toll/active-pricing')
def toll_active_pricing(city: str = 'Riyadh'):
    """Public endpoint â€” no auth. Returns current toll for all tolled zones with ceiling info."""
    from src.config import TOLLED_ZONES
    from src.model import calculate_dynamic_toll_with_ceiling, congestion_level
    import datetime

    df = app.state.df
    now = datetime.datetime.utcnow().isoformat()
    results = []
    for zone in TOLLED_ZONES:
        zone_df = df[df['zone'] == zone]
        score = float(zone_df['congestion_score'].mean()) if not zone_df.empty else 0.3
        toll_result = calculate_dynamic_toll_with_ceiling(zone, score, daily_toll_accumulated=0.0)
        results.append({
            'zone'            : zone,
            'toll_sar'        : toll_result['toll_amount'],
            'congestion_level': congestion_level(score),
            'last_updated'    : now,
            'ceiling_applied' : toll_result['ceiling_applied'],
            'reason'          : toll_result['reason'],
        })
    return {'city': city, 'tolled_zones': results}


@app.post('/toll/estimate')
def toll_estimate(payload: dict, api_key: str = Depends(require_api_key)):
    """Authenticated. Returns estimated toll for a journey with ceiling info."""
    from src.model import calculate_dynamic_toll_with_ceiling, congestion_level

    origin      = payload.get('origin_zone', 'Zone_1')
    destination = payload.get('destination_zone', 'Zone_2')
    vehicle     = payload.get('vehicle_type', 'passenger')
    hour        = int(payload.get('hour', 8))

    df = app.state.df
    def zone_score(z):
        zdf = df[df['zone'] == z]
        return float(zdf['congestion_score'].mean()) if not zdf.empty else 0.3

    origin_score = zone_score(origin)
    dest_score   = zone_score(destination)

    origin_result = calculate_dynamic_toll_with_ceiling(origin, origin_score, 0.0, vehicle)
    dest_result   = calculate_dynamic_toll_with_ceiling(destination, dest_score, 0.0, vehicle)

    total_toll = round(origin_result['toll_amount'] + dest_result['toll_amount'], 2)
    total_ceiling_applied = origin_result['ceiling_applied'] or dest_result['ceiling_applied']

    return {
        'origin_zone'          : origin,
        'destination_zone'     : destination,
        'vehicle_type'         : vehicle,
        'hour'                 : hour,
        'origin_toll_sar'      : origin_result['toll_amount'],
        'origin_ceiling_applied': origin_result['ceiling_applied'],
        'origin_reason'        : origin_result['reason'],
        'destination_toll_sar' : dest_result['toll_amount'],
        'dest_ceiling_applied' : dest_result['ceiling_applied'],
        'dest_reason'          : dest_result['reason'],
        'total_toll_sar'       : total_toll,
        'total_ceiling_applied': total_ceiling_applied,
        'congestion_level'     : congestion_level(max(origin_score, dest_score)),
    }





@app.get("/tolls/recommendation", tags=["tolls"])
@limiter.limit("20/minute")
def tolls_recommendation(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Event-aware dynamic toll recommendations for all tolled zones.
    Zones on Hajj pilgrimage routes return zero toll during Hajj dates.
    Role: OPERATOR or ADMIN. Rate limit: 20 req/min.
    """
    from src.config import TOLLED_ZONES
    from src.model import recommend_toll_rate

    _assert_city_permitted(auth, city)

    results = []
    for zone in TOLLED_ZONES:
        try:
            rec = recommend_toll_rate(zone=zone, city=city)
        except Exception as e:
            rec = {"zone": zone, "error": str(e)}
        results.append(rec)

    results.sort(key=lambda x: x.get("recommended_rate_sar", 0.0), reverse=True)

    hajj_exempt_count = sum(1 for r in results if r.get("hajj_exempt"))
    event_active_count = sum(1 for r in results if r.get("event_active"))

    return {
        "city": city,
        "timestamp": datetime.now().isoformat(),
        "total_tolled_zones": len(results),
        "hajj_exempt_zones": hajj_exempt_count,
        "event_active_zones": event_active_count,
        "recommendations": results,
    }







class ChargeLoadRequest(BaseModel):
    station_id             : str
    arriving_vehicles      : float = Field(..., ge=0)




@app.get("/grid/charger-status", tags=["grid"])
def charger_status(auth: Dict = Depends(require_api_key)):
    """Return predicted grid load status for all EV charging stations."""
    from src.config import EV_FAST_CHARGING_STATIONS

    results = []
    for station_id, sdata in EV_FAST_CHARGING_STATIONS.items():
        assumed_active = int(sdata['chargers'] * 0.6)
        status = predict_ev_charger_demand(
            station_id             = station_id,
            arrival_rate_per_hour  = assumed_active * 1.2,
            current_active_chargers= assumed_active,
        )
        status['total_chargers'] = sdata['chargers']
        results.append(status)

    results.sort(key=lambda x: -x['grid_load_pct'])
    return {'stations': results}


@app.post("/grid/optimize-charge-load", tags=["grid"])
def optimize_charge_load(
    body: ChargeLoadRequest,
    auth: Dict = Depends(require_api_key),
):
    """
    Return load-shifting recommendation for an EV charging station.

    Uses arriving_vehicles as arrival_rate_per_hour and assumes
    70% of chargers are currently active.
    """
    from src.config import EV_FAST_CHARGING_STATIONS

    if body.station_id not in EV_FAST_CHARGING_STATIONS:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown station_id '{body.station_id}'. "
                   f"Valid: {list(EV_FAST_CHARGING_STATIONS.keys())}",
        )

    station         = EV_FAST_CHARGING_STATIONS[body.station_id]
    assumed_active  = int(station['chargers'] * 0.7)

    result = predict_ev_charger_demand(
        station_id             = body.station_id,
        arrival_rate_per_hour  = body.arriving_vehicles,
        current_active_chargers= assumed_active,
    )

    if result['overload_risk']:
        action = f"Redirect incoming vehicles to {result['recommended_redirect_to']}"
    else:
        action = "No action required â€” grid load within threshold"

    return {**result, 'recommended_action': action}




@app.post('/signals/tsp-actuation')
def tsp_actuation(payload: dict, api_key: str = Depends(role_required(['OPERATOR', 'ADMIN']))):
    """TSP green extension decision for an approaching bus."""
    from src.model import evaluate_transit_priority
    return evaluate_transit_priority(
        bus_distance_m          = float(payload.get('bus_distance_m', 200)),
        current_green_remaining_s = float(payload.get('current_green_remaining_s', 30)),
        passenger_count         = int(payload.get('passenger_count', 0)),
    ) | {
        'zone': payload.get('zone', 'unknown'),
    }



import math

@app.get('/federated/params')
def federated_params(api_key: str = Depends(role_required(['OPERATOR', 'ADMIN']))):
    from src.federated import extract_shareable_params
    params = extract_shareable_params(app.state.model)
    
    # Recursively replace NaN with None for JSON compliance
    def clean_nans(obj):
        if isinstance(obj, dict):
            return {k: clean_nans(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [clean_nans(v) for v in obj]
        elif isinstance(obj, float) and math.isnan(obj):
            return None
        else:
            return obj
    
    params = clean_nans(params)
    return params


@app.post('/federated/aggregate')
def federated_aggregate(payload: dict, api_key: str = Depends(role_required(['OPERATOR', 'ADMIN']))):
    """Aggregate params from multiple cities â€” flags for next retrain."""
    from src.federated import simulate_aggregation
    city_params = payload.get('city_params', [])
    if not city_params:
        raise HTTPException(status_code=422, detail='city_params list required')
    result = simulate_aggregation(city_params)
    # Store result for next pipeline run
    app.state.pending_aggregation = result
    return {'status': 'aggregated', 'result': result}



@app.post("/federated/distribute", tags=["federated"])
def federated_distribute(
    city_list: list = Body(...),
    auth: Dict = Depends(role_required(['ADMIN'])),
):
    """
    Distribute the last aggregated model to the specified cities.

    Requires that a prior aggregation has been stored in app.state.pending_aggregation.
    Each city's model goes through the staging gate before promotion.
    Returns perâ€‘city results.
    """
    pending = getattr(app.state, 'pending_aggregation', None)
    if pending is None:
        raise HTTPException(
            status_code=400,
            detail="No pending aggregation found. Run /federated/aggregate first."
        )

    aggregated_params = pending.get('aggregated_params')
    if not aggregated_params:
        raise HTTPException(
            status_code=400,
            detail="Pending aggregation does not contain aggregated_params."
        )

    from src.federated import distribute_aggregated_model
    result = distribute_aggregated_model(aggregated_params, city_list)

    return {
        "status": "distribution_complete",
        "cities": result,
    }




import csv as _csv
from pathlib import Path as _Path
from datetime import datetime as _dt

IDS_LOG_PATH = "ids_log.csv"
_IDS_FIELDS  = ["timestamp", "zone", "hour", "risk_level", "flags",
                 "vehicle_count", "avg_speed"]


def _log_ids_event(ids_result: dict, request_data: dict) -> None:
    """Append one IDS event row to ids_log.csv."""
    from src.training import training_log_path
    import portalocker
    path = _Path(training_log_path(IDS_LOG_PATH))
    is_new = not path.exists()

    with open(path, "a", newline="", encoding="utf-8") as f:
        portalocker.lock(f, portalocker.LOCK_EX)
        writer = _csv.DictWriter(f, fieldnames=_IDS_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({
            "timestamp":     _dt.utcnow().isoformat(),
            "zone":          ids_result["zone"],
            "hour":          ids_result["hour"],
            "risk_level":    ids_result["risk_level"],
            "flags":         "|".join(ids_result["flags"]),
            "vehicle_count": request_data.get("vehicle_count", 0),
            "avg_speed":     request_data.get("avg_speed", 0),
        })
        portalocker.unlock(f)


@app.get("/ids/alerts", tags=["security"])
async def ids_alerts(
    city: str = "Riyadh",
    api_key: str = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """Return last 100 IDS events from ids_log.csv."""
    path = _Path(IDS_LOG_PATH)
    if not path.exists():
        return {"city": city, "alerts": [], "total": 0}

    import pandas as pd
    df = pd.read_csv(path)
    # Most recent first, cap at 100
    alerts = df.tail(100).iloc[::-1].to_dict(orient="records")
    return {
        "city":   city,
        "alerts": alerts,
        "total":  len(df),
    }



@app.get("/security/audit-log", tags=["security"])
@limiter.limit("20/minute")
def security_audit_log(
    request: Request,
    city: str = "Riyadh",
    limit: int = 100,
    auth: Dict = Depends(require_admin),
):
    """
     â€” Unified security audit log for signal actuation
    rejections, IDS-blocked readings, and unconfirmed commands.

    Aggregates from:
      - signal_commands_log.csv  (rejected / error / UNCONFIRMED rows)
      - ids_log.csv              (Blocked / Suspicious rows, if exists)

    ADMIN role required. Rate limit: 20 req/min.
    """
    import pandas as pd

    events = []

    if os.path.exists("signal_commands_log.csv"):
        try:
            sig = pd.read_csv("signal_commands_log.csv", engine="python",
                              on_bad_lines="skip")
            bad = sig[sig["status"].isin(["rejected", "error", "UNCONFIRMED"])]
            for _, r in bad.tail(limit).iterrows():
                events.append({
                    "timestamp": r.get("timestamp"),
                    "source":    "signal_actuation",
                    "zone":      r.get("zone"),
                    "status":    r.get("status"),
                    "reason":    r.get("reason"),
                    "ml_deviation_pct": r.get("ml_deviation_pct"),
                    "justification":    r.get("justification"),
                })
        except Exception:
            pass

    if os.path.exists("ids_log.csv"):
        try:
            ids_df = pd.read_csv("ids_log.csv", engine="python",
                                 on_bad_lines="skip")
            if "risk_level" in ids_df.columns:
                bad = ids_df[ids_df["risk_level"].isin(["Blocked", "Suspicious"])]
                for _, r in bad.tail(limit).iterrows():
                    events.append({
                        "timestamp": r.get("timestamp"),
                        "source":    "sensor_ids",
                        "zone":      r.get("zone"),
                        "status":    r.get("risk_level"),
                        "reason":    r.get("flags"),
                    })
        except Exception:
            pass

    events.sort(key=lambda e: e.get("timestamp", ""), reverse=True)
    return {
        "city":         city,
        "generated_at": datetime.now().isoformat(),
        "total_events": len(events),
        "events":       events[:limit],
    }




@app.get("/environment/noise-map", tags=["environment"])
async def noise_map(
    city: str = "Riyadh",
    auth: Dict = Depends(require_api_key),
):
    """
    PROMPT 041 â€” Returns noise estimates for all zones at current hour,
    sorted loudest to quietest.
    """
    _assert_city_permitted(auth, city)
    hour    = datetime.now().hour
    df      = app.state.city_dfs.get(city, app.state.df)
    results = []

    for zone in df["zone"].unique() if "zone" in df.columns \
                else [p["zone"] for p in [{}]]:
        zone_df   = df[df["zone"] == zone] if "zone" in df.columns else df
        avg_speed = float(zone_df["avg_speed"].mean()) \
                    if "avg_speed" in zone_df.columns else 60.0
        vehicle_count = int(zone_df["vehicle_count"].mean()) \
                        if "vehicle_count" in zone_df.columns else 100
        road_type = str(zone_df["road_type"].mode()[0]) \
                    if "road_type" in zone_df.columns else "arterial"

        noise = estimate_noise_level(
            vehicle_count = vehicle_count,
            avg_speed     = avg_speed,
            road_type     = road_type,
            hour          = hour,
        )
        results.append({"zone": zone, **noise})

    results.sort(key=lambda x: x["noise_db"], reverse=True)
    return {"city": city, "hour": hour, "zones": results}




class GreenWaveRequest(BaseModel):
    city:               str         = Field("Riyadh")
    route:              list[str]   = Field(..., min_length=2)
    vehicle_speed_kmph: float       = Field(PRIORITY_VEHICLE_SPEED_KMPH, gt=0)
    priority_level:     str         = Field("emergency")   # 'emergency' | 'vip'


@app.post("/control/green-wave", tags=["control"])
def green_wave(
    payload: GreenWaveRequest,
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Calculate a synchronized green-wave phase schedule for a priority vehicle corridor.
    Returns per-zone green windows so the vehicle travels without stopping.
    """
    # Validate that every consecutive zone pair is adjacent
    for i in range(len(payload.route) - 1):
        src, dst = payload.route[i], payload.route[i + 1]
        if dst not in ZONE_ADJACENCY.get(src, []):
            raise HTTPException(
                status_code=400,
                detail=f"Non-adjacent zones in route: {src} â†’ {dst}. "
                       f"Adjacent to {src}: {ZONE_ADJACENCY.get(src, [])}",
            )

    from datetime import datetime as _dt
    now = _dt.now()
    departure_s = now.hour * 3600 + now.minute * 60 + now.second

    planner = GreenWavePlanner()
    result  = planner.calculate_green_wave(
        route              = payload.route,
        vehicle_speed_kmph = payload.vehicle_speed_kmph,
        departure_time_s   = float(departure_s),
    )

    result["city"]           = payload.city
    result["priority_level"] = payload.priority_level
    result["generated_at"]   = now.strftime("%Y-%m-%d %H:%M:%S")

    return result



class CrosswalkTimingParams(BaseModel):
    city: str = "Riyadh"
    schedule: str = "standard"




@app.get("/pedestrian/crosswalk-timing", tags=["pedestrian"])
@limiter.limit("20/minute")
async def crosswalk_timing(
    request: Request,                    
    city: str = "Riyadh",
    schedule: str = "standard",
    _key: str = Depends(require_api_key),
):
    """
    Return crosswalk walkâ€‘time recommendations for all zones in the city.
    Schedule can be 'standard', 'friday_prayer', 'hajj', or 'event'.
    """
    # Validate city exists
    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    df = app.state.city_dfs[city]

    zones = sorted(df['zone'].unique())
    result = {}

    for zone in zones:
        zone_rows = df[df['zone'] == zone].sort_values('timestamp')
        if len(zone_rows) == 0:
            continue
        latest = zone_rows.iloc[-1]
        score = latest['congestion_score']

        timing = compute_crosswalk_timing(
            zone=zone,
            hour=int(latest['hour']),
            congestion_score=float(score),
            schedule=schedule,
        )
        result[zone] = timing

    return {
        "city": city,
        "schedule": schedule,
        "zones": result,
    }





@app.get("/pedestrian/crossing-demand", tags=["pedestrian"])
@limiter.limit("20/minute")
def pedestrian_crossing_demand(
    request: Request,
    zone: str = "Zone_1",
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Predict pedestrian crossing demand for a zone and recommend
    pedestrian phase extensions during prayer-time surges.
    Role: OPERATOR or ADMIN. Rate limit: 20 req/min.
    """
    _assert_city_permitted(auth, city)

    try:
        result = predict_pedestrian_crossing_demand(zone=zone, city=city)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return result








@app.get("/infrastructure/heat-risk", tags=["infrastructure"])
@limiter.limit("20/minute")
async def heat_risk(
    request: Request,
    city: str = "Riyadh",
    _key: str = Depends(require_api_key),
):
    # Validate city exists
    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    # Fetch weather data â€“ ensure scalars
    from src.adapters import get_adapter
    weather_adapter = get_adapter('weather')
    try:
        weather_data = weather_adapter.fetch(city)
        # Extract scalars robustly
        if hasattr(weather_data, 'iloc'):  # pandas Series/DataFrame
            air_temp = float(weather_data['temperature_celsius'].iloc[0]) if 'temperature_celsius' in weather_data else 35.0
            weather_condition = str(weather_data['weather'].iloc[0]) if 'weather' in weather_data else 'clear'
        else:  # dict
            air_temp = float(weather_data.get('temperature_celsius', 35.0))
            weather_condition = str(weather_data.get('weather', 'clear'))
    except Exception:
        air_temp = 35.0
        weather_condition = 'clear'

    df = app.state.city_dfs[city]
    zones = sorted(df['zone'].unique())
    result = {}

    for zone in zones:
        zone_rows = df[df['zone'] == zone].sort_values('timestamp')
        if len(zone_rows) == 0:
            continue
        latest = zone_rows.iloc[-1]
        road_type = latest.get('road_type', 'arterial')
        # Ensure road_type is a scalar string
        if hasattr(road_type, 'iloc'):
            road_type = road_type.iloc[0]
        road_type = str(road_type)

        risk = compute_thermal_risk(
            air_temp_celsius=air_temp,
            weather=weather_condition,
            road_type=road_type,
        )
        result[zone] = risk

    return {
        "city": city,
        "air_temp_celsius": air_temp,
        "weather": weather_condition,
        "zones": result,
    }




# ===== Construction Zone Endpoints (PROMPT 125) =====

class ConstructionZoneCreateRequest(BaseModel):
    zone: str = Field(..., description="Zone where construction is happening")
    road_name: str = Field(..., description="Name of the road")
    start_date: str = Field(..., description="ISO date (YYYY-MM-DD)")
    end_date: str = Field(..., description="ISO date (YYYY-MM-DD)")
    start_hour: int = Field(..., ge=0, le=23, description="Start hour (0-23)")
    end_hour: int = Field(..., ge=0, le=23, description="End hour (0-23)")
    lanes_closed: int = Field(1, ge=1, le=6, description="Number of lanes closed")
    total_lanes: int = Field(2, ge=1, le=6, description="Total lanes originally")
    capacity_reduction_pct: float = Field(0.0, ge=0, le=100, description="Override capacity reduction %")
    description: str = Field("", description="Optional description")


@app.post("/construction/zones", tags=["construction"])
@limiter.limit("10/minute")
def construction_create(
    request: Request,
    payload: ConstructionZoneCreateRequest,
    auth: Dict = Depends(require_admin),
):
    """Create a new construction zone. ADMIN only."""
    from src.construction import add_construction_zone
    try:
        result = add_construction_zone(
            zone=payload.zone,
            road_name=payload.road_name,
            start_date=payload.start_date,
            end_date=payload.end_date,
            start_hour=payload.start_hour,
            end_hour=payload.end_hour,
            lanes_closed=payload.lanes_closed,
            total_lanes=payload.total_lanes,
            capacity_reduction_pct=payload.capacity_reduction_pct,
            description=payload.description,
        )
        return {"status": "created", "construction": result}
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/construction/zones", tags=["construction"])
@limiter.limit("20/minute")
def construction_list(
    request: Request,
    city: str = "Riyadh",
    active_only: bool = False,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """List all construction zones (or only active ones). OPERATOR+."""
    from src.construction import get_active_construction, _load_construction_zones
    from dataclasses import asdict
    if active_only:
        active = get_active_construction(city)
        return {"total": len(active), "zones": active}
    else:
        zones = _load_construction_zones()
        zones_list = [asdict(z) for z in zones.values()]
        return {"total": len(zones_list), "zones": zones_list}


@app.get("/construction/zones/{zone_id}", tags=["construction"])
@limiter.limit("20/minute")
def construction_get(
    request: Request,
    zone_id: str,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """Get a specific construction zone by ID. OPERATOR+."""
    from src.construction import get_construction_zone
    zone = get_construction_zone(zone_id)
    if zone is None:
        raise HTTPException(status_code=404, detail=f"Construction zone '{zone_id}' not found.")
    return zone


@app.delete("/construction/zones/{zone_id}", tags=["construction"])
@limiter.limit("10/minute")
def construction_delete(
    request: Request,
    zone_id: str,
    auth: Dict = Depends(require_admin),
):
    """Delete a construction zone. ADMIN only."""
    from src.construction import delete_construction_zone
    deleted = delete_construction_zone(zone_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Construction zone '{zone_id}' not found.")
    return {"status": "deleted", "zone_id": zone_id}


@app.patch("/construction/zones/{zone_id}", tags=["construction"])
@limiter.limit("10/minute")
def construction_update(
    request: Request,
    zone_id: str,
    payload: dict,
    auth: Dict = Depends(require_admin),
):
    """Update a construction zone. ADMIN only."""
    from src.construction import update_construction_zone
    try:
        result = update_construction_zone(zone_id, **payload)
        return {"status": "updated", "construction": result}
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))





@app.get("/construction/diversion/{zone}", tags=["construction"])
@limiter.limit("20/minute")
def construction_diversion(
    request: Request,
    zone: str,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Generate a diversion advisory for a zone with active construction.
    """
    _assert_city_permitted(auth, city)
    result = generate_diversion_advisory(zone, city)
    return result






@app.get("/events/egress-plan", tags=["events"])
@limiter.limit("20/minute")
async def egress_plan(
    request: Request,
    venue_id: str,
    total_vehicles: int,
    current_highway_load_pct: float = 0.0,
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Generate a staged egress plan for a mass event venue.
    """
    try:
        plan = calculate_egress_plan(venue_id, total_vehicles, current_highway_load_pct)
        return plan
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/events/active-surge", tags=["events"])
@limiter.limit("20/minute")
async def active_surge(
    request: Request,
    payload: dict,   # Body: {venue_id, total_vehicles, current_highway_load_pct}
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Immediate egress recommendation for a surge event.
    """
    venue_id = payload.get('venue_id')
    total_vehicles = payload.get('total_vehicles')
    current_highway_load_pct = payload.get('current_highway_load_pct', 0.0)

    if not venue_id or not total_vehicles:
        raise HTTPException(status_code=400, detail="Missing venue_id or total_vehicles")

    try:
        plan = calculate_egress_plan(venue_id, total_vehicles, current_highway_load_pct)
        return plan
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))





@app.get("/vms/active-boards", tags=["vms"])
@limiter.limit("20/minute")
async def vms_active_boards(
    request: Request,
    city: str = "Riyadh",
    _key: str = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Return VMS content for all zones.
    Only shows non-Low messages unless all zones are Low.
    """
    # Validate city exists
    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    df = app.state.city_dfs[city]
    zones = sorted(df['zone'].unique())

    results = []
    all_low = True

    for zone in zones:
        zone_rows = df[df['zone'] == zone].sort_values('timestamp')
        if len(zone_rows) == 0:
            continue

        latest = zone_rows.iloc[-1]
        score = float(latest.get('congestion_score', 0.0))
        level = congestion_level(score)
        weather = str(latest.get('weather', 'clear'))

        # Estimate delay based on congestion level
        delay_map = {'Low': 0, 'Moderate': 5, 'High': 15, 'Critical': 30}
        delay = delay_map.get(level, 0)

        msg = generate_vms_message(zone, level, weather, delay)

                # ---- Semantic validation ----
        validation = validate_vms_message(msg["lines"])
        if not validation["valid"]:
            # Log the failure (we'll print for now, but could log to a file)
            print(f"[VMS] Validation failed for zone {zone}: {validation['errors']}")
            # Fallback to a safe message
            safe_lines = ["CHECK TRAFFIC", "DRIVE SAFE", ""]
            msg = generate_vms_message(zone, "Low", "clear", 0)  # reuse generator with low congestion
            # But to be safe, manually set a fixed fallback:
            msg = {
                "lines": safe_lines,
                "char_counts": [len(l) for l in safe_lines],
                "compliant": True,
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "validation_errors": validation["errors"],
                "fallback": True,
            }
        else:
            # Add validation warnings even if valid (so operators see them)
            if validation["warnings"]:
                msg["validation_warnings"] = validation["warnings"]
        # ---------------------------------

        # Track if all zones are Low
        if level != 'Low':
            all_low = False

        results.append({
            "zone": zone,
            "congestion_level": level,
            "weather": weather,
            "vms": msg,
        })

    # If all zones are Low, show all messages (including Low)
    # Otherwise, filter out Low messages
    if not all_low:
        results = [r for r in results if r["congestion_level"] != "Low"]

    # Sort by congestion level priority: Critical > High > Moderate > Low
    priority = {'Critical': 0, 'High': 1, 'Moderate': 2, 'Low': 3}
    results.sort(key=lambda x: priority.get(x["congestion_level"], 4))

    return {
        "city": city,
        "total_boards": len(results),
        "all_zones_low": all_low,
        "boards": results,
    }



@app.get("/auth/whoami", tags=["auth"])
def auth_whoami(auth: Dict = Depends(role_required(['VIEWER', 'OPERATOR', 'ADMIN', 'AGENCY']))):
    """Return the role and city scope of the authenticated API key."""
    return {"role": auth["role"], "city_scope": auth["city_scope"]}



@app.get("/auth/roles", tags=["auth"])
def auth_roles(auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN']))):
    """
    Return all authentication roles with descriptions.

    Why this exists: the system has 4 role labels (ADMIN, OPERATOR,
    VIEWER, AGENCY) but no endpoint enumerated them. A reviewer
    or new operator needs to see the role catalog; the frontend
    needs it if a role selector is ever added.

    Auth: OPERATOR or ADMIN (VIEWER and AGENCY do not need the
    full catalog â€” VIEWER just uses the dashboard, AGENCY has
    a separate /agency/* surface).
    """
    from src.config import ROLE_DESCRIPTIONS
    return {
        "roles": [
            {"role": name, "description": desc}
            for name, desc in ROLE_DESCRIPTIONS.items()
        ],
        "count": len(ROLE_DESCRIPTIONS),
        "note": (
            "Plan docs PROMPT 048 used 'READ_ONLY'; the implementation "
            "uses 'VIEWER'. Do not create READ_ONLY keys â€” they will "
            "be rejected by role_required."
        ),
    }


@app.post("/auth/keys", tags=["auth"])
def create_api_key(
    role: str = "READ_ONLY",
    city_scope: str = "all",
    auth: Dict = Depends(role_required(['ADMIN'])),
):
    """Create a new API key with specified role and city scope. Admin only."""
    if role not in ['READ_ONLY', 'OPERATOR', 'ADMIN']:
        raise HTTPException(status_code=422, detail=f"Invalid role: {role}")
    plain_key = create_key(role, city_scope)
    return {"api_key": plain_key, "role": role, "city_scope": city_scope}

@app.delete("/auth/keys", tags=["auth"])
def delete_api_key(
    key: str,
    auth: Dict = Depends(role_required(['ADMIN'])),
):
    """Deactivate an existing API key. Admin only."""
    if deactivate_key(key):
        return {"status": "deactivated"}
    else:
        raise HTTPException(status_code=404, detail="Key not found or already inactive")




# â”€â”€ Admin key management endpoints â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
from src.pipeline import (
    add_key_to_registry, revoke_key_from_registry, list_registry_keys
)


class AdminKeyRequest(BaseModel):
    city: str = Field("Riyadh", description="City scope for the key")
    role: str = Field("OPERATOR", description="OPERATOR or ADMIN")


@app.post("/admin/keys", tags=["admin"])
def admin_create_key(
    body: AdminKeyRequest,
    auth: Dict = Depends(require_admin),
):
    """
    Create a new API key. Returns the full key once â€” store it immediately.
    ADMIN role required.
    """
    if body.role.upper() not in ("OPERATOR", "ADMIN"):
        raise HTTPException(status_code=400, detail="role must be OPERATOR or ADMIN")
    new_key = add_key_to_registry(city=body.city, role=body.role.upper())
    return {
        "api_key":  new_key,
        "city":     body.city,
        "role":     body.role.upper(),
        "warning":  "Store this key now. It will not be shown again.",
    }


@app.delete("/admin/keys/{key_prefix}", tags=["admin"])
def admin_revoke_key(
    key_prefix: str,
    auth: Dict = Depends(require_admin),
):
    """
    Revoke a key by its first 8 characters.
    ADMIN role required.
    """
    revoked = revoke_key_from_registry(key_prefix)
    if not revoked:
        raise HTTPException(status_code=404, detail="Key not found or already revoked.")
    return {"revoked": True, "key_prefix": key_prefix}


@app.get("/admin/keys", tags=["admin"])
def admin_list_keys(
    auth: Dict = Depends(require_admin),
):
    """
    List all keys â€” masked to first 8 chars only.
    ADMIN role required.
    """
    return {"keys": list_registry_keys()}





from src.sensor_registry import validate_sensor_payload, register_sensor, list_registered_sensors

class SensorRegistrationRequest(BaseModel):
    sensor_id: str = Field(..., description="Unique sensor identifier")
    zone: str = Field(..., description="Zone where sensor is installed")
    vendor: str = Field(..., description="Sensor manufacturer/vendor")
    schema_version: str = Field("1.0", description="Schema version this sensor uses")


@app.post("/sensors/register", tags=["sensors"])
def sensor_register(
    payload: SensorRegistrationRequest,
    auth: Dict = Depends(require_admin),
):
    """Register a new sensor in the registry. Admin only."""
    result = register_sensor(
        sensor_id=payload.sensor_id,
        zone=payload.zone,
        vendor=payload.vendor,
        schema_version=payload.schema_version,
    )
    return {"status": "registered", **result}


@app.get("/sensors/registry", tags=["sensors"])
def sensor_registry(
    auth: Dict = Depends(require_admin),
):
    """List all registered sensors. Admin only."""
    sensors = list_registered_sensors()
    return {"total": len(sensors), "sensors": sensors}





@app.get("/sensors/drone-status", tags=["sensors"])
@limiter.limit("20/minute")
def drone_status(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Return the latest drone readings for all zones in a city.
    Includes confidence values and weather at capture time.
    Role: OPERATOR or ADMIN. Rate limit: 20 req/min.
    """
    from src.adapters import DroneMonitoringAdapter

    _assert_city_permitted(auth, city)
    adapter = DroneMonitoringAdapter()
    readings = adapter.fetch_all_zones(city)

    return {
        "city": city,
        "timestamp": datetime.now().isoformat(),
        "total_zones": len(readings),
        "readings": readings.to_dict(orient="records"),
    }


@app.get("/sensors/fused-count", tags=["sensors"])
@limiter.limit("20/minute")
def fused_sensor_count(
    request: Request,
    zone: str = "Zone_1",
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Return a confidence-weighted vehicle count for a zone, fusing
    loop detector data (from the city DataFrame) with drone readings.
    Role: OPERATOR or ADMIN. Rate limit: 20 req/min.
    """
    from src.adapters import DroneMonitoringAdapter
    from src.model import fuse_sensor_readings

    _assert_city_permitted(auth, city)

    df = app.state.city_dfs.get(city, app.state.df)
    if df is None:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    zone_df = df[df["zone"] == zone]
    if zone_df.empty:
        raise HTTPException(status_code=404, detail=f"Zone '{zone}' not found in {city}.")

    latest = zone_df.sort_values("timestamp").iloc[-1]
    loop_reading = {
        "source": "loop_detector",
        "vehicle_count": float(latest["vehicle_count"]),
        "confidence": 0.90,
    }

    drone_reading = DroneMonitoringAdapter().fetch_drone_counts(zone, city)

    fused = fuse_sensor_readings([loop_reading, drone_reading])

    return {
        "city": city,
        "zone": zone,
        "timestamp": datetime.now().isoformat(),
        "fused": fused,
    }



@app.post("/auth/rotate", tags=["auth"])
def rotate_api_key(
    key: str,
    auth: Dict = Depends(role_required(['ADMIN'])),
):
    """Rotate an existing key (generate new one, deactivate old). Admin only."""
    new_key = rotate_key(key)
    if new_key:
        return {"new_api_key": new_key}
    else:
        raise HTTPException(status_code=404, detail="Key not found or invalid")



# â”€â”€ System Health Endpoint â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.get("/system/health", tags=["system"])
def system_health():
    """
    Noâ€‘auth health check with detailed system status.
    Returns:
      - status: "healthy" (always)
      - model_loaded: bool
      - redis_connected: bool (attempts to ping Redis)
      - last_backup_timestamp: ISO timestamp of the most recent backup (if any)
    """
    model_loaded = hasattr(app.state, "model") and app.state.model is not None

    redis_connected = False
    try:
        # Attempt to import and use the Redis client from the cache module
        from src.cache import redis_client
        if redis_client is not None:
            try:
                redis_client.ping()
                redis_connected = True
            except Exception:
                pass
    except (ImportError, AttributeError, Exception):
        # Redis client not available or not configured
        pass

    last_backup = None
    if os.path.exists("last_backup.txt"):
        with open("last_backup.txt", "r") as f:
            last_backup = f.read().strip()

    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "redis_connected": redis_connected,
        "last_backup_timestamp": last_backup,
    }


# ===== Operator Training Mode =====

@app.post("/training/start", tags=["training"])
def training_start(auth: Dict = Depends(require_admin)):
    """
    Begin an operator training session. Clears any stale *_training.csv
    files, then redirects all audit-trail writes (predictions, alerts,
    incidents, usage, IDS, scenario logs) to *_training.csv sibling files
    until /training/end is called â€” production logs are never touched
    during an active session. Admin only.
    """
    session = start_session()
    app.state.training_session = session
    return {
        "status"    : "training_started",
        "session_id": session["session_id"],
        "started_at": session["started_at"],
    }


@app.post("/training/end", tags=["training"])
def training_end(auth: Dict = Depends(require_admin)):
    """
    End the active training session. Disables training mode (subsequent
    writes return to production logs) and returns a summary of actions
    taken during the session â€” a row count per training log file. Admin only.
    """
    session = getattr(app.state, "training_session", None)
    summary = end_session(session)
    app.state.training_session = None
    return summary




@app.post("/training/replay", tags=["training"])
@limiter.limit("20/minute")
def training_replay(
    request: Request,
    body: dict = Body(...),
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Replay a historical incident as a training scenario.

    Only allowed when training mode is active (403 otherwise).
    Body: { "incident_id": int, "speed_multiplier": float (default 1.0) }
    Returns frames and incident metadata.

    Rate limit: 20 req/min. Role: OPERATOR or ADMIN.
    """
    from src.training import is_training_mode
    if not is_training_mode():
        raise HTTPException(
            status_code=403,
            detail="Training mode is not active. Start a training session first."
        )

    incident_id = body.get("incident_id")
    if incident_id is None:
        raise HTTPException(status_code=422, detail="Missing 'incident_id'.")
    if not isinstance(incident_id, int):
        raise HTTPException(status_code=422, detail="'incident_id' must be an integer.")

    speed_multiplier = body.get("speed_multiplier", 1.0)
    if not isinstance(speed_multiplier, (int, float)) or speed_multiplier <= 0:
        raise HTTPException(status_code=422, detail="'speed_multiplier' must be a positive number.")

    try:
        from src.simulator import replay_incident
        result = replay_incident(incident_id, speed_multiplier)
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Replay failed: {str(e)}")



# ===== Tamper-Evident Violation Audit Ledger =====

@app.get("/citations/verify-ledger", tags=["citations"])
async def verify_ledger(auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN']))):
    """
    Verify the integrity of the violation ledger.
    Requires OPERATOR or ADMIN role.
    """
    ledger = ViolationLedger()
    report = ledger.verify_chain()
    return report


@app.get("/ledger/verify", tags=["citations"])
async def ledger_verify(auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN']))):
    """
    PROMPT 068 â€” on-demand ledger chain verification at its own
    /ledger/verify path. Functionally identical to /citations/verify-ledger
    (kept unchanged above for backward compatibility with existing tests
    and clients) but returns verify_ledger_chain()'s PROMPT 068 key names
    (valid, total_rows, first_break_at_row) instead of the legacy
    (valid, total_blocks, first_invalid_block) shape. Role requirement
    matches /citations/verify-ledger: PROMPT 067's endpoint-sensitivity
    audit did not introduce a separate AUDITOR role, so this stays on the
    existing OPERATOR/ADMIN set rather than inventing one ad hoc here.
    """
    return verify_ledger_chain()


@app.get("/citations/violations", tags=["citations"])
async def get_violations(
    zone: Optional[str] = None,
    limit: int = 100,
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Return recent violation records, optionally filtered by zone.
    Returns at most `limit` records (default 100), ordered by block number descending.
    """
    ledger = ViolationLedger()
    if not os.path.exists(ledger.path) or os.path.getsize(ledger.path) == 0:
        return {"violations": []}

    with open(ledger.path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Filter by zone if provided
    if zone:
        rows = [r for r in rows if r['zone'] == zone]

    # Sort descending by block_number (most recent first)
    rows.sort(key=lambda r: int(r['block_number']), reverse=True)

    # Limit
    rows = rows[:limit]

    return {"violations": rows}





class TelemetryReading(BaseModel):
    city: str = Field("Riyadh", description="City name")
    zone: str = Field("Zone_1", description="Zone identifier")
    hour: int = Field(..., ge=0, le=23, description="Hour of day")
    vehicle_count: float = Field(..., gt=0, description="Number of vehicles")
    avg_speed: float = Field(..., gt=0, description="Average speed (km/h)")
    weather: str = Field("clear", description="Weather condition")
    road_type: str = Field("arterial", description="Road type")
    rush_hour: int = Field(0, ge=0, le=1, description="Is rush hour?")
    is_weekend: int = Field(0, ge=0, le=1, description="Is weekend?")
    is_late_night: int = Field(0, ge=0, le=1, description="Is late night?")
    event: int = Field(0, ge=0, le=1, description="Event flag")
    hour_multiplier: float = Field(1.0, gt=0, description="Hourly traffic multiplier")

class TelemetryIngestRequest(BaseModel):
    readings: List[TelemetryReading] = Field(..., max_length=1000, description="List of sensor readings")

@app.post("/telemetry/ingest", tags=["telemetry"])
@limiter.limit("60/minute")
async def telemetry_ingest(
    request: Request,
    payload: TelemetryIngestRequest,
    auth: Dict = Depends(require_api_key),
):
    """
    Ingest a batch of sensor readings asynchronously.
    Each reading is enqueued for background processing.
    Returns counts of enqueued and dropped readings, and current queue depth.
    """
    telemetry_queue = getattr(app.state, 'telemetry_queue', None)
    if telemetry_queue is None:
        raise HTTPException(status_code=503, detail="Telemetry queue not initialized")

    enqueued = 0
    dropped = 0
    for reading in payload.readings:
        # Convert to dict
        rd = reading.dict()
        if telemetry_queue.enqueue(rd):
            enqueued += 1
        else:
            dropped += 1

    return {
        "enqueued": enqueued,
        "dropped": dropped,
        "queue_depth": telemetry_queue.queue_depth(),
        "status": "ok"
    }

@app.get("/telemetry/status", tags=["telemetry"])
async def telemetry_status(
    auth: Dict = Depends(require_api_key),
):
    """
    Return the current status of the telemetry queue and worker.
    """
    telemetry_queue = getattr(app.state, 'telemetry_queue', None)
    if telemetry_queue is None:
        raise HTTPException(status_code=503, detail="Telemetry queue not initialized")
    
    QUEUE_DEPTH_GAUGE.set(telemetry_queue.queue_depth())

    return {
        "queue_depth": telemetry_queue.queue_depth(),
        "worker_active": telemetry_queue.is_worker_active(),
        "processed_today": telemetry_queue.processed_today(),
        "queue_max_size": TELEMETRY_QUEUE_MAX_SIZE,
        "batch_size": TELEMETRY_BATCH_SIZE,
        "flush_interval_s": TELEMETRY_FLUSH_INTERVAL_S,
    }




# ===== Parking Occupancy Prediction =====

@app.get("/parking/occupancy-forecast", tags=["parking"])
@limiter.limit("20/minute")
async def parking_occupancy_forecast(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(require_api_key),
):
    """
    Return 3â€‘hour parking occupancy forecast for all garages in the city.

    Uses the latest congestion score for each garage's zone.
    """
    _assert_city_permitted(auth, city)

    df = app.state.city_dfs.get(city, app.state.df)
    if df is None:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    # Get the latest row per zone
    latest = df.sort_values('timestamp').groupby('zone').last().reset_index()

    results = []
    for garage_id, info in PARKING_HUBS.items():
        zone = info['zone']
        zone_row = latest[latest['zone'] == zone]
        if zone_row.empty:
            # fallback: use city-wide average
            congestion = float(df['congestion_score'].mean())
            hour = datetime.now().hour
        else:
            congestion = float(zone_row.iloc[0]['congestion_score'])
            hour = int(zone_row.iloc[0]['hour'])

        # Simulate current fill rate based on congestion (0.3â€“0.9)
        # We'll set current_fill_rate = 0.3 + congestion * 0.6
        current_fill = 0.3 + congestion * 0.6
        current_fill = min(current_fill, 0.95)

        forecast = predict_parking_occupancy(
            garage_id=garage_id,
            current_fill_rate=current_fill,
            congestion_score=congestion,
            hour=hour,
        )
        forecast['zone'] = zone
        forecast['capacity'] = info['capacity']
        results.append(forecast)

    # Sort by current fill rate descending (most full first)
    results.sort(key=lambda x: x['current_fill_rate'], reverse=True)

    return {
        "city": city,
        "timestamp": datetime.now().isoformat(),
        "garages": results,
    }


@app.get("/parking/routing-recommendation", tags=["parking"])
@limiter.limit("20/minute")
async def parking_routing_recommendation(
    request: Request,
    zone: str,
    city: str = "Riyadh",
    auth: Dict = Depends(require_api_key),
):
    """
    Return the garage with the most available capacity near the requested zone.

    Considers garages whose 'zone' matches the requested zone first.
    If no garage exists in that zone, returns the garage with lowest occupancy.
    """
    _assert_city_permitted(auth, city)

    df = app.state.city_dfs.get(city, app.state.df)
    if df is None:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    # Get latest row per zone
    latest = df.sort_values('timestamp').groupby('zone').last().reset_index()

    # Build list of garages with current fill rate
    garage_data = []
    for garage_id, info in PARKING_HUBS.items():
        g_zone = info['zone']
        zone_row = latest[latest['zone'] == g_zone]
        if zone_row.empty:
            congestion = float(df['congestion_score'].mean())
        else:
            congestion = float(zone_row.iloc[0]['congestion_score'])
        current_fill = 0.3 + congestion * 0.6
        current_fill = min(current_fill, 0.95)
        garage_data.append({
            'garage_id': garage_id,
            'zone': g_zone,
            'current_fill': current_fill,
            'capacity': info['capacity'],
            'available': 1.0 - current_fill,
        })

    # First, filter by zone if any garage matches
    zone_garages = [g for g in garage_data if g['zone'] == zone]
    if zone_garages:
        # Pick the one with most available capacity
        best = max(zone_garages, key=lambda x: x['available'])
    else:
        # No garage in that zone; pick the overall least full
        best = min(garage_data, key=lambda x: x['current_fill'])

    return {
        "city": city,
        "requested_zone": zone,
        "recommended_garage": best['garage_id'],
        "garage_zone": best['zone'],
        "current_fill_rate": round(best['current_fill'], 3),
        "available_capacity": round(best['available'] * best['capacity']),
        "capacity": best['capacity'],
    }




# ===== Edge Failover Simulation =====



# ===== Edge Failover Simulation =====

@app.get("/edge/cabinet-status", tags=["edge"])
async def edge_cabinet_status(
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """Return simulated status of all edge controllers in the city."""
    cabinets = getattr(app.state, 'edge_cabinets', {})
    statuses = []
    for zone, cabinet in cabinets.items():
        status = cabinet.get_status()
        status['zone'] = zone
        statuses.append(status)

    return {
        "city": city,
        "total_cabinets": len(statuses),
        "cabinets": statuses,
    }


class EdgeSimulationRequest(BaseModel):
    action: str = Field(..., description="One of: go_offline, restore, status")
    zone_id: str = Field(..., description="Zone identifier (e.g., Zone_1)")
    neighbor_queues: Optional[Dict[str, int]] = Field(None, description="Neighbor zone -> queue length")


@app.post("/edge/simulation", tags=["edge"])
async def edge_simulation(
    payload: EdgeSimulationRequest,
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """Simulate edge controller failover actions."""
    cabinets = getattr(app.state, 'edge_cabinets', {})
    cabinet = cabinets.get(payload.zone_id)
    if cabinet is None:
        raise HTTPException(status_code=404, detail=f"Unknown zone_id: {payload.zone_id}")

    response = {
        "zone_id": payload.zone_id,
        "action": payload.action,
    }

    if payload.action == "go_offline":
        result = cabinet.simulate_heartbeat_loss()
        response["result"] = result
    elif payload.action == "restore":
        result = cabinet.restore_heartbeat()
        response["result"] = result
    elif payload.action == "status":
        response["result"] = cabinet.get_status()
    else:
        raise HTTPException(status_code=422, detail="Invalid action. Use: go_offline, restore, status")

    if payload.neighbor_queues is not None:
        p2p = cabinet.compute_p2p_coordination(payload.neighbor_queues)
        response["p2p_coordination"] = p2p

    return response




from src.sumo_adapter import SUMOAdapter, SimulationResult
from src.config import SIMULATION_ENGINE, SUMO_BINARY_PATH, SUMO_NETWORK_FILE
sumo_adapter = SUMOAdapter()

@app.get("/simulation/sumo-status", tags=["simulation"])
@limiter.limit("20/minute")
def sumo_status(
    request: Request,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Return SUMO availability and configuration status.
    """
    available = sumo_adapter.is_available()
    return {
        "available": available,
        "engine": SIMULATION_ENGINE,
        "binary": SUMO_BINARY_PATH,
        "network_file": SUMO_NETWORK_FILE,
    }


@app.post("/simulation/run", tags=["simulation"])
@limiter.limit("10/minute")
def simulation_run(
    request: Request,
    payload: dict = Body(...),
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Run a traffic simulation (SUMO if available, otherwise static fallback).
    Body: {city, scenario: {zone_closures, speed_reductions, demand_shifts, event_override}, duration_minutes}
    """
    city = payload.get("city", "Riyadh")
    scenario = payload.get("scenario", {})
    duration_minutes = payload.get("duration_minutes", 60)

    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    # Validate scenario keys
    allowed_keys = {"zone_closures", "speed_reductions", "demand_shifts", "event_override"}
    for key in scenario.keys():
        if key not in allowed_keys:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid scenario key '{key}'. Allowed: {allowed_keys}"
            )

    # Add city to scenario for fallback
    scenario["city"] = city

    # Run simulation
    result: SimulationResult = sumo_adapter.run_simulation(scenario, duration_minutes)

    return {
        "engine": result.engine,
        "duration_minutes": result.duration_minutes,
        "run_time_seconds": round(result.run_time_seconds, 2),
        "total_delay_veh_hours": round(result.total_delay_veh_hours, 2),
        "zones": [
            {
                "zone": z,
                "avg_speed_kmh": round(result.avg_speeds.get(z, 0.0), 1),
                "queue_length_vehicles": round(result.queue_lengths.get(z, 0.0), 1),
                "throughput_vph": round(result.throughput_vph.get(z, 0.0), 1),
            }
            for z in result.zones
        ],
        "error": result.error,
    }




@app.get("/rl/agent-performance", tags=["rl"])
@limiter.limit("20/minute")
def rl_agent_performance(
    request: Request,
    auth: Dict = Depends(require_admin),
):
    """
    Return the latest PPO evaluation results versus the heuristic baseline.
    ADMIN only.
    """
    from src.rl_agent import load_latest_performance

    perf = load_latest_performance()
    if perf is None:
        return {
            "status": "no_evaluation",
            "message": "No PPO evaluation has been run yet.",
            "how_to_run": "Call evaluate_rl_agent() or POST /rl/evaluate",
        }
    return {"status": "ok", "performance": perf}


@app.post("/rl/evaluate", tags=["rl"])
@limiter.limit("5/minute")
def rl_evaluate(
    request: Request,
    n_episodes: int = 10,
    auth: Dict = Depends(require_admin),
):
    """
    Run a fresh PPO vs heuristic evaluation. ADMIN only.
    Requires a previously trained PPO model.
    """
    from src.rl_agent import evaluate_rl_agent

    try:
        result = evaluate_rl_agent(n_episodes=n_episodes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {e}")
    return {"status": "ok", "performance": result}


@app.post("/rl/recommend-timing/{zone}", tags=["rl"])
@limiter.limit("20/minute")
def rl_recommend_timing_endpoint(
    request: Request,
    zone: str,
    city: str = "Riyadh",
    auth: Dict = Depends(require_admin),
):
    """
    Use the trained PPO agent to recommend a timing action for a zone.
    EXPERIMENTAL â€” actuation requires ACTUATION_ENABLED=True and is
    routed through the PROMPT 121 interface. ADMIN only.
    """
    from src.rl_agent import rl_recommend_timing

    _assert_city_permitted(auth, city)

    try:
        result = rl_recommend_timing(zone=zone, city=city)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RL recommendation failed: {e}")
    return result





@app.get("/pipeline/hpo-history", tags=["pipeline"])
async def hpo_history(
    limit: int = 10,
    auth: Dict = Depends(require_admin),
):
    """
    Return the last N HPO runs from the Optuna SQLite database.
    Admin only.
    """
    import optuna
    from src.config import HPO_DB_PATH

    if not os.path.exists(HPO_DB_PATH):
        return {"hpo_runs": [], "total": 0}

    storage = f"sqlite:///{HPO_DB_PATH}"
    try:
        study = optuna.load_study(storage=storage, study_name=None)  # loads the latest study? Actually we need to list studies.
        # We need to get all studies. Better: use optuna.study.get_all_study_summaries
        summaries = optuna.get_all_study_summaries(storage)
        # Sort by start time descending
        summaries_sorted = sorted(summaries, key=lambda s: s.start_time, reverse=True)
        # Take limit
        summaries_sorted = summaries_sorted[:limit]
        results = []
        for s in summaries_sorted:
            results.append({
                "study_name": s.study_name,
                "n_trials": s.n_trials,
                "best_trial": {
                    "value": s.best_trial.value,
                    "params": s.best_trial.params,
                },
                "start_time": s.start_time.isoformat() if s.start_time else None,
            })
        return {"hpo_runs": results, "total": len(summaries)}
    except Exception as e:
        # If no study exists, return empty
        return {"hpo_runs": [], "total": 0, "error": str(e)}





# ===== Pareto-Optimal Multi-Criteria Routing =====

class ParetoRouteRequest(BaseModel):
    city: str = Field("Riyadh")
    origin_zone: str = Field(..., description="Starting zone")
    destination_zone: str = Field(..., description="Destination zone")
    time_weight: Optional[float] = Field(None, ge=0, le=1)
    emission_weight: Optional[float] = Field(None, ge=0, le=1)
    cost_weight: Optional[float] = Field(None, ge=0, le=1)
    emissions_weight: float = Field(
        EMISSIONS_ROUTING_WEIGHT, ge=0,
        description="PROMPT 079: penalises routes through zones with high aggregate CO2. Opt-in, default 0.0.",
    )

@app.post("/routing/pareto-recommendations", tags=["routing"])
@limiter.limit("20/minute")
async def pareto_recommendations(
    request: Request,
    payload: ParetoRouteRequest,
    auth: Dict = Depends(require_api_key),
):
    _assert_city_permitted(auth, payload.city)

    df = app.state.city_dfs.get(payload.city, app.state.df)
    if df is None:
        raise HTTPException(status_code=404, detail=f"City '{payload.city}' not found.")

    latest = df.sort_values('timestamp').groupby('zone').last().reset_index()
    congestion_map = {
        str(row['zone']): float(row['congestion_score'])
        for _, row in latest.iterrows()
    }

    if payload.origin_zone not in congestion_map:
        raise HTTPException(status_code=422, detail=f"Unknown origin_zone: {payload.origin_zone}")
    if payload.destination_zone not in congestion_map:
        raise HTTPException(status_code=422, detail=f"Unknown destination_zone: {payload.destination_zone}")

    weights = {}
    if payload.time_weight is not None:
        weights['time_weight'] = payload.time_weight
    if payload.emission_weight is not None:
        weights['emission_weight'] = payload.emission_weight
    if payload.cost_weight is not None:
        weights['cost_weight'] = payload.cost_weight

    if weights:
        total = sum(weights.values())
        if total != 0:
            weights = {k: v/total for k, v in weights.items()}

    zone_emissions_map = None
    if payload.emissions_weight > 0:
        from src.model import compute_equity_summary
        equity = compute_equity_summary(city=payload.city, days=7)
        zone_emissions_map = {
            z['zone']: z['total_co2_kg'] for z in equity.get('zones', [])
        }

    result = calculate_pareto_routes(
        origin_zone=payload.origin_zone,
        destination_zone=payload.destination_zone,
        congestion_map=congestion_map,
        weights=weights if weights else None,
        zone_emissions_map=zone_emissions_map,
        emissions_weight=payload.emissions_weight,
    )
    result['city'] = payload.city
    return result






# ===== Air Quality Index =====

@app.get("/environment/air-quality", tags=["environment"])
@limiter.limit("20/minute")
async def air_quality(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(require_api_key),
):
    """
    Estimate PM2.5 and NOx concentrations per zone.
    Uses live wind speed from WeatherAdapter and current traffic data.
    """
    _assert_city_permitted(auth, city)

    df = app.state.city_dfs.get(city, app.state.df)
    if df is None:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    # Fetch wind speed from WeatherAdapter
    try:
        weather_df = get_adapter("weather").fetch(city)
        wind_speed = float(weather_df.get('wind_speed', 10.0))
        weather_condition = str(weather_df.get('weather', 'clear'))
    except Exception:
        wind_speed = 10.0
        weather_condition = 'clear'

    # Get latest row per zone
    latest = df.sort_values('timestamp').groupby('zone').last().reset_index()

    results = []
    for _, row in latest.iterrows():
        vc = float(row.get('vehicle_count', 100))
        avg_speed = float(row.get('avg_speed', 60))
        weather = str(row.get('weather', weather_condition))

        aq = estimate_air_quality(
            vehicle_count=vc,
            avg_speed=avg_speed,
            wind_speed_kmh=wind_speed,
            weather=weather,
        )
        aq['zone'] = str(row['zone'])
        results.append(aq)

    # Sort worst to best by PM2.5 concentration
    results.sort(key=lambda x: x['pm25_concentration'], reverse=True)

    return {
        "city": city,
        "wind_speed_kmh": round(wind_speed, 1),
        "weather": weather_condition,
        "zones": results,
    }




# ===== Freight Geofencing =====

class FreightValidationRequest(BaseModel):
    zone: str = Field(..., description="Zone identifier")
    hour: int = Field(..., ge=0, le=23, description="Hour of day")
    vehicle_weight_tonnes: float = Field(..., gt=0, description="Vehicle weight in tonnes")
    is_weekend: int = Field(0, ge=0, le=1, description="Is weekend?")
    vehicle_id_hash: str = Field(..., min_length=8, description="Hashed vehicle identifier")


@app.post("/freight/validate", tags=["freight"])
@limiter.limit("20/minute")
async def validate_freight(
    request: Request,
    payload: FreightValidationRequest,
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Validate if a freight vehicle entry complies with zone restrictions.
    Returns compliance status or citation details.
    """
    result = validate_freight_entry(
        zone=payload.zone,
        hour=payload.hour,
        vehicle_weight_tonnes=payload.vehicle_weight_tonnes,
        is_weekend=payload.is_weekend,
        vehicle_id_hash=payload.vehicle_id_hash,
    )
    return result


@app.get("/citations/freight-infractions", tags=["citations"])
@limiter.limit("20/minute")
async def freight_infractions(
    request: Request,
    zone: Optional[str] = None,
    limit: int = 50,
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Return recent freight violations from the audit ledger.
    Filters by zone if provided, sorted newest first.
    """
    ledger = ViolationLedger()
    if not os.path.exists(ledger.path) or os.path.getsize(ledger.path) == 0:
        return {"infractions": [], "total": 0}

    with open(ledger.path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if zone:
        rows = [r for r in rows if r['zone'] == zone]

    rows.sort(key=lambda r: int(r['block_number']), reverse=True)
    rows = rows[:limit]

    return {"infractions": rows, "total": len(rows)}




# In app.py, near other freight endpoints
class FreightOptimisationRequest(BaseModel):
    city: str = Field("Riyadh")
    origin_zone: str = Field(..., description="Departure zone")
    destination_zone: str = Field(..., description="Arrival zone")
    vehicle_weight_tonnes: float = Field(..., gt=0, description="Vehicle weight in tonnes")
    preferred_date: Optional[str] = Field(None, description="ISO date (YYYY-MM-DD) to start from")
    horizon_hours: int = Field(48, ge=1, le=168, description="Look-ahead horizon in hours (max 168 / 7 days)")

@app.post("/freight/optimise-schedule", tags=["freight"])
@limiter.limit("20/minute")
def optimise_freight_schedule_endpoint(
    request: Request,
    payload: FreightOptimisationRequest,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"]))
):
    """
    Recommend optimal departure windows for freight vehicles.

    Returns top 3 windows over the next horizon (default 48 hours).
    Avoids geofenced restrictions, Friday prayer windows, high congestion, event peaks, and active construction zones.

    Role: OPERATOR or ADMIN. Rate limit: 20/min.
    """
    _assert_city_permitted(auth, payload.city)

    try:
        from src.model import optimise_freight_schedule
        result = optimise_freight_schedule(
            city=payload.city,
            origin_zone=payload.origin_zone,
            destination_zone=payload.destination_zone,
            vehicle_weight_tonnes=payload.vehicle_weight_tonnes,
            preferred_date=payload.preferred_date,
            horizon_hours=payload.horizon_hours,
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))




# =====  Evacuation Routing =====

class EvacuationRequest(BaseModel):
    city: str = Field("Riyadh")
    hazard_zones: List[str] = Field(..., description="List of zone IDs to evacuate")
    total_vehicles: int = Field(..., gt=0, description="Total number of vehicles fleeing")
EvacuationRequest.model_rebuild()

@app.post("/emergency/evacuate", tags=["emergency"])
@limiter.limit("10/minute")
async def emergency_evacuate(
    request: Request,
    payload: EvacuationRequest,
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Generate capacityâ€‘aware evacuation routes for multiple hazard zones.

    Requires OPERATOR or ADMIN role.
    Returns a plan with allocations, routes, clearance times, and corridor overload flags.
    """
    _assert_city_permitted(auth, payload.city)

    # Build congestion map from latest data
    df = app.state.city_dfs.get(payload.city)
    if df is None:
        raise HTTPException(status_code=404, detail=f"City '{payload.city}' not found.")

    latest = df.sort_values('timestamp').groupby('zone').last().reset_index()
    congestion_map = {str(row['zone']): float(row['congestion_score']) for _, row in latest.iterrows()}

    # Validate hazard zones exist
    for zone in payload.hazard_zones:
        if zone not in congestion_map:
            raise HTTPException(status_code=422, detail=f"Unknown hazard zone: {zone}")

    try:
        plan = calculate_evacuation_routes(
            hazard_zones=payload.hazard_zones,
            total_vehicles=payload.total_vehicles,
            congestion_map=congestion_map,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    plan['city'] = payload.city
    return plan




@app.get(METRICS_ENDPOINT, tags=["monitoring"])
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)




# ===== Demand-Responsive Transit (DRT) =====

@app.get("/transit/drt-status", tags=["transit"])
@limiter.limit("20/minute")
async def drt_status(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(['OPERATOR', 'ADMIN'])),
):
    """
    Return simulated DRT availability and queue status.
    """
    _assert_city_permitted(auth, city)

    df = app.state.city_dfs.get(city)
    if df is None:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    avg_congestion = float(df['congestion_score'].mean())
    available = max(1, int(10 - avg_congestion * 8))

    queue_status = {}
    for zone in DRT_ELIGIBLE_ZONES:
        zone_df = df[df['zone'] == zone]
        if not zone_df.empty:
            vc = float(zone_df['vehicle_count'].mean())
            q = int(vc * 0.05 + 2)
        else:
            q = 0
        queue_status[zone] = {'queue_length': q, 'estimated_wait_mins': min(5 + q, DRT_MAX_WAIT_MINS)}

    return {
        "city": city,
        "available_shuttles": available,
        "eligible_zones": DRT_ELIGIBLE_ZONES,
        "queue_status": queue_status,
        "shuttle_capacity": DRT_SHUTTLE_CAPACITY,
    }


class DRTRequest(BaseModel):
    origin_zone: str = Field(..., description="Pickup zone")
    destination_zone: str = Field(..., description="Dropoff zone")
    passenger_count: int = Field(1, ge=1, le=DRT_SHUTTLE_CAPACITY)
    city: str = Field("Riyadh")


@app.post("/transit/request-shuttle", tags=["transit"])
@limiter.limit("20/minute")
async def request_shuttle(
    request: Request,
    payload: DRTRequest,
    auth: Dict = Depends(require_api_key),
):
    """
    Request a DRT shuttle. The allocator groups requests with similar destinations.
    """
    _assert_city_permitted(auth, payload.city)

    df = app.state.city_dfs.get(payload.city)
    if df is None:
        raise HTTPException(status_code=404, detail=f"City '{payload.city}' not found.")

    zones = set(df['zone'].unique())
    if payload.origin_zone not in zones:
        raise HTTPException(status_code=422, detail=f"Unknown origin_zone: {payload.origin_zone}")
    if payload.destination_zone not in zones:
        raise HTTPException(status_code=422, detail=f"Unknown destination_zone: {payload.destination_zone}")

    # ---- Initialise state attributes if missing ----
    if not hasattr(app.state, 'drt_pending_requests'):
        app.state.drt_pending_requests = []
    if not hasattr(app.state, 'last_drt_allocation'):
        app.state.last_drt_allocation = {}

    # ---- Add request to pending queue ----
    app.state.drt_pending_requests.append({
        'origin_zone': payload.origin_zone,
        'destination_zone': payload.destination_zone,
        'passengers': payload.passenger_count,
    })

    # ---- Compute available shuttles ----
    avg_congestion = float(df['congestion_score'].mean())
    available = max(1, int(10 - avg_congestion * 8))

    # ---- Build congestion map ----
    latest = df.sort_values('timestamp').groupby('zone').last().reset_index()
    congestion_map = {str(row['zone']): float(row['congestion_score']) for _, row in latest.iterrows()}

    # ---- Allocate â€“ this defines `result` ----
    allocator = DRTAllocator()
    result = allocator.allocate(
        requests=app.state.drt_pending_requests,
        available_shuttles=available,
        congestion_map=congestion_map,
    )

    # ---- Store result (now defined) ----
    app.state.last_drt_allocation[payload.city] = result

    # ---- Clear pending requests ----
    app.state.drt_pending_requests = []

    return {
        "city": payload.city,
        **result,
    }

@app.get("/equity/summary", tags=["equity"])
@limiter.limit("20/minute")
async def equity_summary(
    request: Request,
    city: str = "Riyadh",
    days: int = 30,
    auth: Dict = Depends(require_admin),
):
    """
    Return a per-zone equity summary for toll revenue, CO2 emissions,
    and freight citations over the trailing N days.

    Includes a correlational emissions-delta flag for Pareto-optimal routes.
    """
    from src.model import compute_equity_summary
    result = compute_equity_summary(city=city, days=days)
    return result




@cached(expire=CACHE_TTL_INCIDENTS)
@app.get("/incidents/active", tags=["incidents"])
@limiter.limit("20/minute")
def incidents_active(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Return all currently detected incidents across all zones for a city,
    sorted by severity descending (Critical first).
 
    Runs detect_incidents() live against the latest city DataFrame â€”
    no caching, always reflects current conditions.
 
    Each incident entry includes: zone, severity, speed_drop_pct,
    volume_change_pct, confidence, recommended_action, clearance_mins,
    and timestamp.
 
    Returns an empty list (not 404) when no incidents are detected.
    Rate limit: 20 req/min per IP. Role: OPERATOR or ADMIN.
    """
    _assert_city_permitted(auth, city)
 
    df = app.state.city_dfs.get(city, app.state.df)
    zones = df["zone"].unique() if "zone" in df.columns else []
 
    active = []
    for zone in zones:
        result = detect_incidents(df, zone, tracker=app.state.escalation_tracker)
        if result["incident_detected"]:
            active.append(result)
 
    # Sort Critical â†’ Major â†’ Moderate â†’ Minor
    active.sort(
        key=lambda x: _SEVERITY_ORDER.get(x.get("severity", "Minor"), 0),
        reverse=True,
    )
 
    return {
        "city": city,
        "total_incidents": len(active),
        "incidents": active,
        "timestamp": datetime.now().isoformat(),
    }
 
 
@app.get("/incidents/history", tags=["incidents"])
@limiter.limit("20/minute")
def incidents_history(
    request: Request,
    city: str = "Riyadh",
    hours: int = 24,
    zone: Optional[str] = None,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Return historical incidents from incidents_log.csv for the past N hours.
 
    Filters by city (required) and optionally by zone. Results are sorted
    newest first. Returns an empty list when the log doesn't exist yet.
 
    Parameters:
      city  â€” Target city (default Riyadh).
      hours â€” Look-back window in hours (default 24).
      zone  â€” Optional zone filter (e.g. Zone_1).
 
    Rate limit: 20 req/min per IP. Role: OPERATOR or ADMIN.
    """
    _assert_city_permitted(auth, city)
 
    log_path = INCIDENTS_LOG_PATH
 
    if not os.path.exists(log_path):
        return {
            "city": city,
            "hours": hours,
            "zone_filter": zone,
            "total_incidents": 0,
            "incidents": [],
            "note": "No incidents logged yet.",
        }
 
    log_df = pd.read_csv(log_path, engine="python", on_bad_lines="skip") 
    # --- Time filter ---
    if "timestamp" in log_df.columns:
        log_df["timestamp"] = pd.to_datetime(log_df["timestamp"], errors="coerce")
        cutoff = pd.Timestamp.now() - pd.Timedelta(hours=hours)
        log_df = log_df[log_df["timestamp"] >= cutoff]
 
    # --- City filter ---
    if "city" in log_df.columns:
        log_df = log_df[log_df["city"] == city]
 
    # --- Zone filter (optional) ---
    if zone and "zone" in log_df.columns:
        log_df = log_df[log_df["zone"] == zone]
 
    # Newest first
    if "timestamp" in log_df.columns:
        log_df = log_df.sort_values("timestamp", ascending=False)
 
    records = log_df.to_dict(orient="records")
    # Convert Timestamp objects to strings for JSON serialisation
    for r in records:
        if hasattr(r.get("timestamp"), "isoformat"):
            r["timestamp"] = r["timestamp"].isoformat()
 
    return {
        "city": city,
        "hours": hours,
        "zone_filter": zone,
        "total_incidents": len(records),
        "incidents": records,
    }



@app.get("/incidents/investigate/{incident_id}", tags=["incidents"])
@limiter.limit("10/minute")
def investigate_incident(
    request: Request,
    incident_id: int,
    city: str = "Riyadh",
    auth: Dict = Depends(require_admin),
):
    """
    Full forensic timeline for a past incident. ADMIN only.

    Returns JSON timeline and generates a markdown report in /reports/.
    """
    from src.model import reconstruct_incident_timeline

    try:
        timeline = reconstruct_incident_timeline(incident_id, city)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    # Save the markdown report
    os.makedirs("reports", exist_ok=True)
    report_path = f"reports/INCIDENT_REPORT_{incident_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(timeline["report_markdown"])

    return {
        "incident_id": incident_id,
        "city": city,
        "report_path": report_path,
        "timeline": timeline,
    }



@app.get("/incidents/escalated")
@limiter.limit("20/minute")
def get_escalated_incidents(request: Request, _=Depends(require_api_key)):
    tracker = getattr(app.state, "escalation_tracker", None)
    if tracker is None:
        return []
    return tracker.get_escalated_incidents()






from src.digital_twin import DigitalTwinState, create_twin

# ---- Digital Twin Management ----
MAX_TWINS_PER_CITY = 10

@app.post("/twin/create", tags=["twin"])
@limiter.limit("10/minute")
def twin_create(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Create a named twin snapshot from the current city state.
    Returns twin_id and metadata.
    Limit: 10 twins per city (oldest evicted).
    Role: OPERATOR or ADMIN.
    """
    _assert_city_permitted(auth, city)

    if city not in app.state.city_dfs:
        raise HTTPException(status_code=404, detail=f"City '{city}' not found.")

    twin_id, twin = create_twin(city, app.state)
    return {
        "twin_id": twin_id,
        "city": twin.city,
        "timestamp": twin.timestamp,
        "zone_count": twin.to_dict()["zone_count"],
    }


@app.get("/twin/list", tags=["twin"])
@limiter.limit("20/minute")
def twin_list(
    request: Request,
    city: str = "Riyadh",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    List all digital twins for a city (metadata only).
    Role: OPERATOR or ADMIN.
    """
    _assert_city_permitted(auth, city)

    twins = getattr(app.state, "digital_twins", {})
    city_twins = {tid: twin for tid, twin in twins.items() if twin.city == city}

    return {
        "city": city,
        "total": len(city_twins),
        "twins": [
            {
                "twin_id": tid,
                "created_at": twin.timestamp,
                "zone_count": twin.to_dict()["zone_count"],
                "row_count": twin.to_dict()["row_count"],
                "avg_congestion": twin.to_dict()["summary"]["avg_congestion"],
            }
            for tid, twin in city_twins.items()
        ]
    }


@app.delete("/twin/{twin_id}", tags=["twin"])
def twin_delete(
    twin_id: str,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Delete a digital twin by its ID.
    Role: OPERATOR or ADMIN.
    """
    twins = getattr(app.state, "digital_twins", {})
    if twin_id not in twins:
        raise HTTPException(status_code=404, detail=f"Twin '{twin_id}' not found.")

    del twins[twin_id]
    return {"status": "deleted", "twin_id": twin_id}




from src.digital_twin import run_what_if_on_twin, compare_twins

class WhatIfRequest(BaseModel):
    scenario: dict = Field(..., description="Scenario dict with zone_closures, speed_reductions, demand_shifts, event_override")
    hours_ahead: int = Field(3, ge=1, le=6, description="Forecast horizon in hours")


@app.post("/twin/{twin_id}/what-if", tags=["twin"])
@limiter.limit("10/minute")
def twin_what_if(
    request: Request,
    twin_id: str,
    payload: WhatIfRequest,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    twins = getattr(app.state, "digital_twins", {})
    if twin_id not in twins:
        raise HTTPException(status_code=404, detail=f"Twin '{twin_id}' not found.")
    twin = twins[twin_id]
    _assert_city_permitted(auth, twin.city)

    try:
        result = run_what_if_on_twin(twin, payload.scenario, payload.hours_ahead, app_state=app.state)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"What-if failed: {str(e)}")
    

class CompareTwinsRequest(BaseModel):
    twin_a_id: str = Field(..., description="First twin ID")
    twin_b_id: str = Field(..., description="Second twin ID")


@app.post("/twin/compare", tags=["twin"])
@limiter.limit("10/minute")
def twin_compare(
    request: Request,
    payload: CompareTwinsRequest,
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Compare two digital twins (same city) and return perâ€‘zone congestion deltas.
    Role: OPERATOR or ADMIN.
    """
    twins = getattr(app.state, "digital_twins", {})
    if payload.twin_a_id not in twins:
        raise HTTPException(status_code=404, detail=f"Twin '{payload.twin_a_id}' not found.")
    if payload.twin_b_id not in twins:
        raise HTTPException(status_code=404, detail=f"Twin '{payload.twin_b_id}' not found.")

    twin_a = twins[payload.twin_a_id]
    twin_b = twins[payload.twin_b_id]

    # Check city scope
    if twin_a.city != twin_b.city:
        raise HTTPException(status_code=400, detail="Twins must be from the same city.")

    _assert_city_permitted(auth, twin_a.city)

    try:
        result = compare_twins(twin_a, twin_b)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Comparison failed: {str(e)}")





# ---------------------------------------------------------------------------
 
@app.get("/hajj/readiness-report", tags=["hajj"])
def hajj_readiness_report(
    phase: str = "peak",
    year: int = 2026,
    auth: Dict = Depends(require_admin),
):
    """
    Run the Hajj 2026 compound-stress readiness simulation and return the full report.
 
    - **phase**: 'inbound' | 'peak' | 'outbound'  (default: peak)
    - **year**: Hajj year (default 2026)
    - **role**: ADMIN only
    """
    from src.hajj_simulation import generate_hajj_peak_scenario, run_hajj_readiness_test
 
    try:
        scenario = generate_hajj_peak_scenario(year=year, phase=phase)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
 
    report = run_hajj_readiness_test(scenario)
 
    return {
        "scenario_id"        : report.scenario_id,
        "phases_tested"      : report.phases_tested,
        "test_pass"          : report.test_pass,
        "failure_reasons"    : report.failure_reasons,
        "alerts_fired"       : report.alerts_fired,
        "incidents_detected" : report.incidents_detected,
        "signals_recommended": report.signals_recommended,
        "max_cascade_depth"  : report.max_cascade_depth,
        "bottleneck_zones"   : report.bottleneck_zones,
        "generated_at_utc"   : report.generated_at_utc,
        "zone_results": [
            {
                "zone_id"              : z.zone_id,
                "city"                 : z.city,
                "congestion_score"     : z.congestion_score,
                "congestion_level"     : z.congestion_level,
                "utilisation_pct"      : z.utilisation_pct,
                "alert_fired"          : z.alert_fired,
                "incident_detected"    : z.incident_result.get("incident_detected"),
                "incident_severity"    : z.incident_result.get("severity"),
                "cascade_depth"        : z.cascade_depth,
                "signal_recommendation": z.signal_recommendation,
            }
            for z in report.zone_results
        ],
    }

 





# ===== PROMPT 138 â€” paste before @app.websocket("/ws/live/{city}") =====

@app.get("/hajj/playbook", tags=["hajj"])
def hajj_playbook(
    incident_type: str,
    severity: str = "critical",
    phase: str = "peak",
    format: str = "json",
    auth: Dict = Depends(role_required(["OPERATOR", "ADMIN"])),
):
    """
    Return a Saudi-calibrated Hajj incident response playbook.

    - **incident_type**: crowd_crush_risk | mass_vehicle_breakdown | sandstorm_onset | medical_emergency_convoy
    - **severity**: minor | moderate | critical
    - **phase**: inbound | peak | outbound
    - **format**: json (default) | html
    - **role**: OPERATOR or ADMIN
    """
    from src.model import generate_hajj_playbook

    try:
        playbook = generate_hajj_playbook(
            incident_type=incident_type,
            severity=severity,
            phase=phase,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if format == "html":
        rows = "".join(
            f"<tr><td>{a['step']}</td><td>{a['action']}</td>"
            f"<td>{a['responsible_party']}</td><td>{a['time_limit_minutes']} min</td>"
            f"<td>{'âš ï¸ Prayer hold' if a.get('prayer_time_hold') else 'â€”'}</td></tr>"
            for a in playbook["actions"]
        )
        html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>Hajj Playbook â€” {incident_type}</title>
<style>
  body{{font-family:Arial,sans-serif;background:#0a0a0a;color:#e0e0e0;padding:2rem}}
  h1{{color:#f0a500}}h2{{color:#00bcd4}}
  table{{width:100%;border-collapse:collapse;margin-top:1rem}}
  th{{background:#1a1a2e;color:#00bcd4;padding:8px;text-align:left}}
  td{{padding:8px;border-bottom:1px solid #333}}
  .meta{{color:#aaa;font-size:0.9rem;margin-bottom:1rem}}
  .warn{{color:#f0a500}}
</style></head>
<body>
<h1>Hajj Incident Response Playbook</h1>
<h2>{incident_type.replace("_"," ").title()} â€” {severity.upper()} â€” Phase: {phase}</h2>
<p class="meta">{playbook['phase_note']}<br>
Estimated resolution: <strong>{playbook['estimated_resolution_minutes']} min</strong> |
Prayer constrained: <strong class="warn">{'Yes' if playbook['prayer_constrained'] else 'No'}</strong></p>
<table>
<tr><th>#</th><th>Action</th><th>Responsible Party</th><th>Time Limit</th><th>Prayer Hold</th></tr>
{rows}
</table>
</body></html>"""
        from fastapi.responses import HTMLResponse
        return HTMLResponse(content=html)

    return playbook 






# ---------------------------------------------------------------------------
# WebSocket â€” real-time zone congestion streaming
# ---------------------------------------------------------------------------

from fastapi import WebSocket, WebSocketDisconnect
import asyncio

@app.websocket("/ws/live/{city}")
async def ws_live(websocket: WebSocket, city: str, api_key: str = ""):
    # --- Auth ---
    auth_info = _resolve_api_key(api_key)
    if not auth_info:
        await websocket.close(code=1008)
        return

    if auth_info['role'].upper() not in ['OPERATOR', 'ADMIN']:
        await websocket.close(code=1008)
        return

    await websocket.accept()

    try:
        while True:
            snapshot = _build_city_snapshot(city)
            await websocket.send_json(snapshot)
            await asyncio.sleep(30)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


def _resolve_api_key(key: str) -> Optional[Dict]:
    """
    Validate a raw key string against the configured key registry,
    the SQLite auth DB, or the master API_KEY.

    Returns the auth info dict {key, role, city_scope} if valid,
    otherwise None.
    """
    if not key:
        return None

    # 1. Multi-tenant registry (from lifespan)
    if hasattr(app.state, "key_registry") and app.state.key_registry:
        if key in app.state.key_registry:
            return {
                'key': key,
                'role': app.state.key_registry[key].get('role', 'READ_ONLY'),
                'city_scope': app.state.key_registry[key].get('city_scope', '*')
            }

    # 2. SQLite auth.db (via validate_key)
    auth_info = validate_key(key)
    if auth_info:
        return {
            'key': key,
            'role': auth_info['role'],
            'city_scope': auth_info['city_scope']
        }

    # 3. Single master key fallback
    if key == API_KEY:
        return {
            'key': key,
            'role': 'ADMIN',
            'city_scope': '*'
        }

    return None


def _build_city_snapshot(city: str) -> dict:
    """
    Build a current congestion snapshot for all zones in a city.

    Uses app.state.city_dfs if available (PROMPT 016 multi-city),
    falls back to app.state.df filtered by city.
    """
    from datetime import datetime
    from src.model import congestion_level, compute_accident_risk

    try:
        if hasattr(app.state, "city_dfs") and city in app.state.city_dfs:
            df = app.state.city_dfs[city]
        else:
            df = app.state.df[app.state.df["city"] == city]

        if df.empty:
            return {
                "city": city,
                "timestamp": datetime.now().isoformat(),
                "error": f"No data for city: {city}",
                "zones": [],
            }

        latest = (
            df.sort_values("timestamp")
            .groupby("zone")
            .last()
            .reset_index()
        )

        zones = []
        for _, row in latest.iterrows():
            score = float(row.get("congestion_score", 0.0))
            level = congestion_level(score)
            weather = str(row.get("weather", "clear"))
            hour = int(row.get("hour", 0))
            vehicle_count = float(row.get("vehicle_count", 0))
            avg_speed = float(row.get("avg_speed", 60))
            road_type = str(row.get("road_type", "arterial"))
            is_weekend = int(row.get("is_weekend", 0))
            rush_hour = int(row.get("rush_hour", 0))

            risk_result = compute_accident_risk(
                congestion_score=score,
                weather=weather,
                hour=hour,
                is_weekend=is_weekend,
                rush_hour=rush_hour,
            )

            anomaly_flag = int(row.get("anomaly_flag", 0)) if "anomaly_flag" in row else 0

            zones.append({
                "zone": str(row["zone"]),
                "congestion_score": round(score, 4),
                "congestion_level": level,
                "risk_score": risk_result.get("risk_score", 0.0),
                "risk_level": risk_result.get("risk_level", "Safe"),
                "anomaly_flag": anomaly_flag,
                "vehicle_count": round(vehicle_count, 0),
                "avg_speed": round(avg_speed, 1),
                "weather": weather,
                "hour": hour,
            })

        return {
            "city": city,
            "timestamp": datetime.now().isoformat(),
            "zone_count": len(zones),
            "zones": zones,
        }

    except Exception as e:
        return {
            "city": city,
            "timestamp": datetime.now().isoformat(),
            "error": str(e),
            "zones": [],
        }
    



