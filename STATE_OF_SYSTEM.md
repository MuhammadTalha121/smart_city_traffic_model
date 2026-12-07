# State of the System — Post-Integration Snapshot

Audience: engineers inheriting the project, reviewers assessing scope, stakeholders evaluating readiness.

Principle: every claim is backed by a named function, endpoint, or test. No aspirational phrasing.

---

## Architecture

| Layer | Implementation |
|-------|---------------|
| API server | FastAPI (`app.py`) |
| ML core | `src/model.py` |
| Config | `src/config.py` |
| Pipeline | `src/pipeline.py` |
| Adapters | `src/adapters.py` — weather, OSM, mock, real sensor |
| Auth | `src/auth.py` — JWT + RBAC (VIEWER/OPERATOR/ADMIN/AGENCY) |
| Federated | `src/federated.py` |
| IDS | `src/ids.py` |
| Ledger | `src/ledger.py` |
| Sensor registry | `src/sensor_registry.py` |
| Digital twin | `src/digital_twin.py` |
| GNN | `src/gnn_model.py` |
| Calibration | `src/calibration.py` |
| Simulator | `src/simulator.py` |
| DRT | `src/drt.py` |
| Edge inference | `src/edge_inference.py` |
| GTFS-RT export | `src/gtfs_rt_export.py` |
| Reporter | `src/reporter.py` |
| Dashboard | `dashboard.html` (custom HTML/JS) + `templates/public_portal.html` (citizen-facing) |
| Deployment | Local, Docker-ready, Railway-compatible |

## Data Layer

- **Synthetic generation** — `generate_traffic_data()` per city, Saudi-calibrated parameters
- **Prayer time integration** — Friday 12-13 drop, daily prayer suppression
- **Ramadan schedule** — `RAMADAN_PROGRESSION_FACTOR`, week-aware demand
- **Hajj crowd gradient** — `HAJJ_CROWD_DENSITY_GRADIENT` with zone-specific multipliers
- **Sandstorm severity** — first-class weather category (0.60 speed multiplier)
- **Weather adapter** — Open-Meteo live fetch + 3-hour nowcast
- **OSM adapter** — OpenStreetMap road geometry
- **Real sensor adapter** — interface present, no feed configured
- **Sensor schema registry** — `sensor_registry.json`, `/sensors/register`
- **Calibration framework** — `src/calibration.py`, falls back to default when real data absent
- **Data quality gate** — staleness check, IDS spoof detection

## Prediction Models

### Primary — XGBoost
- Multi-zone, multi-horizon forecasting (1h, 4h, 24h)
- SHAP explainability on every prediction
- Lag features (15m, 30m, 60m) per zone
- Cross-zone lag features (adjacent zone congestion and vehicle count)
- Saudi-calibrated inputs: prayer effect, sandstorm severity, Ramadan factor, Hajj density

### Probabilistic — Quantile XGBoost
- P10 / P50 / P90 confidence bands
- `predict_with_uncertainty()` — horizon-scaled bands
- Guard: if `predict_cascade` were required, this would not work. It isn't required.

### GNN — Parallel
- `src/gnn_model.py`, `train_gnn()`
- Graph edges from `ZONE_ADJACENCY`
- `/predict/gnn` endpoint with delta vs XGBoost
- Runs in shadow, not promoted to production decision path

### Cascade — Not Implemented
- `predict_cascade` does not exist
- Hajj readiness workflow skips the cascade propagation step
- Documented in `DEPLOYMENT_READINESS.md` known gaps

## Anomaly & Incident Detection

- `detect_anomalies()` — volume spikes, 4 severity levels
- `detect_incidents()` — speed collapse, distinct from anomalies
- `estimate_incident_clearance_time()` — weather and road-type aware
- `IncidentEscalationTracker` — registers, escalates, produces preemption plans at Critical
- All incident events logged to `incidents_log.csv` (unified schema with `status` column)

## Traffic Control

- `compute_signal_timing()` — static cycle based on congestion level
- `compute_adaptive_signal_timing()` — SCOOT-style queue and spillback adjustment
- `optimize_corridor_timing()` — green wave with sequential offsets
- `calculate_dynamic_toll()` — congestion-responsive pricing
- `check_toll_ceiling()` — daily circuit breaker at 120 SAR
- `recommend_toll_rate()` — Hajj-route exemption, event pricing, off-peak discount
- **No physical actuation** — `ACTUATION_ENABLED=False` by default, safety-gated

## Safety

- `compute_accident_risk()` — weather, hour, road type
- `compute_pedestrian_risk()` — road type, time-of-day, weather
- `compute_multimodal_index()` — vehicle + DRT + pedestrian composite
- `predict_cascade()` — **not implemented**
- `generate_preemption_plan()` — emergency vehicle corridor
- `check_incident_alerts()` — fires Moderate+ severity incidents to operator webhook
- `calculate_heat_stress_index()` — WBGT approximation with documented limitations

## Freight & Logistics

- Geofenced restrictions — weight, hours per zone
- Delivery window enforcement — citation ledger (`src/ledger.py`)
- `optimise_freight_schedule()` — top 3 windows, avoids construction and prayer
- `generate_diversion_advisory()` in `construction.py` — alternate route for active construction

## Multi-Modal Transport

- GTFS-RT export — `/export/gtfs-rt`
- Multi-modal congestion index — `/mobility/multimodal-status`
- Pedestrian flow — `MockPedestrianFlowAdapter`, `/mobility/pedestrian-flow`
- Journey planner — `plan_journey()`, `/public/journey-plan` with precision flags

## Federated Learning

- Cross-city aggregation — `/federated/distribute`
- Differential privacy — `add_dp_noise()`, Laplace noise on model weights
- Actual multi-city deployment: not live. Aggregation logic is simulation-ready

## Digital Twin

- `src/digital_twin.py` — immutable state snapshots
- `/twin/create`, `/twin/{id}/what-if`, `/twin/{id}/compare`
- Static state; no real-time sensor feed

## Security & Compliance

- JWT authentication, RBAC
- Rate limiting per endpoint
- IDS — anomaly flagging on sensor readings
- Audit ledger — hash-chained violation log
- PDPL compliance report — `/reports/pdpl-audit`
- Injection guard on signal actuation — deviation >20% from ML requires justification

## Data Export

- DATEX II (JSON-shaped, not XML — XFAIL with reason)
- SIRI (JSON-shaped, not XML — XFAIL with reason)
- GTFS-RT (JSON, not protobuf — XFAIL with reason)
- GeoJSON zone export
- CSV citizen export
- Data marketplace — PDPL-validated, 15-minute minimum aggregation

## Dashboard

- Operator dashboard at `/dashboard` — live predictions, SHAP, briefing panel, forecasts
- Citizen portal at `/portal` — zone status, incidents, parking, journey planner, bilingual
- Training mode tab for operator rehearsal
- No physical hardware integration

## Edge Deployment

- `src/edge_inference.py` — standalone bundle, no FastAPI dependency
- Measured: p50=11.75ms, p95=15.69ms, p99=23.57ms
- Bundle size: 485.7 KB
- Not signed (known limitation)

## Deployment State

| Item | Status |
|------|--------|
| Runtime | Local (Windows dev machine) |
| Deployment target | Docker + Railway-compatible |
| CI/CD | pytest suite, manual runs |
| Cloud | Not deployed |
| Database | None (CSV logs, JSON stores) |
| Message queue | `threading.Queue` (not Kafka) |

## Known Gaps (Carried Forward)

1. **Cascade congestion prediction** — not implemented
2. **Real sensor feed** — interface exists, no data
3. **Calibrated toll elasticity** — falls back to default on synthetic data
4. **Physical signal actuation** — disabled, no safety sign-off
5. **Ground-truth validation** — all workflows on synthetic data
6. **Standards-compliant XML/protobuf** — exports are JSON-shaped
7. **Edge latency** — 11-24ms, not sub-5ms (pandas overhead)
8. **`get_active_construction` timestamp parameter** — accepted but ignored
9. **`add_construction_zone` return type** — dict, not string; callers must extract `["id"]`
10. **No signed edge bundle** — tampered bundle loads without complaint

---

*This snapshot reflects the system after full-stack integration testing. Every capability above is implemented; every gap above is genuine and unresolved.*