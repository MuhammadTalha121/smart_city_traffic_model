# Deployment Readiness Assessment

Last updated: full-stack integration test.

## Integration Test Results

Four end-to-end workflows tested by `tests/test_full_integration.py`.

| Workflow | What it exercises | Status |
|----------|-------------------|--------|
| Hajj peak | scenario generator -> readiness test -> advisory -> briefing | See pytest log |
| Construction detour | create zone -> diversion endpoint -> freight conflict | See pytest log |
| Incident escalation | speed collapse -> detect -> tracker -> escalate -> preemption | See pytest log |
| Sustainability | emissions calc -> snapshot -> report -> 2030 KPI | See pytest log |

Exact pass/skip/fail per test appears in `pytest_full_integration.log`.
If a workflow step depends on a missing function, the test skips with a
specific reason naming that dependency — not a generic skip.

## Known Gaps

1. **Cascade congestion prediction is not implemented.** The
   `predict_cascade` function does not exist in `src/model.py`. The
   design called for it. Consequence: the Hajj readiness workflow
   cannot propagate congestion forecasts across adjacent zones. The
   integration test skips this step with the reason "predict_cascade
   missing."

2. **All four workflows use synthetic data.** No workflow has been
   validated against real Riyadh sensor feeds. The adapter interface
   is ready (`RealSensorAdapter`), but no feed is configured.

3. **`generate_diversion_advisory` lives in `construction.py`, not
   `model.py`.** The original design implied `model.py`. The function
   is at `construction.py:236`. Callers should import from
   `construction.py`. This is not a bug — it is a location change that
   consumers need to know about.

4. **The freight optimizer's construction conflict detection is
   time-window based.** If a construction zone spans all 24 hours, the
   optimizer returns no valid windows and sets
   `construction_conflict=True` with empty `recommendations`. The
   integration test uses a narrow window (08:00-10:00) so valid
   off-window hours exist. Real construction sites should be modelled
   with their actual hours, not 24-hour spans, to preserve freight
   scheduling options.

5. **`get_active_construction` accepts a `timestamp` parameter but
   does not use it.** The function signature at `src/construction.py:155`
   promises timestamp-based filtering, but the loop over zones only
   checks `zone.is_active`, which uses `datetime.now()` internally.
   Consequence: a caller asking "what construction is active at 09:00
   tomorrow?" gets back "what construction is active right now."
   The `timestamp` parameter is dead code in the current implementation.
   Not exposed through the API (`/construction/zones` does not accept a
   timestamp parameter), so no user-facing bug today — but it is a
   latent trap for anyone who calls the function directly.

6. **`add_construction_zone` returns a dict, `delete_construction_zone`
   expects a string.** The add function returns the full record
   (`{id, zone, road_name, ...}`), but the delete function takes only
   the UUID. Callers must extract `result["id"]` before deleting.
   Silent failure mode: passing the dict directly to delete raises
   `TypeError`, which is swallowed if wrapped in try/except. The
   integration test now uses the correct extraction.

## Prerequisites for a Pilot Deployment

- **Real sensor integration.** The adapter interface exists. Requires
  `REAL_SENSOR_ENDPOINTS` in `.env` pointing at a real feed. None
  configured.
- **Calibration against real traffic counts.** The calibration
  framework exists (`src/calibration.py`). Requires a CSV of real
  counts. None available.
- **Operator training.** Training mode is functional. No operator has
  been trained on it yet.

## Recommended Pilot Scope

Single-zone shadow-mode pilot on Zone_2 (not Hajj-locked, has metro
access, moderate traffic):

1. Connect one loop detector or camera count to Zone_2.
2. Run the full system in shadow mode for 30 days — recommendations
   generated, no signals changed.
3. Compare model predictions to actual counts via the calibration
   framework.
4. If calibration error stays under 20% over the 30-day window,
   promote to active recommendation mode.
5. Signal actuation stays disabled (`ACTUATION_ENABLED=False`)
   throughout the pilot. The system recommends; operators decide.

## Post-Deployment Monitoring Plan

- **Weekly:** rerun `tests/test_full_integration.py`. All four
  workflows must still pass.
- **Weekly:** check `pipeline_log.csv` for drift score trend.
- **Monthly:** rerun `tests/test_saudi_calendar_invariants.py` if any
  Hijri or Ramadan parameter has been updated.
- **Monthly:** query `GET /security/audit-log` for unexpected
  injection-guard rejections.
- **Quarterly:** regenerate `PDPL_COMPLIANCE_REPORT.md`.

## Test Suite Baseline

- 629 tests before the integration suite.
- 4 integration tests added.
- Expected total after: 633 tests (some may skip if cascade prediction
  is confirmed missing).

See the pytest log for exact pass/skip/fail at time of run.

## What the System Can Do

Every capability below has a named test or endpoint. Nothing here is
aspirational.

- Predict congestion with uncertainty bands via quantile XGBoost.
  Test: `test_quantile_p50_close_to_point_estimate`.
- Explain predictions via SHAP, in English and Arabic.
  Test: `test_arabic_feature_label_cover_all_shap_features`.
- Detect incidents from speed collapse.
  Test: `test_incident_detected_on_sudden_speed_collapse`.
- Escalate unconfirmed incidents.
  Test: `test_incident_escalated_after_clearance_timeout`.
- Produce preemption plans for emergency vehicles.
  Test: `test_automated_preemption_corridor`.
- Reject unsafe signal plans via safety gate and injection guard.
  Test: `test_injection_rejected_outside_valid_range`.
- Compute heat stress via WBGT.
  Test: `test_heat_stress_extreme_above_35_wbgt`.
- Plan multi-modal journeys.
  Test: `test_journey_planner_returns_all_modes_for_metro_zones`.
- Export anonymised data with PDPL validation.
  Test: `test_export_pdpl_validated_before_release`.
- Report Vision 2030 KPIs with explicit data-source labelling.
  Test: `test_kpi_fatality_reduction_calculated_from_incidents`.
- Act under Hajj lockdown constraints.
  Test: `test_no_toll_on_hajj_pilgrimage_routes`.

## What the System Cannot Yet Do

- **Cascade congestion prediction.** Not implemented (gap 1 above).
- **Real-time sensor ingestion.** Interface exists, feed does not.
- **Calibrated toll elasticity.** Calibration falls back to the
  default `-0.35` on synthetic data due to circularity between proxy
  price and demand. See `calibrate_toll_elasticity()` docstring for
  the reasoning.
- **Physical signal actuation.** Disabled by default. Enabling
  requires an explicit production config decision and a safety
  sign-off. No such sign-off exists.
- **Ground-truth validation.** Every workflow above runs on synthetic
  data. Real-world accuracy is unmeasured.
- **Edge prediction at sub-5ms latency.** Measured p50 is 11.75 ms.
  Adequate for edge cabinet use (predictions every 60s or 15min); not
  adequate for continuous inference.






  ## Retrospective — Gap Closure

Evidence-based status of every gap identified.

| Gap identified | Status | Evidence |
|----------------|--------|----------|
| Signal actuation interface | Resolved | `src/signal_controller.py` — `NTCIPStubController`, safety gate, feedback loop. Tests: `test_signal_controller.py::test_actuation_logged_on_success` |
| Dynamic simulation (SUMO) | Partial | `src/sumo_adapter.py` falls back to static simulator when SUMO unavailable. `test_sumo_adapter_falls_back_when_sumo_unavailable` |
| Construction zone modelling | Resolved | `src/construction.py` + `/construction/zones` endpoints. Integration test exercises create -> query -> diversion -> delete |
| Load testing | Resolved | `tests/load/locustfile.py`. Not run in CI — manual only |
| Horizontal scaling | Partial | Redis caching implemented with graceful fallback. CSV logs remain a blocker for true horizontal scaling (documented in SCALING_GUIDE) |
| RL environment | Resolved | `src/rl_environment.py` — OpenAI Gym-compatible. Tests: `test_rl_environment.py` (6 tests) |
| PPO training | Resolved (offline) | `src/rl_agent.py` — trains, evaluates. Integration with live actuation disabled by `ACTUATION_ENABLED=False` |
| Emergency preemption | Resolved | `generate_preemption_plan()` in `src/model.py`. Integration test verifies corridor generation |
| Citizen portal | Resolved | `templates/public_portal.html` + `/public/*` endpoints (5 endpoints, bilingual) |
| Probabilistic forecasts | Resolved | Quantile XGBoost P10/P50/P90. `predict_with_uncertainty()` |
| Arabic explainability | Resolved | `SHAP_FEATURE_NAMES_AR` covers all features. Test: `test_arabic_feature_label_cover_all_shap_features` |
| Vision 2030 KPIs | Resolved with honesty guard | `/kpi/vision-2030`. Fatality KPI returns null. Test: `test_kpi_fatality_reduction_calculated_from_incidents` |
| Standards compliance (DATEX II, SIRI, GTFS-RT) | Partial | Export endpoints exist. Schema validation runs but the export format is JSON, not XML/protobuf — documented as XFAIL with specific reason |
| Disaster recovery | Resolved | `scripts/backup.sh`, `scripts/restore.sh`, `DISASTER_RECOVERY.md` |
| Cascade congestion prediction | **Open** | `predict_cascade` does not exist in `src/model.py`. Integration test skips cascade step with named reason |
| Real sensor ingestion | **Open** | Adapter interface exists (`RealSensorAdapter`). No feed configured |
| Calibrated toll elasticity | **Partial** | `calibrate_toll_elasticity()` falls back to `-0.35` default on synthetic data due to circularity between proxy price and demand. Test: `test_elasticity_negative` — passing, but returns default not calibrated value |

## Pilot Scope — Refined

Based on the retrospective above, the recommended pilot scope is narrower than initially drafted.

**In scope for a pilot:**

- Single-zone shadow deployment on Zone_2
- Congestion prediction with confidence bands (quantile XGBoost)
- SHAP explainability in English and Arabic
- Incident detection from speed collapse
- Escalation tracker and preemption planning (recommendation only, not actuation)
- Construction zone awareness
- Vision 2030 KPI reporting with honesty guards

**Out of scope for a pilot:**

- Cascade congestion prediction (not implemented)
- Any signal actuation (`ACTUATION_ENABLED=False` throughout)
- Toll elasticity pricing (falls back to default on synthetic data)
- Real-time sensor ingestion (interface ready, no feed)
- Standards-compliant DATEX II / SIRI / GTFS-RT XML output (partial — JSON only)

## Operator Training Checklist

For a pilot, operators need to be trained on these specific workflows:

1. **Reading the operator briefing.** Load `/dashboard`, scroll to "Operator Briefing", switch between EN and AR. The briefing explains the current prediction in plain language — this is the primary interface.
2. **Reading the SHAP breakdown.** Click "SHAP Explanation" after running a prediction. Three factors, direction, magnitude. This is how the model justifies itself.
3. **Reviewing a simulated incident.** Run the training mode, inject an incident, walk through the escalation flow.
4. **Reading Vision 2030 KPIs.** Note that fatality reduction returns null — the training should explain why. Operators need to be able to explain to a supervisor why the number is blank.
5. **Reviewing the security audit log.** `/security/audit-log` shows injection guard rejections, IDS blocks, unconfirmed actuations. Operator should know what each status means.
6. **Acknowledging the limits.** The system reports confidence bands, not point estimates. Operators must understand: a wide band means don't trust the number, look at the factors instead.

## Post-Pilot Success Criteria

The pilot succeeds if:

- Calibration error over 30 days stays under 20% (measured against real sensor data)
- Zero false "safe" predictions for zones where a real incident occurred (safety-critical)
- Operator feedback reports the briefing as useful (survey, not a metric)
- No P0 security incidents in the audit log
- Fatality KPI remains null throughout (no fabricated data)

The pilot fails if any of the following occur:

- Calibration error exceeds 30%
- Any incident occurs that the system predicted as "Low" congestion
- Operator disables the system after week 1 (signals a usability failure)
- Any injection-guard rejection is traced to a legitimate operator workflow (signals the guard is too strict)