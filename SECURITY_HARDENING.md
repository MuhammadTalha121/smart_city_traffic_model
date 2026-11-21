# Security Hardening — Cyber-Physical Threat Model

Documents the security controls protecting the system against
signal timing injection, sensor spoofing, and API credential abuse.

---

## Threat Model

### Threat 1 — Signal Timing Injection
**Attack:** An attacker who has compromised an ADMIN API key submits a
timing plan that is technically safe (cycle 30–180s) but that would cause
gridlock or a safety incident.

**Controls:**
- `ACTUATION_ENABLED=False` by default — no command reaches transport
  without explicit production config.
- `ActuationSafetyGate` rejects cycle lengths outside [30, 180] s.
- `ActuationSafetyGate.check_with_injection_guard()` compares the submitted
  green phase against the ML recommendation for the zone at the current
  hour. If deviation exceeds **20%**, the request is rejected unless a
  non-empty `justification` field is provided.
- With justification, the plan is accepted but `ml_deviation_pct` and
  `justification` are written to `signal_commands_log.csv` and surfaced
  at `GET /security/audit-log`.
- Per-zone cooldown of `ACTUATION_COOLDOWN_SECONDS = 60` prevents rapid
  repeated actuations (oscillation attack).
- Zones in `HAJJ_LOCKDOWN_ZONES` are blocked entirely.

**Residual risk:** An attacker with justification capability (i.e., an
ADMIN who also writes the justification string) can still deviate. The
control converts silent override into audited override — it does not
prevent a determined insider. That is the correct tradeoff: signal
override is a legitimate capability that must remain available.

### Threat 2 — Sensor Spoofing
**Attack:** A compromised or spoofed sensor reports physically impossible
or statistically implausible values, corrupting downstream predictions.

**Controls (`src/ids.py`):**
- `IDS_MAX_SPEED_KMPH = 180` — rejects impossible speeds.
- `IDS_MAX_VEHICLE_COUNT = 500` — rejects impossible volumes.
- `IDS_ZERO_TRAFFIC_SUSPECT_HOURS = [7, 8, 9, 17, 18, 19]` — flags
  zero traffic during rush hours on weekdays.
- `IDS_NEIGHBORHOOD_VARIANCE_STD = 3.5` — flags readings more than 3.5
  standard deviations from the zone historical mean.

**Note on 3.5σ vs 3.0σ:** The chain document specified a
"3σ gate." This system uses 3.5σ. The 3.5σ threshold produces a
false-positive rate of roughly 0.05%, versus 0.3% for 3.0σ. In a public
alert system, alert fatigue from false positives is a real operational
cost. 3.5σ was chosen to balance detection sensitivity against
operational noise. **Operators who want tighter detection can change
`IDS_NEIGHBORHOOD_VARIANCE_STD` in `src/config.py` to 3.0**, accepting
approximately 6× more false positives.

### Threat 3 — Credential Abuse
**Attack:** Stolen or brute-forced API keys used to access privileged
endpoints.

**Controls:**
- RBAC via `role_required([...])` on every privileged endpoint.
- Rate limiting via `@limiter.limit(...)` on every endpoint.
- Per-zone cooldown on `/signals/actuate` limits damage from a compromised
  ADMIN key.
- Every API call logged to `usage_log.csv` with `api_key_hash` (first 8
  chars only — never the full key).

---

## Audit Trail

`GET /security/audit-log` (ADMIN only) aggregates:
- Signal actuation rejections, errors, and unconfirmed commands from
  `signal_commands_log.csv`.
- IDS-blocked and suspicious readings from `ids_log.csv`.

Individual logs remain the ground truth. The endpoint is a convenience
view; forensics should always be run against the underlying CSVs.

---

## Known Limitations

1. **Injection guard relies on the ML recommendation being trustworthy.**
   If the ML itself is compromised, the guard is meaningless. The ML is
   protected only by code review, not by cryptographic signing.

2. **`justification` is a text field, not a signature.** An ADMIN who
   writes "emergency" can override any deviation. There is no separate
   approval workflow. In a production deployment, this should require a
   second ADMIN to co-sign.

3. **Rate limiting is per-process.** If the app scales horizontally
   without a shared Redis , cooldown enforcement is per
   worker, not per cluster.

4. **No SIEM integration.** Audit events are logged locally. A production
   deployment should ship them to a centralized SIEM (Splunk, Elastic,
   etc.) for correlation across other city infrastructure.

---

## Testing

Run `pytest tests/test_security_hardening.py -v` before every production
deployment. All four tests must pass.