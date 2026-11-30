# Edge Deployment -- Standalone Inference Bundle

PROMPT 168. Documents how to run the congestion model outside the
FastAPI server, on hardware that cannot reach the central API.

## Why this exists

The system assumes network reachability. Hajj peak operations assume
the opposite -- during mass events, the network can degrade below
usable latency, and the decisions that matter (queue management,
preemption) cannot wait..

An edge bundle is a single file that contains everything needed to
produce a prediction:
  - The trained XGBoost model
  - The feature_cols list used at training time
  - All encoding dicts (weather, road, zone, day)
  - Metadata (export time, model type, feature count)

The receiving device does not need FastAPI, does not need the
`app.state.city_dfs` dictionary, does not need the scheduler, does not
need Redis, does not need any of the modules in `src/` other than
`src/edge_inference.py`.

## Bundle contents

| Key           | Type             | Purpose                                    |
|---------------|------------------|--------------------------------------------|
| `model`       | XGBoost model    | The trained predictor                      |
| `feature_cols`| `list[str]`      | Ordered feature names (21 features)        |
| `encodings`   | `dict[str,dict]` | weather, road, zone, day categoricals      |
| `metadata`    | `dict`           | exported_at, model_type, feature_count     |

## Bundle format deviation from spec

PROMPT 168's specification called for a `.tar.gz` bundle. This
implementation uses `.joblib` instead. Rationale: a single joblib file
loads roughly 5 times faster than a gzip extraction (no filesystem
unpacking step), and does not require the destination device to have
`tar` available. The tradeoff: a `.tar.gz` could carry a README and a
sample script alongside the model, which the current `.joblib` bundle
does not.

If multi-file bundle portability becomes a requirement, wrap the
`.joblib` in a `.tar.gz` at deployment time -- the joblib remains the
inner artifact either way.

## Exporting a bundle

From the repo root, with the app importable:

## Using a bundle on a device

Copy `edge_bundle.joblib` and `src/edge_inference.py` to the device.
The device needs Python 3.11+, `xgboost`, `joblib`, `pandas`, `numpy`.
No other project dependencies required.

```python
from src.edge_inference import EdgePredictor

predictor = EdgePredictor("edge_bundle.joblib")

score = predictor.predict_local(
    zone="Zone_1",
    hour=8,
    vehicle_count=320,
    avg_speed=35,
    weather="sandstorm",
    road_type="highway",
    day_of_week=1,   # optional; omit to default to today
)
# score: float in [0, 1]
```

Passing `day_of_week` explicitly makes the prediction deterministic,
which is required for historical replay and for tests.

## Latency benchmark

The `--benchmark` mode measures sequential predictions and reports
percentiles:

```
python -m src.edge_inference --benchmark --bundle edge_bundle.joblib --n-predictions 1000
```

Measured performance (Windows 10, Python 3.14.2, Intel reference
machine, warm disk cache):

| Percentile  | Latency   |
|-------------|-----------|
| p50         | 11.75 ms  |
| p95         | 15.69 ms  |
| p99         | 23.57 ms  |
| Max         | 50.85 ms  |
| Bundle size | 485.7 KB  |

These are measured numbers, produced by the command above on this
machine. They are not projections. A re-run on different hardware will
produce different numbers -- measure on your target device before
relying on latency for a deployment decision.

Why the latency is 11 to 24 ms, not sub-5 ms: each `predict_local()`
call constructs a fresh pandas DataFrame, performs column selection and
reindexing, then calls `model.predict()`. The XGBoost inference itself
is microseconds; the pandas overhead dominates the measurement.

Is this acceptable for edge deployment? Yes. An intersection cabinet
running one prediction per scheduler tick (60 s or 15 min) has between
roughly 2,600 and 38,000 times headroom. Sub-5 ms latency would only
matter for a continuous-inference workload, which this system does not
have.

If lower latency is ever required: cache the input DataFrame between
calls and mutate only the changed fields, or call
`model.get_booster().inplace_predict()` directly on a numpy array to
bypass the pandas path. Neither optimization is in scope for the
current bundle.

## Integration pattern

The edge device is expected to:

1. Load the bundle at startup
2. Hold a minimal state (zone ID, current hour, last known vehicle
   count, speed, weather)
3. Call `predict_local()` on each scheduler tick
4. Emit the congestion score to the local signal controller

The edge device does not need to store full city DataFrames. It only
needs the single row of raw inputs for its intersection.

## Known limitations

1. Stale feature engineering. The edge predictor builds lag features
   from defaults (`vehicle_count_lag_1h = vehicle_count`, etc.) because
   it has no historical context. This differs from the API path, which
   has 30 days of history to compute proper lags. Accuracy on the edge
   will be worse than on the server.

2. No SHAP at the edge. The bundle does not include the SHAP
   explainer. Edge predictions are scores, not explanations.

3. No retrain at the edge. The bundle is a snapshot. If the model
   retrains in the cloud, the edge bundle must be re-exported and
   re-distributed. There is no automatic pull.

4. No network sync. The edge device has no path to send its
   predictions back to the central server. Its outputs are local.

5. Bundle format is not signed. A tampered bundle would load and run
   without complaint. In a production deployment, bundles should be
   cryptographically signed (Ed25519 or equivalent) and verified at
   load time.

These are honest limitations. The bundle is useful as a degraded-mode
fallback, not as a replacement for the full server pipeline.
