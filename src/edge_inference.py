from __future__ import annotations
"""
Edge Inference Module.

Self-contained prediction bundle for running the congestion model without
FastAPI, without app.state, and without network. Intended for the Hajj
peak scenario where the central API may be unreachable but intersection
cabinets must still produce predictions from their last known state.

A bundle is a single .joblib file containing:
  - the trained model (XGBoost or raw joblib object)
  - feature_cols list (so inference does not need app.state.feature_cols)
  - encoding dicts (weather, road, zone, day)
  - metadata (export time, model type, feature count)

Usage as a library:
    from src.edge_inference import EdgePredictor
    predictor = EdgePredictor("edge_bundle.joblib")
    score = predictor.predict_local(
        zone="Zone_1", hour=8, vehicle_count=320, avg_speed=35,
        weather="sandstorm", road_type="highway",
    )

Usage as a CLI:
    python -m src.edge_inference --export --output edge_bundle.joblib
    python -m src.edge_inference --benchmark --bundle edge_bundle.joblib
    python -m src.edge_inference --predict --bundle edge_bundle.joblib \
        --zone Zone_1 --hour 8 --vehicle_count 320 --avg_speed 35 \
        --weather sandstorm --road_type highway
"""

import argparse
import os
import time
from datetime import datetime
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd


class EdgePredictor:
    """
    Standalone prediction loader. Does not import src.model or src.data â€”
    the bundle carries everything needed for inference.
    """

    def __init__(self, bundle_path: str):
        if not os.path.exists(bundle_path):
            raise FileNotFoundError(f"Edge bundle not found: {bundle_path}")

        bundle = joblib.load(bundle_path)

        # Handle both raw model and {"model": ..., "r2": ...} dict forms
        if isinstance(bundle, dict) and "model" in bundle:
            self.model = bundle["model"]
            self.feature_cols = bundle.get("feature_cols", [])
            self.encodings = bundle.get("encodings", {})
            self.metadata = bundle.get("metadata", {})
        else:
            # Very old bundle â€” raw model only
            self.model = bundle
            self.feature_cols = []
            self.encodings = {}
            self.metadata = {}

        if not self.feature_cols:
            raise ValueError(
                "Edge bundle is missing 'feature_cols' â€” cannot predict. "
                "Re-export using export_for_edge()."
            )

    def predict_local(
        self,
        zone: str,
        hour: int,
        vehicle_count: float,
        avg_speed: float,
        weather: str,
        road_type: str,
        rush_hour: int = 0,
        is_weekend: int = 0,
        is_late_night: int = 0,
        event: int = 0,
        hour_multiplier: float = 1.0,
        day_of_week: Optional[int] = None,
    ) -> float:
        """
        Single local prediction. Returns congestion_score in [0, 1].

        day_of_week : optional int 0â€“6. If None, falls back to today's
        weekday from datetime.now(). Providing this explicitly makes
        the prediction deterministic and suitable for historical replay.

        Feature engineering matches src.model.generate_operator_briefing's
        X_row construction so results are comparable to the API path.
        """
        enc_weather = self.encodings.get("weather", {})
        enc_road = self.encodings.get("road", {})
        enc_zone = self.encodings.get("zone", {})
        enc_day = self.encodings.get("day", {})

        if day_of_week is None:
            day_of_week = enc_day.get(datetime.now().strftime("%A"), 0)

        row = {
            "vehicle_count": vehicle_count,
            "avg_speed": avg_speed,
            "hour": hour,
            "rush_hour": rush_hour,
            "is_weekend": is_weekend,
            "is_late_night": is_late_night,
            "event": event,
            "hour_multiplier": hour_multiplier,
            "weather": enc_weather.get(weather, 0),
            "road_type": enc_road.get(road_type, 0),
            "zone": enc_zone.get(zone, 0),
            "day_of_week": day_of_week,
            "vehicle_count_lag_1h": vehicle_count,
            "vehicle_count_lag_2h": vehicle_count,
            "congestion_lag_1h": 0.0,
            "rolling_mean_3h": vehicle_count,
            "rolling_std_3h": 0.0,
            "adjacent_congestion_lag_1h": 0.0,
            "adjacent_vehicle_count_lag_1h": vehicle_count,
            "adjacent_congestion_lag_2h": 0.0,
            "adjacent_vehicle_count_lag_2h": vehicle_count,
        }

        X_row = pd.DataFrame([row])
        # Preserve only the feature columns the bundle was exported with
        for col in self.feature_cols:
            if col not in X_row.columns:
                X_row[col] = 0
        X_row = X_row[self.feature_cols]

        score = float(self.model.predict(X_row)[0])
        return float(np.clip(score, 0.0, 1.0))


def export_for_edge(
    model_or_bundle,
    feature_cols: list,
    output_path: str,
    metadata_extra: Optional[Dict] = None,
) -> str:
    """
    Build a portable .joblib bundle from a trained model.

    Parameters
    ----------
    model_or_bundle : XGBoost model OR {"model": ...} dict.
    feature_cols    : List of feature names as used at training time.
    output_path     : Destination .joblib path.
    metadata_extra  : Optional dict merged into the bundle metadata.

    Returns the output path.
    """
    from src.model import WEATHER_ENCODING, ROAD_ENCODING, ZONE_ENCODING, DAY_ENCODING

    if isinstance(model_or_bundle, dict) and "model" in model_or_bundle:
        model = model_or_bundle["model"]
    else:
        model = model_or_bundle

    metadata = {
        "exported_at": datetime.now().isoformat(),
        "feature_count": len(feature_cols),
        "model_type": type(model).__name__,
        "schema_version": "1.0",
    }
    if metadata_extra:
        metadata.update(metadata_extra)

    bundle = {
        "model": model,
        "feature_cols": list(feature_cols),
        "encodings": {
            "weather": dict(WEATHER_ENCODING),
            "road": dict(ROAD_ENCODING),
            "zone": dict(ZONE_ENCODING),
            "day": dict(DAY_ENCODING),
        },
        "metadata": metadata,
    }

    joblib.dump(bundle, output_path)
    return output_path


def run_benchmark(bundle_path: str, n_predictions: int = 1000) -> dict:
    """
    Measure inference latency for a loaded bundle.

    Returns {n_predictions, p50_ms, p95_ms, p99_ms, min_ms, max_ms, mean_ms}.
    No warm-up is discarded â€” the first call includes lazy imports in the
    measurement, which is the honest cold-start number.
    """
    predictor = EdgePredictor(bundle_path)

    latencies = []
    for _ in range(n_predictions):
        t0 = time.perf_counter()
        predictor.predict_local(
            zone="Zone_1",
            hour=8,
            vehicle_count=320,
            avg_speed=35,
            weather="clear",
            road_type="highway",
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)

    latencies.sort()
    return {
        "n_predictions": n_predictions,
        "p50_ms": round(latencies[len(latencies) // 2], 2),
        "p95_ms": round(latencies[int(len(latencies) * 0.95)], 2),
        "p99_ms": round(latencies[int(len(latencies) * 0.99)], 2),
        "min_ms": round(latencies[0], 2),
        "max_ms": round(latencies[-1], 2),
        "mean_ms": round(sum(latencies) / len(latencies), 2),
    }


def _export_from_running_app(output_path: str) -> str:
    """
    Load the FastAPI app, extract the model + feature_cols, export.

    DEV-TIME ONLY. This function requires fastapi and httpx, which are
    not part of the edge runtime dependency set. If you are on an edge
    device, do not call this â€” export on a development machine and
    copy the resulting .joblib. The --export CLI mode will raise a
    clear ImportError if these are missing.
    """
    try:
        from fastapi.testclient import TestClient
    except ImportError as e:
        raise ImportError(
            "--export requires fastapi and httpx (dev dependencies). "
            "Export on a development machine, then copy the bundle to the edge device. "
            f"Missing: {e}"
        ) from e

    from app import app

    with TestClient(app):
        model = app.state.model
        feature_cols = app.state.feature_cols

    return export_for_edge(
        model_or_bundle=model,
        feature_cols=feature_cols,
        output_path=output_path,
        metadata_extra={"source": "app.state.model", "exported_from": "lifespan"},
    )


def _export_from_disk(model_path: str, output_path: str) -> str:
    """
    Export a bundle from a model.joblib file on disk, without starting
    the FastAPI app. Requires only joblib, xgboost, pandas, numpy.

    Note: this does not know the feature_cols used at training time.
    If the model.joblib is a {"model": ..., "r2": ...} dict, the
    bundle will fall back to an empty feature_cols list and refuse to
    load. Use --export instead, which pulls from app.state.feature_cols.
    """
    import joblib
    bundle = joblib.load(model_path)
    if isinstance(bundle, dict) and "model" in bundle:
        raise NotImplementedError(
            f"{model_path} is a model bundle without feature_cols metadata. "
            f"Use --export (which reads from app.state.feature_cols) instead."
        )
    raise NotImplementedError(
        f"{model_path} is a raw model file without feature_cols metadata. "
        f"Use --export (which reads from app.state.feature_cols) instead."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Edge inference CLI")
    parser.add_argument("--export", action="store_true",
                        help="Export bundle from running app")
    parser.add_argument("--export-from-model", action="store_true",
                        help="Export from a model path without starting the app "
                             "(not yet implemented â€” use --export for now)")
    parser.add_argument("--model-path", type=str, default="model.joblib",
                        help="Model path for --export-from-model")
    parser.add_argument("--benchmark", action="store_true",
                        help="Benchmark a bundle")
    parser.add_argument("--predict", action="store_true",
                        help="Single prediction")
    parser.add_argument("--bundle", type=str, default="edge_bundle.joblib")
    parser.add_argument("--output", type=str, default="edge_bundle.joblib")
    parser.add_argument("--n-predictions", type=int, default=1000)
    parser.add_argument("--zone", type=str, default="Zone_1")
    parser.add_argument("--hour", type=int, default=8)
    parser.add_argument("--vehicle_count", type=float, default=320.0)
    parser.add_argument("--avg_speed", type=float, default=35.0)
    parser.add_argument("--weather", type=str, default="clear")
    parser.add_argument("--road_type", type=str, default="highway")
    args = parser.parse_args()

    if args.export:
        path = _export_from_running_app(args.output)
        print(f"[Edge] Bundle exported to {path}")
        print(f"[Edge] Size: {os.path.getsize(path) / 1024:.1f} KB")
    elif args.export_from_model:
        try:
            path = _export_from_disk(args.model_path, args.output)
            print(f"[Edge] Bundle exported to {path}")
            print(f"[Edge] Size: {os.path.getsize(path) / 1024:.1f} KB")
        except NotImplementedError as e:
            raise SystemExit(str(e))
    elif args.benchmark:
        result = run_benchmark(args.bundle, args.n_predictions)
        print(f"[Edge] Benchmark ({result['n_predictions']} predictions):")
        print(f"  p50: {result['p50_ms']} ms")
        print(f"  p95: {result['p95_ms']} ms")
        print(f"  p99: {result['p99_ms']} ms")
        print(f"  max: {result['max_ms']} ms")
    elif args.predict:
        predictor = EdgePredictor(args.bundle)
        score = predictor.predict_local(
            zone=args.zone,
            hour=args.hour,
            vehicle_count=args.vehicle_count,
            avg_speed=args.avg_speed,
            weather=args.weather,
            road_type=args.road_type,
        )
        print(f"[Edge] Congestion score: {score:.4f}")
    else:
        parser.print_help()