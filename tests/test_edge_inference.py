"""
Edge inference bundle tests.
"""
import os
import tempfile

import pytest


def test_edge_export_and_load_roundtrip():
    """
    Export a bundle from the live app, load it in a fresh EdgePredictor,
    and confirm predict_local produces a valid score in [0, 1].
    """
    from fastapi.testclient import TestClient
    from app import app
    from src.edge_inference import EdgePredictor, export_for_edge

    with tempfile.TemporaryDirectory() as tmp:
        bundle_path = os.path.join(tmp, "test_bundle.joblib")

        with TestClient(app):
            model = app.state.model
            feature_cols = app.state.feature_cols
            export_for_edge(model, feature_cols, bundle_path)

        assert os.path.exists(bundle_path)
        assert os.path.getsize(bundle_path) > 0

        predictor = EdgePredictor(bundle_path)
        score = predictor.predict_local(
            zone="Zone_1", hour=8, vehicle_count=320, avg_speed=35,
            weather="clear", road_type="highway",
        )

    assert 0.0 <= score <= 1.0, f"Score {score} outside [0, 1]"


def test_edge_predictor_matches_model_predict():
    """
    Core invariant: EdgePredictor.predict_local must equal what the raw
    model.predict() returns for the same X_row. This proves the edge
    path is not silently transforming features differently from the
    server path.

    NOT a comparison to /predict — /predict may apply additional logic
    (formula-based predict_single). This test compares to model.predict,
    which is the invariant that must hold.
    """
    from fastapi.testclient import TestClient
    from app import app
    from src.edge_inference import EdgePredictor, export_for_edge
    from src.model import WEATHER_ENCODING, ROAD_ENCODING, ZONE_ENCODING, DAY_ENCODING
    from datetime import datetime
    import numpy as np
    import pandas as pd

    with tempfile.TemporaryDirectory() as tmp:
        bundle_path = os.path.join(tmp, "test_bundle.joblib")

        with TestClient(app):
            model = app.state.model
            feature_cols = app.state.feature_cols
            export_for_edge(model, feature_cols, bundle_path)

            # Build X_row exactly the way generate_operator_briefing does
            row = {
                "vehicle_count": 320,
                "avg_speed": 35,
                "hour": 8,
                "rush_hour": 0,
                "is_weekend": 0,
                "is_late_night": 0,
                "event": 0,
                "hour_multiplier": 1.0,
                "weather": WEATHER_ENCODING.get("clear", 0),
                "road_type": ROAD_ENCODING.get("highway", 0),
                "zone": ZONE_ENCODING.get("Zone_1", 0),
                "day_of_week": DAY_ENCODING.get(datetime.now().strftime("%A"), 0),
                "vehicle_count_lag_1h": 320,
                "vehicle_count_lag_2h": 320,
                "congestion_lag_1h": 0.0,
                "rolling_mean_3h": 320,
                "rolling_std_3h": 0.0,
                "adjacent_congestion_lag_1h": 0.0,
                "adjacent_vehicle_count_lag_1h": 320,
                "adjacent_congestion_lag_2h": 0.0,
                "adjacent_vehicle_count_lag_2h": 320,
            }
            X_row = pd.DataFrame([row])[feature_cols]
            raw_model = model["model"] if isinstance(model, dict) and "model" in model else model
            expected = float(np.clip(raw_model.predict(X_row)[0], 0.0, 1.0))

        predictor = EdgePredictor(bundle_path)
        actual = predictor.predict_local(
            zone="Zone_1", hour=8, vehicle_count=320, avg_speed=35,
            weather="clear", road_type="highway",
        )

    assert abs(actual - expected) < 1e-6, (
        f"Edge predictor {actual} differs from model.predict {expected}. "
        f"Feature engineering diverged between paths."
    )


def test_edge_bundle_loadable():
    """
    The exported bundle is a single .joblib file that can be loaded by
    a fresh process with no app.state, no lifespan, no network.
    """
    from fastapi.testclient import TestClient
    from app import app
    from src.edge_inference import EdgePredictor, export_for_edge

    with tempfile.TemporaryDirectory() as tmp:
        bundle_path = os.path.join(tmp, "test_bundle.joblib")

        with TestClient(app):
            export_for_edge(app.state.model, app.state.feature_cols, bundle_path)

        # Load in isolation — no TestClient context
        predictor = EdgePredictor(bundle_path)
        assert predictor.feature_cols
        assert predictor.encodings
        assert predictor.metadata.get("exported_at")
        assert predictor.metadata.get("schema_version") == "1.0"





def test_edge_predictor_deterministic_with_fixed_day():
    """
    Two calls with identical explicit inputs (including day_of_week) must
    produce identical scores. This is the determinism property that makes
    the edge predictor usable for historical replay.
    """
    from fastapi.testclient import TestClient
    from app import app
    from src.edge_inference import EdgePredictor, export_for_edge
    import tempfile, os

    with tempfile.TemporaryDirectory() as tmp:
        bundle_path = os.path.join(tmp, "test_bundle.joblib")

        with TestClient(app):
            export_for_edge(app.state.model, app.state.feature_cols, bundle_path)

        predictor = EdgePredictor(bundle_path)

        score_1 = predictor.predict_local(
            zone="Zone_1", hour=8, vehicle_count=320, avg_speed=35,
            weather="clear", road_type="highway", day_of_week=2,
        )
        score_2 = predictor.predict_local(
            zone="Zone_1", hour=8, vehicle_count=320, avg_speed=35,
            weather="clear", road_type="highway", day_of_week=2,
        )

    assert score_1 == score_2, (
        f"Same inputs must produce same score. Got {score_1} vs {score_2}"
    )