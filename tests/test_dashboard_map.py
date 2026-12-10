"""
Contract tests for the GeoJSON endpoint that feeds the Live Map.

MapLibre GL JS depends on /export/geojson returning a valid GeoJSON
FeatureCollection with Point geometry. If this contract breaks, the
map breaks silently in the browser (empty tile layer, no console error
the user would notice). These tests catch that break before it reaches
production.
"""
from fastapi.testclient import TestClient
from app import app


def test_geojson_endpoint_returns_feature_collection():
    """The endpoint must return a valid GeoJSON FeatureCollection."""
    from src.auth import create_key
    key = create_key("ADMIN", city_scope="all")

    with TestClient(app) as client:
        resp = client.get(
            "/export/geojson?city=Riyadh",
            headers={"X-API-Key": key},
        )

    assert resp.status_code == 200, (
        f"Endpoint returned {resp.status_code}: {resp.text[:200]}"
    )

    payload = resp.json()
    assert payload.get("type") == "FeatureCollection", (
        f"Expected FeatureCollection, got {payload.get('type')}"
    )
    assert "features" in payload
    assert isinstance(payload["features"], list)
    assert len(payload["features"]) > 0, "FeatureCollection is empty"


def test_geojson_features_are_points_with_congestion_props():
    """
    Each feature must be Point geometry with the properties the map
    popup reads: zone, congestion_level, congestion_score, vehicle_count,
    avg_speed.
    """
    from src.auth import create_key
    key = create_key("ADMIN", city_scope="all")

    with TestClient(app) as client:
        resp = client.get(
            "/export/geojson?city=Riyadh",
            headers={"X-API-Key": key},
        )

    payload = resp.json()
    required_props = {
        "zone", "congestion_level", "congestion_score",
        "vehicle_count", "avg_speed",
    }

    for i, feature in enumerate(payload["features"]):
        assert feature["geometry"]["type"] == "Point", (
            f"Feature {i} ({feature.get('properties', {}).get('zone', '?')}): "
            f"expected Point geometry, got {feature['geometry']['type']}. "
            f"MapLibre circle layer requires Point features."
        )
        coords = feature["geometry"]["coordinates"]
        assert len(coords) == 2, f"Feature {i}: expected [lon, lat], got {coords}"

        props = feature["properties"]
        missing = required_props - set(props.keys())
        assert not missing, (
            f"Feature {i} ({props.get('zone', '?')}): "
            f"missing properties {missing}"
        )

        assert props["congestion_level"] in (
            "Low", "Moderate", "High", "Critical"
        ), (
            f"Feature {i}: unknown congestion_level '{props['congestion_level']}'"
        )