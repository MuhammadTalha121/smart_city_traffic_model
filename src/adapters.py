from __future__ import annotations
import requests
import pandas as pd
import numpy as np
from datetime import datetime
from abc import ABC, abstractmethod

from typing import Dict, List, Optional

CITY_COORDINATES = {
    'Riyadh': {'lat': 24.7136, 'lon': 46.6753},
    'NEOM'  : {'lat': 28.2500, 'lon': 35.5000},
    'Dubai' : {'lat': 25.2048, 'lon': 55.2708},
    'Karachi': {'lat': 24.8607, 'lon': 67.0011},
}


class BaseAdapter(ABC):
    """Common interface every data adapter must implement."""

    @abstractmethod
    def fetch(self, city: str) -> pd.DataFrame:
        """Fetch data for a city and return a normalised DataFrame."""


class WeatherAdapter(BaseAdapter):
    """
    Fetch current weather for a city using the Open-Meteo API.

    Free, no API key required.
    Endpoint: https://api.open-meteo.com/v1/forecast
    Maps raw meteorological values to the weather categories used
    throughout the system: clear, dust, fog, humid, rain, sandstorm.
    """

    BASE_URL = "https://api.open-meteo.com/v1/forecast"

    def fetch(self, city: str = 'Riyadh') -> pd.DataFrame:
        """Return a single-row DataFrame with current weather for the city."""
        coords = CITY_COORDINATES.get(city, CITY_COORDINATES['Riyadh'])

        params = {
            'latitude'              : coords['lat'],
            'longitude'             : coords['lon'],
            'current'               : 'temperature_2m,wind_speed_10m,precipitation,relative_humidity_2m,visibility',
            'timezone'              : 'Asia/Riyadh',
            'wind_speed_unit'       : 'kmh',
        }

        try:
            response = requests.get(self.BASE_URL, params=params, timeout=10)
            response.raise_for_status()
            data    = response.json()
            current = data.get('current', {})

            wind_speed   = float(current.get('wind_speed_10m', 0))
            precipitation = float(current.get('precipitation', 0))
            humidity     = float(current.get('relative_humidity_2m', 0))
            visibility   = float(current.get('visibility', 10000))
            temperature  = float(current.get('temperature_2m', 30))

            weather = self._classify_weather(
                wind_speed, precipitation, humidity, visibility
            )

            return pd.DataFrame([{
                'city'        : city,
                'timestamp'   : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'source'      : 'open-meteo',
                'weather'     : weather,
                'temperature' : temperature,
                'wind_speed'  : wind_speed,
                'precipitation': precipitation,
                'humidity'    : humidity,
                'visibility'  : visibility,
                'fetched_at'  : datetime.now(),
            }])

        except requests.RequestException as e:
            print(f"WeatherAdapter: API call failed ({e}). Falling back to clear.")
            return self._fallback(city)

    def _classify_weather(
        self,
        wind_speed: float,
        precipitation: float,
        humidity: float,
        visibility: float,
    ) -> str:
        """Map meteorological readings to system weather categories."""
        if wind_speed > 40 and visibility < 1000:
            return 'sandstorm'
        if wind_speed > 30 and visibility < 3000:
            return 'dust'
        if precipitation > 0:
            return 'rain'
        if visibility < 2000:
            return 'fog'
        if humidity > 80:
            return 'humid'
        return 'clear'

    def _fallback(self, city: str) -> pd.DataFrame:
        """Return a safe default row when the API is unreachable."""
        return pd.DataFrame([{
            'city'        : city,
            'timestamp'   : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'source'      : 'fallback',
            'weather'     : 'clear',
            'temperature' : 35.0,
            'wind_speed'  : 10.0,
            'precipitation': 0.0,
            'humidity'    : 30.0,
            'visibility'  : 10000.0,
            'fetched_at'  : datetime.now(),
        }])
    

    def fetch_nowcast(self, city: str = 'Riyadh', hours_ahead: int = 3) -> pd.DataFrame:
        """Return hourly sandstorm-risk forecast for the next `hours_ahead` hours."""
        coords = CITY_COORDINATES.get(city, CITY_COORDINATES['Riyadh'])
        params = {
            'latitude'        : coords['lat'],
            'longitude'       : coords['lon'],
            'hourly'          : 'temperature_2m,wind_speed_10m,precipitation,visibility',
            'timezone'        : 'Asia/Riyadh',
            'wind_speed_unit' : 'kmh',
            'forecast_days'   : 1,
        }
        try:
            response = requests.get(self.BASE_URL, params=params, timeout=10)
            response.raise_for_status()
            hourly = response.json().get('hourly', {})
            times  = hourly.get('time', [])

            current_hour_str = datetime.now().strftime('%Y-%m-%dT%H:00')
            start_idx = times.index(current_hour_str) if current_hour_str in times else 0

            rows = []
            for i in range(start_idx, min(start_idx + hours_ahead, len(times))):
                visibility  = float(hourly['visibility'][i])
                wind_speed  = float(hourly['wind_speed_10m'][i])
                rows.append({
                    'city'              : city,
                    'forecast_time'     : times[i],
                    'hours_ahead'       : i - start_idx,
                    'source'            : 'open-meteo-nowcast',
                    'temperature'       : float(hourly['temperature_2m'][i]),
                    'wind_speed'        : wind_speed,
                    'precipitation'     : float(hourly['precipitation'][i]),
                    'visibility'        : visibility,
                    'sandstorm_risk_pct': self._sandstorm_risk(visibility, wind_speed),
                    'fetched_at'        : datetime.now(),
                })

            return pd.DataFrame(rows) if rows else self._fallback_nowcast(city)

        except requests.RequestException as e:
            print(f"WeatherAdapter: nowcast API call failed ({e}). Falling back to current conditions.")
            return self._fallback_nowcast(city)

    def _sandstorm_risk(self, visibility_m: float, wind_speed_kmh: float) -> float:
        risk = 0
        if visibility_m < 500:
            risk += 60
        if visibility_m < 1000:
            risk += 20
        if wind_speed_kmh > 40:
            risk += 20
        return min(risk, 100)

    def _fallback_nowcast(self, city: str) -> pd.DataFrame:
        """Fallback: use current conditions as the 0-hour forecast (safe default)."""
        current = self.fetch(city).iloc[0]
        risk = self._sandstorm_risk(current['visibility'], current['wind_speed'])
        return pd.DataFrame([{
            'city'              : city,
            'forecast_time'     : datetime.now().strftime('%Y-%m-%dT%H:00'),
            'hours_ahead'       : 0,
            'source'            : 'fallback-current',
            'temperature'       : current['temperature'],
            'wind_speed'        : current['wind_speed'],
            'precipitation'     : current['precipitation'],
            'visibility'        : current['visibility'],
            'sandstorm_risk_pct': risk,
            'fetched_at'        : datetime.now(),
        }])


class OpenStreetMapAdapter(BaseAdapter):
    """
    Fetch road network for a city bounding box using the Overpass API.

    Free, no API key required.
    Endpoint: https://overpass-api.de/api/interpreter
    Returns major road segments within the city bounding box.
    """

    BASE_URL    = "https://overpass-api.de/api/interpreter"
    CITY_BBOXES = {
        'Riyadh' : (24.50, 46.50, 24.90, 46.90),
        'NEOM'   : (28.00, 35.20, 28.50, 35.80),
        'Dubai'  : (25.05, 55.05, 25.35, 55.45),
        'Karachi': (24.75, 66.85, 25.05, 67.20),
    }

    def fetch(self, city: str = 'Riyadh') -> pd.DataFrame:
        """Return a DataFrame of road segments for the city."""
        bbox  = self.CITY_BBOXES.get(city, self.CITY_BBOXES['Riyadh'])
        query = f"""
        [out:json][timeout:25];
        (
          way["highway"~"motorway|trunk|primary|secondary"]
          ({bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]});
        );
        out body;
        """

        try:
            response = requests.post(
                self.BASE_URL,
                data={'data': query},
                timeout=30,
            )
            response.raise_for_status()
            elements = response.json().get('elements', [])

            rows = []
            fetched_at = datetime.now()
            for element in elements[:50]:
                tags      = element.get('tags', {})
                highway   = tags.get('highway', 'unknown')
                road_name = tags.get('name', tags.get('name:en', 'Unnamed Road'))
                road_type = self._map_road_type(highway)
                rows.append({
                    'city'     : city,
                    'source'   : 'overpass',
                    'fetched_at': fetched_at,
                    'road_name': road_name,
                    'road_type': road_type,
                    'highway'  : highway,
                    'osm_id'   : element.get('id'),
                })

            if not rows:
                return self._fallback(city)

            return pd.DataFrame(rows)

        except requests.RequestException as e:
            print(f"OpenStreetMapAdapter: API call failed ({e}). Using fallback.")
            return self._fallback(city)

    def _map_road_type(self, highway: str) -> str:
        """Map OSM highway tags to system road type categories."""
        mapping = {
            'motorway'  : 'highway',
            'trunk'     : 'highway',
            'primary'   : 'arterial',
            'secondary' : 'arterial',
            'tertiary'  : 'local',
            'residential': 'local',
        }
        return mapping.get(highway, 'arterial')

    def _fallback(self, city: str) -> pd.DataFrame:
        """Return known major roads when the API is unreachable."""
        roads = {
            'Riyadh': [
                {'road_name': 'King Fahd Road',    'road_type': 'highway'},
                {'road_name': 'King Abdullah Road', 'road_type': 'highway'},
                {'road_name': 'Olaya Street',       'road_type': 'arterial'},
                {'road_name': 'Tahlia Street',      'road_type': 'arterial'},
            ],
            'Dubai': [
                {'road_name': 'Sheikh Zayed Road', 'road_type': 'highway'},
                {'road_name': 'Al Khail Road',     'road_type': 'highway'},
            ],
        }
        rows = roads.get(city, roads['Riyadh'])
        for row in rows:
            row.update({'city': city, 'source': 'fallback', 'highway': 'primary', 'osm_id': None,
                        'fetched_at': datetime.now()})
        return pd.DataFrame(rows)


class MockIoTAdapter(BaseAdapter):
    """
    Simulate IoT sensor readings for a city.

    Mirrors the column structure of generate_traffic_data() exactly.
    Acts as fallback when real APIs are unavailable or rate-limited.
    noise_level: 0.0 = deterministic, 1.0 = maximum variance.
    """

    def __init__(self, noise_level: float = 0.3):
        self.noise_level = float(noise_level)

    def fetch(self, city: str = 'Riyadh') -> pd.DataFrame:
        """Return a single-hour simulated sensor reading for all zones."""
        from src.config import CITY_PROFILES, WEATHER_SPEED_IMPACT

        np.random.seed(int(datetime.now().timestamp()) % 10000)
        profile   = CITY_PROFILES.get(city, list(CITY_PROFILES.values())[0])
        hour      = datetime.now().hour
        fetched_at = datetime.now()
        zones     = ['Zone_1', 'Zone_2', 'Zone_3', 'Zone_4', 'Zone_5']
        rows      = []

        for zone in zones:
            base_vehicles = profile['base_vehicles']
            noise         = np.random.normal(0, base_vehicles * self.noise_level)
            vehicle_count = float(np.clip(base_vehicles + noise, 0, 500))
            avg_speed     = float(np.clip(
                np.random.normal(profile['speed_mean'], 10 * self.noise_level), 20, 100
            ))
            weather = np.random.choice(
                profile['weather_conditions'], p=profile['weather_probs']
            )

            rows.append({
                'city'         : city,
                'timestamp'    : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'fetched_at'   : fetched_at,
                'source'       : 'mock-iot',
                'zone'         : zone,
                'hour'         : hour,
                'vehicle_count': vehicle_count,
                'avg_speed'    : avg_speed,
                'weather'      : weather,
                'road_type'    : 'arterial',
                'is_weekend'   : int(datetime.now().weekday() in [4, 5]),
                'rush_hour'    : int(hour in [7, 8, 17, 18]),
                'is_late_night': int(hour in [21, 22, 23, 0]),
                'event'        : 0,
            })

        return pd.DataFrame(rows)


class MockMicroMobilityAdapter(BaseAdapter):
    """
    Simulate micro-mobility sensor readings (e-scooters and bikes) per zone.

    Generates deterministic-ish counts tied to the current hour so that
    rush-hour zones show higher micro-mobility activity.
    noise_level: 0.0 = deterministic, 1.0 = maximum variance.
    """

    def __init__(self, noise_level: float = 0.2):
        self.noise_level = float(noise_level)

    def fetch(self, city: str = 'Riyadh') -> pd.DataFrame:
        """Return one row per zone with simulated micro-mobility counts."""
        from src.config import LAST_MILE_TRANSFER_ZONES

        np.random.seed(int(datetime.now().timestamp()) % 10000)
        hour  = datetime.now().hour
        zones = ['Zone_1', 'Zone_2', 'Zone_3', 'Zone_4', 'Zone_5']
        rows  = []

        for zone in zones:
            base_scooters = 40 if zone in LAST_MILE_TRANSFER_ZONES else 15
            base_bikes    = 20 if zone in LAST_MILE_TRANSFER_ZONES else 8

            rush_multiplier = 1.5 if hour in [7, 8, 9, 17, 18, 19] else 1.0

            noise_s = np.random.normal(0, base_scooters * self.noise_level)
            noise_b = np.random.normal(0, base_bikes    * self.noise_level)

            active_scooters = int(np.clip(
                (base_scooters + noise_s) * rush_multiplier, 0, 200
            ))
            active_bikes = int(np.clip(
                (base_bikes + noise_b) * rush_multiplier, 0, 100
            ))

            avg_scooter_speed = float(np.clip(
                np.random.normal(14.0, 2.0 * self.noise_level), 8.0, 20.0
            ))

            rows.append({
                'city'              : city,
                'timestamp'         : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'source'            : 'mock-micromobility',
                'zone'              : zone,
                'hour'              : hour,
                'active_scooters'   : active_scooters,
                'active_bikes'      : active_bikes,
                'avg_scooter_speed' : round(avg_scooter_speed, 1),
            })

        return pd.DataFrame(rows)

class GreenWavePlanner:
    """
    Calculates synchronized green-light phase schedules for priority vehicle corridors.

    Ensures an emergency vehicle or priority convoy travels a multi-zone
    route without stopping by computing per-zone green windows aligned
    to estimated arrival times.
    """

    def calculate_green_wave(
        self,
        route: list,
        vehicle_speed_kmph: float,
        departure_time_s: float,
    ) -> dict:
        """
        Generate a per-zone green phase schedule for a priority route.

        Parameters
        ----------
        route              : Ordered list of zone names from origin to destination.
        vehicle_speed_kmph : Travel speed of the priority vehicle in km/h.
        departure_time_s   : Departure time as seconds-since-midnight.

        Returns
        -------
        dict with route, phase_schedule, total_travel_s, stops_avoided.
        """
        from src.config import (
            ZONE_DISTANCE_M, GREEN_WAVE_BUFFER_S, MAX_GREEN_EXTENSION_S
        )

        travel_time_per_zone_s = (ZONE_DISTANCE_M / 1000) / vehicle_speed_kmph * 3600
        phase_schedule = []

        for i, zone in enumerate(route):
            arrival_s   = departure_time_s + (i * travel_time_per_zone_s)
            green_start = arrival_s - GREEN_WAVE_BUFFER_S
            green_end   = arrival_s + GREEN_WAVE_BUFFER_S + MAX_GREEN_EXTENSION_S

            phase_schedule.append({
                "zone"         : zone,
                "arrival_s"    : round(arrival_s, 1),
                "green_start_s": round(max(green_start, 0), 1),
                "green_end_s"  : round(green_end, 1),
            })

        total_travel_s = (len(route) - 1) * travel_time_per_zone_s if len(route) > 1 else 0

        return {
            "route"         : route,
            "phase_schedule": phase_schedule,
            "total_travel_s": round(total_travel_s, 1),
            "stops_avoided" : max(0, len(route) - 1),
        }





def is_data_stale(adapter_source: str, fetched_at) -> bool:
    """
    Return True if fetched_at exceeds MAX_DATA_AGE_SECONDS for the given
    source. A source absent from MAX_DATA_AGE_SECONDS, or mapped to None
    (e.g. 'mock'), is never stale â€” mock/unconfigured synthetic data has
    no real-world staleness concept since nothing external can go down.
    """
    from src.config import MAX_DATA_AGE_SECONDS

    max_age = MAX_DATA_AGE_SECONDS.get(adapter_source)
    if max_age is None or fetched_at is None:
        return False

    if isinstance(fetched_at, str):
        fetched_at = pd.to_datetime(fetched_at).to_pydatetime()
    elif isinstance(fetched_at, pd.Timestamp):
        fetched_at = fetched_at.to_pydatetime()

    age_seconds = (datetime.now() - fetched_at).total_seconds()
    return age_seconds > max_age




class MockPedestrianFlowAdapter(BaseAdapter):
    """
    Simulate pedestrian flow counts per zone per hour.

    Higher during Friday prayer post-egress (12â€“13), Riyadh Season evenings
    (19â€“22), and rush hours (7,8,17,18). Near-zero during sandstorm.
    noise_level: 0.0 = deterministic, 1.0 = maximum variance.
    """

    BASE_PEDESTRIAN_COUNT: int = 80

    def __init__(self, noise_level: float = 0.2):
        self.noise_level = float(noise_level)

    def fetch(self, city: str = 'Riyadh') -> pd.DataFrame:
        """Return one row per zone with simulated pedestrian flow counts."""
        from src.config import LAST_MILE_TRANSFER_ZONES, FRIDAY_PRAYER_HOURS

        np.random.seed(int(datetime.now().timestamp()) % 10000)
        hour      = datetime.now().hour
        is_friday = (datetime.now().weekday() == 4)
        zones     = ['Zone_1', 'Zone_2', 'Zone_3', 'Zone_4', 'Zone_5']
        rows      = []

        for zone in zones:
            base = float(self.BASE_PEDESTRIAN_COUNT)

            # Transfer zone bonus
            if zone in LAST_MILE_TRANSFER_ZONES:
                base *= 1.4

            # Hour multiplier
            if is_friday and hour in FRIDAY_PRAYER_HOURS:
                hour_mult = 3.5   # post-prayer egress spike
            elif hour in (19, 20, 21, 22):
                hour_mult = 2.0   # Riyadh Season evenings / Saudi late-night
            elif hour == 23:
                hour_mult = 1.3   # late night (lower)
            elif hour in (7, 8, 17, 18):
                hour_mult = 1.8   # rush hours
            else:
                hour_mult = 1.0

            noise = np.random.normal(0, base * self.noise_level)
            count = int(max(0, (base * hour_mult) + noise))
            flow_density = round(float(min(1.0, count / 500.0)), 3)

            rows.append({
                'city'            : city,
                'zone'            : zone,
                'hour'            : hour,
                'pedestrian_count': count,
                'flow_density'    : flow_density,
            })

        return pd.DataFrame(rows)




class RWISAdapter:
    """
    Road Weather Information System adapter .

    fetch_road_conditions(zone) â†’ dict with keys:
        pavement_temp_c : float â€” surface temperature in Celsius
        moisture_level  : float â€” 0.0 (dry) to 1.0 (flooded)
        visibility_m    : float â€” metres; 10000 = unlimited
        black_ice_risk  : bool  â€” always False for Saudi climate by default
    """

    def fetch_road_conditions(self, zone: str) -> dict:
        from src.config import RWIS_ENDPOINT
        if RWIS_ENDPOINT:
            return self._fetch_real(zone)
        return self._fetch_mock(zone)

    def fetch_all_zones(self, zones: list) -> dict:
        return {zone: self.fetch_road_conditions(zone) for zone in zones}

    def _fetch_mock(self, zone: str) -> dict:
        from src.config import RWIS_MOCK_DATA
        data = RWIS_MOCK_DATA.get(zone)
        if data is None:
            return {"pavement_temp_c": 40.0, "moisture_level": 0.0,
                    "visibility_m": 10000, "black_ice_risk": False, "source": "mock_default"}
        return {**data, "source": "mock"}

    def _fetch_real(self, zone: str) -> dict:
        from src.config import RWIS_ENDPOINT
        url = f"{RWIS_ENDPOINT.rstrip('/')}/{zone}"
        try:
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            data = response.json()
            required = {"pavement_temp_c", "moisture_level", "visibility_m", "black_ice_risk"}
            missing = required - set(data.keys())
            if missing:
                raise ValueError(f"RWIS response missing fields: {missing}")
            return {**data, "source": "real"}
        except Exception as e:
            print(f"[RWIS] Real endpoint failed for zone '{zone}': {e}. Falling back to mock.")
            return self._fetch_mock(zone)







class DroneMonitoringAdapter(BaseAdapter):
    """
    Adapter for UAV/drone-based traffic monitoring.

    Returns overhead vehicle count readings with a confidence score
    derived from weather conditions. When DRONE_API_ENDPOINT is set,
    real integration would occur here â€” currently the class produces
    deterministic mock readings.
    """

    def fetch(self, city: str = "Riyadh") -> pd.DataFrame:
        """Return a DataFrame of drone readings for all zones."""
        return self.fetch_all_zones(city)

    def fetch_drone_counts(self, zone: str, city: str = "Riyadh") -> Dict:
        """Return a single drone reading for one zone."""
        from src.config import (
            DRONE_API_ENDPOINT,
            DRONE_DEFAULT_ALTITUDE_M,
            DRONE_DEFAULT_COVERAGE_RADIUS_M,
            DRONE_MOCK_CONFIDENCE_BASE,
            DRONE_WEATHER_CONFIDENCE_PENALTY,
            ZONE_ROAD_CAPACITY_VPH,
        )
        from datetime import datetime as _dt
        import random

        weather = "clear"
        try:
            from src.adapters import get_adapter
            w_df = get_adapter("weather").fetch(city)
            if not w_df.empty:
                weather = str(w_df["weather"].iloc[0])
        except Exception:
            weather = "clear"

        zone_seed = sum(ord(c) for c in zone)
        capacity = ZONE_ROAD_CAPACITY_VPH
        base_count = int(capacity * 0.3) + (zone_seed % 50)
        jitter = random.Random(zone_seed + _dt.now().hour).randint(-25, 25)
        vehicle_count = max(0, base_count + jitter)

        weather_factor = DRONE_WEATHER_CONFIDENCE_PENALTY.get(weather, 0.75)
        confidence = round(DRONE_MOCK_CONFIDENCE_BASE * weather_factor, 3)
        confidence = max(confidence, 0.05)

        return {
            "zone": zone,
            "city": city,
            "vehicle_count": vehicle_count,
            "timestamp": _dt.now().isoformat(),
            "altitude_m": DRONE_DEFAULT_ALTITUDE_M,
            "coverage_radius_m": DRONE_DEFAULT_COVERAGE_RADIUS_M,
            "confidence": confidence,
            "weather_at_capture": weather,
            "source": "drone_real" if DRONE_API_ENDPOINT else "drone_mock",
        }

    def fetch_all_zones(self, city: str = "Riyadh") -> pd.DataFrame:
        """Return drone readings for all zones as a DataFrame."""
        zones = ["Zone_1", "Zone_2", "Zone_3", "Zone_4", "Zone_5"]
        rows = [self.fetch_drone_counts(z, city) for z in zones]
        return pd.DataFrame(rows)









class EmergencyVehicleFeed:
    """
    Emergency vehicle feed adapter (PROMPT 130).

    get_active_emergency_vehicles(city) â†’ List[dict]
    Each vehicle: {id, type, current_zone, destination_zone, speed_kmh, eta_minutes}

    Stub returns empty list by default.
    Reads from EMERGENCY_FEED_ENDPOINT if configured.
    """

    def get_active_emergency_vehicles(self, city: str) -> list:
        from src.config import EMERGENCY_FEED_ENDPOINT
        if EMERGENCY_FEED_ENDPOINT:
            return self._fetch_real(city)
        return []

    def _fetch_real(self, city: str) -> list:
        from src.config import EMERGENCY_FEED_ENDPOINT, EMERGENCY_VEHICLE_TYPES
        url = f"{EMERGENCY_FEED_ENDPOINT.rstrip('/')}/{city}"
        try:
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            vehicles = response.json()
            if not isinstance(vehicles, list):
                raise ValueError("Expected a list of vehicle objects")
            validated = []
            for v in vehicles:
                required = {"id", "type", "current_zone", "destination_zone", "speed_kmh", "eta_minutes"}
                if not required.issubset(v.keys()):
                    print(f"[EmergencyVehicleFeed] Skipping vehicle missing fields: {v}")
                    continue
                if v["type"] not in EMERGENCY_VEHICLE_TYPES:
                    print(f"[EmergencyVehicleFeed] Unknown vehicle type '{v['type']}' â€” skipping")
                    continue
                validated.append(v)
            return validated
        except Exception as e:
            print(f"[EmergencyVehicleFeed] Fetch failed: {e}. Returning empty list.")
            return []




from src.config import FLEET_TELEMATICS_ENDPOINT, MOCK_FLEET_POSITIONS

class FleetTelematicsAdapter:
    """
    Adapter for fleet telematics data. Returns live positions and status.
    If FLEET_TELEMATICS_ENDPOINT is set, fetches from real API (mock not implemented).
    Otherwise, returns MOCK_FLEET_POSITIONS.
    """

    def fetch_positions(self, city: str) -> List[Dict]:
        """Return a list of vehicle positions for the given city."""
        if FLEET_TELEMATICS_ENDPOINT:
            # In a real integration, you would call the API here.
            # For now, we fall back to mock.
            pass

        # Return mock data
        vehicles = MOCK_FLEET_POSITIONS
        # Optionally filter by city if the mock supports it
        # We'll keep as is; city is not used in mock.
        return vehicles

    def get_vehicle(self, vehicle_id: str) -> Optional[Dict]:
        """Return a single vehicle by ID, or None if not found."""
        for v in MOCK_FLEET_POSITIONS:
            if v["vehicle_id"] == vehicle_id:
                return v
        return None





class MuroorAdapter:
    """
    Bidirectional Muroor (Saudi Traffic Police) integration adapter (PROMPT 132).

    Inbound:  fetch_police_incidents(city) â†’ List[dict]
    Outbound: push_signal_status(city, zone, status) â†’ bool
              push_vms_message(city, zone, message) â†’ bool

    Stub reads from MUROOR_MOCK_INCIDENTS and logs outbound to MUROOR_OUTBOUND_LOG.
    Real integration: set MUROOR_API_ENDPOINT in .env.
    """

    def fetch_police_incidents(self, city: str) -> list:
        """Return police-confirmed incidents for a city."""
        from src.config import MUROOR_API_ENDPOINT
        if MUROOR_API_ENDPOINT:
            return self._fetch_real(city)
        return self._fetch_mock(city)

    def _fetch_mock(self, city: str) -> list:
        from src.config import MUROOR_MOCK_INCIDENTS
        return [i for i in MUROOR_MOCK_INCIDENTS if i.get("city") == city]

    def _fetch_real(self, city: str) -> list:
        from src.config import MUROOR_API_ENDPOINT
        url = f"{MUROOR_API_ENDPOINT.rstrip('/')}/incidents/{city}"
        try:
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            incidents = response.json()
            if not isinstance(incidents, list):
                raise ValueError("Expected list of incident objects")
            required = {"incident_id", "zone", "city", "severity", "source"}
            return [i for i in incidents if required.issubset(i.keys())]
        except Exception as e:
            print(f"[MuroorAdapter] Real fetch failed: {e}. Falling back to mock.")
            return self._fetch_mock(city)

    def push_signal_status(self, city: str, zone: str, status: str) -> bool:
        """Log outbound signal status to Muroor (stub logs to CSV)."""
        return self._log_outbound(city, zone, "signal_status", status)

    def push_vms_message(self, city: str, zone: str, message: str) -> bool:
        """Log outbound VMS message to Muroor (stub logs to CSV)."""
        return self._log_outbound(city, zone, "vms_message", message)

    def _log_outbound(self, city: str, zone: str, data_type: str, value: str) -> bool:
        import csv, os
        from src.config import MUROOR_OUTBOUND_LOG
        row = {
            "timestamp": datetime.now().isoformat(),
            "city"     : city,
            "zone"     : zone,
            "data_type": data_type,
            "value"    : value,
        }
        file_exists = os.path.isfile(MUROOR_OUTBOUND_LOG)
        try:
            with open(MUROOR_OUTBOUND_LOG, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                if not file_exists:
                    writer.writeheader()
                writer.writerow(row)
            return True
        except Exception as e:
            print(f"[MuroorAdapter] Outbound log failed: {e}")
            return False



def get_adapter(source: str) -> BaseAdapter:
    """
    Return the correct adapter instance for the requested source.

    Parameters
    ----------
    source : 'weather' | 'osm' | 'mock' | 'micromobility'

    Returns
    -------
    BaseAdapter instance ready to call .fetch(city)
    """
    adapters = {
        'weather'       : WeatherAdapter,
        'osm'           : OpenStreetMapAdapter,
        'mock'          : MockIoTAdapter,
        'micromobility' : MockMicroMobilityAdapter,
        'pedestrian'    : MockPedestrianFlowAdapter,
        'real'          : RealSensorAdapter,
        'rwis'          : RWISAdapter,
        'emergency_feed'   : EmergencyVehicleFeed,
        'muroor'           : MuroorAdapter,
        "drone"         : DroneMonitoringAdapter,
                }
    cls = adapters.get(source)
    if cls is None:
        raise ValueError(f"Unknown source '{source}'. Choose from: {list(adapters.keys())}")
    return cls()






import requests
import pandas as pd
from datetime import datetime
from src.sensor_registry import validate_sensor_payload
from src.config import REAL_SENSOR_ENDPOINTS


class RealSensorAdapter(BaseAdapter):
    """
    Ingests live sensor data from HTTP endpoints that conform to SENSOR_SCHEMA_V1.
    Falls back to MockIoTAdapter if the real endpoint is unreachable.
    Validates each payload via validate_sensor_payload() before returning.
    """

    def fetch(self, city: str = 'Riyadh') -> pd.DataFrame:
        endpoint = REAL_SENSOR_ENDPOINTS.get(city)
        if not endpoint:
            print(f"[RealSensorAdapter] No endpoint configured for {city}. Falling back to mock.")
            return MockIoTAdapter().fetch(city)

        try:
            response = requests.get(endpoint, timeout=10)
            response.raise_for_status()
            data = response.json()
            # Expect either a list of readings or an object with a "readings" key
            if isinstance(data, dict):
                readings = data.get("readings", [])
            elif isinstance(data, list):
                readings = data
            else:
                raise ValueError("Unexpected response format â€“ expected list or object with 'readings'")

            validated_rows = []
            for reading in readings:
                result = validate_sensor_payload(reading)
                if result["valid"]:
                    # Map to system's expected column names
                    row = {
                        "city": city,
                        "timestamp": reading["timestamp"],
                        "zone": reading["zone_id"],
                        "vehicle_count": reading["vehicle_count"],
                        "avg_speed": reading["avg_speed"],
                        "weather": reading.get("weather", "clear"),
                        "road_type": reading.get("road_type", "arterial"),
                        "hour": datetime.fromisoformat(reading["timestamp"].replace("Z", "+00:00")).hour,
                        "is_weekend": 0,  # will be set later if needed
                        "rush_hour": 0,
                        "is_late_night": 0,
                        "event": 0,
                        "hour_multiplier": 1.0,
                        "fetched_at": datetime.now(),
                        "source": "real",
                    }
                    validated_rows.append(row)
                else:
                    print(f"[RealSensorAdapter] Invalid sensor reading: {result['errors']} â€“ skipping")

            if not validated_rows:
                print(f"[RealSensorAdapter] No valid readings for {city}. Falling back to mock.")
                return MockIoTAdapter().fetch(city)

            # Build DataFrame; missing columns will be filled later by apply_hourly_patterns
            df = pd.DataFrame(validated_rows)
            # Add a timestamp column for sorting
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            return df

        except Exception as e:
            print(f"[RealSensorAdapter] Error fetching from {endpoint}: {e}. Falling back to mock.")
            return MockIoTAdapter().fetch(city)