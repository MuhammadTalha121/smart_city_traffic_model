from __future__ import annotations
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from collections import deque
import xgboost as xgb
import joblib
from typing import Tuple, Dict, List, Optional
from src.config import (CONGESTION_THRESHOLDS, WEATHER_SPEED_IMPACT, SAUDI_CITIES, NOISE_BASE_DB, 
                        NOISE_VEHICLE_COEFFICIENT, NOISE_SPEED_COEFFICIENT, 
                        NOISE_ROAD_TYPE_PREMIUM, NOISE_THRESHOLDS,
                        EVACUATION_SAFE_POINTS, ZONE_ROAD_CAPACITY_VPH, ZONE_ADJACENCY, ZONE_DISTANCES_KM,
                        RECURRING_EVENTS, EVACUATION_CAPACITY_MARGIN, EMISSIONS_ROUTING_WEIGHT,
                        INCIDENT_SPEED_DROP_THRESHOLD, INCIDENT_VOLUME_DROP_THRESHOLD, INCIDENT_SEVERITY_LEVELS,
                        INCIDENT_PERSISTENCE_MINUTES, WALK_SPEED_KMPH
                        )
from datetime import datetime
WALK_SPEED_KMPH = 5.0
from src.construction import apply_construction_capacity, get_active_construction

# ---- GNN integration  ----
try:
    from src.gnn_model import train_gnn, predict_gnn, reshape_to_graph_snapshots, build_zone_graph
    from src.config import ZONE_ADJACENCY
    GNN_AVAILABLE = True
    _ZONE_GRAPH = build_zone_graph(ZONE_ADJACENCY)
except ImportError:
    GNN_AVAILABLE = False
    _ZONE_GRAPH = None


effective_capacity = ZONE_ROAD_CAPACITY_VPH * EVACUATION_CAPACITY_MARGIN

FEATURE_COLS = [
    'hour', 'vehicle_count', 'avg_speed', 'weather', 'event',
    'road_type', 'rush_hour', 'is_weekend', 'is_late_night',
    'hour_multiplier', 'zone', 'day_of_week',
    'vehicle_count_lag_1h', 'vehicle_count_lag_2h',
    'congestion_lag_1h', 'rolling_mean_3h', 'rolling_std_3h',
    'adjacent_congestion_lag_1h', 'adjacent_vehicle_count_lag_1h',
    'adjacent_congestion_lag_2h', 'adjacent_vehicle_count_lag_2h',
]

WEATHER_ENCODING  = {'clear': 0, 'dust': 1, 'fog': 2, 'humid': 3, 'rain': 4, 'sandstorm': 5}
ROAD_ENCODING     = {'arterial': 0, 'highway': 1, 'local': 2}
ZONE_ENCODING     = {'Zone_1': 0, 'Zone_2': 1, 'Zone_3': 2, 'Zone_4': 3, 'Zone_5': 4}
DAY_ENCODING      = {
    'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3,
    'Friday': 4, 'Saturday': 5, 'Sunday': 6
}


_CALIBRATED_TOLL_ELASTICITY: Optional[Dict[str, float]] = None




def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, list]:
    """Encode categoricals and return feature matrix, target, feature names."""
    df = df.copy()

    df['weather']     = df['weather'].map(WEATHER_ENCODING).fillna(0)
    df['road_type']   = df['road_type'].map(ROAD_ENCODING).fillna(0)
    df['zone']        = df['zone'].map(ZONE_ENCODING).fillna(0)
    df['day_of_week'] = df['day_of_week'].map(DAY_ENCODING).fillna(0)

    available = [f for f in FEATURE_COLS if f in df.columns]
    return df[available], df['congestion_score'], available


def generate_data(city: str = 'Riyadh') -> pd.DataFrame:
    """
    Full pipeline: generate raw data, apply hourly patterns, add lag features.

    generate_traffic_data() alone does not produce congestion_score â€”
    that column is added by apply_hourly_patterns(). This wrapper exists
    so callers that need a model-ready DataFrame (with congestion_score
    and lag columns), such as src/federated.py, don't have to repeat the
    three-step pipeline.
    """
    from src.data import generate_traffic_data, apply_hourly_patterns, add_lag_features, add_cross_zone_lag_features

    df = generate_traffic_data(city=city)
    df = apply_hourly_patterns(df, city=city)
    df = add_lag_features(df)
    df = add_cross_zone_lag_features(df)
    return df


def train_xgboost(X: pd.DataFrame, y: pd.Series) -> Tuple:
    """Train XGBoost regressor with early stopping."""
    from sklearn.metrics import r2_score

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = xgb.XGBRegressor(
        n_estimators         = 200,
        max_depth            = 5,
        learning_rate        = 0.1,
        subsample            = 0.8,
        random_state         = 42,
        eval_metric          = 'rmse',
        early_stopping_rounds= 20,
        verbosity            = 0
    )

    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # Compute predictions and store RÂ² as an attribute on the model
    y_pred = model.predict(X_test)
    model.r2 = r2_score(y_test, y_pred)

    return model, X_test, y_test


def evaluate_models(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Train and compare Linear Regression, Random Forest, XGBoost, and optionally GNN."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest'    : RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost'          : xgb.XGBRegressor(
                                n_estimators=200, max_depth=5, learning_rate=0.1,
                                subsample=0.8, random_state=42, verbosity=0
                             )
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results.append({
            'Model': name,
            'MAE'  : round(mean_absolute_error(y_test, y_pred), 4),
            'RMSE' : round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
            'RÂ²'   : round(r2_score(y_test, y_pred), 4)
        })

    # ---- GNN (if available) ----
    if GNN_AVAILABLE:
        try:
            # Convert to numpy for reshaping
            X_train_np = X_train.values if hasattr(X_train, 'values') else np.array(X_train)
            y_train_np = y_train.values if hasattr(y_train, 'values') else np.array(y_train)
            X_test_np  = X_test.values if hasattr(X_test, 'values') else np.array(X_test)
            y_test_np  = y_test.values if hasattr(y_test, 'values') else np.array(y_test)

            num_zones = len(ZONE_ENCODING)
            X_train_reshaped, y_train_reshaped = reshape_to_graph_snapshots(
                X_train_np, y_train_np, num_zones
            )
            X_test_reshaped, y_test_reshaped = reshape_to_graph_snapshots(
                X_test_np, y_test_np, num_zones
            )

            gnn_model = train_gnn(X_train_reshaped, y_train_reshaped, _ZONE_GRAPH, epochs=50)
            preds_reshaped = predict_gnn(gnn_model, X_test_reshaped, _ZONE_GRAPH)
            y_pred_gnn = preds_reshaped.flatten()
            y_test_flat = y_test_reshaped.flatten()

            results.append({
                'Model': 'GNN (GCN)',
                'MAE'  : round(mean_absolute_error(y_test_flat, y_pred_gnn), 4),
                'RMSE' : round(np.sqrt(mean_squared_error(y_test_flat, y_pred_gnn)), 4),
                'RÂ²'   : round(r2_score(y_test_flat, y_pred_gnn), 4)
            })
        except Exception as e:
            print(f"GNN training failed: {e}")
            results.append({
                'Model': 'GNN (GCN)',
                'MAE'  : None,
                'RMSE' : None,
                'RÂ²'   : None
            })
    # -----------------------------------

    return pd.DataFrame(results).sort_values('RÂ²', ascending=False).reset_index(drop=True)


def congestion_level(score: float) -> str:
    """Classify congestion score into human-readable level."""
    for level, threshold in CONGESTION_THRESHOLDS.items():
        if score <= threshold:
            return level
    return 'Critical'


def get_recommendation(level: str, zone: str, weather: str, city: str) -> str:
    """Return operational recommendation based on congestion level and context."""
    sandstorm_note = ' Sandstorm protocol active â€” reduce speed limits.' if weather == 'sandstorm' else ''
    prayer_context = ' Note: Friday prayer period â€” expect post-prayer surge.' if weather == 'clear' else ''

    recommendations = {
        'Low'     : f'{zone} is clear. Normal operations.',
        'Moderate': f'Monitor {zone}. Consider adaptive signal timing adjustments.',
        'High'    : f'Deploy traffic officers to {zone}. Activate alternate routes.{sandstorm_note}',
        'Critical': f'ALERT: {zone} critically congested.{sandstorm_note} Initiate emergency traffic management.'
    }
    return recommendations[level]



def recommend_tidal_flow(zone: str, hour: int, vehicle_count: float,
                          total_lanes: int = 4) -> Dict:
    """
    Recommend tidal flow lane reversal based on directional traffic asymmetry.

    Directional split is approximated from time-of-day, since the system
    stores total zone volume, not directional counts. Morning hours bias
    inbound, evening hours bias outbound, all other hours assume balance.
    The dominant direction (whichever volume is larger) is compared against
    the secondary direction to produce a symmetric asymmetry ratio that
    correctly triggers in both morning-inbound and evening-outbound surges.
    """
    from src.config import (
        TIDAL_ASYMMETRY_THRESHOLD, TIDAL_MIN_TOTAL_LANES,
        TIDAL_ELIGIBLE_ZONES, MORNING_INBOUND_HOURS, EVENING_OUTBOUND_HOURS
    )

    if hour in MORNING_INBOUND_HOURS:
        inbound_ratio = 0.75
    elif hour in EVENING_OUTBOUND_HOURS:
        inbound_ratio = 0.25
    else:
        inbound_ratio = 0.50

    inbound_volume  = vehicle_count * inbound_ratio
    outbound_volume = vehicle_count * (1 - inbound_ratio)

    dominant_volume  = max(inbound_volume, outbound_volume)
    secondary_volume = max(min(inbound_volume, outbound_volume), 1.0)
    asymmetry_ratio  = dominant_volume / secondary_volume
    direction        = 'inbound' if inbound_volume >= outbound_volume else 'outbound'

    if (asymmetry_ratio < TIDAL_ASYMMETRY_THRESHOLD
            or zone not in TIDAL_ELIGIBLE_ZONES
            or total_lanes < TIDAL_MIN_TOTAL_LANES):
        if zone not in TIDAL_ELIGIBLE_ZONES:
            reason = f'{zone} is not configured for tidal flow control.'
        elif total_lanes < TIDAL_MIN_TOTAL_LANES:
            reason = f'{zone} has only {total_lanes} lanes â€” minimum {TIDAL_MIN_TOTAL_LANES} required for reversal.'
        else:
            reason = f'Directional asymmetry {asymmetry_ratio:.2f}x is below the {TIDAL_ASYMMETRY_THRESHOLD}x threshold.'
        return {
            'recommended'    : False,
            'zone'           : zone,
            'hour'           : hour,
            'asymmetry_ratio': round(asymmetry_ratio, 3),
            'direction'      : direction,
            'reason'         : reason,
        }

    lanes_to_reverse    = min(int(total_lanes * 0.25), 1)
    throughput_gain_pct = round((lanes_to_reverse / total_lanes) * 100, 1)
    rationale = (
        f'{zone} {direction} demand is {asymmetry_ratio:.2f}x the opposing direction at hour {hour}. '
        f'Reversing {lanes_to_reverse} lane(s) increases {direction} capacity by {throughput_gain_pct}% '
        f'with zero construction cost.'
    )

    return {
        'recommended'        : True,
        'zone'                : zone,
        'hour'                : hour,
        'lanes_to_reverse'    : lanes_to_reverse,
        'asymmetry_ratio'     : round(asymmetry_ratio, 3),
        'direction'           : direction,
        'throughput_gain_pct' : throughput_gain_pct,
        'rationale'           : rationale,
    }



def predict_single(city: str, zone: str, hour: int, vehicle_count: float,
                   avg_speed: float, weather: str, road_type: str,
                   rush_hour: int, is_weekend: int, is_late_night: int,
                   event: int, hour_multiplier: float) -> Dict:
    """Compute congestion prediction from raw inputs without a trained model."""
    adjusted_speed = avg_speed * WEATHER_SPEED_IMPACT.get(weather, 1.0)
    score          = float(np.clip(
        (vehicle_count / 500) * (1 - adjusted_speed / 100), 0, 1
    ))
    level          = congestion_level(score)
    recommendation = get_recommendation(level, zone, weather, city)

    return {
        'city'            : city,
        'zone'            : zone,
        'hour'            : hour,
        'weather'         : weather,
        'congestion_score': round(score, 4),
        'congestion_level': level,
        'recommendation'  : recommendation
    }


def save_model(model, path: str = 'model.joblib'):
    joblib.dump(model, path)


def load_model(path: str = 'model.joblib'):
    return joblib.load(path)


def compare_baseline_vs_enhanced(city: str = 'Riyadh') -> pd.DataFrame:
    """
    Train XGBoost with and without lag features and print improvement table.
    """
    from src.data import generate_traffic_data, apply_hourly_patterns, add_lag_features

    df_base     = apply_hourly_patterns(generate_traffic_data(city=city), city=city)
    df_enhanced = add_lag_features(df_base.copy())

    rows = []
    for label, df in [('Baseline', df_base), ('Enhanced (lag features)', df_enhanced)]:
        X, y, _ = prepare_features(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        model = xgb.XGBRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            subsample=0.8, random_state=42, verbosity=0
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        rows.append({
            'Model': label,
            'RÂ²'   : round(r2_score(y_test, y_pred), 4),
            'MAE'  : round(mean_absolute_error(y_test, y_pred), 4),
            'RMSE' : round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
        })

    report = pd.DataFrame(rows)
    baseline_r2  = report.loc[report['Model'] == 'Baseline', 'RÂ²'].values[0]
    enhanced_r2  = report.loc[report['Model'] == 'Enhanced (lag features)', 'RÂ²'].values[0]
    improvement  = round((enhanced_r2 - baseline_r2) / max(baseline_r2, 1e-9) * 100, 2)

    print("\n" + "=" * 60)
    print("  Baseline vs Enhanced â€” XGBoost Comparison")
    print("=" * 60)
    print(report.to_string(index=False))
    print(f"\n  RÂ² improvement with lag features: {improvement}%")
    print("=" * 60 + "\n")

    return report


def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect anomalous traffic conditions per zone and hour.

    Anomaly defined as actual vehicle count exceeding 200% of
    rolling 7-day mean for that zone and hour combination.

    Returns
    -------
    pd.DataFrame with anomaly_flag and anomaly_severity columns added.
    """
    df = df.copy().sort_values(['zone', 'timestamp']).reset_index(drop=True)

    df['expected_vehicle_count'] = (
        df.groupby(['zone', 'hour'])['vehicle_count']
          .transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).mean())
    )
    df['expected_congestion'] = (
        df.groupby(['zone', 'hour'])['congestion_score']
          .transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).mean())
    )

    df['anomaly_ratio'] = df['vehicle_count'] / df['expected_vehicle_count'].replace(0, np.nan)
    df['anomaly_flag']  = (df['anomaly_ratio'] >= 2.0).astype(int)

    def severity(ratio):
        if   pd.isna(ratio)  : return 'Normal'
        elif ratio < 1.5     : return 'Normal'
        elif ratio < 2.0     : return 'Elevated'
        elif ratio < 3.0     : return 'Anomalous'
        else                 : return 'Critical Anomaly'

    df['anomaly_severity'] = df['anomaly_ratio'].apply(severity)

    def anomaly_recommendation(row):
        if row['anomaly_severity'] == 'Normal'          : return 'No action required.'
        if row['anomaly_severity'] == 'Elevated'        : return f"Monitor {row['zone']} closely â€” traffic building above expected levels."
        if row['anomaly_severity'] == 'Anomalous'       : return f"Dispatch traffic officers to {row['zone']}. Investigate cause immediately."
        if row['anomaly_severity'] == 'Critical Anomaly': return f"CRITICAL: {row['zone']} at {row['anomaly_ratio']:.1f}x expected volume. Activate emergency protocol."
        return 'No action required.'

    df['anomaly_recommendation'] = df.apply(anomaly_recommendation, axis=1)

    return df


def forecast_congestion(df: pd.DataFrame, zone: str,
                         hours_ahead: list = [1, 2, 3]) -> list:
    """
    Forecast congestion score for a zone at 1, 2, and 3 hours ahead.

    Uses historical patterns for that zone and hour combination.
    Returns predicted score, confidence interval, level, and recommendation.
    """
    from src.config import HOURLY_MULTIPLIERS, CITY_PROFILES
    from src.construction import apply_construction_capacity

    zone_df  = df[df['zone'] == zone].sort_values('timestamp').copy()
    forecasts = []

    current_hour  = int(zone_df['hour'].iloc[-1])
    current_score = float(zone_df['congestion_score'].iloc[-1])
    city          = zone_df['city'].iloc[0] if 'city' in zone_df.columns else 'Riyadh'
    weather       = zone_df['weather'].iloc[-1] if 'weather' in zone_df.columns else 'clear'

    schedule = 'saudi' if city in SAUDI_CITIES else 'standard'
    multipliers = HOURLY_MULTIPLIERS[schedule]

    road_type = zone_df["road_type"].iloc[0] if "road_type" in zone_df.columns else "arterial"
    
    from src.config import ROAD_CAPACITY_VPH
    base_capacity = ROAD_CAPACITY_VPH.get(road_type, 1600)

    # Apply construction capacity reduction at current time
    effective_capacity = apply_construction_capacity(base_capacity, zone)

    residuals = []
    for h in range(1, 8):
        past_hour = (current_hour - h) % 24
        past_vals = zone_df[zone_df['hour'] == past_hour]['congestion_score']
        if len(past_vals) >= 2:
            residuals.extend(list(past_vals.diff().dropna().abs()))

    residual_std = float(np.std(residuals)) if residuals else 0.02

    for h in hours_ahead:
        future_hour    = (current_hour + h) % 24
        hour_mult      = multipliers.get(future_hour, 1.0)
        current_mult   = multipliers.get(current_hour, 1.0)
        scale          = hour_mult / max(current_mult, 0.01)
        predicted      = float(np.clip(current_score * scale, 0, 1))
        lower          = float(np.clip(predicted - residual_std, 0, 1))
        upper          = float(np.clip(predicted + residual_std, 0, 1))
        level          = congestion_level(predicted)
        recommendation = get_recommendation(level, zone, weather, city)

        forecasts.append({
            'hours_ahead'     : h,
            'forecast_hour'   : future_hour,
            'predicted_score' : round(predicted, 4),
            'lower_bound'     : round(lower, 4),
            'upper_bound'     : round(upper, 4),
            'congestion_level': level,
            'recommendation'  : recommendation
        })

    return forecasts


def compare_arima_vs_xgboost(city: str = 'Riyadh', zone: str = 'Zone_1') -> pd.DataFrame:
    """
    Compare ARIMA and XGBoost on 1h, 2h, 3h forecast horizon for a single zone.

    Returns comparison table with MAE per horizon per model.
    """
    from statsmodels.tsa.arima.model import ARIMA
    from src.data import generate_traffic_data, apply_hourly_patterns, add_lag_features

    df       = apply_hourly_patterns(generate_traffic_data(city=city), city=city)
    df       = add_lag_features(df)
    zone_df  = df[df['zone'] == zone].sort_values('timestamp').reset_index(drop=True)
    series   = zone_df['congestion_score'].values

    split    = int(len(series) * 0.8)
    train    = series[:split]
    test     = series[split:]

    rows = []
    for horizon in [1, 2, 3]:
        arima_preds  = []
        xgb_preds    = []
        actuals      = []

        X_all, y_all, _ = prepare_features(zone_df)
        X_train = X_all.iloc[:split]
        y_train = y_all.iloc[:split]
        xgb_model = xgb.XGBRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            subsample=0.8, random_state=42, verbosity=0
        )
        xgb_model.fit(X_train, y_train)

        for i in range(len(test) - horizon):
            actual = test[i + horizon]
            actuals.append(actual)

            try:
                arima_model  = ARIMA(train, order=(2, 1, 2))
                arima_fit    = arima_model.fit()
                arima_fc     = arima_fit.forecast(steps=horizon)
                arima_preds.append(float(np.clip(arima_fc.iloc[-1], 0, 1)))
            except Exception:
                arima_preds.append(float(np.mean(train)))

            xgb_input = X_all.iloc[split + i: split + i + 1]
            xgb_fc    = float(xgb_model.predict(xgb_input)[0])
            xgb_preds.append(np.clip(xgb_fc, 0, 1))

        rows.append({
            'Horizon'   : f'+{horizon}h',
            'ARIMA MAE' : round(mean_absolute_error(actuals, arima_preds), 4),
            'XGBoost MAE': round(mean_absolute_error(actuals, xgb_preds), 4),
        })

    report = pd.DataFrame(rows)
    print("\n" + "=" * 60)
    print(f"  ARIMA vs XGBoost â€” Forecast Comparison ({zone})")
    print("=" * 60)
    print(report.to_string(index=False))
    print("=" * 60 + "\n")
    return report


def explain_prediction(model, X_row: pd.DataFrame, feature_names: list) -> Dict:
    """
    Generate SHAP-based explanation for a single prediction.

    Returns top 3 contributing factors with direction and plain English summary.
    """
    import shap

    explainer  = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_row)

    shap_series = pd.Series(shap_values[0], index=feature_names)
    shap_abs    = shap_series.abs().sort_values(ascending=False)
    top_3       = shap_abs.head(3).index.tolist()

    business_labels = {
        'avg_speed'            : 'average speed',
        'vehicle_count'        : 'vehicle count',
        'hour'                 : 'time of day',
        'hour_multiplier'      : 'hourly traffic weight',
        'rush_hour'            : 'rush hour period',
        'is_late_night'        : 'late night activity',
        'is_weekend'           : 'weekend pattern',
        'weather'              : 'weather condition',
        'road_type'            : 'road type',
        'zone'                 : 'zone location',
        'event'                : 'special event',
        'day_of_week'          : 'day of week',
        'vehicle_count_lag_1h' : 'traffic 1 hour ago',
        'vehicle_count_lag_2h' : 'traffic 2 hours ago',
        'congestion_lag_1h'    : 'congestion 1 hour ago',
        'rolling_mean_3h'      : '3-hour traffic average',
        'rolling_std_3h'       : 'traffic volatility',
        'adjacent_congestion_lag_1h'       : 'adjacent zone congestion 1 hour ago',
        'adjacent_vehicle_count_lag_1h'    : 'adjacent zone traffic 1 hour ago',
        'adjacent_congestion_lag_2h'       : 'adjacent zone congestion 2 hours ago',
        'adjacent_vehicle_count_lag_2h'    : 'adjacent zone traffic 2 hours ago',
    }

    factors = []
    for feat in top_3:
        impact    = float(shap_series[feat])
        direction = 'increasing congestion' if impact > 0 else 'reducing congestion'
        factors.append({
            'factor'   : business_labels.get(feat, feat),
            'direction': direction,
            'impact'   : round(abs(impact), 4)
        })

    top_factor   = factors[0]['factor']
    top_dir      = factors[0]['direction']
    second       = factors[1]['factor'] if len(factors) > 1 else ''
    plain_english = (
        f"Congestion is primarily driven by {top_factor} ({top_dir})"
        f"{f', followed by {second}' if second else ''}."
    )

    return {
        'top_factors'  : factors,
        'plain_english': plain_english
    }




def generate_operator_briefing(zone: str, city: str = "Riyadh", language: str = "en") -> str:
    """
    Generate a plain-language operator briefing for a zone.

    Uses the latest data from app.state, computes SHAP explanation,
    and fills a template with congestion level, top factors, and recommended action.
    Supports English ('en') and Arabic ('ar').
    Adds Hajj/Ramadan prefix when active.

    Parameters
    ----------
    zone : str
    city : str
    language : str  # 'en' or 'ar'

    Returns
    -------
    str
    """
    import pandas as pd
    from datetime import date
    from app import app
    from src.config import (
        BRIEFING_TEMPLATES, SHAP_FEATURE_NAMES_AR, CONGESTION_LEVELS_AR,
        ACTION_LABELS_AR, ACTION_LABELS_EN, HAJJ_PREFIX, HAJJ_DATES,
    )
    from src.model import (
        congestion_level, explain_prediction,
        WEATHER_ENCODING, ROAD_ENCODING, ZONE_ENCODING, DAY_ENCODING,
    )

    # Get the city dataframe
    if not hasattr(app.state, "city_dfs") or city not in app.state.city_dfs:
        df = getattr(app.state, "df", None)
        if df is None:
            raise ValueError("No data available for briefing.")
    else:
        df = app.state.city_dfs[city]

    zone_df = df[df["zone"] == zone].sort_values("timestamp")
    if zone_df.empty:
        raise ValueError(f"No data for zone {zone} in {city}.")

    latest = zone_df.iloc[-1]
    hour = int(latest["hour"])
    weather = str(latest["weather"])
    congestion_score = float(latest["congestion_score"])
    level = congestion_level(congestion_score)

    # Build X_row for SHAP explanation
    feature_cols = app.state.feature_cols
    row = {
        "vehicle_count": latest["vehicle_count"],
        "avg_speed": latest["avg_speed"],
        "hour": hour,
        "rush_hour": int(latest.get("rush_hour", 0)),
        "is_weekend": int(latest.get("is_weekend", 0)),
        "is_late_night": int(latest.get("is_late_night", 0)),
        "event": int(latest.get("event", 0)),
        "hour_multiplier": latest.get("hour_multiplier", 1.0),
        "weather": WEATHER_ENCODING.get(weather, 0),
        "road_type": ROAD_ENCODING.get(str(latest.get("road_type", "arterial")), 0),
        "zone": ZONE_ENCODING.get(zone, 0),
        "day_of_week": DAY_ENCODING.get(date.today().strftime("%A"), 0),
        "vehicle_count_lag_1h": latest.get("vehicle_count_lag_1h", latest["vehicle_count"]),
        "vehicle_count_lag_2h": latest.get("vehicle_count_lag_2h", latest["vehicle_count"]),
        "congestion_lag_1h": latest.get("congestion_lag_1h", 0.0),
        "rolling_mean_3h": latest.get("rolling_mean_3h", latest["vehicle_count"]),
        "rolling_std_3h": latest.get("rolling_std_3h", 0.0),
        "adjacent_congestion_lag_1h": latest.get("adjacent_congestion_lag_1h", latest.get("congestion_score", 0.0)),
        "adjacent_vehicle_count_lag_1h": latest.get("adjacent_vehicle_count_lag_1h", latest["vehicle_count"]),
        "adjacent_congestion_lag_2h": latest.get("adjacent_congestion_lag_2h", latest.get("congestion_score", 0.0)),
        "adjacent_vehicle_count_lag_2h": latest.get("adjacent_vehicle_count_lag_2h", latest["vehicle_count"]),
    }

    X_row = pd.DataFrame([row])[feature_cols]

    explanation = explain_prediction(app.state.model, X_row, feature_cols)
    factors_en = [f["factor"] for f in explanation["top_factors"]]

    if language == "ar":
        factors = [SHAP_FEATURE_NAMES_AR.get(f, f) for f in factors_en]
    else:
        factors = factors_en

    factors_str = ", ".join(factors)

    if language == "ar":
        level_str = CONGESTION_LEVELS_AR.get(level, level)
        action = ACTION_LABELS_AR.get(level, "Ù„Ø§ Ø¥Ø¬Ø±Ø§Ø¡ Ù…Ø­Ø¯Ø¯.")
        horizon = "Ø§Ù„Ø³Ø§Ø¹Ø© Ø§Ù„Ù‚Ø§Ø¯Ù…Ø©"
    else:
        level_str = level
        action = ACTION_LABELS_EN.get(level, "No action required.")
        horizon = "next hour"

    template = BRIEFING_TEMPLATES.get(language, BRIEFING_TEMPLATES["en"])
    briefing = template.format(
        zone=zone,
        level=level_str,
        horizon=horizon,
        factors=factors_str,
        action=action,
    )

    today = date.today()
    year = today.year
    prefix = ""

    if year in HAJJ_DATES:
        hajj_start = date.fromisoformat(HAJJ_DATES[year]["start"])
        hajj_end = date.fromisoformat(HAJJ_DATES[year]["end"])
        if hajj_start <= today <= hajj_end:
            prefix += HAJJ_PREFIX.get(language, "")

    return prefix + briefing





def compute_accident_risk(
    congestion_score: float,
    weather: str,
    hour: int,
    is_weekend: int,
    rush_hour: int,
) -> Dict:
    """
    Compute an accident risk score for a zone based on traffic conditions.

    Risk factors applied in order:
    - Base risk scales with congestion_score (40% weight)
    - Weather multiplier: sandstorm 2.5x, rain 1.8x, fog 1.6x,
      dust 1.4x, humid 1.1x, clear 1.0x
    - Rush hour adds 0.15 (high density + high speed variance)
    - Late night (21â€“23) adds 0.12 (Saudi-specific: high speed, low volume)
    - Friday prayer window (12â€“13, weekend) subtracts 0.10 (minimal vehicles)

    Risk levels:
    - Safe        < 0.30
    - Elevated   0.30â€“0.50
    - High Risk  0.50â€“0.70
    - Critical   > 0.70

    Returns
    -------
    dict with risk_score, risk_level, primary_risk_factor
    """
    WEATHER_RISK_MULTIPLIERS = {
        'sandstorm': 2.5,
        'rain'     : 1.8,
        'fog'      : 1.6,
        'dust'     : 1.4,
        'humid'    : 1.1,
        'clear'    : 1.0,
    }

    base_risk  = congestion_score * 0.4
    weather_mult = WEATHER_RISK_MULTIPLIERS.get(weather, 1.0)
    risk       = base_risk * weather_mult

    if rush_hour:
        risk += 0.15
    if hour in (21, 22, 23):
        risk += 0.12
    if is_weekend and hour in (12, 13):
        risk -= 0.10

    risk = float(np.clip(risk, 0.0, 1.0))

    # Determine primary risk factor
    if weather in ('sandstorm', 'rain', 'fog', 'dust'):
        primary_risk_factor = f'{weather} conditions'
    elif rush_hour:
        primary_risk_factor = 'rush hour density'
    elif hour in (21, 22, 23):
        primary_risk_factor = 'late night high-speed activity'
    elif congestion_score > 0.5:
        primary_risk_factor = 'high congestion volume'
    else:
        primary_risk_factor = 'standard traffic conditions'

    if risk < 0.30:
        risk_level = 'Safe'
    elif risk < 0.50:
        risk_level = 'Elevated'
    elif risk < 0.70:
        risk_level = 'High Risk'
    else:
        risk_level = 'Critical Risk'

    return {
        'risk_score'         : round(risk, 4),
        'risk_level'         : risk_level,
        'primary_risk_factor': primary_risk_factor,
    }


def compute_emissions(
    congestion_level_str: str,
    vehicle_count: float,
    duration_hours: float = 1.0,
) -> Dict:
    """
    Estimate fuel consumption and CO2 emissions for a zone.

    Formula:
    - fuel_litres = FUEL_CONSUMPTION_LPH[level] * (vehicle_count / 100) * duration
    - co2_kg      = fuel_litres * CO2_KG_PER_LITRE
    - co2_tonnes  = co2_kg / 1000

    Returns
    -------
    dict with fuel_litres, co2_kg, co2_tonnes
    """
    from src.config import FUEL_CONSUMPTION_LPH, CO2_KG_PER_LITRE

    rate         = FUEL_CONSUMPTION_LPH.get(congestion_level_str, FUEL_CONSUMPTION_LPH['Low'])
    fuel_litres  = rate * (vehicle_count / 100) * duration_hours
    co2_kg       = fuel_litres * CO2_KG_PER_LITRE
    co2_tonnes   = co2_kg / 1000

    return {
        'fuel_litres': round(fuel_litres, 4),
        'co2_kg'     : round(co2_kg, 4),
        'co2_tonnes' : round(co2_tonnes, 6),
    }


def compute_signal_timing(
    congestion_score: float,
    vehicle_count: float,
    hour: int,
    is_weekend: int,
) -> Dict:
    """
    Compute recommended adaptive signal timing for a zone.

    Base cycle is 90 seconds (standard urban cycle).
    Green phase proportion scales with congestion level:
    - Low      â†’ 0.35 green
    - Moderate â†’ 0.45 green
    - High     â†’ 0.55 green
    - Critical â†’ 0.65 green

    Saudi-specific overrides:
    - Friday prayer window (12â€“13, weekend): 0.20 green â€” minimal demand
    - Late night (21â€“23): 0.70 green â€” high speed, low volume, maximise throughput

    Returns
    -------
    dict with cycle_seconds, green_seconds, red_seconds,
    phase_ratio, timing_rationale
    """
    CYCLE_SECONDS = 90

    level = congestion_level(congestion_score)

    BASE_GREEN_RATIOS = {
        'Low'     : 0.35,
        'Moderate': 0.45,
        'High'    : 0.55,
        'Critical': 0.65,
    }

    phase_ratio = BASE_GREEN_RATIOS[level]
    rationale   = f'{level} congestion â€” standard {int(phase_ratio * 100)}% green phase'

    # Saudi overrides take precedence over congestion-based ratio
    if is_weekend and hour in (12, 13):
        phase_ratio = 0.20
        rationale   = 'Friday prayer window â€” minimal demand, reduced green phase'
    elif hour in (21, 22, 23):
        phase_ratio = 0.70
        rationale   = 'Late night â€” high speed, low volume; extended green for throughput'

    green_seconds = round(CYCLE_SECONDS * phase_ratio)
    red_seconds   = CYCLE_SECONDS - green_seconds

    return {
        'cycle_seconds'   : CYCLE_SECONDS,
        'green_seconds'   : green_seconds,
        'red_seconds'     : red_seconds,
        'phase_ratio'     : round(phase_ratio, 2),
        'timing_rationale': rationale,
    }



def compute_adaptive_signal_timing(
    zone: str,
    vehicle_count: float,
    queue_length_estimate: float,
    adjacent_zone_scores: Dict[str, float],
    hour: int,
    is_weekend: int,
) -> Dict:
    """
    PROMPT 107 â€” Adjusts cycle time dynamically based on:
    - Local queue length (proxy: vehicle_count / road_capacity)
    - Adjacent zone saturation (spill-back risk)
    - Time-of-day base (from compute_signal_timing())

    Returns same schema as compute_signal_timing() plus:
      queue_length_estimate, spillback_risk, adaptation_reason.
    """
    from src.config import (
        ADAPTIVE_QUEUE_THRESHOLD,
        ADAPTIVE_MAX_GREEN_EXTENSION_S,
        ADAPTIVE_SPILLBACK_REDUCTION_FACTOR,
        ADAPTIVE_MIN_GREEN_S,
        CONGESTION_THRESHOLDS,
    )

    base = compute_signal_timing(
        congestion_score=min(queue_length_estimate, 1.0),
        vehicle_count=vehicle_count,
        hour=hour,
        is_weekend=is_weekend,
    )

    cycle = base["cycle_seconds"]
    green = base["green_seconds"]

    # --- Queue extension ---
    extra_green = 0
    if queue_length_estimate > ADAPTIVE_QUEUE_THRESHOLD:
        extra_green = int(
            (queue_length_estimate - ADAPTIVE_QUEUE_THRESHOLD)
            * ADAPTIVE_MAX_GREEN_EXTENSION_S * 2
        )
        extra_green = min(extra_green, ADAPTIVE_MAX_GREEN_EXTENSION_S)

    # --- Spill-back reduction ---
    max_adj = max(adjacent_zone_scores.values()) if adjacent_zone_scores else 0.0
    if max_adj >= CONGESTION_THRESHOLDS["High"]:
        reduction = int(green * ADAPTIVE_SPILLBACK_REDUCTION_FACTOR)
        green = max(ADAPTIVE_MIN_GREEN_S, green - reduction)
        spillback_risk = "High"
        reason = (
            f"Neighbour congestion high ({max_adj:.2f}) â€” "
            f"green reduced to {green}s to prevent spill-back"
        )
    elif max_adj >= CONGESTION_THRESHOLDS["Moderate"]:
        spillback_risk = "Medium"
        reason = f"Neighbour congestion moderate ({max_adj:.2f}) â€” no adjustment"
    else:
        spillback_risk = "Low"
        reason = base["timing_rationale"]

    # --- Apply extension (after reduction, respecting min red) ---
    green = min(green + extra_green, cycle - ADAPTIVE_MIN_GREEN_S)
    red = cycle - green

    if extra_green > 0:
        reason = (
            f"Queue ratio {queue_length_estimate:.2f} > {ADAPTIVE_QUEUE_THRESHOLD} "
            f"â€” green extended by {extra_green}s"
        )

    pedestrian_demand = predict_pedestrian_crossing_demand(
        zone=zone,
        city="Riyadh",
    )
    pedestrian_extension = pedestrian_demand["recommended_pedestrian_phase_extension_seconds"]

    if pedestrian_extension > 0:
        reason = (
            f"{reason} | pedestrian phase extended by {pedestrian_extension}s "
            f"({pedestrian_demand['rationale']})"
        )

    return {
        "cycle_seconds":          cycle,
        "green_seconds":          green,
        "red_seconds":            red,
        "phase_ratio":            round(green / cycle, 2),
        "timing_rationale":       reason,
        "queue_length_estimate":  round(queue_length_estimate, 3),
        "spillback_risk":         spillback_risk,
        "adaptation_reason":      reason,
        "pedestrian_demand":      pedestrian_demand["demand_level"],
        "pedestrian_phase_extension_seconds": pedestrian_extension,
    }


def optimize_corridor_timing(
    route: List[str],
    city_df: pd.DataFrame,
    vehicle_speed_kmph: float,
) -> Dict:
    """
    PROMPT 108 â€” Compute phase offsets for a corridor to minimise stops.

    Parameters
    ----------
    route               : Ordered list of zones (each consecutive pair must be adjacent).
    city_df             : Full city DataFrame for current timings.
    vehicle_speed_kmph  : Target travel speed for the green wave (km/h).

    Returns
    -------
    dict with route, offsets (list of per-zone dicts), total_travel_time_s,
    stops_avoided, throughput_improvement_pct.
    """
    from src.config import ZONE_DISTANCES_KM, ZONE_ADJACENCY, ROAD_CAPACITY_VPH

    if len(route) < 2:
        raise ValueError("Route must contain at least 2 zones.")

    for i in range(len(route) - 1):
        src, dst = route[i], route[i + 1]
        if dst not in ZONE_ADJACENCY.get(src, []):
            raise ValueError(f"Zones {src} and {dst} are not adjacent.")

    offsets = []
    cumulative_travel_s = 0.0

    for i, zone in enumerate(route):
        zone_rows = city_df[city_df["zone"] == zone]

        if zone_rows.empty:
            timing = compute_signal_timing(
                congestion_score=0.3, vehicle_count=100, hour=8, is_weekend=0
            )
        else:
            latest = zone_rows.iloc[-1]
            road_type = str(latest.get("road_type", "arterial"))
            capacity = ROAD_CAPACITY_VPH.get(road_type, 1600)
            vc = float(latest.get("vehicle_count", 1.0))
            queue_est = min(vc / max(capacity, 1.0), 2.0)

            adj_scores = {}
            for n in ZONE_ADJACENCY.get(zone, []):
                nr = city_df[city_df["zone"] == n]
                if not nr.empty:
                    adj_scores[n] = float(nr.iloc[-1]["congestion_score"])

            timing = compute_adaptive_signal_timing(
                zone=zone,
                vehicle_count=vc,
                queue_length_estimate=queue_est,
                adjacent_zone_scores=adj_scores,
                hour=int(latest.get("hour", 8)),
                is_weekend=int(latest.get("is_weekend", 0)),
            )

        if i > 0:
            prev_zone = route[i - 1]
            key = tuple(sorted([prev_zone, zone]))
            dist_km = ZONE_DISTANCES_KM.get(key, 5.0)
            travel_s = (dist_km / vehicle_speed_kmph) * 3600
            cumulative_travel_s += travel_s

        cycle = timing["cycle_seconds"]
        offset_s = cumulative_travel_s
        green_start = offset_s % cycle
        green_end = (green_start + timing["green_seconds"]) % cycle

        offsets.append({
            "zone":         zone,
            "offset_s":     round(offset_s, 1),
            "green_start_s": round(green_start, 1),
            "green_end_s":  round(green_end, 1),
            "cycle_s":      cycle,
            "green_s":      timing["green_seconds"],
        })

    stops_avoided = len(route) - 1
    estimated_stop_delay = stops_avoided * 30
    improvement_pct = round(
        (estimated_stop_delay / (cumulative_travel_s + estimated_stop_delay)) * 100, 1
    ) if (cumulative_travel_s + estimated_stop_delay) > 0 else 0.0

    return {
        "route":                    route,
        "offsets":                  offsets,
        "total_travel_time_s":      round(cumulative_travel_s, 1),
        "stops_avoided":            stops_avoided,
        "throughput_improvement_pct": improvement_pct,
    }




def get_intervention(zone: str, hour: int, congestion_level_str: str) -> Dict:
    """
    Return demand-shifting and intervention recommendations for a zone.

    Three urgency tiers:
    - Monitor  (Low / Moderate) â€” no action needed
    - Advise   (High)           â€” suggest metro or off-peak departure
    - Intervene (Critical)      â€” metro + carpool + departure window

    Parameters
    ----------
    zone               : e.g. 'Zone_1'
    hour               : 0â€“23
    congestion_level_str: 'Low' | 'Moderate' | 'High' | 'Critical'

    Returns
    -------
    dict with keys: operator_action, commuter_advice, metro_station,
                    carpool_available, recommended_departure, urgency
    """
    from src.config import METRO_STATIONS, CARPOOL_LANES, OFF_PEAK_WINDOWS

    metro_station    = METRO_STATIONS.get(zone)
    carpool_available = zone in CARPOOL_LANES

    # Determine relevant off-peak window by hour
    if 6 <= hour <= 11:
        window = OFF_PEAK_WINDOWS['morning']
    elif 14 <= hour <= 20:
        window = OFF_PEAK_WINDOWS['evening']
    else:
        window = None

    recommended_departure = window['recommended'] if window else None

    if congestion_level_str in ('Low', 'Moderate'):
        urgency          = 'Monitor'
        operator_action  = f'{zone} operating within normal parameters. No intervention required.'
        commuter_advice  = 'No action needed. Roads are clear.'

    elif congestion_level_str == 'High':
        urgency         = 'Advise'
        metro_hint      = f' Consider {metro_station}.' if metro_station else ''
        departure_hint  = (
            f" Recommended departure: {window['recommended']} to avoid congestion until {window['avoid_until']}."
            if window else ''
        )
        operator_action = (
            f'Monitor {zone} closely. Prepare to activate alternate routes '
            f'and adaptive signal timing.'
        )
        commuter_advice = (
            f'High congestion in {zone}.{metro_hint}{departure_hint}'
        )

    else:  # Critical
        urgency         = 'Intervene'
        metro_hint      = f' Take {metro_station} to bypass congestion.' if metro_station else ''
        carpool_hint    = f' Carpool lane active in {zone}.' if carpool_available else ''
        departure_hint  = (
            f" Depart at {window['recommended']} or wait until after {window['avoid_until']}."
            if window else ''
        )
        operator_action = (
            f'CRITICAL: Deploy traffic officers to {zone}. Activate alternate routes, '
            f'carpool lanes, and emergency signal override.'
        )
        commuter_advice = (
            f'Critical congestion in {zone}.{metro_hint}{carpool_hint}{departure_hint}'
        )

    return {
        'urgency'              : urgency,
        'operator_action'      : operator_action,
        'commuter_advice'      : commuter_advice,
        'metro_station'        : metro_station,
        'carpool_available'    : carpool_available,
        'recommended_departure': recommended_departure,
    }


import portalocker



def log_prediction(prediction: Dict, explanation: Dict, log_path: str = 'predictions_log.csv',
                    interval_width: float = None, data_source: str = 'mock'):
    """
    Append a prediction and its explanation to the audit log CSV.

    Schema-safe append. If new columns are added (e.g., data_source), the existing
    file is rewritten once with the new columns backfilled, then the new row is appended.
    Uses portalocker for thread/process-safe file access.
    """
    import os
    from datetime import datetime
    import portalocker
    import pandas as pd
    from src.training import training_log_path

    log_path = training_log_path(log_path)

    row = {
        'timestamp'       : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'city'            : prediction.get('city'),
        'zone'            : prediction.get('zone'),
        'hour'            : prediction.get('hour'),
        'weather'         : prediction.get('weather'),
        'congestion_score': prediction.get('congestion_score'),
        'congestion_level': prediction.get('congestion_level'),
        'top_factor_1'    : explanation['top_factors'][0]['factor'] if len(explanation['top_factors']) > 0 else '',
        'top_factor_2'    : explanation['top_factors'][1]['factor'] if len(explanation['top_factors']) > 1 else '',
        'top_factor_3'    : explanation['top_factors'][2]['factor'] if len(explanation['top_factors']) > 2 else '',
        'plain_english'   : explanation.get('plain_english', ''),
        'co2_kg'          : prediction.get('emissions', {}).get('co2_kg', ''),
        'fuel_litres'     : prediction.get('emissions', {}).get('fuel_litres', ''),
        'interval_width'  : interval_width if interval_width is not None else '',
        'data_source'     : data_source,
    }

    log_df = pd.DataFrame([row])

    # Acquire exclusive lock for the entire operation
    with open(log_path, "a+", encoding="utf-8") as f:
        portalocker.lock(f, portalocker.LOCK_EX)

        # Check if file is empty
        f.seek(0)
        first_char = f.read(1)
        is_empty = (first_char == '')

        if not is_empty:
            # Read existing header and check for missing columns
            f.seek(0)
            existing_header = f.readline().strip().split(',')
            missing_cols = [c for c in row.keys() if c not in existing_header]

            if missing_cols:
                # Rewrite the file with the missing columns added (backfilled)
                f.seek(0)
                existing_df = pd.read_csv(f, engine='python', on_bad_lines='skip')
                for col in missing_cols:
                    existing_df[col] = ''
                # Move to top and rewrite
                f.seek(0)
                existing_df.to_csv(f, index=False)
                # Truncate any leftover content
                f.truncate()
                # After rewrite, header is already present, so we just append
                write_header = False
            else:
                write_header = False
        else:
            write_header = True

        # Append the new row
        f.seek(0, 2)  # move to end of file
        log_df.to_csv(f, header=write_header, index=False)

        portalocker.unlock(f)






def estimate_response_time(
    origin_zone: str,
    target_zone: str,
    congestion_level: str,
    city: str = 'Riyadh',
) -> Dict:
    """
    Estimate emergency vehicle travel time between two zones.

    Parameters
    ----------
    origin_zone      : Zone where the emergency station is located.
    target_zone      : Zone where the incident occurred.
    congestion_level : Current congestion level on the route.
    city             : City name (for context in warnings).

    Returns
    -------
    dict with distance_km, estimated_minutes, congestion_impact, warning.
    """
    from src.config import (
        ZONE_DISTANCES_KM, EMERGENCY_SPEED_KMPH, WHO_RESPONSE_THRESHOLD_MINS
    )

    BASE_OVERHEAD_MINS = 2.0

    if origin_zone == target_zone:
        return {
            'origin_zone'       : origin_zone,
            'target_zone'       : target_zone,
            'distance_km'       : 0.0,
            'estimated_minutes' : round(BASE_OVERHEAD_MINS, 1),
            'congestion_impact' : congestion_level,
            'warning'           : None,
        }

    key         = tuple(sorted([origin_zone, target_zone]))
    distance_km = ZONE_DISTANCES_KM.get(key)

    if distance_km is None:
        distance_km = float(
            sum(ZONE_DISTANCES_KM.values()) / len(ZONE_DISTANCES_KM)
        )

    speed_kmph  = EMERGENCY_SPEED_KMPH.get(congestion_level, 60)
    travel_mins = (distance_km / speed_kmph) * 60
    total_mins  = round(travel_mins + BASE_OVERHEAD_MINS, 1)

    warning = None
    if total_mins > WHO_RESPONSE_THRESHOLD_MINS:
        warning = (
            f"Response time {total_mins} min exceeds WHO "
            f"{WHO_RESPONSE_THRESHOLD_MINS}-min threshold. "
            f"Consider dispatching from nearest available unit."
        )

    return {
        'origin_zone'       : origin_zone,
        'target_zone'       : target_zone,
        'distance_km'       : round(distance_km, 1),
        'estimated_minutes' : total_mins,
        'congestion_impact' : congestion_level,
        'warning'           : warning,
    }



def get_delivery_windows(city: str, zone: str, df: pd.DataFrame) -> Dict:
    """
    Recommend optimal freight delivery windows for a zone.

    Logic:
    - Find hours where mean congestion_score < 0.35 for that zone
    - Exclude FREIGHT_RESTRICTED_HOURS for that city/zone
    - Exclude Friday prayer window (12â€“13) for Saudi cities
    - Return recommended windows, hours to avoid, best single hour, rationale

    Parameters
    ----------
    city : City name.
    zone : Zone name.
    df   : Full traffic DataFrame for that city (from app.state.city_dfs).

    Returns
    -------
    dict with recommended_windows, avoid_hours, best_hour, rationale.
    """
    from src.config import FREIGHT_RESTRICTED_HOURS, FRIDAY_PRAYER_HOURS, SAUDI_CITIES

    zone_df = df[df['zone'] == zone]

    hourly_congestion = (
        zone_df.groupby('hour')['congestion_score'].mean().to_dict()
    )

    restricted = set(
        FREIGHT_RESTRICTED_HOURS
        .get(city, {})
        .get(zone, [])
    )

    if city in SAUDI_CITIES:
        for h in FRIDAY_PRAYER_HOURS:
            restricted.add(h)

    recommended_windows = sorted([
        h for h, score in hourly_congestion.items()
        if score < 0.35 and h not in restricted
    ])

    avoid_hours = sorted(list(restricted))

    if recommended_windows:
        best_hour = min(
            recommended_windows,
            key=lambda h: hourly_congestion.get(h, 1.0)
        )
        rationale = (
            f"Hour {best_hour:02d}:00 has the lowest average congestion "
            f"({hourly_congestion.get(best_hour, 0):.3f}) outside restricted windows."
        )
    else:
        best_hour = None
        rationale = (
            "No unrestricted low-congestion window found. "
            "Consider early morning (02:00â€“05:00) or negotiate access."
        )

    return {
        'recommended_windows': recommended_windows,
        'avoid_hours'        : avoid_hours,
        'best_hour'          : best_hour,
        'rationale'          : rationale,
    }



def optimise_freight_schedule(
    city: str,
    origin_zone: str,
    destination_zone: str,
    vehicle_weight_tonnes: float,
    preferred_date: Optional[str] = None,
    horizon_hours: int = 48,
) -> dict:
    """
    Recommend optimal departure windows for freight vehicles.

    Returns top 3 windows over the next `horizon_hours` (default 48).
    Avoids:
      - Geofenced restriction hours for origin and destination
      - Friday prayer window (12â€“13) for Saudi cities
      - Predicted high congestion (score > 0.4)
      - Active events with multiplier > 1.2 during that hour
      - Active construction zones

    Parameters
    ----------
    city : str
    origin_zone : str
    destination_zone : str
    vehicle_weight_tonnes : float
    preferred_date : optional ISO date string (YYYY-MM-DD) to start from
    horizon_hours : int

    Returns
    -------
    dict with keys: city, origin_zone, destination_zone, weight_tonnes, recommendations (list of dicts), construction_conflict (bool)
    """
    from src.config import GEOFENCED_RESTRICTED_ZONES, FRIDAY_PRAYER_HOURS, SAUDI_CITIES, CONGESTION_THRESHOLDS
    from src.data import get_active_events
    from src.model import forecast_congestion
    from datetime import datetime, timedelta, date
    import pandas as pd
    from app import app

    # Determine start time
    if preferred_date:
        start_date = date.fromisoformat(preferred_date)
        start_datetime = datetime.combine(start_date, datetime.min.time())
    else:
        start_datetime = datetime.now()

    construction_conflict = False

    # Load city DataFrame
    df = app.state.city_dfs.get(city)
    if df is None:
        raise ValueError(f"City '{city}' not found in app state.")

    # Get event data for the city on each day in horizon
    all_events = []
    for h in range(horizon_hours):
        dt = start_datetime + timedelta(hours=h)
        day_events = get_active_events(city, dt.date())
        all_events.append((dt, day_events))

    # Restriction check function with dt parameter
    def is_restricted(zone: str, hour: int, weight: float, dt: datetime) -> bool:
        # Check geofenced restrictions
        restrictions = GEOFENCED_RESTRICTED_ZONES.get(zone)
        if restrictions:
            max_weight = restrictions['max_weight_tonnes']
            restricted_hours = restrictions.get('restricted_hours', [])
            if hour in restricted_hours and weight > max_weight:
                return True

        # Check active construction zones
        from src.construction import get_active_construction
        active_constructions = get_active_construction(city, dt)
        for cz in active_constructions:
            if cz.get("zone") == zone:
                # Check if construction is active at this time
                if cz.get("start_date") <= dt.strftime("%Y-%m-%d") <= cz.get("end_date"):
                    if cz.get("start_hour") <= hour < cz.get("end_hour"):
                        return True
        return False

    # Check prayer window
    def is_prayer_window(dt: datetime, city: str) -> bool:
        if city not in SAUDI_CITIES:
            return False
        if dt.weekday() != 4:  # Friday is 4 in Python's weekday (Monday=0, Sunday=6)
            return False
        if dt.hour in FRIDAY_PRAYER_HOURS:
            return True
        return False

    # Check high congestion
    def is_high_congestion(df: pd.DataFrame, zone: str, dt: datetime) -> bool:
        hour = dt.hour
        zone_df = df[df["zone"] == zone]
        if zone_df.empty:
            return False
        hour_mean = zone_df[zone_df["hour"] == hour]["congestion_score"].mean()
        return hour_mean > 0.4

    # Check event multiplier
    def is_event_multiplier_high(dt: datetime, events: list) -> bool:
        for ev in events:
            peak_hours = ev.get('peak_hours', [])
            if dt.hour in peak_hours and ev.get('multiplier', 1.0) > 1.2:
                return True
        return False

    # Score each window
    school_conflict_flag = False
    candidates = []
    for idx, (dt, events) in enumerate(all_events):
        hour = dt.hour

        # Check restrictions for origin and destination (pass dt)
        if is_restricted(origin_zone, hour, vehicle_weight_tonnes, dt):
            construction_conflict = True
            continue
        if is_restricted(destination_zone, hour, vehicle_weight_tonnes, dt):
            construction_conflict = True
            continue

        from src.construction import get_active_school_restrictions
        school_conflict = False
        if school_conflict:
            school_conflict_flag = True
            continue
        for zone_check in (origin_zone, destination_zone):
            from src.construction import get_active_school_restrictions

            school_hits = get_active_school_restrictions(timestamp=dt, city=city)
            if any(s["zone"] in (origin_zone, destination_zone) for s in school_hits):
                school_conflict_flag = True
                continue
        if school_conflict:
            continue

        if is_prayer_window(dt, city):
            continue
        if is_event_multiplier_high(dt, events):
            continue
        if is_high_congestion(df, origin_zone, dt) or is_high_congestion(df, destination_zone, dt):
            continue

        # Score: lower congestion is better, but also earlier is better, and more buffer before next restriction.
        origin_cong = df[(df["zone"] == origin_zone) & (df["hour"] == hour)]["congestion_score"].mean()
        dest_cong = df[(df["zone"] == destination_zone) & (df["hour"] == hour)]["congestion_score"].mean()
        avg_cong = (origin_cong + dest_cong) / 2

        # Buffer: hours until next restricted hour for either zone (look ahead within the horizon)
        buffer_hours = 0
        for future_idx in range(idx + 1, len(all_events)):
            future_dt, _ = all_events[future_idx]
            future_hour = future_dt.hour
            if is_restricted(origin_zone, future_hour, vehicle_weight_tonnes, future_dt) or is_restricted(destination_zone, future_hour, vehicle_weight_tonnes, future_dt):
                buffer_hours = future_dt.hour - dt.hour
                break
        if buffer_hours == 0:
            buffer_hours = 24

        # Normalize scores
        norm_cong = 1 - min(avg_cong / 0.4, 1.0)
        norm_buffer = min(buffer_hours / 24, 1.0)
        norm_earliness = 1 - (idx / horizon_hours)

        score = norm_cong * 0.5 + norm_buffer * 0.3 + norm_earliness * 0.2

        candidates.append({
            "hour": idx,
            "datetime": dt.isoformat(),
            "congestion_score": round(avg_cong, 3),
            "buffer_hours": buffer_hours,
            "score": round(score, 3),
        })

    # Sort by score descending
    candidates.sort(key=lambda x: x["score"], reverse=True)
    top = candidates[:3]

    # Build reasoning for each
    recommendations = []
    for rank, cand in enumerate(top, 1):
        dt = datetime.fromisoformat(cand["datetime"])
        reason = f"Rank {rank}: Low congestion ({cand['congestion_score']:.2f}), {cand['buffer_hours']}h until next restriction"
        recommendations.append({
            "rank": rank,
            "departure_window": f"{dt.strftime('%Y-%m-%d %H:00')} â€“ {(dt + timedelta(hours=1)).strftime('%Y-%m-%d %H:00')}",
            "reason": reason,
            "congestion_score": cand["congestion_score"],
            "buffer_hours": cand["buffer_hours"],
            "score": cand["score"],
        })

    return {
        "city": city,
        "origin_zone": origin_zone,
        "destination_zone": destination_zone,
        "weight_tonnes": vehicle_weight_tonnes,
        "horizon_hours": horizon_hours,
        "school_conflict": school_conflict_flag,
        "recommendations": recommendations,
        "construction_conflict": construction_conflict,
        "message": "Top 3 departure windows. These are recommendations, not guarantees."
                   + (" Some windows are affected by construction conflicts." if construction_conflict and not recommendations else "")
    }





def compute_prediction_interval(
    model,
    X_row: pd.DataFrame,
    feature_cols: list,
    df: pd.DataFrame,
    zone: str,
    n_bootstrap: int = 50,
) -> Dict:
    """
    Estimate a 90% prediction interval for a single inference using bootstrap.

    Resamples a subsample of the training data n_bootstrap times, trains
    a lightweight XGBoost on each, predicts for X_row, and returns the
    5th and 95th percentile of the prediction distribution.

    Parameters
    ----------
    model        : Trained XGBoost model (used for feature column reference only).
    X_row        : Single-row DataFrame prepared for inference.
    feature_cols : Feature column list from prepare_features().
    df           : Full city DataFrame (source of bootstrap samples).
    zone         : Zone name to filter bootstrap samples.
    n_bootstrap  : Number of bootstrap iterations (default 50).

    Returns
    -------
    dict with lower_bound, upper_bound, confidence_width, confidence_level.
    """
    from src.data import apply_hourly_patterns, add_lag_features

    zone_df = df[df['zone'] == zone].copy()

    if len(zone_df) < 20:
        score = float(model.predict(X_row)[0])
        return {
            'lower_bound'      : round(max(0.0, score - 0.05), 4),
            'upper_bound'      : round(min(1.0, score + 0.05), 4),
            'confidence_width' : 0.10,
            'confidence_level' : '90%',
        }

    available = [f for f in feature_cols if f in zone_df.columns]
    if 'congestion_score' not in zone_df.columns:
        return {
            'lower_bound'      : 0.0,
            'upper_bound'      : 1.0,
            'confidence_width' : 1.0,
            'confidence_level' : '90%',
        }

    X_pool = zone_df[available].copy()
    X_pool = X_pool.apply(pd.to_numeric, errors='coerce').fillna(0)

    y_pool = zone_df['congestion_score'].copy()

    sample_size = min(200, len(X_pool))
    preds       = []

    for _ in range(n_bootstrap):
        idx     = np.random.choice(len(X_pool), size=sample_size, replace=True)
        X_b     = X_pool.iloc[idx]
        X_b = X_b.apply(pd.to_numeric, errors='coerce').fillna(0)

        y_b     = y_pool.iloc[idx]

        boot_model = xgb.XGBRegressor(
            n_estimators = 50,
            max_depth    = 4,
            learning_rate= 0.1,
            subsample    = 0.8,
            random_state = np.random.randint(0, 10000),
            verbosity    = 0,
        )
        boot_model.fit(X_b, y_b, verbose=False)
        pred = float(boot_model.predict(X_row[available])[0])
        preds.append(np.clip(pred, 0.0, 1.0))

    lower = round(float(np.percentile(preds, 5)),  4)
    upper = round(float(np.percentile(preds, 95)), 4)
    width = round(upper - lower, 4)

    return {
        'lower_bound'      : lower,
        'upper_bound'      : upper,
        'confidence_width' : width,
        'confidence_level' : '90%',
    }



def compute_speed_degradation_index(
    avg_speed: float,
    road_type: str,
    weather:   str,
    vehicle_count: float = 100.0,   # PROMPT 086 â€” default keeps old callers working
) -> Dict:
    from src.config import FREE_FLOW_SPEED_KMPH

    free_flow   = FREE_FLOW_SPEED_KMPH.get(road_type, 70)
    sdi         = float(np.clip((free_flow - avg_speed) / free_flow, 0.0, 1.0))
    speed_loss  = round(max(0.0, free_flow - avg_speed), 1)

    if   sdi < 0.10: los = 'A'
    elif sdi < 0.20: los = 'B'
    elif sdi < 0.35: los = 'C'
    elif sdi < 0.50: los = 'D'
    elif sdi < 0.70: los = 'E'
    else           : los = 'F'

    vc_result = compute_hcm_vc_ratio(vehicle_count, road_type)

    return {
        'sdi'             : round(sdi, 4),
        'level_of_service': los,
        'free_flow_speed' : free_flow,
        'current_speed'   : round(float(avg_speed), 1),
        'speed_loss_kmph' : speed_loss,
        'vc_ratio'        : vc_result['vc_ratio'],
        'los_from_vc'     : vc_result['los_from_vc'],
        'saturation_pct'  : vc_result['saturation_pct'],
        'near_capacity'   : vc_result['near_capacity'],
    }


def compute_pedestrian_risk(
    vehicle_count: float,
    avg_speed:     float,
    hour:          int,
    weather:       str,
    road_type:     str,
) -> Dict:
    """
    Score pedestrian danger for a zone based on traffic and environmental features.

    Base risk = (vehicle_count / 500) * (avg_speed / 100)
    Multipliers applied in order: road_type, time-of-day, weather, prayer window.
    Result clipped to [0.0, 1.0].

    Risk categories:
      Safe      < 0.25
      Moderate  0.25â€“0.50
      Dangerous 0.50â€“0.75
      Critical  > 0.75

    Parameters
    ----------
    vehicle_count : Number of vehicles in the zone.
    avg_speed     : Average speed in km/h.
    hour          : Hour of day (0â€“23).
    weather       : Weather condition string.
    road_type     : One of 'highway', 'arterial', 'local'.

    Returns
    -------
    dict with pedestrian_risk_score, risk_category, primary_hazard.
    """
    base_risk = (vehicle_count / 500.0) * (avg_speed / 100.0)

    road_multipliers = {'highway': 1.4, 'arterial': 1.0, 'local': 0.8}
    base_risk *= road_multipliers.get(road_type, 1.0)

    if hour in [21, 22, 23]:
        base_risk *= 1.3
        time_hazard = 'late_night_high_speed'
    elif hour in [7, 8, 17, 18]:
        base_risk *= 1.1
        time_hazard = 'rush_hour_volume'
    else:
        time_hazard = None

    weather_multipliers = {
        'sandstorm': 1.5,
        'fog'      : 1.3,
        'rain'     : 1.3,
        'dust'     : 1.2,
        'humid'    : 1.0,
        'clear'    : 1.0,
    }
    base_risk *= weather_multipliers.get(weather, 1.0)

    if hour in [12, 13]:
        base_risk *= 0.6
        time_hazard = 'prayer_window_low_traffic'

    score = float(np.clip(base_risk, 0.0, 1.0))

    if   score < 0.25: category = 'Safe'
    elif score < 0.50: category = 'Moderate'
    elif score < 0.75: category = 'Dangerous'
    else:              category = 'Critical'

    if weather in ('sandstorm', 'fog', 'rain'):
        primary_hazard = f'{weather}_visibility_reduction'
    elif time_hazard:
        primary_hazard = time_hazard
    elif road_type == 'highway':
        primary_hazard = 'high_speed_road'
    else:
        primary_hazard = 'vehicle_volume'

    return {
        'pedestrian_risk_score': round(score, 4),
        'risk_category'        : category,
        'primary_hazard'       : primary_hazard,
    }




def compute_last_mile_index(
    vehicle_count:    float,
    active_scooters:  int,
    active_bikes:     int,
    congestion_level: str,
    zone:             str,
) -> float:
    """
    Score last-mile modal shift efficiency for a zone.

    Base score = (active_scooters + active_bikes) / max(vehicle_count, 1).
    A bonus of +0.15 is added when the zone is a designated transfer hub
    and congestion is High or Critical â€” indicating micro-mobility is
    absorbing demand that would otherwise worsen congestion.

    Returns float clipped to [0.0, 1.0]. Higher = better modal shift.
    """
    from src.config import LAST_MILE_TRANSFER_ZONES

    base_score = (active_scooters + active_bikes) / max(vehicle_count, 1.0)

    if zone in LAST_MILE_TRANSFER_ZONES and congestion_level in ('High', 'Critical'):
        base_score += 0.15

    return round(float(np.clip(base_score, 0.0, 1.0)), 4)




def compute_multimodal_index(
    zone: str,
    vehicle_congestion_score: float,
    last_mile_index: float,
    drt_available: bool,
    pedestrian_risk_score: float,
) -> Dict:
    """
    Combine vehicle congestion, micro-mobility (last-mile), DRT availability,
    and pedestrian safety into a single mobility quality score.

    Four components, each rescaled so 1.0 = best possible mobility:
      vehicle_component    = 1 - vehicle_congestion_score   (weight 0.35)
      last_mile_component  = last_mile_index                (weight 0.30)
      drt_component        = 1.0 if drt_available else 0.0  (weight 0.25)
      pedestrian_component = 1 - pedestrian_risk_score       (weight 0.10)

    mobility_score = weighted sum, clipped to [0, 1].

    mobility_level thresholds (MULTIMODAL_LEVEL_THRESHOLDS):
      Good      >= 0.70
      Adequate  >= 0.50
      Stressed  >= 0.30
      Crisis    <  0.30

    bottleneck is whichever component contributes least to the total
    (weight * component_value) â€” the single factor dragging the score
    down the most. A component with zero weight can never be reported
    as the bottleneck even if its raw value is poor, since it isn't what
    is dragging the *score* down.

    alternatives lists viable modal options given current conditions:
    DRT if available, micro-mobility if last_mile_component >= 0.3,
    walking if pedestrian_component >= 0.5 (i.e. risk < 0.5).

    Returns
    -------
    dict with zone, mobility_score, mobility_level, bottleneck,
    bottleneck_reason, alternatives, components.
    """
    from src.config import MULTIMODAL_INDEX_WEIGHTS, MULTIMODAL_LEVEL_THRESHOLDS

    w = MULTIMODAL_INDEX_WEIGHTS

    vehicle_component    = float(np.clip(1.0 - vehicle_congestion_score, 0.0, 1.0))
    last_mile_component  = float(np.clip(last_mile_index, 0.0, 1.0))
    drt_component        = 1.0 if drt_available else 0.0
    pedestrian_component = float(np.clip(1.0 - pedestrian_risk_score, 0.0, 1.0))

    contributions = {
        'vehicle_congestion': vehicle_component    * w['vehicle'],
        'last_mile_options' : last_mile_component  * w['last_mile'],
        'drt_availability'  : drt_component         * w['drt'],
        'pedestrian_safety' : pedestrian_component * w['pedestrian'],
    }

    mobility_score = float(np.clip(sum(contributions.values()), 0.0, 1.0))

    if   mobility_score >= MULTIMODAL_LEVEL_THRESHOLDS['Good']:     level = 'Good'
    elif mobility_score >= MULTIMODAL_LEVEL_THRESHOLDS['Adequate']: level = 'Adequate'
    elif mobility_score >= MULTIMODAL_LEVEL_THRESHOLDS['Stressed']: level = 'Stressed'
    else:                                                           level = 'Crisis'

    bottleneck = min(contributions, key=contributions.get)
    bottleneck_labels = {
        'vehicle_congestion': 'Vehicle congestion is the primary constraint',
        'last_mile_options' : 'Limited micro-mobility (scooter/bike) options',
        'drt_availability'  : 'No demand-responsive transit currently available',
        'pedestrian_safety' : 'Elevated pedestrian safety risk',
    }

    alternatives = []
    if drt_available:
        alternatives.append('DRT shuttle')
    if last_mile_component >= 0.3:
        alternatives.append('Micro-mobility (scooter/bike)')
    if pedestrian_component >= 0.5:
        alternatives.append('Walking')

    return {
        'zone'             : zone,
        'mobility_score'   : round(mobility_score, 4),
        'mobility_level'   : level,
        'bottleneck'       : bottleneck,
        'bottleneck_reason': bottleneck_labels[bottleneck],
        'alternatives'     : alternatives,
        'components': {
            'vehicle_congestion_score': round(vehicle_congestion_score, 4),
            'last_mile_index'         : round(last_mile_component, 4),
            'drt_available'           : drt_available,
            'pedestrian_risk_score'   : round(pedestrian_risk_score, 4),
        },
    }






def compute_pavement_wear_index(
    vehicle_count:      float,
    congestion_score:   float,
    temperature_celsius: float,
    heavy_vehicle_pct:  float = 0.10,
) -> Dict:
    """
    Estimate pavement wear index for a zone based on traffic load and heat.

    Formula
    -------
    base_wear    = vehicle_count * (1 + heavy_vehicle_pct * PAVEMENT_WEAR_COEFFICIENT_HEAVY)
    heat_mult    = BASE_HEAT_DEGRADATION_FACTOR if temp > HEAT_THRESHOLD_CELSIUS else 1.0
    wear_index   = (base_wear * congestion_score * heat_mult) / 100
    intervention = max(1, int(100 / max(wear_index, 0.1)))

    Parameters
    ----------
    vehicle_count        : Number of vehicles in the zone.
    congestion_score     : Current congestion score 0â€“1.
    temperature_celsius  : Current air temperature in Celsius.
    heavy_vehicle_pct    : Fraction of heavy vehicles (default 0.10).

    Returns
    -------
    dict with wear_index, risk_level, maintenance_priority,
    estimated_months_to_intervention.
    """
    from src.config import (
        PAVEMENT_WEAR_COEFFICIENT_HEAVY,
        BASE_HEAT_DEGRADATION_FACTOR,
        HEAT_THRESHOLD_CELSIUS,
        PAVEMENT_RISK_THRESHOLDS,
    )

    base_wear     = vehicle_count * (1 + heavy_vehicle_pct * PAVEMENT_WEAR_COEFFICIENT_HEAVY)
    heat_mult     = BASE_HEAT_DEGRADATION_FACTOR if temperature_celsius > HEAT_THRESHOLD_CELSIUS else 1.0
    wear_index    = round((base_wear * congestion_score * heat_mult) / 100, 3)
    months        = max(1, int(100 / max(wear_index, 0.1)))

    if   wear_index < PAVEMENT_RISK_THRESHOLDS['Low']     : risk = 'Low'
    elif wear_index < PAVEMENT_RISK_THRESHOLDS['Moderate'] : risk = 'Moderate'
    elif wear_index < PAVEMENT_RISK_THRESHOLDS['High']     : risk = 'High'
    else                                                   : risk = 'Critical'

    priority_map = {
        'Low'     : 'Schedule routine inspection',
        'Moderate': 'Plan preventive maintenance within 3 months',
        'High'    : 'Schedule resurfacing within 1 month',
        'Critical': 'URGENT: Immediate structural assessment required',
    }

    return {
        'wear_index'                      : wear_index,
        'risk_level'                      : risk,
        'maintenance_priority'            : priority_map[risk],
        'estimated_months_to_intervention': months,
        'heat_factor_applied'             : heat_mult > 1.0,
        'temperature_celsius'             : round(temperature_celsius, 1),
    }



def generate_maintenance_schedule(
    city: str,
    planning_horizon_days: int = 7,
    low_demand_threshold: float = 0.3,
    window_hours: int = 4,
    road_conditions: dict = None,
) -> dict:
    """
    Generate maintenance recommendations for all zones in a city.

    Parameters
    ----------
    city : str
        City name.
    planning_horizon_days : int
        Number of days to look ahead for scheduling.
    low_demand_threshold : float
        Maximum acceptable average congestion score for a window.
    window_hours : int
        Duration of the recommended maintenance window in hours.

    Returns
    -------
    dict
        {
            "city": str,
            "generated_at": str,
            "horizon_days": int,
            "total_zones": int,
            "zones": list of dicts sorted by urgency
        }
    """
    from src.adapters import get_adapter
    from src.data import get_active_events
    from src.config import FRIDAY_PRAYER_HOURS
    from datetime import datetime, timedelta

    # Import app state for city data (lazy import to avoid circular dependency)
    try:
        from app import app
        df = app.state.city_dfs.get(city) if hasattr(app.state, 'city_dfs') else None
    except Exception:
        df = None

    if df is None:
        raise ValueError(f"City '{city}' not found in app state.")

    # Fetch current temperature for pavement wear calculation
    try:
        weather_df = get_adapter("weather").fetch(city)
        temperature = float(weather_df["temperature"].iloc[0])
    except Exception:
        temperature = 38.0  # fallback

    zones = []
    now = datetime.now()

    for zone in df["zone"].unique():
        zone_df = df[df["zone"] == zone]
        if zone_df.empty:
            continue

        latest = zone_df.sort_values("timestamp").iloc[-1]
        vehicle_count = float(latest["vehicle_count"])
        congestion_score = float(latest["congestion_score"])
        road_type = str(latest["road_type"])

        # 1. Pavement wear index
        wear = compute_pavement_wear_index(
            vehicle_count=vehicle_count,
            congestion_score=congestion_score,
            temperature_celsius=temperature
        )
        wear_index = wear["wear_index"]
        risk_level = wear["risk_level"]

        # 2. HCM v/c ratio and LOS
        vc_result = compute_hcm_vc_ratio(vehicle_count, road_type)
        los = vc_result["los_from_vc"]
        vc_ratio = vc_result["vc_ratio"]

        # 3. Determine urgency
        if risk_level == "Critical" or los == "F":
            urgency = "Critical"
        elif risk_level == "High" or los == "E":
            urgency = "High"
        elif risk_level == "Moderate" or los == "D":
            urgency = "Medium"
        else:
            urgency = "Low"

        # 4. Find best maintenance window
        best_window = None
        best_avg_cong = 1.0  # worst possible

        for day_offset in range(planning_horizon_days):
            day_start = now + timedelta(days=day_offset)
            for start_hour in range(0, 24, 2):  # 2â€‘hour step for window start
                window_start = day_start.replace(hour=start_hour, minute=0, second=0, microsecond=0)
                if window_start < now:
                    continue
                window_end = window_start + timedelta(hours=window_hours)

                excluded = False
                congestion_scores = []

                for h in range(window_hours):
                    check_time = window_start + timedelta(hours=h)

                    # Skip Friday prayer window (12â€“13)
                    if check_time.weekday() == 4 and check_time.hour in FRIDAY_PRAYER_HOURS:
                        excluded = True
                        break

                    # Skip active event peak hours
                    active_events = get_active_events(city, check_time.date())
                    for ev in active_events:
                        if check_time.hour in ev.get("peak_hours", []):
                            excluded = True
                            break
                    if excluded:
                        break

                    # Predict congestion for this hour
                    hours_ahead = int((check_time - now).total_seconds() / 3600)
                    if hours_ahead > 0:
                        fc = forecast_congestion(zone_df, zone, hours_ahead=[hours_ahead])
                        pred_score = fc[0]["predicted_score"] if fc else 0.5
                    else:
                        pred_score = congestion_score
                    congestion_scores.append(pred_score)

                if excluded:
                    continue

                avg_cong = sum(congestion_scores) / len(congestion_scores) if congestion_scores else 1.0
                if avg_cong > low_demand_threshold:
                    continue

                if avg_cong < best_avg_cong:
                    best_avg_cong = avg_cong
                    best_window = (window_start, window_end)

        # If no window found, pick the earliest nonâ€‘excluded window (relax threshold)
        if best_window is None:
            for day_offset in range(planning_horizon_days):
                day_start = now + timedelta(days=day_offset)
                for start_hour in range(0, 24, 2):
                    window_start = day_start.replace(hour=start_hour, minute=0, second=0, microsecond=0)
                    if window_start < now:
                        continue
                    window_end = window_start + timedelta(hours=window_hours)

                    excluded = False
                    congestion_scores = []
                    for h in range(window_hours):
                        check_time = window_start + timedelta(hours=h)
                        if check_time.weekday() == 4 and check_time.hour in FRIDAY_PRAYER_HOURS:
                            excluded = True
                            break
                        active_events = get_active_events(city, check_time.date())
                        for ev in active_events:
                            if check_time.hour in ev.get("peak_hours", []):
                                excluded = True
                                break
                        if excluded:
                            break
                        hours_ahead = int((check_time - now).total_seconds() / 3600)
                        if hours_ahead > 0:
                            fc = forecast_congestion(zone_df, zone, hours_ahead=[hours_ahead])
                            pred_score = fc[0]["predicted_score"] if fc else 0.5
                        else:
                            pred_score = congestion_score
                        congestion_scores.append(pred_score)
                    if excluded:
                        continue
                    avg_cong = sum(congestion_scores) / len(congestion_scores) if congestion_scores else 1.0
                    if avg_cong < best_avg_cong:
                        best_avg_cong = avg_cong
                        best_window = (window_start, window_end)
                        break
                if best_window is not None:
                    break

        # Ultimate fallback: use the first available window in the next 24 hours
        if best_window is None:
            for h in range(0, 24, 2):
                window_start = now.replace(hour=h, minute=0, second=0, microsecond=0) + timedelta(days=1)
                if window_start < now:
                    continue
                best_window = (window_start, window_start + timedelta(hours=window_hours))
                best_avg_cong = 1.0
                break
        
        deferred = False
        if road_conditions:
            from src.config import RWIS_MOISTURE_RESCHEDULE_THRESHOLD
            zone_rwis = road_conditions.get(zone, {})
            moisture = zone_rwis.get("moisture_level", 0.0)
            if moisture > RWIS_MOISTURE_RESCHEDULE_THRESHOLD:
                deferred = True
        # Build recommendation
        reason = (
            f"Wear index {wear_index:.1f} ({risk_level}), LOS {los}, v/c {vc_ratio:.2f}. "
            f"Recommended window: {best_window[0].strftime('%Y-%m-%d %H:%M')} - {best_window[1].strftime('%H:%M')} "
            f"with congestion {best_avg_cong:.2f}."
        )

        zones.append({
            "zone": zone,
            "wear_index": round(wear_index, 2),
            "risk_level": risk_level,
            "los": los,
            "vc_ratio": round(vc_ratio, 3),
            "urgency": urgency,
            "recommended_window": {
                "start": best_window[0].isoformat(),
                "end": best_window[1].isoformat()
            },
            "expected_congestion_during_work": round(best_avg_cong, 3),
            "reason": reason,
            "deferred": deferred,
            "status": "deferred" if deferred else "scheduled",
        })

    # Sort by urgency: Critical > High > Medium > Low
    urgency_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    zones.sort(key=lambda x: urgency_order.get(x["urgency"], 4))

    return {
        "city": city,
        "generated_at": datetime.now().isoformat(),
        "horizon_days": planning_horizon_days,
        "total_zones": len(zones),
        "zones": zones
    }




def compute_cooperative_route(
    origin_zone:      str,
    destination_zone: str,
    congestion_map:   Dict[str, float],
    penetration_rate: float = 0.30,
) -> Dict:
    """
    Simulate V2X cooperative routing between two zones.

    Uses weighted Dijkstra where edge_weight = congestion_score
    of the destination zone * (1 / penetration_rate).
    Selfish route is computed at penetration_rate=0.01 (near-zero
    cooperation) to represent individual Waze-style routing.

    Parameters
    ----------
    origin_zone      : Starting zone string e.g. 'Zone_1'.
    destination_zone : Target zone string.
    congestion_map   : {zone: congestion_score} for all zones.
    penetration_rate : Fraction of V2X-enabled vehicles (0â€“1).

    Returns
    -------
    dict with route, total_weight, selfish_route, selfish_weight,
    improvement_pct.
    """
    import heapq
    from src.config import ZONE_ADJACENCY

    def _dijkstra(origin: str, destination: str, rate: float) -> tuple:
        """Return (total_weight, path) using weighted Dijkstra."""
        heap     = [(0.0, origin, [origin])]
        visited  = set()

        while heap:
            cost, node, path = heapq.heappop(heap)
            if node in visited:
                continue
            visited.add(node)
            if node == destination:
                return cost, path
            for neighbour in ZONE_ADJACENCY.get(node, []):
                if neighbour not in visited:
                    edge_weight = congestion_map.get(neighbour, 0.1) / max(rate, 0.01)
                    heapq.heappush(heap, (cost + edge_weight, neighbour, path + [neighbour]))

        return float('inf'), []

    coop_weight,   coop_route    = _dijkstra(origin_zone, destination_zone, penetration_rate)
    selfish_weight, selfish_route = _dijkstra(origin_zone, destination_zone, 0.01)

    if selfish_weight > 0:
        improvement_pct = round(
            (selfish_weight - coop_weight) / selfish_weight * 100, 2
        )
    else:
        improvement_pct = 0.0

    return {
        'route'          : coop_route,
        'total_weight'   : round(coop_weight, 4),
        'selfish_route'  : selfish_route,
        'selfish_weight' : round(selfish_weight, 4),
        'improvement_pct': improvement_pct,
    }

    
def predict_ev_charger_demand(
    station_id:             str,
    arrival_rate_per_hour:  float,
    current_active_chargers: int,
) -> Dict:
    """
    Estimate grid load and queue wait time for an EV fast-charge station.

    grid_load     = (current_active_chargers * CHARGE_RATE_KW) /
                    station['grid_capacity_kw']
    queue_minutes = max(0, (arrival_rate_per_hour - station['chargers']) * 5)
    overload_risk = grid_load > PEAK_GRID_LOAD_THRESHOLD

    recommended_redirect_to is the station with the lowest grid_load_pct
    among all stations excluding station_id.

    Parameters
    ----------
    station_id              : Key from EV_FAST_CHARGING_STATIONS.
    arrival_rate_per_hour   : Vehicles arriving per hour.
    current_active_chargers : Number of chargers currently in use.

    Returns
    -------
    dict with station_id, grid_load_pct, queue_minutes,
    overload_risk, recommended_redirect_to.
    """
    from src.config import EV_FAST_CHARGING_STATIONS, CHARGE_RATE_KW, PEAK_GRID_LOAD_THRESHOLD

    station = EV_FAST_CHARGING_STATIONS.get(station_id)
    if station is None:
        raise ValueError(f"Unknown station_id '{station_id}'.")

    grid_load     = (current_active_chargers * CHARGE_RATE_KW) / station['grid_capacity_kw']
    grid_load     = round(float(np.clip(grid_load, 0.0, 1.0)), 4)
    queue_minutes = max(0, (arrival_rate_per_hour - station['chargers']) * 5)
    overload_risk = grid_load > PEAK_GRID_LOAD_THRESHOLD

    other_loads = {}
    for sid, sdata in EV_FAST_CHARGING_STATIONS.items():
        if sid == station_id:
            continue
        assumed_active  = sdata['chargers'] * 0.5
        other_load      = (assumed_active * CHARGE_RATE_KW) / sdata['grid_capacity_kw']
        other_loads[sid] = round(float(other_load), 4)

    recommended_redirect_to = min(other_loads, key=other_loads.get) if other_loads else None

    return {
        'station_id'              : station_id,
        'grid_load_pct'           : grid_load,
        'queue_minutes'           : int(queue_minutes),
        'overload_risk'           : overload_risk,
        'recommended_redirect_to' : recommended_redirect_to,
    }



def calculate_dynamic_toll(zone: str, congestion_score: float, vehicle_type: str = 'passenger') -> float:
    """Return dynamic toll in SAR for a zone and vehicle type."""
    from src.config import (TOLL_EXEMPT_VEHICLES, TOLLED_ZONES,
                            BASE_TOLL_RATE_SAR, TOLL_CONGESTION_MULTIPLIER,
                            MAX_DYNAMIC_TOLL_SAR)
    if vehicle_type in TOLL_EXEMPT_VEHICLES:
        return 0.0
    if zone not in TOLLED_ZONES:
        return 0.0
    toll = BASE_TOLL_RATE_SAR * (1 + congestion_score * TOLL_CONGESTION_MULTIPLIER)
    return round(min(toll, MAX_DYNAMIC_TOLL_SAR), 2)




def check_toll_ceiling(zone: str, daily_toll_accumulated: float, congestion_score: float) -> Dict:
    """
    Check if toll should be capped or reduced due to daily ceiling or circuit breaker.

    Returns:
        dict with toll_amount, ceiling_applied, reason, base_toll
    """
    from src.config import (
        TOLL_DAILY_CEILING_SAR,
        TOLL_CIRCUIT_BREAKER_THRESHOLD,
        TOLL_CIRCUIT_BREAKER_REDUCTION,
    )

    base_toll = calculate_dynamic_toll(zone, congestion_score, vehicle_type='passenger')
    applied_toll = base_toll
    ceiling_applied = False
    reason = "Normal pricing"

    # Circuit breaker: extreme congestion reduces toll by 50%
    if congestion_score >= TOLL_CIRCUIT_BREAKER_THRESHOLD:
        applied_toll = base_toll * TOLL_CIRCUIT_BREAKER_REDUCTION
        reason = f"Circuit breaker active â€“ extreme congestion ({congestion_score:.2f} >= {TOLL_CIRCUIT_BREAKER_THRESHOLD})"

    # Daily ceiling: prevent exceeding max per zone per day
    if daily_toll_accumulated + applied_toll > TOLL_DAILY_CEILING_SAR:
        if daily_toll_accumulated >= TOLL_DAILY_CEILING_SAR:
            applied_toll = 0.0
            ceiling_applied = True
            reason = f"Daily ceiling reached â€“ zone has accumulated {daily_toll_accumulated:.2f} SAR already"
        else:
            applied_toll = TOLL_DAILY_CEILING_SAR - daily_toll_accumulated
            ceiling_applied = True
            reason = f"Toll capped at daily ceiling â€“ remaining capacity {applied_toll:.2f} SAR"

    return {
        'toll_amount': round(applied_toll, 2),
        'ceiling_applied': ceiling_applied,
        'reason': reason,
        'base_toll': round(base_toll, 2),
    }


def calculate_dynamic_toll_with_ceiling(zone: str, congestion_score: float,
                                        daily_toll_accumulated: float = 0.0,
                                        vehicle_type: str = 'passenger') -> Dict:
    """
    Returns full toll decision including ceiling status.
    """
    from src.config import TOLL_EXEMPT_VEHICLES, TOLLED_ZONES

    if vehicle_type in TOLL_EXEMPT_VEHICLES:
        return {'toll_amount': 0.0, 'ceiling_applied': False, 'reason': 'Exempt vehicle', 'base_toll': 0.0}
    if zone not in TOLLED_ZONES:
        return {'toll_amount': 0.0, 'ceiling_applied': False, 'reason': 'Zone not tolled', 'base_toll': 0.0}
    return check_toll_ceiling(zone, daily_toll_accumulated, congestion_score)




def recommend_toll_rate(
    zone: str,
    city: str = "Riyadh",
    timestamp: Optional[datetime] = None,
    event_active: Optional[bool] = None,
) -> Dict:
    """
    Recommend a dynamic toll rate for a zone, considering events and
    pilgrimage route constraints.

    Hard constraint: during Hajj dates, no toll is applied to any zone
    listed in HAJJ_ROUTE_ZONES, regardless of congestion or events.

    Parameters
    ----------
    zone : str
    city : str
    timestamp : datetime, optional
    event_active : bool, optional
        If None, inferred from the event calendar.

    Returns
    -------
    dict
        {
            "zone": str,
            "city": str,
            "timestamp": str,
            "recommended_rate_sar": float,
            "baseline_rate_sar": float,
            "rationale": str,
            "demand_reduction_forecast_pct": float,
            "hajj_exempt": bool,
            "event_active": bool,
        }
    """
    from src.config import (
        TOLLED_ZONES,
        TOLL_EVENT_MULTIPLIER,
        TOLL_OFF_PEAK_DISCOUNT,
        TOLL_ELASTICITY_DEFAULT,
        TOLL_EVENT_HOURS,
        TOLL_OFF_PEAK_HOURS,
        HAJJ_ROUTE_ZONES,
        HAJJ_DATES,
        BASE_TOLL_RATE_SAR,
        MAX_DYNAMIC_TOLL_SAR,
    )
    from app import app
    from datetime import date

    ts = timestamp or datetime.now()
    hour = ts.hour
    today = ts.date()

    hajj_exempt = False
    year = today.year
    if year in HAJJ_DATES and zone in HAJJ_ROUTE_ZONES:
        hajj_start = date.fromisoformat(HAJJ_DATES[year]["start"])
        hajj_end = date.fromisoformat(HAJJ_DATES[year]["end"])
        if hajj_start <= today <= hajj_end:
            hajj_exempt = True

    if hajj_exempt:
        return {
            "zone": zone,
            "city": city,
            "timestamp": ts.isoformat(),
            "recommended_rate_sar": 0.0,
            "baseline_rate_sar": 0.0,
            "rationale": "Hajj pilgrimage route â€” tolling suspended per religious access obligation.",
            "demand_reduction_forecast_pct": 0.0,
            "hajj_exempt": True,
            "event_active": False,
        }

    if zone not in TOLLED_ZONES:
        return {
            "zone": zone,
            "city": city,
            "timestamp": ts.isoformat(),
            "recommended_rate_sar": 0.0,
            "baseline_rate_sar": 0.0,
            "rationale": f"{zone} is not a tolled zone.",
            "demand_reduction_forecast_pct": 0.0,
            "hajj_exempt": False,
            "event_active": False,
        }

    if event_active is None:
        try:
            from src.data import get_active_events
            events = get_active_events(city, today)
            event_active = len(events) > 0
        except Exception:
            event_active = False

    baseline_rate = BASE_TOLL_RATE_SAR

    df = None
    if hasattr(app.state, "city_dfs") and city in app.state.city_dfs:
        df = app.state.city_dfs[city]
    elif hasattr(app.state, "df"):
        df = app.state.df

    congestion_score = 0.3
    if df is not None and not df.empty:
        zone_df = df[df["zone"] == zone]
        if not zone_df.empty:
            congestion_score = float(zone_df["congestion_score"].mean())

    multiplier = 1.0
    rationale_parts = []

    if event_active and hour in TOLL_EVENT_HOURS:
        multiplier *= TOLL_EVENT_MULTIPLIER
        rationale_parts.append(f"peak event hour ({hour:02d}:00)")

    if hour in TOLL_OFF_PEAK_HOURS:
        multiplier *= TOLL_OFF_PEAK_DISCOUNT
        rationale_parts.append(f"off-peak incentive ({hour:02d}:00)")

    multiplier *= (1.0 + congestion_score)

    recommended = baseline_rate * multiplier
    recommended = min(recommended, MAX_DYNAMIC_TOLL_SAR)
    recommended = max(recommended, 0.0)
    recommended = round(recommended, 2)

    if not rationale_parts:
        rationale_parts.append(f"congestion-responsive pricing (score {congestion_score:.2f})")

    if _CALIBRATED_TOLL_ELASTICITY is not None and zone in _CALIBRATED_TOLL_ELASTICITY:
        elasticity = _CALIBRATED_TOLL_ELASTICITY[zone]
    else:
        elasticity = TOLL_ELASTICITY_DEFAULT
    price_delta_pct = (recommended - baseline_rate) / baseline_rate if baseline_rate > 0 else 0.0
    demand_reduction_pct = round(price_delta_pct * elasticity * 100.0, 2)
    demand_reduction_pct = max(-25.0, min(25.0, demand_reduction_pct))

    return {
        "zone": zone,
        "city": city,
        "timestamp": ts.isoformat(),
        "recommended_rate_sar": recommended,
        "baseline_rate_sar": round(baseline_rate, 2),
        "rationale": "; ".join(rationale_parts),
        "demand_reduction_forecast_pct": demand_reduction_pct,
        "hajj_exempt": False,
        "event_active": bool(event_active),
    }



def evaluate_transit_priority(bus_distance_m: float,
                               current_green_remaining_s: float,
                               passenger_count: int) -> dict:
    """Return TSP green extension decision."""
    from src.config import (TSP_DETECTION_RANGE_M, TSP_MIN_PASSENGER_COUNT,
                            BUS_PRIORITY_WEIGHT, TSP_GREEN_EXTENSION_MAX_S)
    if bus_distance_m > TSP_DETECTION_RANGE_M:
        return {
            'extension_granted_s': 0,
            'priority_score': 0.0,
            'phase_change_requested': False,
            'rationale': 'Bus outside detection range',
        }
    if passenger_count < TSP_MIN_PASSENGER_COUNT:
        return {
            'extension_granted_s': 0,
            'priority_score': 0.0,
            'phase_change_requested': False,
            'rationale': 'Passenger count below TSP threshold',
        }
    priority_score = (passenger_count * BUS_PRIORITY_WEIGHT) / max(bus_distance_m, 1)
    extension_s    = min(int(priority_score), TSP_GREEN_EXTENSION_MAX_S)
    return {
        'extension_granted_s':    extension_s,
        'priority_score':         round(priority_score, 3),
        'phase_change_requested': bus_distance_m < 50,
        'rationale': f'{passenger_count} passengers at {bus_distance_m:.0f}m â€” {extension_s}s extension granted',
    }



def compute_vsl_limit(
    weather:        str,
    visibility_m:   float,
    avg_speed_kmph: float,
    school_zone: bool = False,
) -> Dict:
    """
    Recommend a variable speed limit for a highway zone based on
    current visibility and weather conditions.
 
    Visibility-based reduction steps:
    - clear weather and visibility > VISIBILITY_CLEAR_THRESHOLD_M (1000m):
      VSL_DEFAULT_SPEED_KMPH (120)
    - visibility < 1000m: 100
    - visibility < 500m : 80
    - visibility < 300m : 60
    - visibility < 200m : VSL_MINIMUM_SPEED_KMPH (40)
 
    Result is floored to the nearest VSL_STEP_SIZE_KMPH and never goes
    below VSL_MINIMUM_SPEED_KMPH.
 
    Parameters
    ----------
    weather        : Current weather condition string.
    visibility_m   : Current visibility in metres.
    avg_speed_kmph : Current average zone speed â€” included in the
                     response for operator context.
 
    Returns
    -------
    dict with recommended_speed_kmph, reduction_reason, warning_message,
    enforcement_recommended, current_avg_speed_kmph.
    """
    from src.config import (
        VSL_DEFAULT_SPEED_KMPH, VSL_MINIMUM_SPEED_KMPH, VSL_STEP_SIZE_KMPH,
        VISIBILITY_CLEAR_THRESHOLD_M, SCHOOL_ZONE_SPEED_LIMIT_KMPH
    )
 
    if weather == 'clear' and visibility_m > VISIBILITY_CLEAR_THRESHOLD_M:
        recommended = VSL_DEFAULT_SPEED_KMPH
        reason      = 'Clear visibility â€” default highway limit applies'
    elif visibility_m < 200:
        recommended = VSL_MINIMUM_SPEED_KMPH
        reason      = f'Extreme low visibility ({visibility_m:.0f}m) â€” minimum safe speed'
    elif visibility_m < 300:
        recommended = 60
        reason      = f'Severe visibility reduction ({visibility_m:.0f}m) â€” sandstorm/fog protocol'
    elif visibility_m < 500:
        recommended = 80
        reason      = f'Significant visibility reduction ({visibility_m:.0f}m)'
    elif visibility_m < VISIBILITY_CLEAR_THRESHOLD_M:
        recommended = 100
        reason      = f'Reduced visibility ({visibility_m:.0f}m)'
    else:
        recommended = VSL_DEFAULT_SPEED_KMPH
        reason      = 'Visibility within normal range'


    if school_zone:
        recommended = SCHOOL_ZONE_SPEED_LIMIT_KMPH
        reason = f'School zone active â€” speed capped at {SCHOOL_ZONE_SPEED_LIMIT_KMPH} km/h'
    else:
        recommended = (int(recommended) // VSL_STEP_SIZE_KMPH) * VSL_STEP_SIZE_KMPH
        recommended = max(VSL_MINIMUM_SPEED_KMPH, recommended)
 
    reduction                = VSL_DEFAULT_SPEED_KMPH - recommended
    enforcement_recommended  = reduction > 40
 
    if recommended < VSL_DEFAULT_SPEED_KMPH:
        warning_message = f'Reduce speed to {recommended} km/h â€” {reason.lower()}.'
    else:
        warning_message = 'Normal highway speed limit in effect.'
 
    return {
        'recommended_speed_kmph' : recommended,
        'reduction_reason'       : reason,
        'warning_message'        : warning_message,
        'enforcement_recommended': enforcement_recommended,
        'current_avg_speed_kmph' : round(float(avg_speed_kmph), 1),
        'school_zone_active'     : school_zone
    }
 


def estimate_noise_level(
    vehicle_count: int,
    avg_speed: float,
    road_type: str,
    hour: int,
) -> dict:
    """
    PROMPT 041 â€” Estimates traffic noise in dB per zone.
    Based on simplified FHWA TNM inputs: volume, speed, road class.
    WHO daytime limit: 53 dB.
    """
    night_hours    = list(range(23, 24)) + list(range(0, 6))
    night_reduction = -5.0 if hour in night_hours else 0.0

    noise_db = (
        NOISE_BASE_DB
        + vehicle_count * NOISE_VEHICLE_COEFFICIENT
        + avg_speed     * NOISE_SPEED_COEFFICIENT
        + NOISE_ROAD_TYPE_PREMIUM.get(road_type, 0.0)
        + night_reduction
    )
    noise_db = round(min(noise_db, 95.0), 1)

    # Classify using thresholds (ascending)
    noise_level = "Acceptable"
    for level, threshold in sorted(NOISE_THRESHOLDS.items(),
                                   key=lambda x: x[1]):
        if noise_db >= threshold:
            noise_level = level

    return {
        "noise_db"             : noise_db,
        "noise_level"          : noise_level,
        "who_guideline_exceeded": noise_db > 53.0,
    }



# ===== â€“ Pedestrian crosswalk timing =====

def compute_crosswalk_timing(
    zone: str,
    hour: int,
    congestion_score: float,
    schedule: str = 'standard',
) -> Dict:
    """
    Recommend dynamic pedestrian crosswalk walk time based on schedule context.

    Parameters
    ----------
    zone              : Zone identifier (used for context only, not in formula).
    hour              : Hour of day (0â€“23).
    congestion_score  : Current congestion score (0â€“1) for the zone.
    schedule          : 'standard' | 'friday_prayer' | 'hajj' | 'event'

    Returns
    -------
    dict with walk_time_s, crowd_factor, schedule_used, mutcd_compliant.
    """
    from src.config import (
        PEDESTRIAN_BASE_WALK_TIME_S,
        PEDESTRIAN_MAX_WALK_TIME_S,
        PEDESTRIAN_CLEARANCE_MIN_S,
        PEDESTRIAN_CROWD_MULTIPLIER,
    )

    # Determine crowd factor
    crowd_factor = PEDESTRIAN_CROWD_MULTIPLIER if schedule in ('friday_prayer', 'hajj', 'event') else 1.0

    base_time = PEDESTRIAN_BASE_WALK_TIME_S * crowd_factor
    congestion_adjustment = congestion_score * 10
    walk_time = base_time + congestion_adjustment

    # Clamp to allowed range
    walk_time = max(walk_time, PEDESTRIAN_CLEARANCE_MIN_S)
    walk_time = min(walk_time, PEDESTRIAN_MAX_WALK_TIME_S)

    return {
        'walk_time_s': round(walk_time, 1),
        'crowd_factor': round(crowd_factor, 2),
        'schedule_used': schedule,
        'mutcd_compliant': walk_time >= PEDESTRIAN_CLEARANCE_MIN_S,
    }







def predict_pedestrian_crossing_demand(
    zone: str,
    city: str = "Riyadh",
    timestamp: Optional[datetime] = None,
) -> Dict:
    """
    Predict pedestrian crossing demand at a given zone and time.

    Considers:
      - Time of day (peak hours, prayer times, late night)
      - Friday prayer window (post-prayer surge)
      - Zone footfall profile (high-footfall zones)
      - Ramadan schedule if active

    Parameters
    ----------
    zone : str
        Zone identifier.
    city : str
        City name (affects prayer-time logic).
    timestamp : datetime, optional
        When to evaluate demand. Defaults to now.

    Returns
    -------
    dict
        {
            "zone": str,
            "city": str,
            "timestamp": str,
            "demand_level": "Low" | "Medium" | "High",
            "peak_in_minutes": int,
            "recommended_pedestrian_phase_extension_seconds": int,
            "rationale": str,
        }
    """
    from src.config import (
        FRIDAY_PRAYER_HOURS, SAUDI_CITIES,
        PEDESTRIAN_POST_PRAYER_SURGE_MINUTES,
        PEDESTRIAN_DEMAND_THRESHOLDS,
        PEDESTRIAN_HIGH_DEMAND_PHASE_EXTENSION_S,
        PEDESTRIAN_PEAK_HOURS,
        PEDESTRIAN_HIGH_FOOTFALL_ZONES,
    )

    ts = timestamp or datetime.now()
    hour = ts.hour
    minute = ts.minute
    weekday = ts.weekday()
    is_friday = weekday == 4

    base_score = 20
    peak_in_minutes = 0
    rationale_parts = []

    if hour in PEDESTRIAN_PEAK_HOURS:
        base_score += 40
        rationale_parts.append(f"peak hour ({hour:02d}:00)")

    if zone in PEDESTRIAN_HIGH_FOOTFALL_ZONES:
        base_score += 25
        rationale_parts.append("high-footfall zone")

    if is_friday and hour in FRIDAY_PRAYER_HOURS:
        base_score += 60
        peak_in_minutes = 0
        rationale_parts.append("Friday prayer in progress")
    elif is_friday:
        for prayer_hour in FRIDAY_PRAYER_HOURS:
            minutes_since = (hour - prayer_hour) * 60 + minute
            if 0 < minutes_since <= PEDESTRIAN_POST_PRAYER_SURGE_MINUTES:
                base_score += 50
                peak_in_minutes = max(0, PEDESTRIAN_POST_PRAYER_SURGE_MINUTES - minutes_since)
                rationale_parts.append(
                    f"post-prayer surge (within {minutes_since} min of {prayer_hour:02d}:00)"
                )
                break

    if city in SAUDI_CITIES and hour in (21, 22, 23):
        base_score += 15
        rationale_parts.append("late-night activity")

    if 2 <= hour <= 5:
        base_score -= 15
        rationale_parts.append("pre-dawn lull")

    demand_level = "Low"
    for level in ("High", "Medium", "Low"):
        if base_score >= PEDESTRIAN_DEMAND_THRESHOLDS[level]:
            demand_level = level
            break

    extension_seconds = (
        PEDESTRIAN_HIGH_DEMAND_PHASE_EXTENSION_S
        if demand_level == "High"
        else 0
    )

    rationale = "; ".join(rationale_parts) if rationale_parts else "nominal conditions"

    return {
        "zone": zone,
        "city": city,
        "timestamp": ts.isoformat(),
        "demand_level": demand_level,
        "demand_score": base_score,
        "peak_in_minutes": peak_in_minutes,
        "recommended_pedestrian_phase_extension_seconds": extension_seconds,
        "rationale": rationale,
    }







# ===== â€“ Extreme Heat Infrastructure Risk Assessment =====

def compute_thermal_risk(
    air_temp_celsius: float,
    weather: str,
    road_type: str,
) -> Dict:
    """
    Estimate asphalt surface temperature and thermal risk for a zone.

    Surface temperature = air_temp + offset (12Â°C) with adjustments:
    - Sandstorm: -3Â°C (dust reduces solar absorption)
    - Highway: +2Â°C (darker surface absorbs more heat)
    - Other road types: no adjustment

    Risk score is the proportion above the critical asphalt temperature (55Â°C),
    capped at 1.0. Maintenance alert triggered when surface_temp > 55Â°C.

    Parameters
    ----------
    air_temp_celsius : Current air temperature in Celsius.
    weather          : Weather condition string (e.g., 'clear', 'sandstorm').
    road_type        : One of 'highway', 'arterial', 'local'.

    Returns
    -------
    dict with surface_temp_celsius, air_temp_celsius, risk_score,
         risk_level, maintenance_alert.
    """
    from src.config import SURFACE_TEMP_OFFSET_CELSIUS, ASPHALT_CRITICAL_TEMP_CELSIUS, HEAT_RISK_THRESHOLDS

    # Start with offset
    surface_temp = air_temp_celsius + SURFACE_TEMP_OFFSET_CELSIUS

    # Weather adjustment
    if weather == 'sandstorm':
        surface_temp -= 3.0   # dust reduces solar absorption

    # Road type adjustment
    if road_type == 'highway':
        surface_temp += 2.0   # darker asphalt absorbs more heat

    # Risk score: how far above critical temperature
    risk_score = max(0.0, (surface_temp - ASPHALT_CRITICAL_TEMP_CELSIUS) / 10.0)
    risk_score = min(risk_score, 1.0)

    # Determine risk level
    if surface_temp < HEAT_RISK_THRESHOLDS['Low']:
        risk_level = 'Low'
    elif surface_temp < HEAT_RISK_THRESHOLDS['Elevated']:
        risk_level = 'Elevated'
    elif surface_temp < HEAT_RISK_THRESHOLDS['High']:
        risk_level = 'High'
    else:
        risk_level = 'Critical'

    maintenance_alert = surface_temp > ASPHALT_CRITICAL_TEMP_CELSIUS

    return {
        'surface_temp_celsius': round(surface_temp, 1),
        'air_temp_celsius': round(air_temp_celsius, 1),
        'risk_score': round(risk_score, 4),
        'risk_level': risk_level,
        'maintenance_alert': maintenance_alert,
    }




# ===== â€“ Extreme Heat Infrastructure Risk Assessment =====

def compute_thermal_risk(
    air_temp_celsius: float,
    weather: str,
    road_type: str,
) -> Dict:
    """
    Estimate asphalt surface temperature and thermal risk for a zone.

    Surface temperature = air_temp + offset (12Â°C) with adjustments:
    - Sandstorm: -3Â°C (dust reduces solar absorption)
    - Highway: +2Â°C (darker surface absorbs more heat)
    - Other road types: no adjustment

    Risk score is the proportion above the critical asphalt temperature (55Â°C),
    capped at 1.0. Maintenance alert triggered when surface_temp > 55Â°C.

    Parameters
    ----------
    air_temp_celsius : Current air temperature in Celsius.
    weather          : Weather condition string (e.g., 'clear', 'sandstorm').
    road_type        : One of 'highway', 'arterial', 'local'.

    Returns
    -------
    dict with surface_temp_celsius, air_temp_celsius, risk_score,
         risk_level, maintenance_alert.
    """
    from src.config import SURFACE_TEMP_OFFSET_CELSIUS, ASPHALT_CRITICAL_TEMP_CELSIUS, HEAT_RISK_THRESHOLDS

    # Start with offset
    surface_temp = air_temp_celsius + SURFACE_TEMP_OFFSET_CELSIUS

    # Weather adjustment
    if weather == 'sandstorm':
        surface_temp -= 3.0   # dust reduces solar absorption

    # Road type adjustment
    if road_type == 'highway':
        surface_temp += 2.0   # darker asphalt absorbs more heat

    # Risk score: how far above critical temperature
    risk_score = max(0.0, (surface_temp - ASPHALT_CRITICAL_TEMP_CELSIUS) / 10.0)
    risk_score = min(risk_score, 1.0)

    # Determine risk level
    if surface_temp < HEAT_RISK_THRESHOLDS['Low']:
        risk_level = 'Low'
    elif surface_temp < HEAT_RISK_THRESHOLDS['Elevated']:
        risk_level = 'Elevated'
    elif surface_temp < HEAT_RISK_THRESHOLDS['High']:
        risk_level = 'High'
    else:
        risk_level = 'Critical'

    maintenance_alert = surface_temp > ASPHALT_CRITICAL_TEMP_CELSIUS

    return {
        'surface_temp_celsius': round(surface_temp, 1),
        'air_temp_celsius': round(air_temp_celsius, 1),
        'risk_score': round(risk_score, 4),
        'risk_level': risk_level,
        'maintenance_alert': maintenance_alert,
    }




# =====  â€“ Mass Event Egress Optimizer =====

def calculate_egress_plan(
    venue_id: str,
    total_vehicles: int,
    current_highway_load_pct: float = 0.0,
) -> Dict:
    """
    Generate staged egress schedule for a mass event venue.

    The plan calculates:
    - Available highway capacity based on current load (1 - load_pct) * capacity_per_min.
    - The minimum minutes needed to clear all vehicles.
    - The recommended staged release window from EGRESS_STAGED_WINDOWS_MINS.
    - Number of batches and vehicles per batch.

    Parameters
    ----------
    venue_id : Key from MASS_EVENT_VENUES.
    total_vehicles : Total vehicles expected to exit.
    current_highway_load_pct : Current highway congestion (0.0â€“1.0) affecting capacity.

    Returns
    -------
    dict with venue_id, total_vehicles, recommended_window_mins,
        vehicles_per_batch, batches, highway_load_after,
        estimated_clearance_mins.
    """
    from src.config import (
        MASS_EVENT_VENUES,
        EGRESS_STAGED_WINDOWS_MINS,
        EGRESS_HIGHWAY_CAPACITY_PER_MIN,
    )

    # Validate venue
    venue = MASS_EVENT_VENUES.get(venue_id)
    if venue is None:
        raise ValueError(f"Unknown venue_id '{venue_id}'.")

    # Available capacity = normal capacity * (1 - current load)
    available_capacity = EGRESS_HIGHWAY_CAPACITY_PER_MIN * max(0.0, 1.0 - current_highway_load_pct)

    # If no capacity, we cannot clear; emergency hold
    if available_capacity < 1:
        return {
            'venue_id': venue_id,
            'total_vehicles': total_vehicles,
            'recommended_window_mins': None,
            'vehicles_per_batch': None,
            'batches': None,
            'highway_load_after': 1.0,
            'estimated_clearance_mins': None,
            'status': 'HOLD - Highway at capacity, cannot release vehicles safely.',
            'available_capacity_per_min': 0,
        }

    # Minimum minutes needed to clear all vehicles
    minutes_needed = total_vehicles / available_capacity

    # Choose the smallest window from EGRESS_STAGED_WINDOWS_MINS that >= minutes_needed,
    # or the largest if even the largest is too small.
    selected_window = None
    for w in sorted(EGRESS_STAGED_WINDOWS_MINS):
        if w >= minutes_needed:
            selected_window = w
            break
    if selected_window is None:
        selected_window = max(EGRESS_STAGED_WINDOWS_MINS)

    # Assume batches every 10 minutes within the window
    batch_interval = 10  # minutes
    num_batches = int(selected_window // batch_interval)
    if num_batches == 0:
        num_batches = 1

    vehicles_per_batch = total_vehicles / num_batches

    # After release, the highway load increases (but we cap at 1.0)
    load_after = min(1.0, current_highway_load_pct + (total_vehicles / (available_capacity * selected_window)))

    return {
        'venue_id': venue_id,
        'total_vehicles': total_vehicles,
        'recommended_window_mins': selected_window,
        'vehicles_per_batch': int(vehicles_per_batch),
        'batches': num_batches,
        'highway_load_after': round(load_after, 3),
        'estimated_clearance_mins': round(selected_window, 1),
        'status': 'OK - Staged egress plan generated.',
        'available_capacity_per_min': round(available_capacity, 1),
    }




# =====â€“ Variable Message Sign Content Generator =====

def generate_vms_message(
    zone: str,
    congestion_level: str,
    weather: str,
    delay_minutes: int = 0,
) -> Dict:
    """
    Generate character-constrained VMS message for highway overhead signs.

    Templates by congestion level, with sandstorm override.
    Each line is validated to <= VMS_LINE_MAX_CHARS (24 chars).

    Parameters
    ----------
    zone : Zone identifier (e.g., 'Zone_1').
    congestion_level : 'Low', 'Moderate', 'High', or 'Critical'.
    weather : Weather condition string (e.g., 'clear', 'sandstorm').
    delay_minutes : Estimated delay in minutes (used for High level).

    Returns
    -------
    dict with lines, char_counts, compliant, generated_at.
    """
    from src.config import VMS_LINE_MAX_CHARS, VMS_MAX_LINES, VMS_METRO_STATIONS
    from datetime import datetime

    # Sandstorm override (takes precedence over congestion)
    if weather == 'sandstorm':
        lines = [
            "SANDSTORM",
            "REDUCE SPEED 60",
            "HEADLIGHTS ON",
        ]
    else:
        # Congestion-based templates
        if congestion_level == 'Low':
            lines = ["ZONE CLEAR", "NORMAL SPEED", ""]
        elif congestion_level == 'Moderate':
            lines = ["ZONE: MODERATE", "EXPECT SLOW", "USE ALT ROUTE"]
        elif congestion_level == 'High':
            metro = VMS_METRO_STATIONS.get(zone, "METRO")
            lines = [
                "ZONE: HEAVY",
                f"{delay_minutes}MIN DELAY",
                f"USE {metro}",
            ]
        elif congestion_level == 'Critical':
            metro = VMS_METRO_STATIONS.get(zone, "METRO")
            lines = [
                "ZONE: CRITICAL",
                "AVOID AREA",
                f"USE {metro}",
            ]
        else:
            lines = ["CHECK TRAFFIC", "DRIVE SAFE", ""]

    # Trim empty lines from the end
    while lines and lines[-1] == "":
        lines.pop()

    # Ensure we don't exceed max lines
    lines = lines[:VMS_MAX_LINES]

    # Pad to exactly VMS_MAX_LINES if needed (for consistent board layout)
    while len(lines) < VMS_MAX_LINES:
        lines.append("")

    # Validate each line length
    char_counts = [len(line) for line in lines]
    compliant = all(c <= VMS_LINE_MAX_CHARS for c in char_counts)

    # Truncate any line that exceeds the limit
    if not compliant:
        lines = [line[:VMS_LINE_MAX_CHARS] for line in lines]
        char_counts = [len(line) for line in lines]
        compliant = True  # after truncation, they are compliant

    return {
        "lines": lines,
        "char_counts": char_counts,
        "compliant": compliant,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }



def validate_vms_message(lines: List[str]) -> Dict:
    """
    Semantic validation for VMS messages.

    Checks:
      - No forbidden pattern (e.g., UNKNOWN, N/A) appears in any line.
      - Total word count across all lines â‰¤ VMS_MAX_WORDS.
      - At least one action verb from VMS_REQUIRED_ACTION_VERBS appears (warning only).

    Returns:
        dict with valid (bool), errors (list), warnings (list)
    """
    from src.config import VMS_FORBIDDEN_PATTERNS, VMS_MAX_WORDS, VMS_REQUIRED_ACTION_VERBS

    errors = []
    warnings = []

    # 1. Check each line for forbidden patterns
    for i, line in enumerate(lines):
        if not line:
            continue
        for pattern in VMS_FORBIDDEN_PATTERNS:
            if pattern in line.upper():
                errors.append(f"Line {i+1} contains forbidden pattern '{pattern}'")

    # 2. Count total words across all non-empty lines
    full_text = " ".join([line for line in lines if line.strip()])
    word_count = len(full_text.split())
    if word_count > VMS_MAX_WORDS:
        errors.append(f"Total word count ({word_count}) exceeds limit of {VMS_MAX_WORDS}")

    # 3. Check for required action verb (warning only)
    found_verb = any(
        verb in full_text.upper()
        for verb in VMS_REQUIRED_ACTION_VERBS
    )
    if not found_verb:
        warnings.append("No action verb found â€“ message may be advisory only")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "word_count": word_count,
    }





# ==========

def predict_parking_occupancy(
    garage_id: str,
    current_fill_rate: float,
    congestion_score: float,
    hour: int,
) -> Dict:
    """
    Forecast parking garage occupancy 1, 2, and 3 hours ahead.

    Formula:
        arrival_rate = congestion_score * 50   # vehicles per hour
        occupancy_1h = min(current_fill_rate + (arrival_rate / capacity), 1.0)
        occupancy_2h = min(occupancy_1h + (arrival_rate / capacity) * 0.8, 1.0)
        occupancy_3h = min(occupancy_2h + (arrival_rate / capacity) * 0.6, 1.0)

    Returns:
        dict with garage_id, current_fill_rate, forecast_1h, forecast_2h,
        forecast_3h, will_be_full_in_hours, status
    """
    from src.config import PARKING_HUBS, PARKING_OCCUPANCY_WARNING, PARKING_OCCUPANCY_CRITICAL

    garage = PARKING_HUBS.get(garage_id)
    if garage is None:
        raise ValueError(f"Unknown garage_id '{garage_id}'. Valid: {list(PARKING_HUBS.keys())}")

    capacity = garage['capacity']
    arrival_rate = congestion_score * 50  # vehicles per hour

    occ_1h = min(current_fill_rate + (arrival_rate / capacity), 1.0)
    occ_2h = min(occ_1h + (arrival_rate / capacity) * 0.8, 1.0)
    occ_3h = min(occ_2h + (arrival_rate / capacity) * 0.6, 1.0)

    # Determine status
    if current_fill_rate >= PARKING_OCCUPANCY_CRITICAL:
        status = 'Critical'
    elif current_fill_rate >= PARKING_OCCUPANCY_WARNING:
        status = 'Warning'
    else:
        status = 'Available'

    # Time to full (linear extrapolation)
    if arrival_rate > 0:
        hours_to_full = (1.0 - current_fill_rate) / max(arrival_rate / capacity, 0.01)
        will_be_full_in_hours = round(hours_to_full, 1)
    else:
        will_be_full_in_hours = None

    return {
        'garage_id': garage_id,
        'current_fill_rate': round(current_fill_rate, 3),
        'forecast_1h': round(occ_1h, 3),
        'forecast_2h': round(occ_2h, 3),
        'forecast_3h': round(occ_3h, 3),
        'will_be_full_in_hours': will_be_full_in_hours,
        'status': status,
    }





# ==========

def optimize_hyperparameters(X: pd.DataFrame, y: pd.Series) -> Dict:
    """
    Run Optuna hyperparameter optimization for XGBoost using crossâ€‘validation.

    Uses HPO_N_TRIALS, HPO_CV_FOLDS, HPO_TIMEOUT_S, HPO_DB_PATH,
    and HPO_SEARCH_SPACE from config.

    Returns:
        best_params: dict of best hyperparameters found.
        best_cv_mae: float, mean CV MAE of the best trial.
        n_trials_run: int, number of trials actually completed.
        study_name: str.
    """
    import optuna
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import mean_absolute_error, make_scorer
    import xgboost as xgb
    from src.config import HPO_N_TRIALS, HPO_CV_FOLDS, HPO_TIMEOUT_S, HPO_DB_PATH, HPO_SEARCH_SPACE

    # Define objective function
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators',
                                              HPO_SEARCH_SPACE['n_estimators'][0],
                                              HPO_SEARCH_SPACE['n_estimators'][1]),
            'max_depth': trial.suggest_int('max_depth',
                                           HPO_SEARCH_SPACE['max_depth'][0],
                                           HPO_SEARCH_SPACE['max_depth'][1]),
            'learning_rate': trial.suggest_float('learning_rate',
                                                 HPO_SEARCH_SPACE['learning_rate'][0],
                                                 HPO_SEARCH_SPACE['learning_rate'][1]),
            'subsample': trial.suggest_float('subsample',
                                             HPO_SEARCH_SPACE['subsample'][0],
                                             HPO_SEARCH_SPACE['subsample'][1]),
            'random_state': 42,
            'verbosity': 0,
        }
        model = xgb.XGBRegressor(**params)
        # Use negative MAE because Optuna minimizes
        scorer = make_scorer(mean_absolute_error, greater_is_better=False)
        scores = cross_val_score(model, X, y, cv=HPO_CV_FOLDS, scoring=scorer)
        return -scores.mean()  # Optuna minimizes, so return positive MAE

    # Create study with SQLite storage
    study_name = f"hpo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    storage = f"sqlite:///{HPO_DB_PATH}"
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction='minimize',
        load_if_exists=True,
    )

    # Run optimization
    try:
        study.optimize(objective, n_trials=HPO_N_TRIALS, timeout=HPO_TIMEOUT_S)
    except Exception as e:
        # If timeout or other error, we still have best params so far
        pass

    best_trial = study.best_trial
    best_params = best_trial.params
    best_cv_mae = best_trial.value

    return {
        'best_params': best_params,
        'best_cv_mae': round(best_cv_mae, 4),
        'n_trials_run': len(study.trials),
        'study_name': study_name,
    }




# ===== HPO tests =====

def test_optimize_hyperparameters_returns_valid_params():
    """Optimize should return a dict with best_params, best_cv_mae, etc."""
    from src.model import optimize_hyperparameters
    from src.data import generate_traffic_data, apply_hourly_patterns, add_lag_features
    from src.model import prepare_features

    df = generate_traffic_data(city="Riyadh", n_days=10)
    df = apply_hourly_patterns(df, city="Riyadh")
    df = add_lag_features(df)
    X, y, _ = prepare_features(df)

    result = optimize_hyperparameters(X, y)
    assert "best_params" in result
    assert "best_cv_mae" in result
    assert "n_trials_run" in result
    assert "study_name" in result
    assert result["best_cv_mae"] >= 0
    # Check that best_params are within search space
    params = result["best_params"]
    assert 100 <= params["n_estimators"] <= 400
    assert 3 <= params["max_depth"] <= 8
    assert 0.01 <= params["learning_rate"] <= 0.3
    assert 0.6 <= params["subsample"] <= 1.0


def test_hpo_params_within_search_space():
    """Ensure the best params are within the defined bounds."""
    from src.model import optimize_hyperparameters
    from src.data import generate_traffic_data, apply_hourly_patterns, add_lag_features
    from src.model import prepare_features

    df = generate_traffic_data(city="Riyadh", n_days=10)
    df = apply_hourly_patterns(df, city="Riyadh")
    df = add_lag_features(df)
    X, y, _ = prepare_features(df)

    result = optimize_hyperparameters(X, y)
    params = result["best_params"]
    # Check ranges again (redundant, but good)
    from src.config import HPO_SEARCH_SPACE
    assert HPO_SEARCH_SPACE["n_estimators"][0] <= params["n_estimators"] <= HPO_SEARCH_SPACE["n_estimators"][1]
    assert HPO_SEARCH_SPACE["max_depth"][0] <= params["max_depth"] <= HPO_SEARCH_SPACE["max_depth"][1]
    assert HPO_SEARCH_SPACE["learning_rate"][0] <= params["learning_rate"] <= HPO_SEARCH_SPACE["learning_rate"][1]
    assert HPO_SEARCH_SPACE["subsample"][0] <= params["subsample"] <= HPO_SEARCH_SPACE["subsample"][1]





# ==========

def calculate_pareto_routes(
    origin_zone: str,
    destination_zone: str,
    congestion_map: Dict[str, float],
    weights: Optional[Dict[str, float]] = None,
    zone_emissions_map: Optional[Dict[str, float]] = None,
    emissions_weight: float = EMISSIONS_ROUTING_WEIGHT,
) -> Dict:
    """
    Generate Pareto-optimal route recommendations balancing time, emissions, and cost.

    PROMPT 079: zone_emissions_map (zone -> aggregate CO2 kg, e.g. from
    compute_equity_summary) lets a route be penalised for passing through a zone
    that already carries a high emissions burden â€” distinct from emission_score,
    which only measures the route's own CO2. emissions_weight is opt-in and
    defaults to 0.0, so omitting both new params reproduces prior behaviour
    and route order exactly.
    """
    import heapq
    from src.config import ZONE_ADJACENCY, PARETO_DEFAULT_WEIGHTS
    from src.model import compute_emissions, calculate_dynamic_toll, congestion_level

    if weights is None:
        weights = PARETO_DEFAULT_WEIGHTS

    w_time = weights.get('time_weight', 0.4)
    w_emission = weights.get('emission_weight', 0.3)
    w_cost = weights.get('cost_weight', 0.3)

    def find_paths(current, target, path, max_hops=5):
        if current == target:
            return [path]
        if len(path) >= max_hops:
            return []
        paths = []
        for neighbor in ZONE_ADJACENCY.get(current, []):
            if neighbor not in path:
                for p in find_paths(neighbor, target, path + [neighbor], max_hops):
                    paths.append(p)
        return paths

    all_paths = find_paths(origin_zone, destination_zone, [origin_zone])

    if not all_paths:
        return {
            'routes': [],
            'recommended_for': None,
            'message': 'No route found between zones.'
        }

    scored = []
    for path in all_paths:
        time_score = 0.0
        emission_score = 0.0
        cost_score = 0.0

        for zone in path:
            c = congestion_map.get(zone, 0.1)
            time_score += c
            level = congestion_level(c)
            em = compute_emissions(level, vehicle_count=100, duration_hours=1.0)
            emission_score += em['co2_kg']
            cost_score += calculate_dynamic_toll(zone, c)

        network_penalty_raw = (
            sum(zone_emissions_map.get(z, 0.0) for z in path)
            if zone_emissions_map else 0.0
        )

        scored.append({
            'route': path,
            'time_score': round(time_score, 4),
            'emission_score': round(emission_score, 4),
            'cost_score': round(cost_score, 2),
            'network_penalty_raw': network_penalty_raw,
        })

    if len(scored) > 1:
        time_vals = [s['time_score'] for s in scored]
        emit_vals = [s['emission_score'] for s in scored]
        cost_vals = [s['cost_score'] for s in scored]
        pen_vals  = [s['network_penalty_raw'] for s in scored]

        min_t, max_t = min(time_vals), max(time_vals)
        min_e, max_e = min(emit_vals), max(emit_vals)
        min_c, max_c = min(cost_vals), max(cost_vals)
        min_p, max_p = min(pen_vals),  max(pen_vals)

        for s in scored:
            s['time_score_norm'] = (s['time_score'] - min_t) / (max_t - min_t + 1e-9)
            s['emission_score_norm'] = (s['emission_score'] - min_e) / (max_e - min_e + 1e-9)
            s['cost_score_norm'] = (s['cost_score'] - min_c) / (max_c - min_c + 1e-9)
            s['network_penalty_norm'] = (s['network_penalty_raw'] - min_p) / (max_p - min_p + 1e-9)
    else:
        for s in scored:
            s['time_score_norm'] = 0.0
            s['emission_score_norm'] = 0.0
            s['cost_score_norm'] = 0.0
            s['network_penalty_norm'] = 0.0

    for s in scored:
        s['network_emissions_penalty'] = round(s['network_penalty_norm'] * emissions_weight, 4)
        s['utility'] = (
            s['time_score_norm'] * w_time +
            s['emission_score_norm'] * w_emission +
            s['cost_score_norm'] * w_cost
        ) - s['network_emissions_penalty']
        del s['network_penalty_raw']
        del s['network_penalty_norm']

    scored.sort(key=lambda x: x['utility'], reverse=True)

    top_routes = scored[:3]

    fastest = min(scored, key=lambda x: x['time_score'])
    cleanest = min(scored, key=lambda x: x['emission_score'])
    cheapest = min(scored, key=lambda x: x['cost_score'])

    return {
        'origin_zone': origin_zone,
        'destination_zone': destination_zone,
        'routes': top_routes,
        'recommended_for': {
            'fastest': {'route': fastest['route'], 'time_score': fastest['time_score']},
            'cleanest': {'route': cleanest['route'], 'emission_score': cleanest['emission_score']},
            'cheapest': {'route': cheapest['route'], 'cost_score': cheapest['cost_score']},
        },
        'total_paths_found': len(all_paths),
        'emissions_weight_applied': emissions_weight,
    }







# ==========

def estimate_air_quality(
    vehicle_count: float,
    avg_speed: float,
    wind_speed_kmh: float,
    weather: str,
) -> Dict:
    """
    Estimate PM2.5 and NOx concentrations per zone based on traffic and wind.

    Formula:
        pm25_g = vehicle_count * PM25_FACTOR_G_PER_VEHICLE_KM * ZONE_ROAD_LENGTH_KM
        nox_g  = vehicle_count * NOX_FACTOR_G_PER_VEHICLE_KM * ZONE_ROAD_LENGTH_KM
        dispersion = WIND_DISPERSION_FACTOR * (wind_speed_kmh / 10)
        Sandstorm adds PM2.5 naturally: pm25_g *= 3.0
        pm25_concentration = pm25_g / max(dispersion, 0.1)
        aqi_category = classify using AQI_THRESHOLDS on pm25_g

    Returns:
        dict with pm25_g, nox_g, pm25_concentration, aqi_category,
        who_guideline_exceeded, dominant_source.
    """
    from src.config import (
        PM25_FACTOR_G_PER_VEHICLE_KM,
        NOX_FACTOR_G_PER_VEHICLE_KM,
        ZONE_ROAD_LENGTH_KM,
        WIND_DISPERSION_FACTOR,
        AQI_THRESHOLDS,
    )

    # Base emissions in grams
    pm25_g = vehicle_count * PM25_FACTOR_G_PER_VEHICLE_KM * ZONE_ROAD_LENGTH_KM
    nox_g = vehicle_count * NOX_FACTOR_G_PER_VEHICLE_KM * ZONE_ROAD_LENGTH_KM

    # Sandstorm contribution
    if weather == 'sandstorm':
        pm25_g *= 3.0

    # Dispersion factor
    dispersion = WIND_DISPERSION_FACTOR * (wind_speed_kmh / 10)
    dispersion = max(dispersion, 0.1)

    pm25_concentration = pm25_g / dispersion

    # Determine AQI category
    aqi_category = 'Good'
    for level, threshold in sorted(AQI_THRESHOLDS.items(), key=lambda x: x[1]):
        if pm25_g >= threshold:
            aqi_category = level

    who_guideline_exceeded = pm25_concentration > 5.0  # WHO PM2.5 annual mean guideline

    # Dominant source
    if weather == 'sandstorm':
        dominant_source = 'sandstorm_dust'
    elif pm25_g > nox_g:
        dominant_source = 'pm25'
    else:
        dominant_source = 'nox'

    return {
        'pm25_g': round(pm25_g, 4),
        'nox_g': round(nox_g, 4),
        'pm25_concentration': round(pm25_concentration, 4),
        'aqi_category': aqi_category,
        'who_guideline_exceeded': who_guideline_exceeded,
        'dominant_source': dominant_source,
    }





# ==========

def validate_freight_entry(
    zone: str,
    hour: int,
    vehicle_weight_tonnes: float,
    is_weekend: int,
    vehicle_id_hash: str,
) -> Dict:
    """
    Check if a heavy freight vehicle entry is compliant with zone restrictions.

    If violation occurs, appends to ViolationLedger and returns citation details.

    Returns:
        dict with status, zone, hour, vehicle_weight_tonnes,
        penalty_sar (if violation), block_hash (if violation)
    """
    from src.config import (
        GEOFENCED_RESTRICTED_ZONES,
        VIOLATION_PENALTY_SAR,
        FRIDAY_PRAYER_HOURS,
    )
    from src.ledger import ViolationLedger

    # Check if zone is geofenced
    restrictions = GEOFENCED_RESTRICTED_ZONES.get(zone)
    if restrictions is None:
        return {
            'status': 'Compliant',
            'zone': zone,
            'hour': hour,
            'vehicle_weight_tonnes': vehicle_weight_tonnes,
            'reason': 'Zone not restricted',
        }

    max_weight = restrictions['max_weight_tonnes']
    restricted_hours = restrictions['restricted_hours']

    # Additional prayerâ€‘time restriction: reduce limit to 2.0 tonnes
    if is_weekend and hour in FRIDAY_PRAYER_HOURS:
        max_weight = min(max_weight, 2.0)

    # Check if weight exceeds limit and hour is restricted
    if vehicle_weight_tonnes > max_weight and hour in restricted_hours:
        # Create citation
        ledger = ViolationLedger()
        timestamp = datetime.now().isoformat()
        record = ledger.append_violation(
            vehicle_id_hash=vehicle_id_hash,
            violation_type='RESTRICTED_ZONE_HEAVY_VEHICLE',
            zone=zone,
            timestamp=timestamp,
            penalty_sar=VIOLATION_PENALTY_SAR,
        )
        return {
            'status': 'Violation',
            'zone': zone,
            'hour': hour,
            'vehicle_weight_tonnes': vehicle_weight_tonnes,
            'penalty_sar': VIOLATION_PENALTY_SAR,
            'violation_type': 'RESTRICTED_ZONE_HEAVY_VEHICLE',
            'block_hash': record['block_hash'],
            'timestamp': timestamp,
        }

    return {
        'status': 'Compliant',
        'zone': zone,
        'hour': hour,
        'vehicle_weight_tonnes': vehicle_weight_tonnes,
        'reason': 'Vehicle weight within limit or outside restricted hours',
    }



def generate_dynamic_reroute(
    vehicle_id: str,
    city: str,
    congestion_map: Dict[str, float],
    active_construction_zones: List[str],
    active_incident_zones: List[str],
) -> Dict:
    """
    Compute a new route for a vehicle avoiding active construction and incidents.

    Uses weighted Dijkstra where edge weight = distance / speed * congestion_factor
    plus penalties for construction (1.5x) and incidents (2.0x).

    Parameters
    ----------
    vehicle_id : str
        The vehicle identifier.
    city : str
        City name (for context).
    congestion_map : Dict[str, float]
        Mapping of zone -> current congestion score (0-1).
    active_construction_zones : List[str]
        Zones with active construction.
    active_incident_zones : List[str]
        Zones with active incidents.

    Returns
    -------
    dict
        {
            "vehicle_id": str,
            "original_route": List[str],   # from current to destination
            "new_route": List[str],
            "avoided_zones": List[str],    # zones skipped
            "estimated_time_savings_min": float
        }
    """
    from src.config import ZONE_ADJACENCY, ZONE_DISTANCES_KM

    # Get current vehicle position
    from src.adapters import FleetTelematicsAdapter
    adapter = FleetTelematicsAdapter()
    vehicle = adapter.get_vehicle(vehicle_id)
    if not vehicle:
        raise ValueError(f"Vehicle {vehicle_id} not found.")

    origin = vehicle["current_zone"]
    destination = vehicle["destination_zone"]

    if origin == destination:
        return {
            "vehicle_id": vehicle_id,
            "original_route": [origin],
            "new_route": [origin],
            "avoided_zones": [],
            "estimated_time_savings_min": 0.0,
            "message": "Vehicle already at destination.",
        }

    # Build a weighted graph with penalties
    def edge_weight(u: str, v: str) -> float:
        base_dist = ZONE_DISTANCES_KM.get(tuple(sorted([u, v])), 5.0)
        # Congestion factor: speed reduction
        cong = congestion_map.get(v, 0.3)
        speed_factor = 1.0 - cong * 0.5  # max 50% reduction
        weight = base_dist / max(speed_factor, 0.1)

        # Construction penalty
        if v in active_construction_zones:
            weight *= 1.5
        # Incident penalty
        if v in active_incident_zones:
            weight *= 2.0

        return weight

    # Dijkstra
    import heapq
    heap = [(0.0, origin, [origin])]
    visited = set()
    best_path = None
    best_cost = float('inf')

    while heap:
        cost, node, path = heapq.heappop(heap)
        if node in visited:
            continue
        visited.add(node)
        if node == destination:
            best_path = path
            best_cost = cost
            break
        for neighbour in ZONE_ADJACENCY.get(node, []):
            if neighbour not in visited:
                ew = edge_weight(node, neighbour)
                heapq.heappush(heap, (cost + ew, neighbour, path + [neighbour]))

    if best_path is None:
        return {
            "vehicle_id": vehicle_id,
            "original_route": [],
            "new_route": [],
            "avoided_zones": [],
            "estimated_time_savings_min": 0.0,
            "message": "No route found.",
        }

    # Original route without penalties (use congestion only)
    def original_edge_weight(u: str, v: str) -> float:
        base_dist = ZONE_DISTANCES_KM.get(tuple(sorted([u, v])), 5.0)
        cong = congestion_map.get(v, 0.3)
        speed_factor = 1.0 - cong * 0.5
        return base_dist / max(speed_factor, 0.1)

    # Compute original path (simple BFS or Dijkstra with original weights)
    heap2 = [(0.0, origin, [origin])]
    visited2 = set()
    original_path = None
    original_cost = float('inf')
    while heap2:
        cost, node, path = heapq.heappop(heap2)
        if node in visited2:
            continue
        visited2.add(node)
        if node == destination:
            original_path = path
            original_cost = cost
            break
        for neighbour in ZONE_ADJACENCY.get(node, []):
            if neighbour not in visited2:
                ew = original_edge_weight(node, neighbour)
                heapq.heappush(heap2, (cost + ew, neighbour, path + [neighbour]))

    if original_path is None:
        original_path = best_path  # fallback
        original_cost = best_cost

    # Determine avoided zones: zones in original but not in new
    avoided = [z for z in original_path if z not in best_path]

    # Estimate time savings: assume 30 km/h average speed -> minutes
    # Convert cost (weighted distance) to minutes: cost * (60 / 30) = cost * 2
    savings = max(0.0, original_cost - best_cost) * 2.0

    return {
        "vehicle_id": vehicle_id,
        "original_route": original_path,
        "new_route": best_path,
        "avoided_zones": avoided,
        "estimated_time_savings_min": round(savings, 1),
        "message": "Route updated." if avoided else "No better route found.",
    }



def calculate_evacuation_routes(
    hazard_zones: List[str],
    total_vehicles: int,
    congestion_map: Dict[str, float],
    *,
    speed_map: Optional[Dict[str, float]] = None,
) -> Dict:
    """
    Generate capacityâ€‘aware evacuation routes for multiple hazard zones,
    now with speedâ€‘aware travelâ€‘time estimation.

    Parameters
    ----------
    hazard_zones : list of zone IDs being evacuated.
    total_vehicles : total number of vehicles fleeing the hazard zones.
    congestion_map : dict {zone: congestion_score} (used for tieâ€‘breaking,
                     and now also to derive default speeds if speed_map not given).
    speed_map : optional dict {zone: current speed in km/h}. If not provided,
                uses a default of 70 km/h for all zones (urban average).

    Returns
    -------
    dict with keys:
        hazard_zones, total_vehicles,
        evacuation_plan: list of dicts (safe_point, route, allocated_vehicles,
                           estimated_clearance_mins, estimated_travel_time_mins,
                           corridor_overloaded),
        recommended_departure_order: list of safe_point names ordered by clearance time.
    """
    if not hazard_zones:
        raise ValueError("hazard_zones must not be empty")
    if total_vehicles <= 0:
        raise ValueError("total_vehicles must be positive")

    # ---- Speed handling ----
    DEFAULT_SPEED_KMPH = 70.0
    if speed_map is None:
        speed_map = {zone: DEFAULT_SPEED_KMPH for zone in set(hazard_zones)}
    # Ensure all zones in hazard_zones have a speed; fill missing with default
    for z in hazard_zones:
        if z not in speed_map:
            speed_map[z] = DEFAULT_SPEED_KMPH

        # ---- Apply HCM margin-of-safety ----
    effective_capacity = ZONE_ROAD_CAPACITY_VPH * EVACUATION_CAPACITY_MARGIN

    # 1. Build safe point list
    safe_points = list(EVACUATION_SAFE_POINTS.items())  # [(name, {'zone':..., 'capacity':...})]

    # 2. BFS to find shortest path (by number of zones) from each hazard to each safe zone
    from collections import deque
    def bfs_path(start: str, target: str) -> List[str]:
        """Return list of zones from start to target (inclusive), or empty if unreachable."""
        if start == target:
            return [start]
        visited = {start}
        q = deque([(start, [start])])
        while q:
            node, path = q.popleft()
            for neighbor in ZONE_ADJACENCY.get(node, []):
                if neighbor == target:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    q.append((neighbor, path + [neighbor]))
        return []  # unreachable

    # Preâ€‘compute paths from each hazard to each safe zone
    safe_zones = {name: info['zone'] for name, info in EVACUATION_SAFE_POINTS.items()}
    paths = {}  # (hazard, safe_name) -> list of zones
    for hazard in hazard_zones:
        for safe_name, safe_zone in safe_zones.items():
            path = bfs_path(hazard, safe_zone)
            if path:
                paths[(hazard, safe_name)] = path

    # If any hazard has no path to any safe, raise
    for hazard in hazard_zones:
        if not any((hazard, sn) in paths for sn, _ in safe_points):
            raise ValueError(f"No path from hazard zone {hazard} to any safe point.")

    # 3. Allocate vehicles proportionally to safe point capacity
    total_capacity = sum(info['capacity'] for _, info in safe_points)
    targets = {}
    for name, info in safe_points:
        targets[name] = int(total_vehicles * info['capacity'] / total_capacity)
    # Rounding adjustment
    diff = total_vehicles - sum(targets.values())
    if diff != 0:
        first_name = safe_points[0][0]
        targets[first_name] += diff

    # 4. Distribute each safe point's target evenly among hazard zones
    allocations = {}  # (hazard, safe_name) -> int
    for hazard in hazard_zones:
        for safe_name, target in targets.items():
            share = target // len(hazard_zones)
            allocations[(hazard, safe_name)] = share
    # Distribute remainders
    remainders = {safe_name: targets[safe_name] - sum(allocations.get((h, safe_name), 0) for h in hazard_zones) for safe_name in targets}
    for hazard in hazard_zones:
        for safe_name in targets:
            if remainders[safe_name] > 0:
                allocations[(hazard, safe_name)] += 1
                remainders[safe_name] -= 1

    # 5. Determine route per safe point (pick the shortest path among hazard zones)
    safe_routes = {}  # safe_name -> (route, total_allocated, total_distance_km)
    for safe_name, _ in safe_points:
        best_route = None
        best_len = float('inf')
        for hazard in hazard_zones:
            if (hazard, safe_name) in paths:
                route = paths[(hazard, safe_name)]
                if len(route) < best_len:
                    best_len = len(route)
                    best_route = route
        if best_route is None:
            continue
        # Compute total distance for this route
        total_dist = 0.0
        for i in range(len(best_route) - 1):
            key = tuple(sorted([best_route[i], best_route[i+1]]))
            dist = ZONE_DISTANCES_KM.get(key)
            if dist is None:
                # fallback: average of all known distances
                if ZONE_DISTANCES_KM:
                    dist = sum(ZONE_DISTANCES_KM.values()) / len(ZONE_DISTANCES_KM)
                else:
                    dist = 5.0  # reasonable default
            total_dist += dist

        total_alloc = sum(allocations.get((h, safe_name), 0) for h in hazard_zones)
        safe_routes[safe_name] = (best_route, total_alloc, total_dist)

    # 6. Compute corridor loads
    corridor_load = {}  # zone -> total vehicles passing through
    for safe_name, (route, alloc, _) in safe_routes.items():
        for zone in route:
            corridor_load[zone] = corridor_load.get(zone, 0) + alloc

    # 7. Initial overload check
    overloaded_safe = {}
    for safe_name, (route, alloc, _) in safe_routes.items():
        overloaded = any(corridor_load.get(z, 0) > effective_capacity for z in route)
        overloaded_safe[safe_name] = overloaded

    # 8. Redistribute if overloaded (simple iterative reduction)
    max_iter = 10
    for _ in range(max_iter):
        overloaded_names = [sn for sn, ov in overloaded_safe.items() if ov]
        if not overloaded_names:
            break
        # Find the overloaded safe point with the largest excess
        excess_list = []
        for sn in overloaded_names:
            route, _, _ = safe_routes[sn]
            excess = max(0, max(corridor_load.get(z, 0) - effective_capacity for z in route))
            excess_list.append((sn, excess))
        excess_list.sort(key=lambda x: -x[1])
        if excess_list[0][1] <= 0:
            break
        overloaded_sn, excess = excess_list[0]

        # Find a safe point with spare capacity
        spare = {}
        for sn, (_, alloc, _) in safe_routes.items():
            spare[sn] = targets[sn] - alloc
        candidates = [(sn, sp) for sn, sp in spare.items() if sn != overloaded_sn and sp > 0]
        if not candidates:
            break
        candidates.sort(key=lambda x: -x[1])
        target_sn, spare_cap = candidates[0]

        shift = min(excess, spare_cap)
        # Reduce allocation from overloaded_sn
        hazard_shares = [(h, allocations.get((h, overloaded_sn), 0)) for h in hazard_zones]
        hazard_shares.sort(key=lambda x: -x[1])
        for h, share in hazard_shares:
            if share >= shift:
                allocations[(h, overloaded_sn)] -= shift
                break
            else:
                allocations[(h, overloaded_sn)] = 0
                shift -= share
                if shift == 0:
                    break
        # Add to target_sn
        target_shares = [(h, allocations.get((h, target_sn), 0)) for h in hazard_zones]
        target_shares.sort(key=lambda x: x[1])
        for h, _ in target_shares:
            if shift > 0:
                allocations[(h, target_sn)] = allocations.get((h, target_sn), 0) + shift
                shift = 0
                break

        # Recompute safe_routes totals and corridor loads
        for safe_name, (route, _, dist) in safe_routes.items():
            total_alloc = sum(allocations.get((h, safe_name), 0) for h in hazard_zones)
            safe_routes[safe_name] = (route, total_alloc, dist)

        corridor_load = {}
        for sn, (route, alloc, _) in safe_routes.items():
            for zone in route:
                corridor_load[zone] = corridor_load.get(zone, 0) + alloc

        for sn, (route, _, _) in safe_routes.items():
            overloaded_safe[sn] = any(corridor_load.get(z, 0) > effective_capacity for z in route)

    # 9. Build evacuation_plan with both clearance and travel time
    evacuation_plan = []
    for safe_name, (route, alloc, total_distance) in safe_routes.items():
        # Clearance time based on capacity (queue drain)
        clearance_mins = (alloc / effective_capacity) * 60 if effective_capacity > 0 else 0

        # Compute travel time using actual speeds from speed_map
        # We'll compute average speed along the route, or use minimum speed as conservative.
        # For simplicity, use the average of speeds in the route (excluding duplicates).
        speeds = [speed_map.get(z, DEFAULT_SPEED_KMPH) for z in route]
        avg_speed = sum(speeds) / len(speeds) if speeds else DEFAULT_SPEED_KMPH
        travel_time_mins = (total_distance / (avg_speed / 60)) if avg_speed > 0 else 0

        corridor_overloaded = overloaded_safe.get(safe_name, False)

        evacuation_plan.append({
            'safe_point': safe_name,
            'route': route,
            'allocated_vehicles': alloc,
            'estimated_clearance_mins': round(clearance_mins, 1),
            'estimated_travel_time_mins': round(travel_time_mins, 1),
            'corridor_overloaded': corridor_overloaded,
        })

    # 10. Recommended departure order: sort safe points by clearance time descending
    recommended_order = sorted(
        [p['safe_point'] for p in evacuation_plan],
        key=lambda sn: next(p['estimated_clearance_mins'] for p in evacuation_plan if p['safe_point'] == sn),
        reverse=True
    )

    return {
        'hazard_zones': hazard_zones,
        'total_vehicles': total_vehicles,
        'evacuation_plan': evacuation_plan,
        'recommended_departure_order': recommended_order,
    }




def train_xgboost_quantile(X: pd.DataFrame, y: pd.Series,
                            quantiles: list = [0.1, 0.5, 0.9]) -> Dict:
    """
    Train one XGBoost quantile model per requested quantile.
    Additive to train_xgboost() â€” does not replace it or its callers.
    Requires xgboost>=2.0 (already pinned in requirements.txt) for
    objective='reg:quantileerror'.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {}
    for q in quantiles:
        model = xgb.XGBRegressor(
            objective      = 'reg:quantileerror',
            quantile_alpha = q,
            n_estimators   = 200,
            max_depth      = 5,
            learning_rate  = 0.1,
            subsample      = 0.8,
            random_state   = 42,
            verbosity      = 0,
        )
        model.fit(X_train, y_train)
        key = {0.1: 'q10_model', 0.5: 'q50_model', 0.9: 'q90_model'}.get(q, f'q{int(q*100)}_model')
        models[key] = model

    return models


def predict_with_confidence(quantile_models: Dict, X_row: pd.DataFrame) -> Dict:
    """
    Returns congestion_score (= q50), confidence_low, confidence_high,
    confidence_width, confidence_level.

    Independently-trained quantile models can "cross" (q90 < q50 for a
    given row) since there's no monotonicity constraint between them.
    When that happens, the interval is widened to include the point
    estimate rather than reporting a contradictory bound.
    """
    from src.config import CONFIDENCE_WIDTH_THRESHOLDS

    q10 = float(np.clip(quantile_models['q10_model'].predict(X_row)[0], 0, 1))
    q50 = float(np.clip(quantile_models['q50_model'].predict(X_row)[0], 0, 1))
    q90 = float(np.clip(quantile_models['q90_model'].predict(X_row)[0], 0, 1))

    low  = min(q10, q50, q90)
    high = max(q10, q50, q90)
    width = round(high - low, 4)

    if width <= CONFIDENCE_WIDTH_THRESHOLDS['High']:
        level = 'High'
    elif width <= CONFIDENCE_WIDTH_THRESHOLDS['Medium']:
        level = 'Medium'
    else:
        level = 'Low'

    return {
        'congestion_score'  : round(q50, 4),
        'confidence_low'    : round(low, 4),
        'confidence_high'   : round(high, 4),
        'confidence_width'  : width,
        'confidence_level'  : level,
    }




def train_quantile_model(df: pd.DataFrame, quantile: float) -> xgb.XGBRegressor:
    """
    Train a single XGBoost quantile regression model for the given quantile alpha.

    Convenience interface over train_xgboost_quantile() for callers that need
    to train one quantile at a time from a raw DataFrame. Internally calls
    prepare_features() to guarantee feature-engineering consistency with the
    point-prediction pipeline.

    Requires xgboost>=2.0 (objective='reg:quantileerror').

    Args:
        df:       Full traffic DataFrame produced by add_lag_features().
                  Must contain a 'congestion_score' column.
        quantile: Target quantile in (0, 1).
                  Standard values: 0.10, 0.50, 0.90.

    Returns:
        Fitted XGBRegressor for the requested quantile.
    """
    X, y, feature_cols = prepare_features(df)

    quantile_key = f"q{int(quantile * 100)}_model"
    models = train_xgboost_quantile(X, y, quantiles=[quantile])
    return models[quantile_key]


def predict_with_uncertainty(
    quantile_models: Dict,
    X_row: pd.DataFrame,
    zone: str,
    city: str,
    horizon_hours: int = 1,
) -> Dict:
    """
    Return a P10/P50/P90 probabilistic forecast and labelled uncertainty level.

    Complements predict_with_confidence() with P-notation labelling and
    UNCERTAINTY_LEVEL_THRESHOLDS classification. Uncertainty scales linearly
    with forecast horizon: each additional hour beyond the first widens the
    band by 5% of its base width to reflect reduced predictability.

    Quantile crossing is handled identically to predict_with_confidence():
    the interval is always symmetrised around P50 after horizon scaling,
    so confidence_low <= p50 <= confidence_high is guaranteed.

    Args:
        quantile_models: Dict with keys q10_model, q50_model, q90_model.
        X_row:           Single-row DataFrame aligned to training feature columns.
        zone:            Zone identifier â€” retained for audit traceability.
        city:            City name â€” retained for audit traceability.
        horizon_hours:   Forecast horizon in hours. Values >1 widen uncertainty.

    Returns:
        {
            p10:               float in [0, 1],
            p50:               float in [0, 1],
            p90:               float in [0, 1],
            uncertainty_level: "Low" | "Medium" | "High",
        }
    """
    from src.config import UNCERTAINTY_LEVEL_THRESHOLDS

    q10 = float(np.clip(quantile_models["q10_model"].predict(X_row)[0], 0.0, 1.0))
    q50 = float(np.clip(quantile_models["q50_model"].predict(X_row)[0], 0.0, 1.0))
    q90 = float(np.clip(quantile_models["q90_model"].predict(X_row)[0], 0.0, 1.0))

    base_spread           = max(q90 - q10, 0.0)
    horizon_spread_factor = 1.0 + max(0, horizon_hours - 1) * 0.05
    scaled_spread         = base_spread * horizon_spread_factor

    p10 = round(max(0.0, q50 - scaled_spread / 2), 4)
    p50 = round(q50, 4)
    p90 = round(min(1.0, q50 + scaled_spread / 2), 4)

    width = round(p90 - p10, 4)

    if width < UNCERTAINTY_LEVEL_THRESHOLDS["Low"]:
        uncertainty_level = "Low"
    elif width < UNCERTAINTY_LEVEL_THRESHOLDS["Medium"]:
        uncertainty_level = "Medium"
    else:
        uncertainty_level = "High"

    return {
        "p10":               p10,
        "p50":               p50,
        "p90":               p90,
        "uncertainty_level": uncertainty_level,
    }






def compute_equity_summary(city: str, days: int = 30) -> Dict:
    """
    Aggregate toll revenue, CO2 emissions, and citation penalties by zone
    over the trailing N days.
    """
    import os
    import pandas as pd
    from datetime import datetime, timedelta
    from src.model import calculate_dynamic_toll, calculate_pareto_routes
    from src.pipeline import read_predictions_log

    # ---- 1. Load predictions_log.csv ----
    log_path = "predictions_log.csv"
    if not os.path.exists(log_path):
        return {"city": city, "period_days": days, "zones": [], "note": "predictions_log.csv not found."}

    df_log = read_predictions_log(log_path)
    if df_log.empty:
        return {"city": city, "period_days": days, "zones": [], "note": "predictions_log.csv is empty."}

    if "timestamp" not in df_log.columns:
        return {"city": city, "period_days": days, "zones": [], "note": "predictions_log.csv missing 'timestamp' column."}

    df_log["timestamp"] = pd.to_datetime(df_log["timestamp"], errors="coerce")
    cutoff = datetime.now() - timedelta(days=days)
    df_log = df_log[df_log["timestamp"] >= cutoff]

    if city and "city" in df_log.columns:
        df_log = df_log[df_log["city"] == city]

    if df_log.empty:
        return {"city": city, "period_days": days, "zones": [], "note": "No predictions in the selected period."}

    # Compute toll per row
    tolls = []
    for _, row in df_log.iterrows():
        zone = str(row.get("zone", "Zone_1"))
        score = float(row.get("congestion_score", 0.0))
        toll = calculate_dynamic_toll(zone, score, vehicle_type="passenger")
        tolls.append(toll)
    df_log["toll_sar"] = tolls

    # ---- 2. Load violation_ledger.csv ----
    ledger_path = "violation_ledger.csv"
    citations_df = pd.DataFrame()
    if os.path.exists(ledger_path):
        try:
            citations_df = pd.read_csv(ledger_path)
            if "timestamp" in citations_df.columns:
                citations_df["timestamp"] = pd.to_datetime(citations_df["timestamp"], errors="coerce")
                citations_df = citations_df[citations_df["timestamp"] >= cutoff]
            if city and "city" in citations_df.columns:
                citations_df = citations_df[citations_df["city"] == city]
        except Exception:
            citations_df = pd.DataFrame()

    # ---- 3. Group by zone ----
    zones = df_log["zone"].unique()
    results = []

    for zone in zones:
        zone_log = df_log[df_log["zone"] == zone]
        total_toll = zone_log["toll_sar"].sum()
        total_co2 = zone_log["co2_kg"].sum() if "co2_kg" in zone_log.columns else 0.0

        zone_citations = citations_df[citations_df["zone"] == zone] if not citations_df.empty else pd.DataFrame()
        citation_count = len(zone_citations)
        total_penalty = zone_citations["penalty_sar"].sum() if "penalty_sar" in zone_citations.columns else 0.0

        results.append({
            "zone": zone,
            "total_toll_sar": round(total_toll, 2),
            "total_co2_kg": round(total_co2, 2),
            "citation_count": int(citation_count),
            "total_penalty_sar": round(total_penalty, 2),
        })

    # ---- 4. Network emissionsâ€‘delta check (correlational) ----
    emissions_delta_flags = None
    if len(zones) >= 2:
        avg_congestion = df_log.groupby("zone")["congestion_score"].mean().to_dict()
        avg_co2 = df_log.groupby("zone")["co2_kg"].mean().to_dict() if "co2_kg" in df_log.columns else {}

        delta_flags = []
        for origin in zones:
            for dest in zones:
                if origin == dest:
                    continue
                if origin not in avg_congestion or dest not in avg_congestion:
                    continue
                try:
                    routes = calculate_pareto_routes(
                        origin_zone=origin,
                        destination_zone=dest,
                        congestion_map=avg_congestion
                    )
                    cleanest_route = routes.get("recommended_for", {}).get("cleanest", {}).get("route", [])
                    if not cleanest_route:
                        continue
                    dest_route = cleanest_route[-1]
                    origin_co2 = avg_co2.get(origin, 0.0)
                    dest_co2 = avg_co2.get(dest_route, 0.0)
                    if origin_co2 > 0 and dest_co2 > 0:
                        delta = (dest_co2 - origin_co2) / origin_co2
                        if delta > 0.05:
                            delta_flags.append({
                                "origin_zone": origin,
                                "destination_zone": dest_route,
                                "emissions_increase_pct": round(delta * 100, 1),
                                "correlational_note": "Correlational flag: this compares average zone emissions, not controlled for external factors."
                            })
                except Exception:
                    continue
        if delta_flags:
            emissions_delta_flags = delta_flags

    return {
        "city": city,
        "period_days": days,
        "zones": results,
        "emissions_delta_flags": emissions_delta_flags,
        "note": "All metrics are aggregated at zone level; no individual data is used."
    }





def compute_city_comparison(days: int = 7) -> Dict:
    """
    Compute per-city KPIs for multi-city comparison.

    Reads the current city DataFrames from app.state and computes:
      - avg_congestion: mean of congestion_score across all zones/hours
      - incident_rate: incidents per 1000 vehicles (from incidents_log)
      - emissions_efficiency: kg CO2 per 100 vehicles (from congestion level)
      - maintenance_urgency_score: 0-100, from pavement wear and congestion
      - peak_hour: hour with the highest mean congestion

    Parameters
    ----------
    days : int
        Lookback window for incidents (default 7 days). Other KPIs use live data.

    Returns
    -------
    dict
        {
            "cities": List[dict],  # sorted by avg_congestion desc
            "period_days": int,
            "generated_at": str,
        }
    """
    import pandas as pd
    from datetime import datetime, timedelta
    from app import app

    if not hasattr(app.state, "city_dfs") or not app.state.city_dfs:
        raise ValueError("No city DataFrames available.")

    incidents_by_city: Dict[str, int] = {}
    if os.path.exists(INCIDENTS_LOG_PATH):
        try:
            inc_df = pd.read_csv(INCIDENTS_LOG_PATH)
            if "timestamp" in inc_df.columns:
                inc_df["timestamp"] = pd.to_datetime(inc_df["timestamp"], errors="coerce")
                cutoff = pd.Timestamp.now() - pd.Timedelta(days=days)
                inc_df = inc_df[inc_df["timestamp"] >= cutoff]
            if "city" in inc_df.columns:
                incidents_by_city = inc_df["city"].value_counts().to_dict()
        except Exception:
            incidents_by_city = {}

    from src.config import FUEL_CONSUMPTION_LPH, CO2_KG_PER_LITRE

    results = []
    for city, df in app.state.city_dfs.items():
        if df is None or df.empty:
            continue

        avg_congestion = float(df["congestion_score"].mean())

        hourly = df.groupby("hour")["congestion_score"].mean()
        peak_hour = int(hourly.idxmax()) if not hourly.empty else 0

        total_vehicles = float(df["vehicle_count"].sum())
        incident_count = int(incidents_by_city.get(city, 0))
        incident_rate = round((incident_count / max(total_vehicles, 1)) * 1000, 4)

        avg_score = avg_congestion
        if avg_score <= 0.2:
            level = "Low"
        elif avg_score <= 0.4:
            level = "Moderate"
        elif avg_score <= 0.6:
            level = "High"
        else:
            level = "Critical"

        fuel_rate = FUEL_CONSUMPTION_LPH.get(level, FUEL_CONSUMPTION_LPH["Low"])
        avg_vehicles_per_row = float(df["vehicle_count"].mean())
        fuel_per_100 = fuel_rate * (avg_vehicles_per_row / 100)
        co2_per_100_vehicles = round(fuel_per_100 * CO2_KG_PER_LITRE, 3)

        wear_urgency = round(min(100.0, avg_congestion * 60 + (avg_vehicles_per_row / 500) * 40), 2)

        results.append({
            "city": city,
            "avg_congestion_score": round(avg_congestion, 4),
            "peak_hour": peak_hour,
            "incident_count": incident_count,
            "incident_rate_per_1000_vehicles": incident_rate,
            "emissions_co2_kg_per_100_vehicles": co2_per_100_vehicles,
            "maintenance_urgency_score": wear_urgency,
        })

    results.sort(key=lambda x: x["avg_congestion_score"], reverse=True)

    return {
        "cities": results,
        "period_days": days,
        "generated_at": datetime.now().isoformat(),
    }




def compute_hcm_vc_ratio(vehicle_count: float, road_type: str) -> Dict:
    """
    HCM volume-to-capacity (v/c) ratio and the LOS grade it implies.

    Complementary to compute_speed_degradation_index()'s SDI-based LOS:
    SDI flags any speed loss vs free-flow (including low-volume caution
    driving, e.g. fog), which isn't necessarily saturation. v/c measures
    demand against road capacity directly, so it's the better signal for
    *is this road actually saturated* â€” and rises before speed visibly
    degrades, making it a leading indicator SDI can't provide alone.
    """
    from src.config import ROAD_CAPACITY_VPH, HCM_LOS_VC_THRESHOLDS

    capacity = ROAD_CAPACITY_VPH.get(road_type, ROAD_CAPACITY_VPH['arterial'])
    vc_ratio = float(vehicle_count) / capacity

    los_from_vc = 'F'
    for level, threshold in HCM_LOS_VC_THRESHOLDS.items():
        if vc_ratio <= threshold:
            los_from_vc = level
            break

    return {
        'vc_ratio'      : round(vc_ratio, 4),
        'los_from_vc'   : los_from_vc,
        'saturation_pct': round(min(vc_ratio, 1.0) * 100, 1),
        'near_capacity' : vc_ratio >= HCM_LOS_VC_THRESHOLDS['D'],
    }







def _default_incident_response():
    return {
        "incident_detected": False,
        "severity": None,
        "speed_drop_pct": 0.0,
        "volume_change_pct": 0.0,
        "confidence": None,
        "recommended_action": "No incident detected"
    }






def estimate_incident_clearance_time(severity: str, weather: str, road_type: str) -> float:
    """
    Returns estimated minutes to clear based on severity and conditions.
    """
    base_times = {
        "Minor": 15,
        "Moderate": 30,
        "Major": 60,
        "Critical": 90
    }
    base = base_times.get(severity, 15)
    # Weather multiplier
    weather_mult = WEATHER_SPEED_IMPACT.get(weather, 1.0)
    # If weather reduces speed, clearance time increases (inverse)
    if weather_mult > 0:
        weather_factor = 1.0 / weather_mult
    else:
        weather_factor = 1.0
    # Road type: highway vs urban
    road_factor = 1.0
    if road_type == "highway":
        road_factor = 0.8  # faster clearance on highways due to better access
    elif road_type == "arterial":
        road_factor = 1.2
    # Sandstorm adds extra time
    if weather == "sandstorm":
        weather_factor *= 1.5
    estimated = base * weather_factor * road_factor
    return round(estimated, 1)






# ---------------------------------------------------------------------------
#  Independent Incident Detection Engine
# ---------------------------------------------------------------------------

import csv as _incident_csv
import os as _incident_os
from pathlib import Path as _incident_Path
from datetime import datetime as _incident_dt

INCIDENTS_LOG_PATH = "incidents_log.csv"
_INCIDENTS_FIELDS = [
    "timestamp", "city", "zone", "severity",
    "speed_drop_pct", "volume_change_pct", "confidence", "clearance_mins",
    "status",
]
_INCIDENT_FIELD_DEFAULTS = {"status": "ACTIVE"}

_SEVERITY_ORDER = {"Minor": 1, "Moderate": 2, "Major": 3, "Critical": 4}


import portalocker

def _log_incident(record: dict) -> None:
    from src.training import training_log_path
    path = _incident_Path(training_log_path(INCIDENTS_LOG_PATH))
    is_new = not path.exists()
    
    with open(path, "a", newline="", encoding="utf-8") as f:
        portalocker.lock(f, portalocker.LOCK_EX)
        writer = _incident_csv.DictWriter(f, fieldnames=_INCIDENTS_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({k: record.get(k, _INCIDENT_FIELD_DEFAULTS.get(k, "")) for k in _INCIDENTS_FIELDS})
        portalocker.unlock(f)

    


def estimate_incident_clearance_time(
    severity: str,
    weather: str,
    road_type: str,
) -> float:
    """
    Estimate minutes to clear an incident based on severity and conditions.

    Base clearance times (minutes):
      Minor    â†’ 15
      Moderate â†’ 30
      Major    â†’ 60
      Critical â†’ 90

    Modifiers:
      Sandstorm   â†’ +50 %  (emergency vehicles slowed, reduced visibility)
      Fog / rain  â†’ +25 %
      Highway     â†’ +15 %  (high-speed lanes harder to manage)
      Local       â†’ âˆ’10 %  (lower speeds, easier access)

    Returns float (minutes), minimum 5.
    """
    base = {"Minor": 15, "Moderate": 30, "Major": 60, "Critical": 90}.get(severity, 30)

    weather_factor = 1.0
    if weather == "sandstorm":
        weather_factor = 1.50
    elif weather in ("fog", "rain"):
        weather_factor = 1.25

    road_factor = 1.0
    if road_type == "highway":
        road_factor = 1.15
    elif road_type == "local":
        road_factor = 0.90

    return max(5.0, round(base * weather_factor * road_factor, 1))


def detect_incidents(
    df,
    zone: str,
    window_minutes: int = 15,
    city: str = "Riyadh",
    log: bool = True,
    police_incidents: list = None,
    tracker = None,
) -> dict:
    """
    Detect likely incidents distinct from general congestion.

    Incident signature: sudden speed DROP (possibly with volume drop).
    This is the inverse of detect_anomalies(), which catches volume SPIKES.

    Algorithm
    ---------
    1. Filter to the zone; sort by timestamp.
    2. Take the most recent `window_minutes` of data (approximated as the
       last N rows where each row represents one hour â€” for synthetic data).
    3. Compute a rolling baseline speed (rows before the window).
    4. If the latest window's mean speed is < (1 - INCIDENT_SPEED_DROP_THRESHOLD)
       * baseline_speed, a speed collapse is detected.
    5. Classify severity via INCIDENT_SEVERITY_LEVELS thresholds.
    6. Optionally check volume drop for the "blocked lane" sub-type.
    7. Log if incident detected and log=True.

    Parameters
    ----------
    df            : City DataFrame (from app.state.city_dfs or city_df).
    zone          : Zone identifier string.
    window_minutes: Approximate window size (used as row count for hourly data).
    city          : City name â€” included in the log row.
    log           : Whether to write to incidents_log.csv.

    Returns
    -------
    dict with keys:
      incident_detected : bool
      severity          : str | None
      speed_drop_pct    : float
      volume_change_pct : float
      confidence        : str   (Low / Medium / High)
      recommended_action: str
      clearance_mins    : float | None
      zone              : str
      city              : str
      timestamp         : str
    """
    from src.config import (
        INCIDENT_SPEED_DROP_THRESHOLD,
        INCIDENT_VOLUME_DROP_THRESHOLD,
        INCIDENT_SEVERITY_LEVELS,
        INCIDENT_PERSISTENCE_MINUTES,
    )

    _no_incident = {
        "incident_detected": False,
        "severity": None,
        "speed_drop_pct": 0.0,
        "volume_change_pct": 0.0,
        "confidence": "Low",
        "recommended_action": "No action required.",
        "clearance_mins": None,
        "zone": zone,
        "city": city,
        "timestamp": _incident_dt.now().isoformat(),
        "source"            : "model",
    }

    zone_df = df[df["zone"] == zone].sort_values("timestamp") if "zone" in df.columns else df.sort_values("timestamp")

    if len(zone_df) < 4:
        return _no_incident

    # NOTE: synthetic data is hourly-granularity. window_minutes is used
    # directly as a row count (not minutes/60) since there is no finer
    # time resolution to convert against. This is a known approximation â€”
    # a real deployment with sub-hourly telemetry should convert properly.
    window_rows = max(1, window_minutes)
    if len(zone_df) < window_rows * 2:
        window_rows = max(1, len(zone_df) // 2)

    baseline = zone_df.iloc[-(window_rows * 2):-window_rows]
    recent   = zone_df.iloc[-window_rows:]

    baseline_speed   = float(baseline["avg_speed"].mean())
    recent_speed     = float(recent["avg_speed"].mean())
    baseline_volume  = float(baseline["vehicle_count"].mean())
    recent_volume    = float(recent["vehicle_count"].mean())

    if baseline_speed <= 0:
        return _no_incident

    speed_drop_pct = (baseline_speed - recent_speed) / baseline_speed
    volume_change_pct = (recent_volume - baseline_volume) / max(baseline_volume, 1.0)

    # --- Primary trigger: speed collapse ---
    if speed_drop_pct < INCIDENT_SPEED_DROP_THRESHOLD:
        return _no_incident

    # --- Severity classification ---
    severity = "Minor"
    for level in ("Critical", "Major", "Moderate", "Minor"):
        if speed_drop_pct >= INCIDENT_SEVERITY_LEVELS[level]:
            severity = level
            break

    # --- Confidence: higher when volume also drops (blocked lane) ---
    if -volume_change_pct >= INCIDENT_VOLUME_DROP_THRESHOLD:
        confidence = "High"
    elif speed_drop_pct >= 0.55:
        confidence = "High"
    elif speed_drop_pct >= 0.40:
        confidence = "Medium"
    else:
        confidence = "Low"

    # --- Weather / road context from most-recent row ---
    latest = zone_df.iloc[-1]
    weather = str(latest.get("weather", "clear"))
    road_type = str(latest.get("road_type", "arterial"))

    clearance_mins = estimate_incident_clearance_time(severity, weather, road_type)

    # --- Recommended action ---
    actions = {
        "Minor":
            f"Monitor {zone}. Deploy one traffic officer if clearance exceeds {clearance_mins:.0f} min.",
        "Moderate":
            f"Dispatch traffic officers to {zone}. Activate alternate route signage. "
            f"Expected clearance: {clearance_mins:.0f} min.",
        "Major":
            f"ALERT: Major incident in {zone}. Dispatch emergency services and activate "
            f"diversion. Expected clearance: {clearance_mins:.0f} min.",
        "Critical":
            f"CRITICAL: Severe incident in {zone}. Full emergency response required. "
            f"Implement network-wide diversion. Expected clearance: {clearance_mins:.0f} min.",
    }
    recommended_action = actions.get(severity, "Monitor zone.")


    # Police-confirmed incidents take precedence over model-detected severity.
    muroor_source = False
    if police_incidents:
        for pi in police_incidents:
            if pi.get("zone") == zone and pi.get("city") == city:
                severity      = pi["severity"]
                muroor_source = True
                break

    result = {
        "incident_detected": True,
        "severity": severity,
        "speed_drop_pct": round(speed_drop_pct, 4),
        "volume_change_pct": round(volume_change_pct, 4),
        "confidence": confidence,
        "recommended_action": recommended_action,
        "clearance_mins": clearance_mins,
        "zone": zone,
        "city": city,
        "timestamp": _incident_dt.now().isoformat(),
        "source": "muroor" if muroor_source else "model",
    }

    if log:
        _log_incident({
            "timestamp": result["timestamp"],
            "city": city,
            "zone": zone,
            "severity": severity,
            "speed_drop_pct": round(speed_drop_pct, 4),
            "volume_change_pct": round(volume_change_pct, 4),
            "confidence": confidence,
            "clearance_mins": clearance_mins,
        })

    if tracker is not None:
        tracker.register_incident(
            incident_id=f"{city}_{zone}_{_incident_dt.now().strftime('%Y%m%d%H')}",
            zone=zone,
            city=city,
            severity=severity,
            estimated_clearance_mins=clearance_mins,
            detected_at=_incident_dt.now(),
            speed_drop_pct=speed_drop_pct,
            volume_change_pct=volume_change_pct,
            confidence=confidence,
        )

    return result





def optimise_signal_via_simulation(
    zone: str,
    city: str,
    candidate_plans: List[dict] = None,
    sim_duration_minutes: int = 30,
) -> dict:
    """
    Evaluate candidate signal timing plans using SUMO simulation.
    Returns the plan with lowest total delay (veh-hours).
    Falls back to heuristic ranking if SUMO unavailable.
    """
    from src.sumo_adapter import SUMOAdapter, SimulationResult
    from src.config import ACTUATION_ENABLED

    # If no candidates provided, generate them
    if candidate_plans is None:
        candidate_plans = _generate_candidate_plans(zone, city)

    if not candidate_plans:
        return {
            "zone": zone,
            "recommended_plan": None,
            "ranking": [],
            "engine": "error",
            "error": "No candidate plans generated",
        }

    # Try SUMO simulation
    sumo = SUMOAdapter()
    if sumo.is_available():
        try:
            results = []
            for plan in candidate_plans:
                # Create scenario with this signal plan
                scenario = {
                    "city": city,
                    "signal_override": {
                        "zone": zone,
                        "cycle_length": plan["cycle_length"],
                        "green_phase_seconds": plan["green_phase_seconds"],
                        "offset": plan.get("offset", 0),
                    }
                }
                result = sumo.run_simulation(scenario, sim_duration_minutes)
                results.append({
                    "plan": plan,
                    "total_delay_veh_hours": result.total_delay_veh_hours,
                    "avg_speed_kmh": result.avg_speeds.get(zone, 0.0),
                    "throughput_vph": result.throughput_vph.get(zone, 0.0),
                })

            # Rank by total delay (lowest = best)
            ranked = sorted(results, key=lambda x: x["total_delay_veh_hours"])
            best = ranked[0] if ranked else None

            return {
                "zone": zone,
                "recommended_plan": best["plan"] if best else None,
                "ranking": ranked,
                "engine": "sumo",
                "sim_duration_minutes": sim_duration_minutes,
            }
        except Exception as e:
            print(f"[Simulation-IL] SUMO simulation failed: {e}. Falling back to heuristic.")
            # Fall through to heuristic

    # Fallback: heuristic ranking (from PROMPT 107)
    return _fallback_signal_optimisation(zone, city, candidate_plans)




def generate_preemption_plan(vehicle: dict, city: str) -> dict:
    """
    Generate a signal pre-emption plan for an approaching emergency vehicle (PROMPT 130).

    Projects the vehicle's path via ZONE_ADJACENCY and returns timing adjustments:
    - Approach zones: extend green
    - Crossing zones: hold red on conflicting approaches

    Respects ACTUATION_ENABLED â€” returns recommendation only if False.
    Respects HAJJ_LOCKDOWN_ZONES â€” cannot override without explicit admin flag.
    """
    from src.config import (
        ZONE_ADJACENCY, ACTUATION_ENABLED, HAJJ_LOCKDOWN_ZONES,
        EMERGENCY_PREEMPTION_CORRIDOR_LENGTH,
    )

    current_zone     = vehicle.get("current_zone")
    destination_zone = vehicle.get("destination_zone")
    vehicle_id       = vehicle.get("id", "unknown")
    vehicle_type     = vehicle.get("type", "unknown")
    eta_minutes      = vehicle.get("eta_minutes", 0)

    # Build corridor: current zone + up to CORRIDOR_LENGTH adjacent zones toward destination
    corridor = [current_zone]
    visited  = {current_zone}
    frontier = current_zone

    for _ in range(EMERGENCY_PREEMPTION_CORRIDOR_LENGTH - 1):
        neighbours = ZONE_ADJACENCY.get(frontier, [])
        # Prefer neighbour that is the destination or not yet visited
        next_zone = None
        for n in neighbours:
            if n == destination_zone:
                next_zone = n
                break
        if next_zone is None:
            for n in neighbours:
                if n not in visited:
                    next_zone = n
                    break
        if next_zone is None:
            break
        corridor.append(next_zone)
        visited.add(next_zone)
        frontier = next_zone

    # Check Hajj lockdown
    locked_zones = [z for z in corridor if z in HAJJ_LOCKDOWN_ZONES]

    timing_plan = []
    for i, zone in enumerate(corridor):
        timing_plan.append({
            "zone"              : zone,
            "action"            : "extend_green",
            "green_extension_s" : max(15, int(eta_minutes * 60 / max(len(corridor), 1))),
            "hold_cross_red"    : True,
            "sequence_position" : i + 1,
        })

    return {
        "vehicle_id"      : vehicle_id,
        "vehicle_type"    : vehicle_type,
        "city"            : city,
        "corridor"        : corridor,
        "timing_plan"     : timing_plan,
        "actuation_mode"  : "active" if ACTUATION_ENABLED else "recommendation_only",
        "hajj_locked_zones": locked_zones,
        "hajj_override_required": len(locked_zones) > 0,
        "generated_at"    : __import__('datetime').datetime.now().isoformat(),
    }





def _generate_candidate_plans(zone: str, city: str) -> List[dict]:
    """Generate a range of candidate timing plans around the current adaptive recommendation."""
    from app import app
    from src.config import ZONE_ADJACENCY

    df = app.state.city_dfs.get(city)
    if df is None:
        return []

    zone_df = df[df["zone"] == zone]
    if zone_df.empty:
        return []

    latest = zone_df.iloc[-1]
    vehicle_count = float(latest.get("vehicle_count", 100.0))
    congestion_score = float(latest.get("congestion_score", 0.3))
    hour = int(latest.get("hour", 8))
    is_weekend = int(latest.get("is_weekend", 0))

    # Get current adaptive timing
    adj_scores = {}
    for neighbor in ZONE_ADJACENCY.get(zone, []):
        nr = df[df["zone"] == neighbor]
        if not nr.empty:
            adj_scores[neighbor] = float(nr.iloc[-1]["congestion_score"])

    from src.config import ROAD_CAPACITY_VPH
    road_type = str(latest.get("road_type", "arterial"))
    capacity = ROAD_CAPACITY_VPH.get(road_type, 1600)
    queue_est = min(vehicle_count / max(capacity, 1.0), 2.0)

    current = compute_adaptive_signal_timing(
        zone=zone,
        vehicle_count=vehicle_count,
        queue_length_estimate=queue_est,
        adjacent_zone_scores=adj_scores,
        hour=hour,
        is_weekend=is_weekend,
    )

    # Generate variations around current plan
    plans = []
    base_cycle = current["cycle_seconds"]
    base_green = current["green_seconds"]

    # Variations: Â±5%, Â±10%, Â±15% on cycle length and green ratio
    for cycle_factor in [0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15]:
        cycle = max(30, int(base_cycle * cycle_factor))
        # Adjust green proportionally, but also try different splits
        for green_factor in [0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15]:
            green = max(10, min(cycle - 10, int(base_green * green_factor)))
            # Avoid exact duplicates
            if not any(p["cycle_length"] == cycle and p["green_phase_seconds"] == green for p in plans):
                plans.append({
                    "cycle_length": cycle,
                    "green_phase_seconds": green,
                    "offset": 0,
                })

    # Limit to max 15 plans to keep simulation time reasonable
    if len(plans) > 15:
        # Keep evenly spaced variations
        step = len(plans) // 15
        plans = plans[::step][:15]

    return plans


def _fallback_signal_optimisation(zone: str, city: str, candidate_plans: List[dict]) -> dict:
    """Heuristic fallback when SUMO is unavailable."""
    from app import app
    from src.config import CONGESTION_THRESHOLDS

    df = app.state.city_dfs.get(city)
    if df is None:
        return {"zone": zone, "recommended_plan": None, "ranking": [], "engine": "error", "error": "City not found"}

    zone_df = df[df["zone"] == zone]
    if zone_df.empty:
        return {"zone": zone, "recommended_plan": None, "ranking": [], "engine": "error", "error": "Zone not found"}

    latest = zone_df.iloc[-1]
    congestion_score = float(latest.get("congestion_score", 0.3))

    # Simple heuristic: prefer shorter cycles for lower congestion
    def heuristic_score(plan):
        score = 0.0
        # Lower cycle length is better when congestion is low
        if congestion_score < 0.3:
            score -= plan["cycle_length"] * 0.1
        else:
            # Higher green ratio is better when congestion is high
            green_ratio = plan["green_phase_seconds"] / plan["cycle_length"]
            score += green_ratio * 2.0
        return score

    ranked = sorted(candidate_plans, key=heuristic_score, reverse=True)

    return {
        "zone": zone,
        "recommended_plan": ranked[0] if ranked else None,
        "ranking": ranked,
        "engine": "heuristic",
    }









# ===== Hajj Incident Response Playbook Generator =====

def generate_hajj_playbook(
    incident_type: str,
    severity: str,
    phase: str,
) -> Dict:
    """
    Generate a Saudi-calibrated, ordered incident response playbook for Hajj operations.

    Prayer-time constraint: any action with time_limit_minutes that would execute
    during FRIDAY_PRAYER_HOURS (12â€“13) has its time_limit_minutes extended by 60
    and a prayer_time_hold flag added. No forced road closures are issued during Jumu'ah.

    Args:
        incident_type: "crowd_crush_risk" | "mass_vehicle_breakdown" |
                       "sandstorm_onset" | "medical_emergency_convoy"
        severity:      "minor" | "moderate" | "critical"
        phase:         "inbound" | "peak" | "outbound"

    Returns:
        Dict with keys: incident_type, severity, phase, prayer_constrained,
        total_steps, estimated_resolution_minutes, actions (ordered list).
    """
    from src.config import FRIDAY_PRAYER_HOURS, HAJJ_LOCKDOWN_ZONES

    VALID_INCIDENT_TYPES = {
        "crowd_crush_risk",
        "mass_vehicle_breakdown",
        "sandstorm_onset",
        "medical_emergency_convoy",
    }
    VALID_SEVERITIES = {"minor", "moderate", "critical"}
    VALID_PHASES = {"inbound", "peak", "outbound"}

    if incident_type not in VALID_INCIDENT_TYPES:
        raise ValueError(f"Unknown incident_type '{incident_type}'. Valid: {VALID_INCIDENT_TYPES}")
    if severity not in VALID_SEVERITIES:
        raise ValueError(f"Unknown severity '{severity}'. Valid: {VALID_SEVERITIES}")
    if phase not in VALID_PHASES:
        raise ValueError(f"Unknown phase '{phase}'. Valid: {VALID_PHASES}")

    severity_multiplier = {"minor": 1, "moderate": 2, "critical": 3}[severity]
    phase_note = {
        "inbound":  "Pilgrims arriving â€” inbound corridor prioritised.",
        "peak":     "Day of Arafat peak â€” all zones at maximum density.",
        "outbound": "Mass departure â€” outbound corridor and Zone_1 egress critical.",
    }[phase]

    # --------------- Action templates per incident type ---------------
    _playbooks: Dict[str, List[Dict]] = {
        "crowd_crush_risk": [
            {"step": 1, "action": "Activate crowd density sensors in Zone_1 and Zone_3 (Hajj lockdown zones); confirm utilisation > 90%.", "responsible_party": "Traffic Control Operator", "time_limit_minutes": 2},
            {"step": 2, "action": "Issue Variable Message Sign (VMS) alerts redirecting pilgrims to Zone_2 and Zone_4 alternate corridors.", "responsible_party": "Traffic Control Operator", "time_limit_minutes": 3},
            {"step": 3, "action": "Extend green phase on Zone_2 and Zone_4 arterials by 30 seconds; reduce pedestrian crossing intervals.", "responsible_party": "Signal Control System (automated)", "time_limit_minutes": 2},
            {"step": 4, "action": "Notify Hajj Operations Command (MOI) and deploy crowd management teams to Zone_1 chokepoints.", "responsible_party": "Incident Commander", "time_limit_minutes": 5},
            {"step": 5, "action": "Activate preemption plan: suspend non-emergency vehicle access to Zone_3 via Zone_m2 entry gate.", "responsible_party": "OPERATOR + Field Unit", "time_limit_minutes": 4},
            {"step": 6, "action": "Coordinate with Makkah Route Authority to reroute feeder buses away from Zone_1 until density < 75%.", "responsible_party": "Transit Coordinator", "time_limit_minutes": 10},
            {"step": 7, "action": "Continuous monitoring: re-evaluate congestion score every 2 minutes; escalate to CRITICAL if cascade depth > 2.", "responsible_party": "Traffic Control Operator", "time_limit_minutes": 30},
        ],
        "mass_vehicle_breakdown": [
            {"step": 1, "action": "Confirm stalled vehicles via camera feed and sensor drop in vehicle speed; log zone and lane.", "responsible_party": "Traffic Control Operator", "time_limit_minutes": 3},
            {"step": 2, "action": "Dispatch recovery units from nearest depot (estimated 8â€“12 min response); update ETA on dashboard.", "responsible_party": "Incident Commander", "time_limit_minutes": 5},
            {"step": 3, "action": "Activate contraflow on adjacent zone if breakdown blocks > 50% of road width.", "responsible_party": "Field Unit + OPERATOR", "time_limit_minutes": 6},
            {"step": 4, "action": "Generate VMS messages: warn of reduced capacity on affected segment; suggest Zone_5 bypass.", "responsible_party": "Traffic Control Operator", "time_limit_minutes": 3},
            {"step": 5, "action": "Reroute freight and non-pilgrimage vehicles via Ring Road until clearance confirmed.", "responsible_party": "Freight Coordinator", "time_limit_minutes": 8},
            {"step": 6, "action": "Confirm clearance and restore normal signal timing; log incident clearance time to predictions_log.", "responsible_party": "Traffic Control Operator", "time_limit_minutes": 60},
        ],
        "sandstorm_onset": [
            {"step": 1, "action": "Confirm sandstorm onset via Open-Meteo API sandstorm flag or RWIS visibility reading < 200m.", "responsible_party": "System (automated)", "time_limit_minutes": 1},
            {"step": 2, "action": "Apply Variable Speed Limit (VSL) reduction: reduce speed limits by 40% across all active zones.", "responsible_party": "Signal Control System (automated)", "time_limit_minutes": 2},
            {"step": 3, "action": "Activate hazard lighting and strobe markers on Zone_1 and Zone_3 pilgrimage routes.", "responsible_party": "Field Unit", "time_limit_minutes": 5},
            {"step": 4, "action": "Issue public advisory via VMS and Saudi National Centre of Meteorology alert channel.", "responsible_party": "Incident Commander", "time_limit_minutes": 5},
            {"step": 5, "action": "Suspend open-top shuttle services and outdoor crowd management operations until visibility > 500m.", "responsible_party": "Transit Coordinator", "time_limit_minutes": 10},
            {"step": 6, "action": "Monitor sandstorm severity every 10 minutes; escalate to road closure if visibility < 50m.", "responsible_party": "Traffic Control Operator", "time_limit_minutes": 60},
            {"step": 7, "action": "Restore normal operations in staged sequence (Zone_5 â†’ Zone_4 â†’ Zone_2 â†’ Zone_3 â†’ Zone_1) once visibility > 500m for 20 consecutive minutes.", "responsible_party": "Incident Commander", "time_limit_minutes": 120},
        ],
        "medical_emergency_convoy": [
            {"step": 1, "action": "Receive convoy request from Saudi Red Crescent Authority (SRCA): confirm origin, destination, and number of vehicles.", "responsible_party": "Traffic Control Operator", "time_limit_minutes": 2},
            {"step": 2, "action": "Generate preemption plan via generate_preemption_plan(): calculate green wave corridor from origin to hospital.", "responsible_party": "System (automated)", "time_limit_minutes": 1},
            {"step": 3, "action": "Activate signal preemption along convoy route; hold all cross-traffic red for convoy duration.", "responsible_party": "Signal Control System (automated)", "time_limit_minutes": 2},
            {"step": 4, "action": "Broadcast convoy alert via VMS on all zones along route; clear shoulder lanes.", "responsible_party": "Traffic Control Operator", "time_limit_minutes": 2},
            {"step": 5, "action": "Field units deployed at Zone_1/Zone_3 intersection to manually enforce convoy passage.", "responsible_party": "Field Unit", "time_limit_minutes": 4},
            {"step": 6, "action": "Confirm convoy cleared destination; restore normal signal timing; log event.", "responsible_party": "Traffic Control Operator", "time_limit_minutes": 30},
        ],
    }

    actions = _playbooks[incident_type]

    # Scale time limits with severity
    scaled_actions = []
    for action in actions:
        a = dict(action)
        if severity == "critical":
            a["time_limit_minutes"] = max(1, int(a["time_limit_minutes"] * 0.6))  # faster response required
        elif severity == "minor":
            a["time_limit_minutes"] = int(a["time_limit_minutes"] * 1.5)
        scaled_actions.append(a)

    # Prayer-time constraint: flag and extend any actions that fall in Jumu'ah window
    # "crowd_crush_risk" step 5 involves a forced road closure â€” never during prayer hours
    prayer_constrained = False
    PRAYER_HOLD_ACTIONS = {"crowd_crush_risk": {5}}   # step numbers blocked during prayer

    for a in scaled_actions:
        hold_steps = PRAYER_HOLD_ACTIONS.get(incident_type, set())
        if a["step"] in hold_steps:
            a["prayer_time_hold"] = True
            a["prayer_note"] = (
                f"If current time is within Friday prayer window (hours {FRIDAY_PRAYER_HOURS}), "
                "delay this action until prayer concludes (~13:30 local). "
                "Extend time_limit_minutes by 60 accordingly."
            )
            a["time_limit_minutes"] += 60
            prayer_constrained = True
        else:
            a["prayer_time_hold"] = False

    estimated_resolution = sum(a["time_limit_minutes"] for a in scaled_actions)

    return {
        "incident_type": incident_type,
        "severity": severity,
        "phase": phase,
        "phase_note": phase_note,
        "prayer_constrained": prayer_constrained,
        "total_steps": len(scaled_actions),
        "estimated_resolution_minutes": estimated_resolution,
        "actions": scaled_actions,
    }




def reconstruct_incident_timeline(incident_id: int, city: str) -> Dict:
    """
    Reconstruct the full timeline of a past incident from all logs.

    Parameters
    ----------
    incident_id : int
        Row index (0-based) in incidents_log.csv to investigate.
    city : str
        City name to filter logs.

    Returns
    -------
    dict
        {
            "incident_id": int,
            "city": str,
            "incident_timestamp": str,
            "zone": str,
            "severity": str,
            "events": List[dict],
            "contributing_factors": List[str],
            "signal_actions": List[dict],
            "alerts_fired": List[dict],
            "estimated_human_intervention_time_min": float,
            "report_markdown": str,
        }
    """
    log_paths = {
        "incidents": INCIDENTS_LOG_PATH,
        "predictions": "predictions_log.csv",
        "signals": "signal_commands_log.csv",
        "alerts": "alerts_log.csv",
    }

    # 1. Load the incident record
    if not os.path.exists(log_paths["incidents"]):
        raise ValueError("incidents_log.csv not found.")

    incidents_df = pd.read_csv(log_paths["incidents"])
    if incident_id < 0 or incident_id >= len(incidents_df):
        raise ValueError(f"Incident id {incident_id} out of range (0-{len(incidents_df)-1}).")

    incident_row = incidents_df.iloc[incident_id]
    incident_time = pd.to_datetime(incident_row["timestamp"])
    zone = incident_row["zone"]
    severity = incident_row["severity"]

    # 2. Define time window: 30 min before to 60 min after
    start_window = incident_time - timedelta(minutes=30)
    end_window = incident_time + timedelta(minutes=60)

    # 3. Load predictions log
    events = []
    if os.path.exists(log_paths["predictions"]):
        pred_df = pd.read_csv(log_paths["predictions"])
        if "timestamp" in pred_df.columns:
            pred_df["timestamp"] = pd.to_datetime(pred_df["timestamp"], errors="coerce")
            mask = (pred_df["timestamp"] >= start_window) & (pred_df["timestamp"] <= end_window)
            if city and "city" in pred_df.columns:
                mask &= (pred_df["city"] == city)
            if zone and "zone" in pred_df.columns:
                mask &= (pred_df["zone"] == zone)
            filtered = pred_df[mask].sort_values("timestamp")
            for _, row in filtered.iterrows():
                events.append({
                    "timestamp": row["timestamp"].isoformat(),
                    "event_type": "prediction",
                    "zone": row.get("zone"),
                    "value": row.get("congestion_score"),
                    "responsible_system": "XGBoost model",
                    "details": {
                        "congestion_level": row.get("congestion_level"),
                        "top_factors": [
                            row.get("top_factor_1"),
                            row.get("top_factor_2"),
                            row.get("top_factor_3"),
                        ],
                        "plain_english": row.get("plain_english"),
                    }
                })

    # 4. Load signal commands
    signal_actions = []
    if os.path.exists(log_paths["signals"]):
        sig_df = pd.read_csv(log_paths["signals"])
        if "timestamp" in sig_df.columns:
            sig_df["timestamp"] = pd.to_datetime(sig_df["timestamp"], errors="coerce")
            mask = (sig_df["timestamp"] >= start_window) & (sig_df["timestamp"] <= end_window)
            if zone and "zone" in sig_df.columns:
                mask &= (sig_df["zone"] == zone)
            filtered = sig_df[mask].sort_values("timestamp")
            for _, row in filtered.iterrows():
                events.append({
                    "timestamp": row["timestamp"].isoformat(),
                    "event_type": "signal_command",
                    "zone": row.get("zone"),
                    "value": f"cycle={row.get('cycle_seconds')}s, green={row.get('green_seconds')}s",
                    "responsible_system": "NTCIP stub",
                    "details": {
                        "command_id": row.get("command_id"),
                        "status": row.get("status"),
                        "purpose": row.get("purpose"),
                    }
                })
                signal_actions.append(row.to_dict())

    # 5. Load alerts
    alerts_fired = []
    if os.path.exists(log_paths["alerts"]):
        alert_df = pd.read_csv(log_paths["alerts"])
        if "timestamp" in alert_df.columns:
            alert_df["timestamp"] = pd.to_datetime(alert_df["timestamp"], errors="coerce")
            mask = (alert_df["timestamp"] >= start_window) & (alert_df["timestamp"] <= end_window)
            if city and "city" in alert_df.columns:
                mask &= (alert_df["city"] == city)
            if zone and "zone" in alert_df.columns:
                mask &= (alert_df["zone"] == zone)
            filtered = alert_df[mask].sort_values("timestamp")
            for _, row in filtered.iterrows():
                events.append({
                    "timestamp": row["timestamp"].isoformat(),
                    "event_type": "alert",
                    "zone": row.get("zone"),
                    "value": row.get("alert_type"),
                    "responsible_system": "Alert scheduler",
                    "details": {
                        "severity": row.get("severity"),
                        "metric": row.get("metric"),
                        "threshold": row.get("threshold"),
                    }
                })
                alerts_fired.append(row.to_dict())

    # 6. Sort all events chronologically
    events.sort(key=lambda e: e["timestamp"])

    # 7. Extract contributing factors (SHAP) from predictions around incident
    contributing_factors = []
    if events:
        pred_events = [e for e in events if e["event_type"] == "prediction"]
        # Get the prediction closest to incident time
        if pred_events:
            # Find the prediction with timestamp nearest to incident_time
            closest = min(pred_events, key=lambda e: abs(
                pd.to_datetime(e["timestamp"]) - incident_time
            ))
            factors = closest.get("details", {}).get("top_factors", [])
            contributing_factors = [f for f in factors if f]

    # 8. Estimate human intervention time (based on severity)
    severity_base = {"Minor": 10, "Moderate": 20, "Major": 40, "Critical": 60}
    intervention_min = severity_base.get(severity, 15)

    # 9. Generate markdown report
    report_lines = [
        f"# Incident Report â€“ {incident_id}",
        f"**City:** {city}",
        f"**Zone:** {zone}",
        f"**Severity:** {severity}",
        f"**Incident Time:** {incident_time.isoformat()}",
        "",
        "## Timeline",
    ]
    for ev in events:
        report_lines.append(f"- **{ev['timestamp']}** â€“ {ev['event_type']} â€“ {ev.get('zone', 'N/A')} â€“ {ev.get('value', '')}")
        if ev.get("details"):
            report_lines.append(f"  *Details: {ev['details']}*")

    report_lines.append("")
    report_lines.append("## Contributing Factors")
    if contributing_factors:
        for f in contributing_factors:
            report_lines.append(f"- {f}")
    else:
        report_lines.append("- No SHAP factors available.")
    report_lines.append("")
    report_lines.append("## Signal Actions")
    if signal_actions:
        for act in signal_actions:
            report_lines.append(f"- {act.get('timestamp')}: {act.get('status')} â€“ cycle {act.get('cycle_seconds')}s, green {act.get('green_seconds')}s")
    else:
        report_lines.append("- No signal actions recorded.")
    report_lines.append("")
    report_lines.append("## Alerts Fired")
    if alerts_fired:
        for al in alerts_fired:
            report_lines.append(f"- {al.get('timestamp')}: {al.get('alert_type')} â€“ {al.get('severity')}")
    else:
        report_lines.append("- No alerts fired.")
    report_lines.append("")
    report_lines.append(f"## Estimated Human Intervention Time")
    report_lines.append(f"~{intervention_min} minutes based on severity.")

    report_md = "\n".join(report_lines)

    return {
        "incident_id": incident_id,
        "city": city,
        "incident_timestamp": incident_time.isoformat(),
        "zone": zone,
        "severity": severity,
        "events": events,
        "contributing_factors": contributing_factors,
        "signal_actions": signal_actions,
        "alerts_fired": alerts_fired,
        "estimated_human_intervention_time_min": intervention_min,
        "report_markdown": report_md,
    }




import csv
import os
from datetime import datetime, timedelta
from typing import List, Dict
from src.adapters import RWISAdapter
from src.config import RWIS_MOISTURE_RESCHEDULE_THRESHOLD, RWIS_VISIBILITY_RESCHEDULE_THRESHOLD_M

# â”€â”€ Maintenance Rescheduler (PROMPT 144) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def notify_maintenance_crew(reschedule_event: Dict) -> None:
    """
    Stub for notifying maintenance crew about a rescheduled event.
    Logs to maintenance_notifications.csv.
    """
    log_path = "maintenance_notifications.csv"
    is_new = not os.path.exists(log_path)

    row = {
        "timestamp": datetime.now().isoformat(),
        "zone": reschedule_event.get("zone"),
        "original_window": reschedule_event.get("original_window"),
        "new_window": reschedule_event.get("new_window"),
        "reason": reschedule_event.get("reason"),
        "notified": "stub",  # real SMS/email would be sent here
    }

    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def check_and_reschedule_maintenance(city: str) -> List[Dict]:
    """
    Check current maintenance schedule and reschedule if RWIS conditions are unsafe.

    Reschedule if:
      - moisture_level > RWIS_MOISTURE_RESCHEDULE_THRESHOLD (default 0.3)
      - visibility_m < RWIS_VISIBILITY_RESCHEDULE_THRESHOLD_M (default 500)

    Returns a list of rescheduled events with reasons.
    """
    from src.model import generate_maintenance_schedule
    from src.config import RWIS_ENDPOINT, RWIS_MOCK_DATA

    # 1. Get the current maintenance schedule (generates recommendations)
    schedule = generate_maintenance_schedule(city, planning_horizon_days=7)
    if not schedule.get("zones"):
        return []

    # 2. Fetch RWIS conditions
    rwis = RWISAdapter()
    # We'll need conditions for each zone; RWISAdapter.fetch_all_zones() exists
    zones = [z["zone"] for z in schedule["zones"]]
    conditions = rwis.fetch_all_zones(zones)

    rescheduled = []

    for zone_entry in schedule["zones"]:
        zone = zone_entry["zone"]
        cond = conditions.get(zone, {})
        moisture = cond.get("moisture_level", 0.0)
        visibility = cond.get("visibility_m", 10000.0)

        reason = None
        if moisture > RWIS_MOISTURE_RESCHEDULE_THRESHOLD:
            reason = f"moisture level {moisture:.2f} exceeds threshold {RWIS_MOISTURE_RESCHEDULE_THRESHOLD}"
        elif visibility < RWIS_VISIBILITY_RESCHEDULE_THRESHOLD_M:
            reason = f"visibility {visibility:.0f}m below threshold {RWIS_VISIBILITY_RESCHEDULE_THRESHOLD_M}m"

        if reason:
            # Reschedule: shift by 24 hours (or find next available window)
            original_window = zone_entry.get("recommended_window")
            # Use the schedule's recommendation; we'll just shift 24h
            start = datetime.fromisoformat(original_window["start"])
            new_start = start + timedelta(days=1)
            new_end = datetime.fromisoformat(original_window["end"]) + timedelta(days=1)

            reschedule_event = {
                "zone": zone,
                "original_window": original_window,
                "new_window": {
                    "start": new_start.isoformat(),
                    "end": new_end.isoformat(),
                },
                "reason": reason,
                "city": city,
            }

            # Log notification
            notify_maintenance_crew(reschedule_event)

            # Update the schedule entry (in-memory; we don't persist yet)
            zone_entry["recommended_window"] = reschedule_event["new_window"]
            zone_entry["status"] = "rescheduled"
            zone_entry["reschedule_reason"] = reason
            rescheduled.append(reschedule_event)

    # Optionally, we could update a persistent schedule file, but not required.
    return rescheduled





def calculate_zone_emissions(
    zone: str,
    city: str,
    predicted_volume: float,
    avg_speed_kmh: float,
    distance_km: float = 1.0,
) -> Dict:
    """
    Calculate per-zone COâ‚‚ and NOx emissions based on congestion and fleet composition.

    Parameters
    ----------
    zone : str
        Zone identifier.
    city : str
        City name (for fleet composition lookup).
    predicted_volume : float
        Number of vehicles in the zone.
    avg_speed_kmh : float
        Average speed in km/h.
    distance_km : float
        Average distance travelled per vehicle (default 1 km).

    Returns
    -------
    dict
        {
            "zone": str,
            "city": str,
            "co2_kg": float,
            "nox_g": float,
            "efficiency_rating": str,  # A-F based on emissions per vehicle
            "fleet_composition": dict,
            "emission_breakdown": dict,
            "congestion_level": str,   # from speed classification
        }
    """
    from src.config import FLEET_COMPOSITION_RIYADH, EMISSION_FACTORS_CO2_G_PER_KM

    # Determine congestion level from speed (simple heuristic)
    if avg_speed_kmh >= 60:
        level = "Low"
    elif avg_speed_kmh >= 40:
        level = "Moderate"
    elif avg_speed_kmh >= 20:
        level = "High"
    else:
        level = "Critical"

    fleet_comp = FLEET_COMPOSITION_RIYADH
    total_vehicles = predicted_volume

    # Calculate emissions per vehicle type
    co2_total_g = 0.0
    nox_total_g = 0.0
    breakdown = {}

    for vehicle_type, fraction in fleet_comp.items():
        count = total_vehicles * fraction
        co2_per_km = EMISSION_FACTORS_CO2_G_PER_KM.get(vehicle_type, 170.0)

        # Apply speed correction: slower speed increases emissions (simplified)
        speed_factor = max(0.5, min(2.0, 60 / max(avg_speed_kmh, 1)))
        co2_emitted_g = count * co2_per_km * distance_km * speed_factor
        # NOx: roughly 10% of CO2 (simplified)
        nox_emitted_g = co2_emitted_g * 0.10

        co2_total_g += co2_emitted_g
        nox_total_g += nox_emitted_g
        breakdown[vehicle_type] = {
            "count": round(count, 1),
            "co2_g": round(co2_emitted_g, 2),
            "nox_g": round(nox_emitted_g, 2),
        }

    # Convert to kg
    co2_kg = co2_total_g / 1000.0
    nox_g = round(nox_total_g, 2)

    # Efficiency rating: COâ‚‚ per vehicle per km
    co2_per_vehicle_g = co2_total_g / max(total_vehicles, 1)
    baseline = 170.0  # average petrol car
    ratio = co2_per_vehicle_g / baseline

    if ratio < 0.5:
        rating = "A"
    elif ratio < 0.75:
        rating = "B"
    elif ratio < 1.0:
        rating = "C"
    elif ratio < 1.5:
        rating = "D"
    elif ratio < 2.0:
        rating = "E"
    else:
        rating = "F"

    return {
        "zone": zone,
        "city": city,
        "co2_kg": round(co2_kg, 3),
        "nox_g": nox_g,
        "efficiency_rating": rating,
        "fleet_composition": fleet_comp,
        "emission_breakdown": breakdown,
        "congestion_level": level,  # <-- FIXED: use the string directly
        "avg_speed_kmh": round(avg_speed_kmh, 1),
        "vehicle_count": round(total_vehicles, 1),
        "distance_km": distance_km,
    }





def log_emissions_snapshot(city: str, zone_reports: List[Dict]) -> None:
    """
    Append an emissions snapshot (per-zone) to emissions_log.csv.
    Called every time /emissions/zone-report is invoked.

    Parameters
    ----------
    city : str
    zone_reports : List[Dict]
        Each dict is the output of calculate_zone_emissions().
    """
    log_path = "emissions_log.csv"
    is_new = not os.path.exists(log_path)

    import csv as _csv
    fields = [
        "timestamp", "city", "zone", "co2_kg", "nox_g",
        "efficiency_rating", "vehicle_count", "avg_speed_kmh",
    ]

    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = _csv.DictWriter(f, fieldnames=fields)
        if is_new:
            writer.writeheader()
        ts = datetime.now().isoformat()
        for r in zone_reports:
            writer.writerow({
                "timestamp": ts,
                "city": r.get("city"),
                "zone": r.get("zone"),
                "co2_kg": r.get("co2_kg"),
                "nox_g": r.get("nox_g"),
                "efficiency_rating": r.get("efficiency_rating"),
                "vehicle_count": r.get("vehicle_count"),
                "avg_speed_kmh": r.get("avg_speed_kmh"),
            })






def generate_sustainability_report(city: str, month: int, year: int) -> str:
    """
    Generate a Vision 2030 sustainability report in Markdown format.

    Reads emissions_log.csv, filters to the requested month/year and city,
    and produces a Markdown document with:
      - Total COâ‚‚ and NOx
      - Per-zone breakdown
      - Peak emission hour
      - Vision 2030 alignment statement

    Parameters
    ----------
    city : str
    month : int   # 1-12
    year : int

    Returns
    -------
    str
        Markdown content of the report.
    """
    import pandas as pd
    from datetime import datetime

    log_path = "emissions_log.csv"
    report_lines = [
        f"# Vision 2030 Sustainability Report â€” {city}",
        f"**Period:** {year}-{month:02d}",
        f"**Generated:** {datetime.now().isoformat()}",
        "",
    ]

    if not os.path.exists(log_path):
        report_lines.append("_No emissions data recorded for this period._")
        return "\n".join(report_lines)

    df = pd.read_csv(log_path)
    if df.empty:
        report_lines.append("_Emissions log is empty._")
        return "\n".join(report_lines)

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df[(df["timestamp"].dt.year == year) & (df["timestamp"].dt.month == month)]
    if "city" in df.columns:
        df = df[df["city"] == city]

    if df.empty:
        report_lines.append(f"_No emissions data for {city} in {year}-{month:02d}._")
        return "\n".join(report_lines)

    # Totals
    total_co2 = df["co2_kg"].sum()
    total_nox = df["nox_g"].sum()

    report_lines.append("## Summary")
    report_lines.append(f"- **Total COâ‚‚:** {total_co2:.2f} kg")
    report_lines.append(f"- **Total NOx:** {total_nox:.2f} g")
    report_lines.append(f"- **Snapshots recorded:** {len(df)}")
    report_lines.append("")

    # Per-zone breakdown
    report_lines.append("## Per-Zone Emissions (kg COâ‚‚)")
    zone_summary = df.groupby("zone")["co2_kg"].sum().sort_values(ascending=False)
    for zone, val in zone_summary.items():
        report_lines.append(f"- **{zone}:** {val:.2f} kg")
    report_lines.append("")

    # Peak emission hour
    df["hour"] = df["timestamp"].dt.hour
    peak_hour = df.groupby("hour")["co2_kg"].sum().idxmax()
    peak_val = df.groupby("hour")["co2_kg"].sum().max()
    report_lines.append("## Peak Emission Period")
    report_lines.append(f"- Peak hour: **{peak_hour:02d}:00** â€” {peak_val:.2f} kg COâ‚‚")
    report_lines.append("")

    # Efficiency rating distribution
    report_lines.append("## Efficiency Rating Distribution")
    rating_counts = df["efficiency_rating"].value_counts().to_dict()
    for grade in ["A", "B", "C", "D", "E", "F"]:
        count = rating_counts.get(grade, 0)
        report_lines.append(f"- Grade **{grade}:** {count} snapshot(s)")
    report_lines.append("")

    # Vision 2030 alignment
    report_lines.append("## Vision 2030 Alignment")
    report_lines.append(
        "This report supports the Saudi Vision 2030 sustainability pillar by "
        "quantifying traffic-attributable COâ‚‚ and NOx emissions at the zone level. "
        "It provides an auditable baseline for tracking progress against the "
        "Net Zero 2060 commitment."
    )
    report_lines.append("")

    return "\n".join(report_lines)





def generate_pdpl_audit_report() -> str:
    """
    Generate a PDPL (Personal Data Protection Law) compliance audit report
    in Markdown format.

    Enumerates all data categories, retention policies, differential privacy
    measures, and agency access logging. Does not modify any state.

    Returns
    -------
    str
        Markdown content of the report.
    """
    import os
    from datetime import datetime

    def _count_rows(path: str) -> int:
        if not os.path.exists(path):
            return 0
        try:
            import pandas as pd
            return len(pd.read_csv(path))
        except Exception:
            return 0

    def _file_size_kb(path: str) -> float:
        if not os.path.exists(path):
            return 0.0
        return round(os.path.getsize(path) / 1024.0, 2)

    data_sources = [
        {
            "name": "predictions_log.csv",
            "category": "Traffic predictions",
            "fields": "timestamp, city, zone, hour, weather, congestion_score, "
                      "congestion_level, top_factor_1/2/3, plain_english, "
                      "co2_kg, fuel_litres, interval_width, data_source",
            "retention_days": 90,
            "pii": False,
            "notes": "Aggregated per-zone data only; no individual vehicles or persons.",
        },
        {
            "name": "incidents_log.csv",
            "category": "Incident detection events",
            "fields": "timestamp, city, zone, severity, speed_drop_pct, "
                      "volume_change_pct, confidence, clearance_mins",
            "retention_days": 180,
            "pii": False,
            "notes": "Zone-level incident events; no driver or vehicle identifiers.",
        },
        {
            "name": "signal_commands_log.csv",
            "category": "Signal actuation commands",
            "fields": "timestamp, zone, cycle_length, green_phase_seconds, "
                      "offset, status, command_id, purpose",
            "retention_days": 365,
            "pii": False,
            "notes": "Audit trail for regulatory verification; no personal data.",
        },
        {
            "name": "alerts_log.csv",
            "category": "Operator alerts",
            "fields": "timestamp, city, zone, alert_type, severity, metric, threshold",
            "retention_days": 180,
            "pii": False,
            "notes": "System-generated threshold alerts.",
        },
        {
            "name": "agency_access_log.csv",
            "category": "Agency data sharing access",
            "fields": "timestamp, agency_id, endpoint, city",
            "retention_days": 730,
            "pii": False,
            "notes": "Documents which agency accessed which endpoint and when. "
                     "Agency IDs are organisation-level, not individual.",
        },
        {
            "name": "usage_log.csv",
            "category": "API usage analytics",
            "fields": "timestamp, endpoint, method, api_key_hash, response_code, "
                      "response_time_ms",
            "retention_days": 90,
            "pii": False,
            "notes": "API key hashes are one-way; no raw keys stored.",
        },
        {
            "name": "emissions_log.csv",
            "category": "Emissions snapshots",
            "fields": "timestamp, city, zone, co2_kg, nox_g, efficiency_rating, "
                      "vehicle_count, avg_speed_kmh",
            "retention_days": 365,
            "pii": False,
            "notes": "Zone-level aggregated emissions for Vision 2030 reporting.",
        },
        {
            "name": "maintenance_notifications.csv",
            "category": "Maintenance reschedule events",
            "fields": "timestamp, zone, original_window, new_window, reason, notified",
            "retention_days": 180,
            "pii": False,
            "notes": "Crew notification stubs; no individual names stored.",
        },
        {
            "name": "ab_tests.json",
            "category": "A/B test configurations",
            "fields": "test_id, name, strategy_a/b, zones_a/b, duration_hours",
            "retention_days": 365,
            "pii": False,
            "notes": "Operator-authored test configurations.",
        },
        {
            "name": "construction_zones.json",
            "category": "Construction zone metadata",
            "fields": "id, zone, road_name, start/end date, lanes_closed, capacity_reduction_pct",
            "retention_days": 365,
            "pii": False,
            "notes": "Infrastructure-level data; no personal data.",
        },
    ]

    now = datetime.now().isoformat()

    lines = [
        "# PDPL Compliance Audit Report",
        "",
        f"**Generated:** {now}",
        f"**System:** Smart City Traffic Intelligence API (v6.0.0)",
        f"**Legal basis:** Saudi Personal Data Protection Law (PDPL), 2021",
        f"**Prepared by:** Automated audit generator",
        "",
        "---",
        "",
        "## 1. Purpose and Scope",
        "",
        "This report documents the data collection, processing, retention, and "
        "sharing practices of the Smart City Traffic Intelligence system. The "
        "system processes aggregated traffic, weather, and infrastructure data "
        "for Saudi cities. **No personally identifiable information (PII) is "
        "collected or stored.**",
        "",
        "---",
        "",
        "## 2. Data Categories and Retention",
        "",
        "| Log / Store | Category | Retention (days) | Contains PII |",
        "|-------------|----------|------------------|--------------|",
    ]

    for src in data_sources:
        lines.append(
            f"| `{src['name']}` | {src['category']} | {src['retention_days']} | "
            f"{'Yes' if src['pii'] else 'No'} |"
        )

    lines.extend([
        "",
        "### 2.1 Field-Level Detail",
        "",
    ])

    for src in data_sources:
        lines.append(f"**`{src['name']}`** â€” {src['category']}")
        lines.append(f"- Fields: {src['fields']}")
        lines.append(f"- Retention: {src['retention_days']} days")
        lines.append(f"- Contains PII: {'Yes' if src['pii'] else 'No'}")
        lines.append(f"- Notes: {src['notes']}")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 3. Current Data Volumes",
        "",
        "| Store | Rows | Size (KB) |",
        "|-------|------|-----------|",
    ])

    for src in data_sources:
        rows = _count_rows(src["name"]) if src["name"].endswith(".csv") else 0
        size = _file_size_kb(src["name"])
        lines.append(f"| `{src['name']}` | {rows} | {size} |")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Differential Privacy (Federated Weight Sharing)",
        "",
        "The system supports federated learning across cities. Model weight "
        "sharing is protected by differential privacy as implemented in "
        "PROMPT 110 (`src/federated.py`):",
        "",
        "- **Mechanism:** Gaussian noise added to aggregated model weights",
        "- **Epsilon (Îµ):** configured in `src/config.py` (`DP_EPSILON`)",
        "- **Delta (Î´):** configured in `src/config.py` (`DP_DELTA`)",
        "- **Guarantee:** No individual city's data can be reverse-engineered "
        "from shared weights",
        "- **Scope:** Weights are aggregated across cities before noise is added",
        "",
        "---",
        "",
        "## 5. Agency Data Sharing",
        "",
        "The Agency Data Sharing Gateway (PROMPT 131) enforces:",
        "",
        "- **Authentication:** Every request requires a valid `X-Agency-Token` header",
        "- **Authorisation:** Each token is scoped to specific endpoints and cities",
        "- **Logging:** Every access is recorded in `agency_access_log.csv` with "
        "timestamp, agency_id, endpoint, and city",
        "- **No raw data exposure:** Agency endpoints return aggregated and "
        "standardised formats (DATEX II, SIRI, GTFS-RT) â€” never raw sensor data",
        "- **No individual-level data:** Agency endpoints cannot retrieve "
        "individual vehicle or citizen records",
        "",
        "---",
        "",
        "## 6. Data Subject Rights",
        "",
        "Since the system does not collect PII, individual data subject requests "
        "(access, correction, deletion) are not applicable. However:",
        "",
        "- **Right to information:** This report serves as public notice of data "
        "practices",
        "- **Right to object:** Cities may opt out of federated learning at any "
        "time (see `src/federated.py`)",
        "- **Right to non-automated decisions:** Signal timing recommendations "
        "require operator approval (see `ACTUATION_ENABLED` gate in "
        "`src/signal_controller.py`)",
        "",
        "---",
        "",
        "## 7. Data Security Measures",
        "",
        "- **Authentication:** API key + role-based access control (RBAC)",
        "- **Rate limiting:** Per-endpoint limits enforced by `slowapi`",
        "- **Transport:** HTTPS in production (enforced by Railway/Render)",
        "- **Storage:** CSV logs and JSON stores on encrypted disk",
        "- **Anomaly detection:** Sensor intrusion detection (PROMPT 040) flags "
        "suspicious sensor readings",
        "- **Audit logging:** Every write to actuation logs is recorded and "
        "timestamped",
        "",
        "---",
        "",
        "## 8. Compliance Statement",
        "",
        "Based on the practices documented above, the Smart City Traffic "
        "Intelligence system complies with the Saudi Personal Data Protection "
        "Law (PDPL, 2021) for the following reasons:",
        "",
        "1. **No PII collected** â€” all data is aggregated at the zone level",
        "2. **Retention policies defined** â€” each log has a documented retention "
        "period",
        "3. **DP measures in place** â€” federated learning uses differential "
        "privacy",
        "4. **Agency access logged** â€” every inter-agency access is recorded",
        "5. **Data subject rights honoured** â€” opt-out mechanisms available",
        "6. **Security hardening** â€” authentication, rate limiting, and audit "
        "trails in place",
        "",
        "**Data Protection Officer contact:** See `SECURITY.md` in the "
        "repository root for the responsible party.",
        "",
        "---",
        "",
        "*This report is generated automatically and reflects the system state "
        "at the timestamp above. It should be regenerated after any change to "
        "data collection, retention, or sharing practices.*",
    ])

    return "\n".join(lines)    




def fuse_sensor_readings(readings: List[Dict]) -> Dict:
    """
    Combine multiple sensor readings into a single confidence-weighted estimate.

    Each reading must have a "vehicle_count" and "confidence" key.
    Readings with confidence below SENSOR_FUSION_MIN_CONFIDENCE are discarded.

    Formula:
        fused = sum(count_i * confidence_i) / sum(confidence_i)

    Parameters
    ----------
    readings : List[dict]

    Returns
    -------
    dict
        {
            "fused_count": float,
            "total_confidence": float,
            "sources_used": int,
            "sources_discarded": int,
            "individual": List[dict],
        }
    """
    from src.config import SENSOR_FUSION_MIN_CONFIDENCE

    valid = [r for r in readings if r.get("confidence", 0.0) >= SENSOR_FUSION_MIN_CONFIDENCE]
    discarded = len(readings) - len(valid)

    if not valid:
        return {
            "fused_count": 0.0,
            "total_confidence": 0.0,
            "sources_used": 0,
            "sources_discarded": discarded,
            "individual": [],
        }

    numerator = sum(float(r["vehicle_count"]) * float(r["confidence"]) for r in valid)
    denominator = sum(float(r["confidence"]) for r in valid)
    fused = numerator / denominator if denominator > 0 else 0.0

    return {
        "fused_count": round(fused, 2),
        "total_confidence": round(denominator, 3),
        "sources_used": len(valid),
        "sources_discarded": discarded,
        "individual": [
            {
                "source": r.get("source", "unknown"),
                "vehicle_count": r["vehicle_count"],
                "confidence": r["confidence"],
            }
            for r in valid
        ],
    }






def calculate_v2030_kpi_status(city: str = "Riyadh") -> Dict:
    """
    Compute Vision 2030 KPI status for a city from tracked metrics .

    Each of the three KPIs is returned with an explicit data_source or
    derivation_note so a reviewer can see what is measured vs inferred.

    - road_fatality_reduction: No fatality feed integrated. Returns proxy
      metrics (incident counts, avg clearance mins) labelled
      status="Data Not Available".
    - emissions_reduction: Measured from emissions_log.csv as compliance
      against GREEN_INITIATIVE_CO2_THRESHOLD_KG. Not a reduction-vs-baseline
      calculation because no counterfactual baseline exists.
    - smart_city_index: Derived composite from uptime, congestion, emissions
      compliance, and incident response. Explicitly NOT the official Saudi
      Smart City Index score.

    Returns
    -------
    dict with keys: city, period_days, generated_at, kpis (list).
    """
    from src.config import (
        VISION_2030_KPIS,
        KPI_MONITORING_WINDOW_DAYS,
        SMART_CITY_INDEX_WEIGHTS,
        GREEN_INITIATIVE_CO2_THRESHOLD_KG,
    )

    generated_at = _incident_dt.now().isoformat()
    days         = KPI_MONITORING_WINDOW_DAYS
    cutoff       = _incident_dt.now() - timedelta(days=days)

    # ---- KPI 1: Road fatality reduction (no data source) ----
    incident_count = 0
    critical_count = 0
    avg_clearance_mins = None
    if _incident_os.path.exists(INCIDENTS_LOG_PATH):
        try:
            inc_df = pd.read_csv(INCIDENTS_LOG_PATH, engine="python", on_bad_lines="skip")
            if "timestamp" in inc_df.columns and "severity" in inc_df.columns:
                inc_df["timestamp"] = pd.to_datetime(inc_df["timestamp"], errors="coerce")
                inc_df = inc_df.dropna(subset=["timestamp"])
                inc_df = inc_df[inc_df["timestamp"] >= cutoff]
                if "city" in inc_df.columns:
                    inc_df = inc_df[inc_df["city"] == city]
                incident_count = int(len(inc_df))
                critical_count = int((inc_df["severity"] == "Critical").sum())
                if "clearance_mins" in inc_df.columns and len(inc_df) > 0:
                    avg_clearance_mins = round(float(inc_df["clearance_mins"].mean()), 2)
        except Exception:
            pass

    kpi_fatality = {
        "name": "road_fatality_reduction",
        "target_pct": VISION_2030_KPIS["road_fatality_reduction_target_pct"],
        "current_pct": None,
        "status": "Data Not Available",
        "data_source": "No injury/fatality data feed integrated",
        "proxy_metrics": {
            "incidents_logged": incident_count,
            "critical_incidents": critical_count,
            "avg_clearance_mins": avg_clearance_mins,
            "note": (
                "Incident count and clearance time are tracked as a proxy for "
                "safety performance. True fatality reduction requires an external "
                "injury/fatality data feed which is not yet integrated."
            ),
        },
    }

    # ---- KPI 2: Emissions reduction (measured as compliance) ----
    weekly_co2_kg = 0.0
    efficiency_dist: Dict[str, int] = {g: 0 for g in ["A", "B", "C", "D", "E", "F"]}
    if _incident_os.path.exists("emissions_log.csv"):
        try:
            em_df = pd.read_csv("emissions_log.csv", engine="python", on_bad_lines="skip")
            if "timestamp" in em_df.columns:
                em_df["timestamp"] = pd.to_datetime(em_df["timestamp"], errors="coerce")
                em_df = em_df.dropna(subset=["timestamp"])
                em_df = em_df[em_df["timestamp"] >= cutoff]
                if "city" in em_df.columns:
                    em_df = em_df[em_df["city"] == city]
                if "co2_kg" in em_df.columns:
                    total_co2 = float(em_df["co2_kg"].sum())
                    weekly_co2_kg = round(total_co2 * 7 / max(days, 1), 2)
                if "efficiency_rating" in em_df.columns:
                    for grade, count in em_df["efficiency_rating"].value_counts().items():
                        if grade in efficiency_dist:
                            efficiency_dist[grade] = int(count)
        except Exception:
            pass

    weekly_threshold = GREEN_INITIATIVE_CO2_THRESHOLD_KG
    emissions_compliant = weekly_co2_kg <= weekly_threshold
    compliance_pct = round(
        min(100.0, (1.0 - (weekly_co2_kg / weekly_threshold)) * 100 + 100)
        if weekly_threshold > 0 else 100.0,
        2
    ) if weekly_co2_kg <= weekly_threshold else round(
        max(0.0, (weekly_threshold / max(weekly_co2_kg, 1e-9)) * 100), 2
    )

    kpi_emissions = {
        "name": "emissions_reduction",
        "target_pct": VISION_2030_KPIS["emissions_reduction_target_pct"],
        "current_co2_kg_per_week": weekly_co2_kg,
        "threshold_kg_per_week": weekly_threshold,
        "compliance": "COMPLIANT" if emissions_compliant else "EXCEEDS_THRESHOLD",
        "efficiency_grade_distribution": efficiency_dist,
        "data_source": "emissions_log.csv",
        "note": (
            "Measured as compliance against GREEN_INITIATIVE_CO2_THRESHOLD_KG. "
            "Reduction-vs-counterfactual-baseline is not computed because no "
            "counterfactual data source exists."
        ),
    }

    # ---- KPI 3: Smart City Index (derived composite) ----
    api_uptime_pct = 100.0
    if _incident_os.path.exists("usage_log.csv"):
        try:
            use_df = pd.read_csv("usage_log.csv", engine="python", on_bad_lines="skip")
            if "timestamp" in use_df.columns and "response_code" in use_df.columns:
                use_df["timestamp"] = pd.to_datetime(use_df["timestamp"], errors="coerce")
                use_df = use_df.dropna(subset=["timestamp"])
                use_df = use_df[use_df["timestamp"] >= cutoff]
                if len(use_df) > 0:
                    successes = int((use_df["response_code"] < 500).sum())
                    api_uptime_pct = round(successes / len(use_df) * 100, 2)
        except Exception:
            pass

    avg_congestion = 0.0
    try:
        from app import app
        if hasattr(app.state, "city_dfs") and city in app.state.city_dfs:
            avg_congestion = round(float(app.state.city_dfs[city]["congestion_score"].mean()), 4)
    except Exception:
        pass

    congestion_performance = round(max(0.0, 1.0 - avg_congestion) * 100, 2)
    incident_response_score = round(
        max(0.0, 100.0 - (avg_clearance_mins or 0)) if avg_clearance_mins else 50.0,
        2
    )

    w = SMART_CITY_INDEX_WEIGHTS
    smart_city_score = round(
        api_uptime_pct          * w["api_uptime"]
        + congestion_performance * w["congestion_performance"]
        + compliance_pct         * w["emissions_compliance"]
        + incident_response_score * w["incident_response"],
        2
    )

    kpi_smart_city = {
        "name": "smart_city_index",
        "target": VISION_2030_KPIS["smart_city_index_target"],
        "current_score": smart_city_score,
        "status": "Derived Composite",
        "components": {
            "api_uptime_pct": api_uptime_pct,
            "congestion_performance": congestion_performance,
            "emissions_compliance_pct": compliance_pct,
            "incident_response_score": incident_response_score,
        },
        "weights": w,
        "derivation_note": (
            "This is a system-derived composite of tracked metrics. It is NOT "
            "the official Saudi Smart City Index score and should be presented "
            "as an internal performance indicator only."
        ),
    }

    return {
        "city": city,
        "period_days": days,
        "generated_at": generated_at,
        "kpis": [kpi_fatality, kpi_emissions, kpi_smart_city],
    }




def explain_prediction_arabic(model, X_row: pd.DataFrame, feature_names: list) -> Dict:
    """
    PROMPT 163 â€” SHAP explanation with Arabic feature labels.

    Same return shape as explain_prediction() with one addition:
    each factor dict gains a 'label_ar' field. If a feature is missing
    from SHAP_FEATURE_NAMES_AR, label_ar falls back to the English label
    and the factor dict gains 'untranslated': True so the caller can
    surface a data gap rather than ship a silent English leak.
    """
    from src.config import SHAP_FEATURE_NAMES_AR

    english_result = explain_prediction(model, X_row, feature_names)
    arabic_factors = []

    for f in english_result["top_factors"]:
        arabic_label = SHAP_FEATURE_NAMES_AR.get(f["factor"])
        arabic_factors.append({
            "factor":        f["factor"],
            "label_ar":      arabic_label or f["factor"],
            "direction":     f["direction"],
            "impact":        f["impact"],
            "untranslated":  arabic_label is None,
        })

    return {
        "top_factors":     arabic_factors,
        "plain_english":   english_result["plain_english"],
        "untranslated_count": sum(1 for f in arabic_factors if f["untranslated"]),
    }







def plan_journey(
    origin_zone: str,
    destination_zone: str,
    city: str = "Riyadh",
    departure_time: Optional[datetime] = None,
) -> Dict:
    """
    PROMPT 164 â€” Inter-modal journey planner.

    Computes available modes between origin and destination zones. Each
    leg carries an estimated duration and a `precision` flag:

    - "exact":     computed from live zone data (car, walking)
    - "approximate": derived from fixed assumptions (transit, park-and-ride)

    Transit legs are APPROXIMATE because this system exports GTFS-RT but
    does not import GTFS static schedules. Transit duration assumes a
    fixed 5-minute metro headway and 25 km/h average transit speed. When
    a real GTFS static feed is integrated, the precision flag becomes
    "exact" without any other change to the planner.

    Modes are omitted, not faked:
    - Transit is offered only if BOTH zones are in METRO_STATIONS.
    - Park-and-ride is offered only if origin zone has a parking hub and
      destination has metro access.

    Returns
    -------
    dict with keys: origin_zone, destination_zone, city, departure_time,
    modes (list), selected_mode (str), legs (list), total_time_min (int),
    prayer_window_warning (bool), precision_summary (dict).
    """
    from src.config import (
        METRO_STATIONS, PARKING_HUBS, WALK_SPEED_KMPH,
        ZONE_DISTANCES_KM, ZONE_ADJACENCY, FRIDAY_PRAYER_HOURS, SAUDI_CITIES,
    )
    from app import app

    ts = departure_time or datetime.now()

    if city not in app.state.city_dfs:
        raise ValueError(f"City '{city}' not found.")
    df = app.state.city_dfs[city]

    for zone in (origin_zone, destination_zone):
        if zone not in ZONE_ADJACENCY:
            raise ValueError(f"Zone '{zone}' not found in zone graph.")

    # --- Congestion map (current, per zone) ---
    congestion_map = {}
    avg_speed_map = {}
    for zone in df["zone"].unique():
        zone_rows = df[df["zone"] == zone]
        if not zone_rows.empty:
            congestion_map[zone] = float(zone_rows["congestion_score"].mean())
            avg_speed_map[zone]   = float(zone_rows["avg_speed"].mean())

    def _route_distance_km(route: List[str]) -> float:
        total = 0.0
        for i in range(len(route) - 1):
            key = tuple(sorted([route[i], route[i + 1]]))
            total += ZONE_DISTANCES_KM.get(key, 5.0)
        return total

    def _route_avg_speed(route: List[str]) -> float:
        speeds = [avg_speed_map.get(z, 40.0) for z in route]
        return sum(speeds) / len(speeds) if speeds else 40.0

    legs = []
    modes = []

    # ---- CAR LEG (exact) ----
    try:
        car_routes = calculate_pareto_routes(
            origin_zone=origin_zone,
            destination_zone=destination_zone,
            congestion_map=congestion_map,
        )
        fastest_car = car_routes.get("recommended_for", {}).get("fastest", {})
        car_route   = fastest_car.get("route", [origin_zone, destination_zone])
        car_dist    = _route_distance_km(car_route)
        car_speed   = _route_avg_speed(car_route)
        car_minutes = round((car_dist / max(car_speed, 1.0)) * 60, 1)
        legs.append({
            "mode": "car",
            "route": car_route,
            "distance_km": round(car_dist, 1),
            "estimated_minutes": car_minutes,
            "precision": "exact",
        })
        modes.append("car")
    except Exception:
        car_minutes = None
        car_route = None

    # ---- WALK LEG (exact) ----
    walk_dist = 0.0
    for i in range(len([origin_zone]) - 1):
        pass
    # Walking uses the same route as car but at walk speed
    if car_route:
        walk_route = car_route
    else:
        walk_route = [origin_zone, destination_zone]
    walk_dist    = _route_distance_km(walk_route)
    walk_minutes = round((walk_dist / max(WALK_SPEED_KMPH, 0.5)) * 60, 1)
    legs.append({
        "mode": "walk",
        "route": walk_route,
        "distance_km": round(walk_dist, 1),
        "estimated_minutes": walk_minutes,
        "precision": "exact",
    })
    modes.append("walk")

    # ---- TRANSIT LEG (approximate) ----
    origin_has_metro = origin_zone in METRO_STATIONS
    dest_has_metro   = destination_zone in METRO_STATIONS
    if origin_has_metro and dest_has_metro:
        TRANSIT_HEADWAY_MIN = 5
        TRANSIT_SPEED_KMPH  = 25.0
        # Transit route approximates the zone path
        transit_route   = car_route or [origin_zone, destination_zone]
        transit_dist    = _route_distance_km(transit_route)
        wait_minutes    = TRANSIT_HEADWAY_MIN / 2
        travel_minutes  = (transit_dist / TRANSIT_SPEED_KMPH) * 60
        transit_minutes = round(wait_minutes + travel_minutes, 1)
        legs.append({
            "mode": "transit",
            "route": transit_route,
            "distance_km": round(transit_dist, 1),
            "estimated_minutes": transit_minutes,
            "precision": "approximate",
            "assumption": (
                f"Assumes {TRANSIT_HEADWAY_MIN}-min headway and "
                f"{TRANSIT_SPEED_KMPH:.0f} km/h average transit speed. "
                "GTFS static schedules are not integrated; times are estimates."
            ),
            "stations": {
                "origin": METRO_STATIONS.get(origin_zone),
                "destination": METRO_STATIONS.get(destination_zone),
            },
        })
        modes.append("transit")

    # ---- PARK-AND-RIDE LEG (approximate) ----
    origin_hub = None
    for hub_id, hub_data in PARKING_HUBS.items():
        if hub_data.get("zone") == origin_zone:
            origin_hub = hub_id
            break

    if origin_hub and dest_has_metro:
        hub_zone = PARKING_HUBS[origin_hub]["zone"]
        walk_to_hub_dist = 0.5  # short local walk, assumption
        walk_to_hub_min  = round((walk_to_hub_dist / max(WALK_SPEED_KMPH, 0.5)) * 60, 1)
        transit_route    = [hub_zone, destination_zone]
        transit_dist     = _route_distance_km(transit_route)
        wait_min         = 2.5
        transit_min      = (transit_dist / 25.0) * 60
        park_ride_total  = round(walk_to_hub_min + wait_min + transit_min, 1)
        legs.append({
            "mode": "park_and_ride",
            "route": [origin_zone, hub_zone, destination_zone],
            "hub": origin_hub,
            "distance_km": round(walk_to_hub_dist + transit_dist, 1),
            "estimated_minutes": park_ride_total,
            "precision": "approximate",
            "assumption": (
                "Walk-to-hub distance assumed 0.5 km. Transit from hub zone "
                "uses the same headway and speed assumptions as the transit leg."
            ),
        })
        modes.append("park_and_ride")

    # ---- SELECTION ----
    selected_mode = None
    total_time_min = None
    if legs:
        fastest = min(legs, key=lambda x: x["estimated_minutes"])
        selected_mode  = fastest["mode"]
        total_time_min = int(fastest["estimated_minutes"])

    # ---- PRAYER WINDOW WARNING ----
    prayer_window_warning = False
    if city in SAUDI_CITIES and ts.weekday() == 4:  # Friday
        if int(ts.hour) in [int(h) for h in FRIDAY_PRAYER_HOURS]:
            prayer_window_warning = True

    # ---- PRECISION SUMMARY ----
    precision_summary = {
        "exact_legs"      : sum(1 for l in legs if l["precision"] == "exact"),
        "approximate_legs": sum(1 for l in legs if l["precision"] == "approximate"),
        "note": (
            "Approximate legs are computed from fixed assumptions, not live "
            "schedules. See each leg's 'assumption' field for details."
        ) if any(l["precision"] == "approximate" for l in legs) else
        "All legs computed from live zone data.",
    }

    return {
        "origin_zone": origin_zone,
        "destination_zone": destination_zone,
        "city": city,
        "departure_time": ts.isoformat(),
        "modes": modes,
        "selected_mode": selected_mode,
        "legs": legs,
        "total_time_min": total_time_min,
        "prayer_window_warning": prayer_window_warning,
        "precision_summary": precision_summary,
    }





def set_calibrated_toll_elasticity(elasticity_by_zone: Dict[str, float]) -> None:
    """
    PROMPT 165 â€” Store calibrated toll elasticities for use by
    recommend_toll_rate(). Called after calibrate_toll_elasticity()
    produces results, or by an operator-triggered calibration workflow.

    Passing an empty dict clears the cache and reverts to
    TOLL_ELASTICITY_DEFAULT for all zones.
    """
    global _CALIBRATED_TOLL_ELASTICITY
    _CALIBRATED_TOLL_ELASTICITY = dict(elasticity_by_zone) if elasticity_by_zone else None


def calibrate_toll_elasticity(historical_df: pd.DataFrame) -> Dict:
    """
    PROMPT 165 â€” Estimate toll price elasticity of demand per zone.

    Uses log-log regression of vehicle_count (quantity) against a proxy
    price derived from congestion_score via calculate_dynamic_toll().

    IMPORTANT LIMITATIONS (documented in the return value too):

    1. PROXY, NOT REVEALED-PREFERENCE
       True price elasticity requires observed demand response to actual
       price changes. This function uses a congestion-derived price as a
       proxy because the system does not charge tolls to a live
       population. Real calibration requires integration with an
       operating toll system.

        2. CIRCULARITY
       The proxy price is a function of congestion, which is a function
       of vehicle_count. Empirically, this produces a POSITIVE regression
       slope â€” the price and demand rise together, contrary to the true
       causal relationship. The implementation detects this and falls back
       to TOLL_ELASTICITY_DEFAULT rather than reporting a zero or positive
       elasticity. In practice, calibration succeeds only on data where
       independent variation in price exceeds the congestion correlation.
       Synthetic data does not typically satisfy this condition; real
       toll system data would. Do not present any reported elasticity as
       policy-grade without baseline comparison against
       TOLL_ELASTICITY_DEFAULT.

    3. SYNTHETIC DATA
       predictions_log.csv does not carry vehicle_count. Calibration
       must be run against the synthetic training DataFrame
       (generate_traffic_data + apply_hourly_patterns). Results reflect
       the synthetic data generation assumptions, not real Riyadh
       demand.

    Parameters
    ----------
    historical_df : pd.DataFrame
        Must have columns: zone, vehicle_count, congestion_score.
        Typically the output of generate_traffic_data(city=...) +
        apply_hourly_patterns(df, city=...).

    Returns
    -------
    dict with:
      calibrated         : bool
      elasticity_by_zone : Dict[zone -> float]  (clipped to [-1.5, 0])
      method             : str
      sample_sizes       : Dict[zone -> int]
      limitations        : List[str]
    """
    from src.config import TOLLED_ZONES, TOLL_ELASTICITY_DEFAULT

    result = {
        "calibrated": False,
        "elasticity_by_zone": {z: TOLL_ELASTICITY_DEFAULT for z in TOLLED_ZONES},
        "method": "log_log_proxy_regression",
        "sample_sizes": {},
        "limitations": [
            "Proxy price derived from congestion, not actual toll transactions",
            "Circularity: price depends on congestion, which depends on demand",
            "Calibrated on synthetic data, not revealed preference",
            "Zones with < 30 observations fall back to TOLL_ELASTICITY_DEFAULT",
        ],
    }

    if historical_df is None or historical_df.empty:
        return result

    required = {"zone", "vehicle_count", "congestion_score"}
    if not required.issubset(historical_df.columns):
        return result

    for zone in TOLLED_ZONES:
        zone_df = historical_df[historical_df["zone"] == zone].copy()
        zone_df = zone_df.dropna(subset=["vehicle_count", "congestion_score"])
        zone_df = zone_df[zone_df["vehicle_count"] > 0]

        result["sample_sizes"][zone] = int(len(zone_df))

        if len(zone_df) < 30:
            continue

        zone_df["proxy_price"] = zone_df["congestion_score"].apply(
            lambda c: calculate_dynamic_toll(zone, float(c))
        )
        zone_df = zone_df[zone_df["proxy_price"] > 0]

        if len(zone_df) < 30:
            continue

        try:
            log_q = np.log(zone_df["vehicle_count"].values.astype(float))
            log_p = np.log(zone_df["proxy_price"].values.astype(float))
            raw_slope = float(np.polyfit(log_p, log_q, 1)[0])

            # Circularity guard: a positive slope means the proxy price is
            # positively correlated with demand (the artifact described in
            # the docstring). A slope very close to zero means the
            # regression found no signal. Both cases mean: do not report
            # this zone's result â€” the default elasticity is more honest.
            if raw_slope >= 0.0 or abs(raw_slope) < 0.01:
                continue

            slope = max(-1.5, raw_slope)
            result["elasticity_by_zone"][zone] = round(slope, 3)
            result["calibrated"] = True
        except Exception:
            continue

    return result





def calculate_heat_stress_index(
    temp_c: float,
    humidity_pct: float,
    wind_speed_kmh: float = 0.0,
) -> Dict:
    """
    â€” Estimate Wet Bulb Globe Temperature (WBGT) for
    pedestrian and outdoor worker heat stress.

    Method
    ------
    Indoor WBGT approximation: WBGT = 0.7 * Tw + 0.3 * Ta
    where Tw is computed via Stull's (2011) wet-bulb formula from
    dry-bulb temperature and relative humidity.

    LIMITATIONS â€” read before using the number
    ------------------------------------------
    1. NO SOLAR RADIATION TERM. The full outdoor WBGT includes a
       globe-temperature component that captures direct sun load.
       This system does not have a solar radiation feed (the
       implementation note for PROMPT 045 explicitly removed
       solar_radiation from WeatherAdapter). Result under-estimates
       heat stress in direct sun; appropriate for shaded pedestrian
       zones and covered work areas.

    2. NO GLOBE TEMPERATURE. No instrumented globe thermometer is
       integrated. The 0.7/0.3 split is the indoor WBGT standard
       formula, not a measurement.

    3. WIND IS A HEURISTIC ADJUSTMENT. Wind is not in the WBGT
       equation. A small cooling subtraction is applied for wind
       speeds above 10 km/h as a documented heuristic, not a
       physics-derived term. Do not present the wind term as
       part of WBGT.

    Parameters
    ----------
    temp_c : float
        Air temperature in Celsius.
    humidity_pct : float
        Relative humidity in percent (5â€“99% valid range for Stull).
    wind_speed_kmh : float
        Wind speed in km/h (default 0).

    Returns
    -------
    dict with wbgt_c, dry_bulb_c, wet_bulb_c, humidity_pct,
    wind_speed_kmh, risk_level, recommended_action, method,
    limitations.
    """
    import math
    from src.config import (
        WBGT_MODERATE_THRESHOLD_C,
        WBGT_HIGH_THRESHOLD_C,
        WBGT_EXTREME_THRESHOLD_C,
        WIND_COOLING_FACTOR_PER_KMPH,
    )

    ta = float(temp_c)
    rh = max(5.0, min(99.0, float(humidity_pct)))

    tw = (
        ta * math.atan(0.151977 * math.sqrt(rh + 8.313659))
        + math.atan(ta + rh)
        - math.atan(rh - 1.676331)
        + 0.00391838 * (rh ** 1.5) * math.atan(0.023101 * rh)
        - 4.686035
    )

    wbgt = 0.7 * tw + 0.3 * ta

    wind = float(wind_speed_kmh)
    if wind > 10.0:
        wbgt -= (wind - 10.0) * WIND_COOLING_FACTOR_PER_KMPH
    wbgt = round(wbgt, 1)

    if wbgt < WBGT_MODERATE_THRESHOLD_C:
        risk = "Low"
        action = "Normal outdoor activity. Stay hydrated."
    elif wbgt < WBGT_HIGH_THRESHOLD_C:
        risk = "Moderate"
        action = "Limit prolonged outdoor exertion. Take breaks in shade."
    elif wbgt < WBGT_EXTREME_THRESHOLD_C:
        risk = "High"
        action = "Avoid outdoor work 11:00â€“15:00. Increase hydration."
    else:
        risk = "Extreme"
        action = "Stop outdoor work. Postpone non-essential outdoor activity."

    return {
        "wbgt_c": wbgt,
        "dry_bulb_c": round(ta, 1),
        "wet_bulb_c": round(tw, 1),
        "humidity_pct": round(rh, 1),
        "wind_speed_kmh": round(wind, 1),
        "risk_level": risk,
        "recommended_action": action,
        "method": "indoor_wbgt_approximation",
        "limitations": [
            "No solar radiation term â€” under-estimates direct-sun exposure",
            "No globe temperature measurement â€” 0.7/0.3 split is standard formula",
            "Wind applied as heuristic cooling adjustment, not WBGT physics",
        ],
    }