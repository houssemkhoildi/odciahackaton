"""
CX Pulse 2026 - Module 7: Service Degradation Prediction
Time-series/regression model predicting future degradation per site.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import timedelta

from config.settings import (
    DATA_PROCESSED, DATA_OUTPUT, EXPORT_FORMATS, COMPRESSION,
    SITE_ID_COL, CELL_ID_COL, DATE_COL, TECHNOLOGY_COL,
    GOVERNORATE_COL, DELEGATION_COL, NA_VALUE,
    DEGRADATION_CONFIG, DB_CONFIG
)
from src.utils.io import load_dataset, save_output, save_multiple_to_database
from src.utils.logging import get_logger, PipelineLogger
from src.utils.helpers import (
    ensure_directory, get_month_start, clip_score
)

logger = get_logger('m7_degradation_prediction')

# Try importing ML libraries
try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.seasonal import seasonal_decompose
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

try:
    from prophet import Prophet
    HAS_PROPHET = True
except ImportError:
    HAS_PROPHET = False


# =============================================================================
# EVENT CALENDAR
# =============================================================================

# Tunisian holidays and events 2026 (approximate)
TUNISIA_EVENTS_2026 = [
    # Ramadan 2026: ~Feb 18 - Mar 19
    {'name': 'ramadan_start', 'date': '2026-02-18', 'type': 'ramadan', 'days_before': 7, 'days_after': 30},
    {'name': 'ramadan_end', 'date': '2026-03-19', 'type': 'eid', 'days_before': 3, 'days_after': 7},
    # Eid al-Adha: ~May 28
    {'name': 'eid_adha', 'date': '2026-05-28', 'type': 'eid', 'days_before': 3, 'days_after': 7},
    # National holidays
    {'name': 'independence_day', 'date': '2026-03-20', 'type': 'national_holiday', 'days_before': 1, 'days_after': 1},
    {'name': 'revolution_day', 'date': '2026-01-14', 'type': 'national_holiday', 'days_before': 1, 'days_after': 1},
    {'name': 'labor_day', 'date': '2026-05-01', 'type': 'national_holiday', 'days_before': 1, 'days_after': 1},
    {'name': 'republic_day', 'date': '2026-07-25', 'type': 'national_holiday', 'days_before': 1, 'days_after': 1},
    {'name': 'women_day', 'date': '2026-08-13', 'type': 'national_holiday', 'days_before': 1, 'days_after': 1},
    {'name': 'evacuation_day', 'date': '2026-10-15', 'type': 'national_holiday', 'days_before': 1, 'days_after': 1},
]


def get_event_impact_window(date: pd.Timestamp, events: List[Dict]) -> Dict[str, int]:
    """Get event impact features for a given date."""
    features = {
        'is_ramadan': 0,
        'is_eid': 0,
        'is_sports_match': 0,
        'is_national_holiday': 0,
        'days_to_ramadan': 999,
        'days_to_eid': 999,
    }
    
    for event in events:
        event_date = pd.Timestamp(event['date'])
        days_diff = (date - event_date).days
        
        if event['type'] == 'ramadan':
            if -event['days_before'] <= days_diff <= event['days_after']:
                features['is_ramadan'] = 1
            if days_diff > -event['days_before']:
                features['days_to_ramadan'] = min(features['days_to_ramadan'], days_diff)
        elif event['type'] == 'eid':
            if -event['days_before'] <= days_diff <= event['days_after']:
                features['is_eid'] = 1
            if days_diff > -event['days_before']:
                features['days_to_eid'] = min(features['days_to_eid'], days_diff)
        elif event['type'] == 'national_holiday':
            if -event['days_before'] <= days_diff <= event['days_after']:
                features['is_national_holiday'] = 1
    
    return features


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

def prepare_site_features(
    site_qos: pd.DataFrame,
    kpi_hourly: pd.DataFrame,
    events: List[Dict] = None,
) -> pd.DataFrame:
    """
    Prepare features for site degradation prediction.
    """
    events = events or TUNISIA_EVENTS_2026
    
    df = site_qos.copy()
    df = df.sort_values([SITE_ID_COL, DATE_COL])
    
    # Ensure month column
    df['month'] = pd.to_datetime(df[DATE_COL]).dt.to_period('M').dt.to_timestamp()
    
    # Target: next month's QoS score
    df['target_qos'] = df.groupby(SITE_ID_COL)['cell_qos_score'].shift(-1)
    
    # Lag features
    for lag in [1, 2, 3, 6]:
        df[f'qos_lag_{lag}'] = df.groupby(SITE_ID_COL)['cell_qos_score'].shift(lag)
    
    # Rolling statistics
    for window in [3, 6]:
        df[f'qos_rolling_mean_{window}'] = df.groupby(SITE_ID_COL)['cell_qos_score'].transform(
            lambda x: x.rolling(window, min_periods=1).mean().shift(1)
        )
        df[f'qos_rolling_std_{window}'] = df.groupby(SITE_ID_COL)['cell_qos_score'].transform(
            lambda x: x.rolling(window, min_periods=1).std().shift(1)
        )
        df[f'qos_rolling_min_{window}'] = df.groupby(SITE_ID_COL)['cell_qos_score'].transform(
            lambda x: x.rolling(window, min_periods=1).min().shift(1)
        )
    
    # Trend (slope of last 3 months)
    def calc_slope(x):
        if len(x) < 2:
            return 0
        y = x.values
        x_vals = np.arange(len(y))
        return np.polyfit(x_vals, y, 1)[0]
    
    df['qos_trend_3m'] = df.groupby(SITE_ID_COL)['cell_qos_score'].transform(
        lambda x: x.rolling(3, min_periods=2).apply(calc_slope, raw=True).shift(1)
    )
    
    # KPI-specific features from hourly data (aggregated)
    if len(kpi_hourly) > 0:
        kpi_hourly = kpi_hourly.copy()
        kpi_hourly['month'] = pd.to_datetime(kpi_hourly[DATE_COL]).dt.to_period('M').dt.to_timestamp()
        
        # Aggregate hourly KPIs to monthly per site
        kpi_cols = [c for c in kpi_hourly.columns if c.endswith('_score') or c in 
                   ['prb_util_dl', 'dl_throughput', 'latency', 'connected_users']]
        available_kpi = [c for c in kpi_cols if c in kpi_hourly.columns]
        
        if available_kpi:
            kpi_monthly = kpi_hourly.groupby([SITE_ID_COL, 'month'])[available_kpi].mean().reset_index()
            kpi_monthly = kpi_monthly.add_prefix('kpi_').rename(columns={'kpi_site_id': SITE_ID_COL, 'kpi_month': 'month'})
            
            df = df.merge(kpi_monthly, on=[SITE_ID_COL, 'month'], how='left')
    
    # Event features
    event_features = df['month'].apply(lambda d: pd.Series(get_event_impact_window(d, events)))
    df = pd.concat([df, event_features], axis=1)
    
    # Site characteristics (static)
    site_chars = df.groupby(SITE_ID_COL).agg({
        GOVERNORATE_COL: 'first',
        DELEGATION_COL: 'first',
        TECHNOLOGY_COL: 'first',
    }).reset_index()
    
    # Encode categorical
    for col in [GOVERNORATE_COL, DELEGATION_COL, TECHNOLOGY_COL]:
        if col in site_chars.columns:
            site_chars[f'{col}_encoded'] = pd.factorize(site_chars[col])[0]
    
    df = df.merge(site_chars.drop(columns=[GOVERNORATE_COL, DELEGATION_COL, TECHNOLOGY_COL]), on=SITE_ID_COL, how='left')
    
    # Drop rows without target
    df = df.dropna(subset=['target_qos'])
    
    return df


# =============================================================================
# MODEL TRAINING
# =============================================================================

def train_degradation_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_type: str = 'gradient_boosting',
) -> Tuple[Any, Dict]:
    """Train degradation prediction model."""
    
    if model_type == 'gradient_boosting' and HAS_SKLEARN:
        model = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42,
        )
    elif model_type == 'random_forest' and HAS_SKLEARN:
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        )
    elif model_type == 'ridge' and HAS_SKLEARN:
        model = Ridge(alpha=1.0)
    else:
        # Simple fallback
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
    
    model.fit(X_train, y_train)
    
    # Predict
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    metrics = {
        'train_mae': float(mean_absolute_error(y_train, y_pred_train)),
        'test_mae': float(mean_absolute_error(y_test, y_pred_test)),
        'train_rmse': float(np.sqrt(mean_squared_error(y_train, y_pred_train))),
        'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_pred_test))),
        'train_r2': float(model.score(X_train, y_train)),
        'test_r2': float(model.score(X_test, y_test)),
    }
    
    # Feature importance
    if hasattr(model, 'feature_importances_'):
        importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        metrics['feature_importance'] = importance.to_dict('records')[:20]
    
    return model, metrics


def predict_degradation(
    model: Any,
    X: pd.DataFrame,
    site_ids: pd.Series,
    dates: pd.Series,
    horizon_days: int,
) -> pd.DataFrame:
    """Generate degradation predictions."""
    preds = model.predict(X)
    
    results = pd.DataFrame({
        SITE_ID_COL: site_ids,
        'prediction_date': dates,
        'horizon_days': horizon_days,
        'predicted_qos_score': np.clip(preds, 0, 100),
    })
    
    # Add current QoS if available
    if 'cell_qos_score' in X.columns:
        results['current_qos_score'] = X['cell_qos_score'].values
    
    # Degradation probability (score drops below 65)
    results['degradation_probability'] = (results['predicted_qos_score'] < 65).astype(int)
    
    # Key drivers (top 3 features by importance * value)
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        # For each prediction, find top contributing features
        # Simplified: just return global top features
        top_features = X.columns[np.argsort(importance)[-3:]]
        results['key_drivers'] = [','.join(top_features)] * len(results)
    
    return results


# =============================================================================
# BEFORE/AFTER EVENT ANALYSIS
# =============================================================================

def analyze_event_impact(
    site_qos: pd.DataFrame,
    events: List[Dict],
) -> pd.DataFrame:
    """
    Analyze QoS impact before/after events.
    """
    results = []
    
    for event in events:
        event_date = pd.Timestamp(event['date'])
        before_start = event_date - timedelta(days=event['days_before'])
        after_end = event_date + timedelta(days=event['days_after'])
        
        before = site_qos[
            (site_qos[DATE_COL] >= before_start) & (site_qos[DATE_COL] < event_date)
        ]
        after = site_qos[
            (site_qos[DATE_COL] >= event_date) & (site_qos[DATE_COL] <= after_end)
        ]
        
        if len(before) > 0 and len(after) > 0:
            impact = after.groupby(SITE_ID_COL)['cell_qos_score'].mean() - \
                     before.groupby(SITE_ID_COL)['cell_qos_score'].mean()
            
            for site_id, delta in impact.items():
                results.append({
                    'event_name': event['name'],
                    'event_type': event['type'],
                    'event_date': event_date,
                    SITE_ID_COL: site_id,
                    'qos_before': before[before[SITE_ID_COL] == site_id]['cell_qos_score'].mean(),
                    'qos_after': after[after[SITE_ID_COL] == site_id]['cell_qos_score'].mean(),
                    'qos_delta': delta,
                    'degraded': delta < -5,  # Significant degradation
                })
    
    return pd.DataFrame(results)


# =============================================================================
# MAIN M7 FUNCTION
# =============================================================================

def run_m7_degradation_prediction(
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    save_outputs: bool = True,
    model_type: str = 'gradient_boosting',
) -> Dict[str, pd.DataFrame]:
    """
    Run Module 7: Service Degradation Prediction.
    
    Returns:
        Dictionary with output DataFrames:
        - degradation_predictions
        - event_impact_analysis
        - model_metrics
    """
    with PipelineLogger("M7: Service Degradation Prediction") as pl:
        # M1 outputs in DATA_PROCESSED, M2 outputs in DATA_OUTPUT
        output_dir = output_dir or DATA_OUTPUT
        ensure_directory(output_dir)
        
        # ---------------------------------------------------------------------
        # LOAD DATA
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Loading QoS and hourly KPI data")
        
        site_qos = load_dataset("m2_site_monthly_scores", path=DATA_OUTPUT)
        kpi_hourly = load_dataset("clean_kpi_reseau_hourly", path=DATA_PROCESSED)
        
        if len(site_qos) == 0:
            logger.error("No site QoS data found!")
            return {}
        
        pl.log_dataframe_info("Site QoS", site_qos)
        pl.log_dataframe_info("Hourly KPI", kpi_hourly)
        
        # ---------------------------------------------------------------------
        # PREPARE FEATURES
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Preparing features")
        features = prepare_site_features(site_qos, kpi_hourly)
        pl.log_dataframe_info("Features", features)
        
        if len(features) == 0:
            logger.error("No features generated!")
            return {}
        
        # ---------------------------------------------------------------------
        # TEMPORAL SPLIT
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Temporal train/test split")
        
        # Split by date: train on earlier months, test on last 3 months
        max_date = features['month'].max()
        split_date = max_date - timedelta(days=90)
        
        train = features[features['month'] <= split_date]
        test = features[features['month'] > split_date]
        
        pl.log_metric("Train size", len(train))
        pl.log_metric("Test size", len(test))
        
        if len(train) == 0 or len(test) == 0:
            logger.error("Insufficient data for train/test split")
            return {}
        
        # Feature columns (exclude non-feature columns)
        exclude_cols = [SITE_ID_COL, CELL_ID_COL, DATE_COL, 'month', 'target_qos', GOVERNORATE_COL, DELEGATION_COL, TECHNOLOGY_COL]
        feature_cols = [c for c in train.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(train[c])]
        
        X_train = train[feature_cols].fillna(-999)
        y_train = train['target_qos']
        X_test = test[feature_cols].fillna(-999)
        y_test = test['target_qos']
        
        # ---------------------------------------------------------------------
        # TRAIN MODEL
        # ---------------------------------------------------------------------
        pl.log_metric("Step", f"Training {model_type} model")
        model, metrics = train_degradation_model(X_train, y_train, X_test, y_test, model_type)
        
        pl.log_metric("Test MAE", metrics['test_mae'])
        pl.log_metric("Test R2", metrics['test_r2'])
        
        # ---------------------------------------------------------------------
        # PREDICT ON TEST SET
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Generating predictions")
        horizon_days = DEGRADATION_CONFIG['prediction_horizon_days']
        
        predictions = predict_degradation(
            model, X_test,
            test[SITE_ID_COL], test['month'],
            horizon_days
        )
        
        # Add geography info
        geo_cols = [SITE_ID_COL, GOVERNORATE_COL, DELEGATION_COL]
        available_geo = [c for c in geo_cols if c in test.columns]
        if len(available_geo) > 1:
            predictions = predictions.merge(test[available_geo].drop_duplicates(), on=SITE_ID_COL, how='left')
        
        pl.log_dataframe_info("Degradation predictions", predictions)
        
        # ---------------------------------------------------------------------
        # EVENT IMPACT ANALYSIS
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Analyzing event impacts")
        event_impact = analyze_event_impact(site_qos, TUNISIA_EVENTS_2026)
        pl.log_dataframe_info("Event impact analysis", event_impact)
        
        # ---------------------------------------------------------------------
        # FUTURE PREDICTIONS (next period)
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Generating future predictions")
        
        # Use latest data per site for future prediction
        latest = features.sort_values('month').groupby(SITE_ID_COL).tail(1)
        X_future = latest[feature_cols].fillna(-999)
        
        future_preds = predict_degradation(
            model, X_future,
            latest[SITE_ID_COL], latest['month'],
            horizon_days
        )
        future_preds['prediction_type'] = 'future'
        predictions['prediction_type'] = 'backtest'
        
        all_predictions = pd.concat([predictions, future_preds], ignore_index=True)
        
        # ---------------------------------------------------------------------
        # SAVE OUTPUTS
        # ---------------------------------------------------------------------
        outputs = {
            'degradation_predictions': all_predictions,
            'event_impact_analysis': event_impact,
            'model_metrics': pd.DataFrame([metrics]),
        }
        
        if save_outputs:
            pl.log_metric("Step", "Saving outputs")
            for name, df in outputs.items():
                if len(df) > 0:
                    save_output(df, f"m7_{name}", output_dir, formats=EXPORT_FORMATS)
            
            # Save model
            import joblib
            joblib.dump(model, output_dir / "degradation_model.pkl")
            
            save_multiple_to_database(
                {f"m7_{k}": v for k, v in outputs.items() if len(v) > 0},
                db_type='duckdb'
            )
        
        pl.log_metric("Completed", f"Test MAE: {metrics['test_mae']:.2f}, R2: {metrics['test_r2']:.3f}")
    
    return outputs


if __name__ == "__main__":
    outputs = run_m7_degradation_prediction()
    print("M7 completed")
    for name, df in outputs.items():
        print(f"  {name}: {df.shape}")