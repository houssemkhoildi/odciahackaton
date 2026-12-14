"""
CX Pulse 2026 - Module 8: Predictive CX KPIs
30/90-day predictions for complaint rate, repeat complaint rate, churn rate per site/region/offer.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import timedelta

from config.settings import (
    DATA_PROCESSED, DATA_OUTPUT, EXPORT_FORMATS, COMPRESSION,
    CUSTOMER_ID_COL, SITE_ID_COL, DATE_COL, GOVERNORATE_COL, DELEGATION_COL,
    NA_VALUE, PREDICTIVE_KPI_CONFIG, DB_CONFIG
)
from src.utils.io import load_dataset, save_output, save_multiple_to_database
from src.utils.logging import get_logger, PipelineLogger
from src.utils.helpers import (
    ensure_directory, get_month_start, aggregate_by_level, clip_score
)

logger = get_logger('m8_predictive_kpis')

# Try importing ML libraries
try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


# =============================================================================
# TARGET COMPUTATION
# =============================================================================

def compute_historical_kpis(
    complaints: pd.DataFrame,
    client_bss: pd.DataFrame,
    churn_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute historical CX KPIs per site/region/offer per month.
    """
    # Customer base per site/month
    client_bss = client_bss.copy()
    client_bss['month'] = pd.to_datetime(client_bss[DATE_COL]).dt.to_period('M').dt.to_timestamp()
    
    cust_base = client_bss.groupby(['month', SITE_ID_COL, GOVERNORATE_COL, DELEGATION_COL, 'offer_name'])[CUSTOMER_ID_COL].nunique().reset_index()
    cust_base = cust_base.rename(columns={CUSTOMER_ID_COL: 'customer_base'})
    
    # Complaints per site/month
    if len(complaints) > 0:
        complaints = complaints.copy()
        complaints['month'] = pd.to_datetime(complaints[DATE_COL]).dt.to_period('M').dt.to_timestamp()
        
        # Need site mapping for complaints
        # For now, use governorate/delegation level
        complaint_agg = complaints.groupby(['month', GOVERNORATE_COL, DELEGATION_COL]).agg(
            total_complaints=('typology', 'count'),
            tech_complaints=('family', lambda x: (x == 'Technical').sum()),
            comm_complaints=('family', lambda x: (x == 'Commercial').sum()),
            cancel_complaints=('family', lambda x: (x == 'Cancellation').sum()),
        ).reset_index()
        
        # Multi-complainant rate
        multi = complaints.groupby(['month', GOVERNORATE_COL, DELEGATION_COL, CUSTOMER_ID_COL, 'typology']).size().reset_index(name='cnt')
        multi_flag = multi[multi['cnt'] >= 3].groupby(['month', GOVERNORATE_COL, DELEGATION_COL])[CUSTOMER_ID_COL].nunique().reset_index()
        multi_flag = multi_flag.rename(columns={CUSTOMER_ID_COL: 'multi_complainant_customers'})
        
        complaint_agg = complaint_agg.merge(multi_flag, on=['month', GOVERNORATE_COL, DELEGATION_COL], how='left')
        complaint_agg['multi_complainant_customers'] = complaint_agg['multi_complainant_customers'].fillna(0)
        
        # Recurring complaints
        recurring = complaints.sort_values([CUSTOMER_ID_COL, 'typology', 'month'])
        recurring['prev_month'] = recurring.groupby([CUSTOMER_ID_COL, 'typology'])['month'].shift(1)
        recurring['is_recurring'] = (recurring['month'] - recurring['prev_month']).dt.days <= 35
        
        recur_agg = recurring[recurring['is_recurring']].groupby(['month', GOVERNORATE_COL, DELEGATION_COL]).size().reset_index(name='recurring_complaints')
        complaint_agg = complaint_agg.merge(recur_agg, on=['month', GOVERNORATE_COL, DELEGATION_COL], how='left')
        complaint_agg['recurring_complaints'] = complaint_agg['recurring_complaints'].fillna(0)
    else:
        complaint_agg = pd.DataFrame()
    
    # Churn rate from predictions (or actual if available)
    if len(churn_predictions) > 0:
        churn_pred = churn_predictions.copy()
        churn_pred['month'] = pd.to_datetime(churn_pred['prediction_date']).dt.to_period('M').dt.to_timestamp()
        
        # Merge with customer base to get site
        # This is simplified - in practice need customer->site mapping
        churn_agg = churn_pred.groupby(['month', 'service_type']).agg(
            predicted_churn_rate=('churn_probability', 'mean'),
            high_risk_customers=('churn_probability', lambda x: (x > 0.5).sum()),
        ).reset_index()
    else:
        churn_agg = pd.DataFrame()
    
    # Combine at governorate/delegation level
    kpis = cust_base.groupby(['month', GOVERNORATE_COL, DELEGATION_COL])['customer_base'].sum().reset_index()
    
    if len(complaint_agg) > 0:
        kpis = kpis.merge(complaint_agg, on=['month', GOVERNORATE_COL, DELEGATION_COL], how='left')
    
    # Compute rates per 1000
    for col in ['total_complaints', 'tech_complaints', 'comm_complaints', 'cancel_complaints',
                'multi_complainant_customers', 'recurring_complaints']:
        if col in kpis.columns:
            rate_col = col.replace('_complaints', '_rate_per_1000').replace('_customers', '_rate_per_1000')
            kpis[rate_col] = np.where(
                kpis['customer_base'] > 0,
                kpis[col] / kpis['customer_base'] * 1000,
                0
            )
    
    # Repeat complaint rate
    if 'recurring_complaints' in kpis.columns and 'total_complaints' in kpis.columns:
        kpis['repeat_complaint_rate'] = np.where(
            kpis['total_complaints'] > 0,
            kpis['recurring_complaints'] / kpis['total_complaints'] * 100,
            0
        )
    
    return kpis


# =============================================================================
# FORECASTING MODELS
# =============================================================================

def prepare_forecasting_features(kpis: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """
    Prepare features for time series forecasting.
    """
    df = kpis.copy()
    df = df.sort_values(['month', GOVERNORATE_COL, DELEGATION_COL])
    
    # Group by geography
    geo_cols = [GOVERNORATE_COL, DELEGATION_COL]
    available_geo = [c for c in geo_cols if c in df.columns]
    
    # Lag features
    for lag in [1, 2, 3, 6, 12]:
        df[f'{target_col}_lag_{lag}'] = df.groupby(available_geo)[target_col].shift(lag)
    
    # Rolling statistics
    for window in [3, 6]:
        df[f'{target_col}_rolling_mean_{window}'] = df.groupby(available_geo)[target_col].transform(
            lambda x: x.rolling(window, min_periods=1).mean().shift(1)
        )
        df[f'{target_col}_rolling_std_{window}'] = df.groupby(available_geo)[target_col].transform(
            lambda x: x.rolling(window, min_periods=1).std().shift(1)
        )
    
    # Trend
    def calc_slope(x):
        if len(x) < 2:
            return 0
        y = x.values
        x_vals = np.arange(len(y))
        return np.polyfit(x_vals, y, 1)[0]
    
    df[f'{target_col}_trend_3m'] = df.groupby(available_geo)[target_col].transform(
        lambda x: x.rolling(3, min_periods=2).apply(calc_slope, raw=True).shift(1)
    )
    
    # Seasonal features
    df['month_num'] = df['month'].dt.month
    df['quarter'] = df['month'].dt.quarter
    
    # Target
    df['target'] = df[target_col]
    
    return df.dropna(subset=['target'])


def train_forecasting_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[Any, Dict]:
    """Train forecasting model."""
    
    if HAS_SKLEARN:
        model = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42,
        )
    else:
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    
    # Prediction intervals using residual std
    residuals = y_train - model.predict(X_train)
    residual_std = np.std(residuals)
    
    metrics = {
        'mae': float(mae),
        'residual_std': float(residual_std),
        'train_size': len(X_train),
        'test_size': len(X_test),
    }
    
    if hasattr(model, 'feature_importances_'):
        importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        metrics['feature_importance'] = importance.to_dict('records')[:10]
    
    return model, metrics, residual_std


def generate_forecast(
    model: Any,
    residual_std: float,
    X_future: pd.DataFrame,
    geo_keys: pd.DataFrame,
    horizon_days: int,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Generate forecast with confidence intervals."""
    from scipy import stats
    
    preds = model.predict(X_future)
    
    # Confidence interval
    z = stats.norm.ppf((1 + confidence) / 2)
    margin = z * residual_std * np.sqrt(horizon_days / 30)  # Scale by horizon
    
    results = pd.DataFrame({
        'predicted_value': np.clip(preds, 0, None),
        'ci_lower': np.clip(preds - margin, 0, None),
        'ci_upper': preds + margin,
        'confidence_level': confidence,
        'horizon_days': horizon_days,
    })
    
    # Add geography keys
    for col in geo_keys.columns:
        results[col] = geo_keys[col].values
    
    return results


# =============================================================================
# MAIN M8 FUNCTION
# =============================================================================

def run_m8_predictive_kpis(
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    save_outputs: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Run Module 8: Predictive CX KPIs.
    
    Returns:
        Dictionary with output DataFrames:
        - predictive_kpis (all levels, horizons)
        - historical_kpis
        - model_metrics
    """
    with PipelineLogger("M8: Predictive CX KPIs") as pl:
        # M1 outputs in DATA_PROCESSED, M5/M6 outputs in DATA_OUTPUT
        output_dir = output_dir or DATA_OUTPUT
        ensure_directory(output_dir)
        
        # ---------------------------------------------------------------------
        # LOAD DATA
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Loading complaints, BSS, churn predictions")
        
        complaints = load_dataset("clean_reclamations_monthly", path=DATA_PROCESSED)
        client_bss = load_dataset("clean_client_bss_monthly", path=DATA_PROCESSED)
        churn_predictions = load_dataset("m6_churn_predictions", path=DATA_OUTPUT)
        
        if len(client_bss) == 0:
            logger.error("No client_bss_monthly data found!")
            return {}
        
        # ---------------------------------------------------------------------
        # COMPUTE HISTORICAL KPIs
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Computing historical KPIs")
        historical_kpis = compute_historical_kpis(complaints, client_bss, churn_predictions)
        pl.log_dataframe_info("Historical KPIs", historical_kpis)
        
        # ---------------------------------------------------------------------
        # FORECAST PER KPI
        # ---------------------------------------------------------------------
        kpi_config = PREDICTIVE_KPI_CONFIG
        horizons = kpi_config['horizons']
        target_kpis = kpi_config['kpis']
        confidence = kpi_config['confidence_level']
        
        all_forecasts = []
        all_metrics = []
        
        geo_cols = [GOVERNORATE_COL, DELEGATION_COL]
        available_geo = [c for c in geo_cols if c in historical_kpis.columns]
        
        for target_kpi in target_kpis:
            rate_col = f"{target_kpi}"
            if target_kpi == 'complaint_rate_per_1000':
                rate_col = 'total_complaints_rate_per_1000'
            elif target_kpi == 'repeat_complaint_rate':
                rate_col = 'repeat_complaint_rate'
            elif target_kpi == 'churn_rate':
                rate_col = 'predicted_churn_rate'
            
            if rate_col not in historical_kpis.columns:
                logger.warning(f"KPI {rate_col} not found in historical data, skipping")
                continue
            
            pl.log_metric(f"Forecasting {target_kpi}", f"Using {rate_col}")
            
            # Prepare features
            features = prepare_forecasting_features(historical_kpis, rate_col)
            
            if len(features) < 20:
                logger.warning(f"Insufficient data for {target_kpi}")
                continue
            
            # Feature columns
            exclude = ['month', 'target', GOVERNORATE_COL, DELEGATION_COL, SITE_ID_COL, 'offer_name']
            feature_cols = [c for c in features.columns if c not in exclude and pd.api.types.is_numeric_dtype(features[c])]
            
            # Temporal split
            max_month = features['month'].max()
            split_month = max_month - timedelta(days=90)
            
            train = features[features['month'] <= split_month]
            test = features[features['month'] > split_month]
            
            if len(train) < 10 or len(test) < 2:
                continue
            
            X_train = train[feature_cols].fillna(0)
            y_train = train['target']
            X_test = test[feature_cols].fillna(0)
            y_test = test['target']
            
            # Train model
            model, metrics, residual_std = train_forecasting_model(X_train, y_train, X_test, y_test)
            metrics['target_kpi'] = target_kpi
            all_metrics.append(metrics)
            
            # Backtest predictions
            backtest_preds = generate_forecast(model, residual_std, X_test, test[available_geo], 30, confidence)
            backtest_preds['target_kpi'] = target_kpi
            backtest_preds['prediction_type'] = 'backtest'
            backtest_preds['prediction_date'] = test['month'].values
            backtest_preds['observed_value'] = y_test.values
            backtest_preds['variance'] = backtest_preds['predicted_value'] - backtest_preds['observed_value']
            all_forecasts.append(backtest_preds)
            
            # Future forecasts for each horizon
            for horizon in horizons:
                # Use latest data per geography
                latest = features.sort_values('month').groupby(available_geo).tail(1)
                X_future = latest[feature_cols].fillna(0)
                
                future_preds = generate_forecast(model, residual_std, X_future, latest[available_geo], horizon, confidence)
                future_preds['target_kpi'] = target_kpi
                future_preds['prediction_type'] = 'forecast'
                future_preds['prediction_date'] = max_month + timedelta(days=horizon)
                all_forecasts.append(future_preds)
        
        # Combine all forecasts
        if all_forecasts:
            predictive_kpis = pd.concat(all_forecasts, ignore_index=True)
        else:
            predictive_kpis = pd.DataFrame()
        
        model_metrics = pd.DataFrame(all_metrics) if all_metrics else pd.DataFrame()
        
        pl.log_dataframe_info("Predictive KPIs", predictive_kpis)
        pl.log_dataframe_info("Model metrics", model_metrics)
        
        # ---------------------------------------------------------------------
        # SAVE OUTPUTS
        # ---------------------------------------------------------------------
        outputs = {
            'predictive_kpis': predictive_kpis,
            'historical_kpis': historical_kpis,
            'model_metrics': model_metrics,
        }
        
        if save_outputs:
            pl.log_metric("Step", "Saving outputs")
            for name, df in outputs.items():
                if len(df) > 0:
                    save_output(df, f"m8_{name}", output_dir, formats=EXPORT_FORMATS)
            
            save_multiple_to_database(
                {f"m8_{k}": v for k, v in outputs.items() if len(v) > 0},
                db_type='duckdb'
            )
        
        pl.log_metric("Completed", f"{len(all_forecasts)} forecasts generated")
    
    return outputs


if __name__ == "__main__":
    outputs = run_m8_predictive_kpis()
    print("M8 completed")
    for name, df in outputs.items():
        print(f"  {name}: {df.shape}")