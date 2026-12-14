"""
CX Pulse 2026 - Module 6: Churn Prediction
Train supervised models (Mobile/Maxbox) with temporal split, output probabilities + SHAP.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging
import json
import pickle
from datetime import timedelta

from config.settings import (
    DATA_PROCESSED, DATA_OUTPUT, EXPORT_FORMATS, COMPRESSION,
    CUSTOMER_ID_COL, DATE_COL, GOVERNORATE_COL, DELEGATION_COL, SITE_ID_COL,
    NA_VALUE, CHURN_CONFIG, MODEL_CONFIG, FEATURE_GROUPS, DB_CONFIG
)
from src.utils.io import load_dataset, save_output, save_multiple_to_database, save_json
from src.utils.logging import get_logger, PipelineLogger
from src.utils.helpers import (
    ensure_directory, get_month_start, months_between, clip_score
)

logger = get_logger('m6_churn_prediction')

# Try importing ML libraries
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    logger.warning("XGBoost not available, using sklearn fallback")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    logger.warning("SHAP not available, explainability disabled")

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

def prepare_churn_features(
    client_bss: pd.DataFrame,
    qoe_scores: pd.DataFrame,
    behavioral_scores: pd.DataFrame,
    qos_scores: pd.DataFrame,
    complaints: pd.DataFrame,
    incidents: pd.DataFrame,
    customer_site_map: pd.DataFrame,
    service_type: str = 'mobile',
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare features and target for churn prediction.
    
    Args:
        service_type: 'mobile' or 'maxbox'
    
    Returns:
        (features_df, target_series)
    """
    config = CHURN_CONFIG[service_type]
    target_col = config['target_col']
    obs_window = config['observation_window_months']
    pred_horizon = config['prediction_horizon_days']
    
    # Filter client_bss for service type
    offer_type_col = 'offer_type'
    if offer_type_col in client_bss.columns:
        if service_type == 'mobile':
            client_bss = client_bss[client_bss[offer_type_col] == 'Mobile'].copy()
        else:
            client_bss = client_bss[client_bss[offer_type_col] == 'Maxbox'].copy()
    
    # Sort by customer and date
    client_bss = client_bss.sort_values([CUSTOMER_ID_COL, DATE_COL]).reset_index(drop=True)
    
    # Create target: churn = no activity for definition_days
    # For each customer, find last activity date
    last_activity = client_bss.groupby(CUSTOMER_ID_COL)[DATE_COL].max().reset_index()
    last_activity.columns = [CUSTOMER_ID_COL, 'last_activity_date']
    
    # Max date in dataset
    max_date = client_bss[DATE_COL].max()
    cutoff_date = max_date - timedelta(days=config['definition_days'])
    
    # Customer churned if last activity before cutoff
    last_activity[target_col] = (last_activity['last_activity_date'] < cutoff_date).astype(int)
    
    # We can only label customers with enough history
    # Observation window: need at least obs_window months before prediction point
    prediction_date = max_date - timedelta(days=pred_horizon)
    min_history_date = prediction_date - timedelta(days=obs_window * 30)
    
    # Features: aggregate over observation window
    feature_window = client_bss[
        (client_bss[DATE_COL] >= min_history_date) & 
        (client_bss[DATE_COL] <= prediction_date)
    ].copy()
    
    if len(feature_window) == 0:
        logger.warning(f"No data in observation window for {service_type}")
        return pd.DataFrame(), pd.Series(dtype=int)
    
    # Aggregate features per customer
    agg_features = feature_window.groupby(CUSTOMER_ID_COL).agg({
        'voice_minutes': ['mean', 'std', 'min', 'max', 'sum'],
        'data_volume_gb': ['mean', 'std', 'min', 'max', 'sum'],
        'sms_count': ['mean', 'sum'],
        'session_count': ['mean', 'sum'],
        'topup_amount': ['mean', 'std', 'sum'],
        'topup_count': ['mean', 'sum'],
        'arpu': ['mean', 'std'],
        'lifetime_days': 'max',
        'sos_credit_used': 'sum',
        'sos_credit_amount': 'sum',
        'status': lambda x: (x == 'Active').mean(),
    }).reset_index()
    
    # Flatten columns
    agg_features.columns = [CUSTOMER_ID_COL] + [
        f"{col[0]}_{col[1]}" if col[1] else col[0] 
        for col in agg_features.columns[1:]
    ]
    
    # Trend features (last 3 months vs previous 3 months)
    recent = feature_window[feature_window[DATE_COL] >= (prediction_date - timedelta(days=90))]
    previous = feature_window[
        (feature_window[DATE_COL] >= (prediction_date - timedelta(days=180))) & 
        (feature_window[DATE_COL] < (prediction_date - timedelta(days=90)))
    ]
    
    for feat in ['voice_minutes', 'data_volume_gb', 'topup_amount', 'arpu']:
        if feat in recent.columns and feat in previous.columns:
            recent_avg = recent.groupby(CUSTOMER_ID_COL)[feat].mean()
            prev_avg = previous.groupby(CUSTOMER_ID_COL)[feat].mean()
            trend = (recent_avg - prev_avg) / (prev_avg.abs() + 1) * 100
            agg_features[f'{feat}_trend_pct'] = agg_features[CUSTOMER_ID_COL].map(trend)
    
    # Merge QoE scores (latest in window)
    if len(qoe_scores) > 0:
        qoe_latest = qoe_scores[qoe_scores[DATE_COL] <= prediction_date] \
            .sort_values(DATE_COL).groupby(CUSTOMER_ID_COL).tail(1)
        qoe_cols = [c for c in qoe_latest.columns if c.endswith('_qoe_score') or c == 'overall_qoe_score']
        if qoe_cols:
            agg_features = agg_features.merge(
                qoe_latest[[CUSTOMER_ID_COL] + qoe_cols], on=CUSTOMER_ID_COL, how='left'
            )
    
    # Merge Behavioral scores
    if len(behavioral_scores) > 0:
        beh_latest = behavioral_scores[behavioral_scores[DATE_COL] <= prediction_date] \
            .sort_values(DATE_COL).groupby(CUSTOMER_ID_COL).tail(1)
        beh_cols = [c for c in beh_latest.columns if c.endswith('_score') or c == 'segment']
        if beh_cols:
            agg_features = agg_features.merge(
                beh_latest[[CUSTOMER_ID_COL] + beh_cols], on=CUSTOMER_ID_COL, how='left'
            )
    
    # Merge QoS scores via customer_site_map
    if len(qos_scores) > 0 and len(customer_site_map) > 0:
        qos_latest = qos_scores[qos_scores[DATE_COL] <= prediction_date] \
            .sort_values(DATE_COL).groupby(SITE_ID_COL).tail(1)
        cust_site = customer_site_map[[CUSTOMER_ID_COL, SITE_ID_COL]].drop_duplicates()
        qos_cust = cust_site.merge(qos_latest[[SITE_ID_COL, 'cell_qos_score']], on=SITE_ID_COL, how='left')
        agg_features = agg_features.merge(qos_cust[[CUSTOMER_ID_COL, 'cell_qos_score']], on=CUSTOMER_ID_COL, how='left')
    
    # Merge Complaints
    if len(complaints) > 0:
        complaints_window = complaints[complaints[DATE_COL] <= prediction_date]
        if 'month' not in complaints_window.columns:
            complaints_window['month'] = pd.to_datetime(complaints_window[DATE_COL]).dt.to_period('M').dt.to_timestamp()
        
        complaint_agg = complaints_window.groupby(CUSTOMER_ID_COL).agg(
            total_complaints=('typology', 'count'),
            tech_complaints=('family', lambda x: (x == 'Technical').sum()),
            comm_complaints=('family', lambda x: (x == 'Commercial').sum()),
            cancel_complaints=('family', lambda x: (x == 'Cancellation').sum()),
        ).reset_index()
        
        # Multi-complainant flag
        multi = complaints_window.groupby([CUSTOMER_ID_COL, 'month', 'typology']).size().reset_index(name='cnt')
        multi_flag = multi[multi['cnt'] >= 3].groupby(CUSTOMER_ID_COL).size().reset_index(name='multi_complainant_months')
        multi_flag['multi_complainant_flag'] = True
        complaint_agg = complaint_agg.merge(multi_flag[[CUSTOMER_ID_COL, 'multi_complainant_flag']], on=CUSTOMER_ID_COL, how='left')
        complaint_agg['multi_complainant_flag'] = complaint_agg['multi_complainant_flag'].fillna(False).astype(int)
        
        agg_features = agg_features.merge(complaint_agg, on=CUSTOMER_ID_COL, how='left')
    
    # Merge Incidents
    if len(incidents) > 0:
        incidents_window = incidents[incidents[DATE_COL] <= prediction_date]
        incident_agg = incidents_window.groupby(CUSTOMER_ID_COL).agg(
            total_incidents=('incident_type', 'count'),
            high_severity_incidents=('severity', lambda x: (x.isin(['High', 'Critical'])).sum()),
        ).reset_index()
        agg_features = agg_features.merge(incident_agg, on=CUSTOMER_ID_COL, how='left')
    
    # Add geographic features
    if GOVERNORATE_COL in client_bss.columns:
        geo_latest = client_bss.sort_values(DATE_COL).groupby(CUSTOMER_ID_COL).tail(1)[[CUSTOMER_ID_COL, GOVERNORATE_COL, DELEGATION_COL]]
        agg_features = agg_features.merge(geo_latest, on=CUSTOMER_ID_COL, how='left')
    
    # Merge target
    agg_features = agg_features.merge(last_activity[[CUSTOMER_ID_COL, target_col]], on=CUSTOMER_ID_COL, how='left')
    
    # Only keep customers with target label (have enough history)
    labeled = agg_features.dropna(subset=[target_col])
    
    if len(labeled) == 0:
        logger.warning(f"No labeled samples for {service_type}")
        return pd.DataFrame(), pd.Series(dtype=int)
    
    # Separate features and target
    feature_cols = [c for c in labeled.columns if c not in [CUSTOMER_ID_COL, target_col, GOVERNORATE_COL, DELEGATION_COL]]
    X = labeled[feature_cols].copy()
    y = labeled[target_col].astype(int)
    
    # Handle categorical features
    cat_cols = X.select_dtypes(include=['object', 'category']).columns
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
    
    # Fill missing
    X = X.fillna(-999)
    
    logger.info(f"{service_type}: {len(X)} samples, {X.shape[1]} features, churn rate: {y.mean():.2%}")
    
    return X, y, labeled[CUSTOMER_ID_COL]


def temporal_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    customer_ids: pd.Series,
    client_bss: pd.DataFrame,
    test_size: float = 0.2,
) -> Tuple:
    """
    Split based on time: train on earlier months, test on later months.
    """
    # Get prediction date for each customer (last month in their data)
    # For simplicity, use a global time split based on the overall date distribution
    # In practice, would use customer-specific prediction dates
    
    # Use the date from client_bss to determine split
    dates = client_bss.groupby(CUSTOMER_ID_COL)[DATE_COL].max()
    customer_dates = customer_ids.map(dates)
    
    # Sort by date
    sort_idx = customer_dates.sort_values().index
    X = X.loc[sort_idx]
    y = y.loc[sort_idx]
    customer_ids = customer_ids.loc[sort_idx]
    customer_dates = customer_dates.loc[sort_idx]
    
    # Split point
    split_idx = int(len(X) * (1 - test_size))
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    ids_train, ids_test = customer_ids.iloc[:split_idx], customer_ids.iloc[split_idx:]
    
    logger.info(f"Train: {len(X_train)}, Test: {len(X_test)}")
    logger.info(f"Train churn rate: {y_train.mean():.2%}, Test churn rate: {y_test.mean():.2%}")
    logger.info(f"Train period: {customer_dates.iloc[:split_idx].min()} to {customer_dates.iloc[:split_idx].max()}")
    logger.info(f"Test period: {customer_dates.iloc[split_idx:].min()} to {customer_dates.iloc[split_idx:].max()}")
    
    return X_train, X_test, y_train, y_test, ids_train, ids_test


# =============================================================================
# MODEL TRAINING
# =============================================================================

def train_churn_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_type: str = 'xgboost',
) -> Tuple[Any, Dict]:
    """
    Train churn prediction model.
    """
    if model_type == 'xgboost' and HAS_XGB:
        model = xgb.XGBClassifier(
            n_estimators=MODEL_CONFIG['n_estimators'],
            max_depth=MODEL_CONFIG['max_depth'],
            learning_rate=MODEL_CONFIG['learning_rate'],
            subsample=MODEL_CONFIG['subsample'],
            colsample_bytree=MODEL_CONFIG['colsample_bytree'],
            eval_metric=MODEL_CONFIG['eval_metric'],
            early_stopping_rounds=MODEL_CONFIG['early_stopping_rounds'],
            random_state=MODEL_CONFIG['random_state'],
            n_jobs=-1,
            verbosity=0,
        )
        
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        
    elif model_type == 'lightgbm' and HAS_LGB:
        model = lgb.LGBMClassifier(
            n_estimators=MODEL_CONFIG['n_estimators'],
            max_depth=MODEL_CONFIG['max_depth'],
            learning_rate=MODEL_CONFIG['learning_rate'],
            subsample=MODEL_CONFIG['subsample'],
            colsample_bytree=MODEL_CONFIG['colsample_bytree'],
            random_state=MODEL_CONFIG['random_state'],
            n_jobs=-1,
            verbosity=-1,
        )
        
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            callbacks=[lgb.early_stopping(MODEL_CONFIG['early_stopping_rounds'], verbose=False)]
        )
        
    else:
        # Fallback to GradientBoostingClassifier
        model = GradientBoostingClassifier(
            n_estimators=MODEL_CONFIG['n_estimators'],
            max_depth=MODEL_CONFIG['max_depth'],
            learning_rate=MODEL_CONFIG['learning_rate'],
            subsample=MODEL_CONFIG['subsample'],
            random_state=MODEL_CONFIG['random_state'],
        )
        model.fit(X_train, y_train)
    
    # Evaluate
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)
    
    # Feature importance
    if hasattr(model, 'feature_importances_'):
        importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
    else:
        importance = pd.DataFrame()
    
    metrics = {
        'auc': float(auc),
        'train_size': len(X_train),
        'test_size': len(X_test),
        'train_churn_rate': float(y_train.mean()),
        'test_churn_rate': float(y_test.mean()),
        'feature_importance': importance.to_dict('records')[:20],
    }
    
    return model, metrics


def compute_shap_values(model: Any, X: pd.DataFrame, sample_size: int = 1000) -> pd.DataFrame:
    """
    Compute SHAP values for model explainability.
    """
    if not HAS_SHAP:
        logger.warning("SHAP not available, skipping explainability")
        return pd.DataFrame()
    
    # Sample for performance
    if len(X) > sample_size:
        X_sample = X.sample(sample_size, random_state=42)
    else:
        X_sample = X
    
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        
        # For binary classification, shap_values is list of two arrays
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Positive class
        
        # Create DataFrame
        shap_df = pd.DataFrame(shap_values, columns=X_sample.columns, index=X_sample.index)
        shap_df = shap_df.reset_index().rename(columns={'index': CUSTOMER_ID_COL})
        
        # Melt to long format
        shap_long = shap_df.melt(
            id_vars=[CUSTOMER_ID_COL],
            var_name='feature',
            value_name='shap_value'
        )
        
        return shap_long
    
    except Exception as e:
        logger.error(f"SHAP computation failed: {e}")
        return pd.DataFrame()


# =============================================================================
# MAIN M6 FUNCTION
# =============================================================================

def run_m6_churn_prediction(
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    save_outputs: bool = True,
    model_type: str = 'xgboost',
) -> Dict[str, pd.DataFrame]:
    """
    Run Module 6: Churn Prediction.
    
    Returns:
        Dictionary with output DataFrames:
        - churn_predictions_mobile
        - churn_predictions_maxbox
        - shap_values_mobile
        - shap_values_maxbox
        - model_metrics
    """
    with PipelineLogger("M6: Churn Prediction") as pl:
        # M1 outputs in DATA_PROCESSED, M2/M3/M4 outputs in DATA_OUTPUT
        processed_dir = DATA_PROCESSED
        output_dir = output_dir or DATA_OUTPUT
        ensure_directory(output_dir)
        
        # ---------------------------------------------------------------------
        # LOAD DATA
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Loading all data sources")
        
        # M1 outputs
        client_bss = load_dataset("clean_client_bss_monthly", path=DATA_PROCESSED)
        complaints = load_dataset("clean_reclamations_monthly", path=DATA_PROCESSED)
        incidents = load_dataset("clean_incidents", path=DATA_PROCESSED)
        customer_site_map = load_dataset("clean_customer_site_mapping", path=DATA_PROCESSED)
        
        # M2/M3/M4 outputs
        qoe_scores = load_dataset("m3_overall_customer_qoe", path=DATA_OUTPUT)
        behavioral_scores = load_dataset("m4_behavioral_scores", path=DATA_OUTPUT)
        qos_scores = load_dataset("m2_site_monthly_scores", path=DATA_OUTPUT)
        
        if len(client_bss) == 0:
            logger.error("No client_bss_monthly data found!")
            return {}
        
        # ---------------------------------------------------------------------
        # MOBILE CHURN
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Preparing Mobile churn features")
        X_mob, y_mob, ids_mob = prepare_churn_features(
            client_bss, qoe_scores, behavioral_scores, qos_scores,
            complaints, incidents, customer_site_map, 'mobile'
        )
        
        if len(X_mob) > 0:
            pl.log_metric("Step", "Temporal train/test split (Mobile)")
            X_train_m, X_test_m, y_train_m, y_test_m, ids_train_m, ids_test_m = temporal_train_test_split(
                X_mob, y_mob, ids_mob, client_bss
            )
            
            pl.log_metric("Step", f"Training {model_type} model (Mobile)")
            model_mob, metrics_mob = train_churn_model(
                X_train_m, y_train_m, X_test_m, y_test_m, model_type
            )
            
            pl.log_metric("Mobile AUC", metrics_mob['auc'])
            
            # Predict on test set
            y_pred_proba_m = model_mob.predict_proba(X_test_m)[:, 1]
            
            # Create predictions DataFrame
            pred_mob = pd.DataFrame({
                CUSTOMER_ID_COL: ids_test_m,
                'prediction_date': pd.Timestamp.now(),
                'churn_probability': y_pred_proba_m,
                'model_version': f"{model_type}_v1",
                'service_type': 'mobile',
            })
            
            # SHAP values
            pl.log_metric("Step", "Computing SHAP values (Mobile)")
            shap_mob = compute_shap_values(model_mob, X_test_m)
            if len(shap_mob) > 0:
                shap_mob['service_type'] = 'mobile'
            
            # Feature importance
            fi_mob = pd.DataFrame(metrics_mob['feature_importance'])
            fi_mob['service_type'] = 'mobile'
        else:
            pred_mob = pd.DataFrame()
            shap_mob = pd.DataFrame()
            fi_mob = pd.DataFrame()
            metrics_mob = {}
        
        # ---------------------------------------------------------------------
        # MAXBOX CHURN
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Preparing Maxbox churn features")
        X_mbx, y_mbx, ids_mbx = prepare_churn_features(
            client_bss, qoe_scores, behavioral_scores, qos_scores,
            complaints, incidents, customer_site_map, 'maxbox'
        )
        
        if len(X_mbx) > 0:
            pl.log_metric("Step", "Temporal train/test split (Maxbox)")
            X_train_mb, X_test_mb, y_train_mb, y_test_mb, ids_train_mb, ids_test_mb = temporal_train_test_split(
                X_mbx, y_mbx, ids_mbx, client_bss
            )
            
            pl.log_metric("Step", f"Training {model_type} model (Maxbox)")
            model_mbx, metrics_mbx = train_churn_model(
                X_train_mb, y_train_mb, X_test_mb, y_test_mb, model_type
            )
            
            pl.log_metric("Maxbox AUC", metrics_mbx['auc'])
            
            # Predict on test set
            y_pred_proba_mb = model_mbx.predict_proba(X_test_mb)[:, 1]
            
            pred_mbx = pd.DataFrame({
                CUSTOMER_ID_COL: ids_test_mb,
                'prediction_date': pd.Timestamp.now(),
                'churn_probability': y_pred_proba_mb,
                'model_version': f"{model_type}_v1",
                'service_type': 'maxbox',
            })
            
            # SHAP values
            pl.log_metric("Step", "Computing SHAP values (Maxbox)")
            shap_mbx = compute_shap_values(model_mbx, X_test_mb)
            if len(shap_mbx) > 0:
                shap_mbx['service_type'] = 'maxbox'
            
            fi_mbx = pd.DataFrame(metrics_mbx['feature_importance'])
            fi_mbx['service_type'] = 'maxbox'
        else:
            pred_mbx = pd.DataFrame()
            shap_mbx = pd.DataFrame()
            fi_mbx = pd.DataFrame()
            metrics_mbx = {}
        
        # ---------------------------------------------------------------------
        # COMBINE RESULTS
        # ---------------------------------------------------------------------
        all_predictions = pd.concat([pred_mob, pred_mbx], ignore_index=True)
        all_shap = pd.concat([shap_mob, shap_mbx], ignore_index=True)
        all_fi = pd.concat([fi_mob, fi_mbx], ignore_index=True)
        
        metrics = {
            'mobile': metrics_mob,
            'maxbox': metrics_mbx,
            'model_type': model_type,
            'training_date': pd.Timestamp.now().isoformat(),
        }
        
        # ---------------------------------------------------------------------
        # SAVE OUTPUTS
        # ---------------------------------------------------------------------
        outputs = {
            'churn_predictions': all_predictions,
            'shap_values': all_shap,
            'feature_importance': all_fi,
        }
        
        if save_outputs:
            pl.log_metric("Step", "Saving outputs")
            for name, df in outputs.items():
                if len(df) > 0:
                    save_output(df, f"m6_{name}", output_dir, formats=EXPORT_FORMATS)
            
            # Save metrics as JSON
            save_json(metrics, "m6_model_metrics", output_dir)
            
            # Save models
            import joblib
            joblib.dump(model_mob, output_dir / "churn_model_mobile.pkl")
            joblib.dump(model_mbx, output_dir / "churn_model_maxbox.pkl")
            
            save_multiple_to_database(
                {f"m6_{k}": v for k, v in outputs.items() if len(v) > 0},
                db_type='duckdb'
            )
        
        pl.log_metric("Completed", f"Mobile AUC: {metrics_mob.get('auc', 'N/A'):.4f}, Maxbox AUC: {metrics_mbx.get('auc', 'N/A'):.4f}")
    
    return outputs


if __name__ == "__main__":
    outputs = run_m6_churn_prediction()
    print("M6 completed")
    for name, df in outputs.items():
        print(f"  {name}: {df.shape}")