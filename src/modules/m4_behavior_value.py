"""
CX Pulse 2026 - Module 4: Behavior & Value (/100) + Global Customer Score
Segment customers, compute behavioral score, combine with QoE and QoS for global score.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

from config.settings import (
    DATA_PROCESSED, DATA_OUTPUT, EXPORT_FORMATS, COMPRESSION,
    CUSTOMER_ID_COL, DATE_COL, GOVERNORATE_COL, DELEGATION_COL, SITE_ID_COL,
    NA_VALUE, GLOBAL_SCORE_WEIGHTS, RATING_THRESHOLDS, ACTION_THRESHOLD,
    SEGMENT_DEFINITIONS, BEHAVIORAL_SCORE_WEIGHTS, DB_CONFIG
)
from src.utils.io import load_dataset, save_output, save_multiple_to_database
from src.utils.logging import get_logger, PipelineLogger
from src.utils.helpers import (
    compute_trend_score, segment_customer, compute_global_score,
    rating_from_score, action_needed, clip_score, weighted_score,
    reweight_for_nan, ensure_directory, aggregate_by_level, get_month_start, months_between
)

logger = get_logger('m4_behavior_value')


# =============================================================================
# BEHAVIORAL FEATURE ENGINEERING
# =============================================================================

def compute_customer_features(client_bss: pd.DataFrame) -> pd.DataFrame:
    """
    Compute behavioral features per customer per month.
    Uses rolling windows (3M, 6M) for trend computation.
    """
    df = client_bss.copy()
    df = df.sort_values([CUSTOMER_ID_COL, DATE_COL])
    
    # Ensure month column
    df['month'] = pd.to_datetime(df[DATE_COL]).dt.to_period('M').dt.to_timestamp()
    
    # Features to compute trends for
    feature_cols = ['voice_minutes', 'data_volume_gb', 'topup_amount', 'topup_count', 'arpu']
    available_features = [c for c in feature_cols if c in df.columns]
    
    # Compute rolling averages (3-month) per customer
    for feat in available_features:
        # 3-month rolling average (excluding current month)
        df[f'{feat}_3m_avg'] = df.groupby(CUSTOMER_ID_COL)[feat].transform(
            lambda x: x.rolling(3, min_periods=1).mean().shift(1)
        )
        # 6-month rolling average
        df[f'{feat}_6m_avg'] = df.groupby(CUSTOMER_ID_COL)[feat].transform(
            lambda x: x.rolling(6, min_periods=1).mean().shift(1)
        )
    
    # Compute trend scores (current vs 3M avg)
    for feat in available_features:
        if f'{feat}_3m_avg' in df.columns:
            higher_better = feat not in ['complaint_count']  # Lower complaints is better
            df[f'{feat}_trend_score'] = df.apply(
                lambda row: compute_trend_score(
                    row[feat], row[f'{feat}_3m_avg'], higher_is_better=higher_better
                ), axis=1
            )
    
    # Usage trend (composite of voice + data)
    usage_trend_cols = [c for c in df.columns if c.endswith('_trend_score') and 
                        any(f in c for f in ['voice', 'data'])]
    if usage_trend_cols:
        df['usage_trend_score'] = df[usage_trend_cols].mean(axis=1)
    
    # Topup trend
    topup_trend_cols = [c for c in df.columns if c.endswith('_trend_score') and 'topup' in c]
    if topup_trend_cols:
        df['topup_trend_score'] = df[topup_trend_cols].mean(axis=1)
    
    # Topup drop percentage (for fragile segment)
    if 'topup_amount_3m_avg' in df.columns:
        df['topup_drop_pct'] = np.where(
            df['topup_amount_3m_avg'] > 0,
            (df['topup_amount'] - df['topup_amount_3m_avg']) / df['topup_amount_3m_avg'] * 100,
            0
        )
    
    # Usage drop percentage
    if 'data_volume_gb_3m_avg' in df.columns:
        df['usage_drop_pct'] = np.where(
            df['data_volume_gb_3m_avg'] > 0,
            (df['data_volume_gb'] - df['data_volume_gb_3m_avg']) / df['data_volume_gb_3m_avg'] * 100,
            0
        )
    
    # Topup consistency (fraction of months with topup > 0 in last 6M)
    if 'topup_count' in df.columns:
        df['topup_consistency'] = df.groupby(CUSTOMER_ID_COL)['topup_count'].transform(
            lambda x: x.rolling(6, min_periods=1).apply(lambda y: (y > 0).mean())
        ).shift(1)
    
    # SOS frequency
    if 'sos_credit_used' in df.columns:
        df['sos_frequency_pct'] = df.groupby(CUSTOMER_ID_COL)['sos_credit_used'].transform(
            lambda x: x.rolling(6, min_periods=1).mean() * 100
        ).shift(1)
    
    # Average monthly topup (for high value segment)
    if 'topup_amount' in df.columns:
        df['avg_monthly_topup'] = df.groupby(CUSTOMER_ID_COL)['topup_amount'].transform(
            lambda x: x.expanding().mean().shift(1)
        )
    
    # Average monthly usage
    if 'data_volume_gb' in df.columns:
        df['avg_monthly_usage'] = df.groupby(CUSTOMER_ID_COL)['data_volume_gb'].transform(
            lambda x: x.expanding().mean().shift(1)
        )
    
    return df


def compute_behavioral_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute behavioral score components and overall behavioral score.
    """
    df = df.copy()
    
    # Component scores (0-100)
    # 1. Usage trend score (already computed)
    if 'usage_trend_score' not in df.columns:
        df['usage_trend_score'] = NA_VALUE
    
    # 2. Topup trend score
    if 'topup_trend_score' not in df.columns:
        df['topup_trend_score'] = NA_VALUE
    
    # 3. Lifetime score (normalized: 0-100 based on tenure)
    if 'lifetime_days' in df.columns:
        # Score increases with lifetime, caps at 100 around 2 years
        df['lifetime_score'] = np.clip(df['lifetime_days'] / 730 * 100, 0, 100)
    else:
        df['lifetime_score'] = NA_VALUE
    
    # 4. SOS dependency score (inverse: lower SOS usage = higher score)
    if 'sos_frequency_pct' in df.columns:
        df['sos_dependency_score'] = np.clip(100 - df['sos_frequency_pct'] * 2, 0, 100)
    else:
        df['sos_dependency_score'] = NA_VALUE
    
    # 5. Complaint history score (will be filled from M5 output, placeholder for now)
    if 'complaint_history_score' not in df.columns:
        df['complaint_history_score'] = 100.0  # Default good, will be updated
    
    # Compute overall behavioral score
    score_cols = {
        'usage_trend': 'usage_trend_score',
        'topup_trend': 'topup_trend_score',
        'lifetime_score': 'lifetime_score',
        'sos_dependency': 'sos_dependency_score',
        'complaint_history': 'complaint_history_score',
    }
    
    def calc_behavioral(row):
        scores = {k: row[v] for k, v in score_cols.items() if v in row.index}
        return weighted_score(scores, BEHAVIORAL_SCORE_WEIGHTS)
    
    df['behavioral_score'] = df.apply(calc_behavioral, axis=1)
    df['behavioral_score'] = df['behavioral_score'].apply(clip_score)
    
    return df


def assign_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Assign customer segment based on rules."""
    df = df.copy()
    df['segment'] = df.apply(segment_customer, axis=1)
    return df


# =============================================================================
# GLOBAL SCORE COMPUTATION
# =============================================================================

def merge_scores_for_global(
    behavioral: pd.DataFrame,
    qoe: pd.DataFrame,
    qos: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge behavioral, QoE, and QoS scores for global score computation.
    """
    # Behavioral is per customer per month
    # QoE is per customer per month
    # QoS is per site per month -> need to map customer to site
    
    # Merge behavioral + QoE
    merged = behavioral.merge(
        qoe,
        on=[CUSTOMER_ID_COL, DATE_COL],
        how='left',
        suffixes=('_beh', '_qoe')
    )
    
    # QoS: site monthly scores need to be mapped to customers
    # This requires customer->site mapping (from M1)
    # For now, we'll add QoS as a separate merge step
    
    return merged


def compute_global_customer_score(
    behavioral_df: pd.DataFrame,
    qoe_df: pd.DataFrame,
    qos_df: Optional[pd.DataFrame] = None,
    customer_site_map: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Compute global customer score combining QoE, Behavioral, QoS.
    """
    # Merge behavioral + QoE
    merged = behavioral_df.merge(
        qoe_df[[CUSTOMER_ID_COL, DATE_COL, 'overall_qoe_score']],
        on=[CUSTOMER_ID_COL, DATE_COL],
        how='left'
    )
    
    # Add QoS if available
    if qos_df is not None and customer_site_map is not None:
        # Map customer to site (use latest mapping from customer_site_map)
        cust_site = customer_site_map[[CUSTOMER_ID_COL, SITE_ID_COL]].drop_duplicates()
        
        # Merge QoS to customer via site
        # QoS is per site per month
        qos_df = qos_df.copy()
        qos_df['month'] = pd.to_datetime(qos_df[DATE_COL]).dt.to_period('M').dt.to_timestamp()
        
        merged['month'] = pd.to_datetime(merged[DATE_COL]).dt.to_period('M').dt.to_timestamp()
        
        # Drop existing site_id from merged (from behavioral_df) to use latest mapping from cust_site
        if SITE_ID_COL in merged.columns:
            merged = merged.drop(columns=[SITE_ID_COL])
        
        # Merge customer -> site -> QoS
        merged = merged.merge(cust_site, on=CUSTOMER_ID_COL, how='left')
        merged = merged.merge(
            qos_df[[SITE_ID_COL, 'month', 'cell_qos_score']],
            left_on=[SITE_ID_COL, 'month'],
            right_on=[SITE_ID_COL, 'month'],
            how='left'
        )
        merged = merged.rename(columns={'cell_qos_score': 'qos_score'})
        merged = merged.drop(columns=['month', SITE_ID_COL], errors='ignore')
    
    # Ensure columns exist
    for col in ['overall_qoe_score', 'behavioral_score', 'qos_score']:
        if col not in merged.columns:
            merged[col] = NA_VALUE
    
    # Compute global score
    def calc_global(row):
        score, weights = compute_global_score(
            row.get('overall_qoe_score', NA_VALUE),
            row.get('behavioral_score', NA_VALUE),
            row.get('qos_score', NA_VALUE)
        )
        return pd.Series({'global_score': score, 'weights_used': str(weights)})
    
    global_scores = merged.apply(calc_global, axis=1)
    merged = pd.concat([merged, global_scores], axis=1)
    
    # Rating and action needed
    merged['rating'] = merged['global_score'].apply(rating_from_score)
    merged['action_needed'] = merged['global_score'].apply(action_needed)
    
    return merged


# =============================================================================
# MAIN M4 FUNCTION
# =============================================================================

def run_m4_behavior_value(
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    save_outputs: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Run Module 4: Behavior & Value + Global Customer Score.
    
    Returns:
        Dictionary with output DataFrames:
        - customer_features
        - behavioral_scores
        - customer_segments
        - global_customer_scores
        - aggregated scores by geography
    """
    with PipelineLogger("M4: Behavior & Value + Global Score") as pl:
        processed_dir = DATA_PROCESSED
        output_dir = output_dir or DATA_OUTPUT
        ensure_directory(output_dir)
        
        # ---------------------------------------------------------------------
        # LOAD DATA
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Loading client BSS, QoE, QoS data")
        
        # M1 outputs are in DATA_PROCESSED
        client_bss = load_dataset("clean_client_bss_monthly", path=DATA_PROCESSED)
        customer_site_map = load_dataset("clean_customer_site_mapping", path=DATA_PROCESSED)
        
        # M2/M3 outputs are in DATA_OUTPUT
        qoe_scores = load_dataset("m3_overall_customer_qoe", path=DATA_OUTPUT)
        qos_scores = load_dataset("m2_site_monthly_scores", path=DATA_OUTPUT)
        
        if len(client_bss) == 0:
            logger.error("No client_bss_monthly data found!")
            return {}
        
        pl.log_dataframe_info("client_bss_monthly", client_bss)
        pl.log_dataframe_info("QoE scores", qoe_scores)
        pl.log_dataframe_info("QoS scores", qos_scores)
        
        # ---------------------------------------------------------------------
        # COMPUTE BEHAVIORAL FEATURES
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Computing behavioral features & trends")
        features = compute_customer_features(client_bss)
        pl.log_dataframe_info("Customer features", features)
        
        # ---------------------------------------------------------------------
        # COMPUTE BEHAVIORAL SCORES
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Computing behavioral scores")
        behavioral = compute_behavioral_scores(features)
        pl.log_dataframe_info("Behavioral scores", behavioral)
        
        # ---------------------------------------------------------------------
        # ASSIGN SEGMENTS
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Assigning customer segments")
        behavioral = assign_segments(behavioral)
        segment_dist = behavioral['segment'].value_counts()
        pl.log_metric("Segment distribution", segment_dist.to_dict())
        
        # ---------------------------------------------------------------------
        # COMPUTE GLOBAL CUSTOMER SCORE
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Computing global customer score")
        global_scores = compute_global_customer_score(
            behavioral, qoe_scores, qos_scores, customer_site_map
        )
        pl.log_dataframe_info("Global customer scores", global_scores)
        
        # Rating distribution
        rating_dist = global_scores['rating'].value_counts()
        pl.log_metric("Rating distribution", rating_dist.to_dict())
        action_count = global_scores['action_needed'].sum()
        pl.log_metric("Customers needing action", int(action_count))
        
        # ---------------------------------------------------------------------
        # AGGREGATE TO HIGHER LEVELS
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Aggregating to geography levels")
        
        score_cols = ['behavioral_score', 'overall_qoe_score', 'qos_score', 'global_score']
        available_scores = [c for c in score_cols if c in global_scores.columns]
        
        gov_monthly = aggregate_by_level(global_scores, 'governorate', available_scores)
        del_monthly = aggregate_by_level(global_scores, 'delegation', available_scores)
        nat_monthly = aggregate_by_level(global_scores, 'national', available_scores)
        
        # ---------------------------------------------------------------------
        # SAVE OUTPUTS
        # ---------------------------------------------------------------------
        outputs = {
            'customer_features': features,
            'behavioral_scores': behavioral,
            'customer_segments': behavioral[[CUSTOMER_ID_COL, DATE_COL, 'segment', 'behavioral_score']],
            'global_customer_scores': global_scores,
            'governorate_monthly_scores': gov_monthly,
            'delegation_monthly_scores': del_monthly,
            'national_monthly_scores': nat_monthly,
        }
        
        if save_outputs:
            pl.log_metric("Step", "Saving outputs")
            for name, df in outputs.items():
                if len(df) > 0:
                    save_output(df, f"m4_{name}", output_dir, formats=EXPORT_FORMATS)
            
            save_multiple_to_database(
                {f"m4_{k}": v for k, v in outputs.items() if len(v) > 0},
                db_type='duckdb'
            )
        
        pl.log_metric("Completed", f"{len(outputs)} output tables generated")
    
    return outputs


if __name__ == "__main__":
    outputs = run_m4_behavior_value()
    print("M4 completed")
    for name, df in outputs.items():
        print(f"  {name}: {df.shape}")