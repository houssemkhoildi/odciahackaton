"""
CX Pulse 2026 - Module 3: QoE Score (/100 per customer)
Compute per-service QoE scores and overall QoE per customer.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

from config.settings import (
    DATA_PROCESSED, DATA_OUTPUT, EXPORT_FORMATS, COMPRESSION,
    CUSTOMER_ID_COL, DATE_COL, GOVERNORATE_COL, DELEGATION_COL,
    NA_VALUE, QOE_INDICATORS, QOE_SERVICE_WEIGHTS,
    MIN_ELIGIBLE_EVENTS, DB_CONFIG
)
from src.utils.io import load_dataset, save_output, save_multiple_to_database
from src.utils.logging import get_logger, PipelineLogger
from src.utils.helpers import (
    compute_service_qoe_score, compute_overall_qoe, clip_score,
    weighted_score, ensure_directory, aggregate_by_level, get_month_start
)

logger = get_logger('m3_qoe_score')


# =============================================================================
# INDICATOR MAPPING (Smartcare columns -> QOE_INDICATORS keys)
# =============================================================================

SMARTCARE_TO_QOE_MAP = {
    'voice': {
        'mos': 'mos',
        'call_setup_time': 'call_setup_time',
        'call_drop_rate': 'drop_rate',
    },
    'browsing': {
        'page_load_time': 'page_load_time',
        'browsing_success_rate': 'success_rate',
        'browsing_throughput': 'throughput',
    },
    'video': {
        'video_start_time': 'start_time',
        'rebuffer_ratio': 'rebuffer_ratio',
        'resolution_quality': 'resolution_quality',
        'video_throughput': 'throughput',
    },
    'maxbox': {
        'maxbox_startup_time': 'startup_time',
        'freeze_ratio': 'freeze_ratio',
        'bitrate': 'bitrate',
        'availability': 'availability',
    },
}


# =============================================================================
# CORE FUNCTIONS
# =============================================================================

def prepare_qoe_indicators(smartcare: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare QoE indicators from smartcare daily data.
    Maps smartcare columns to standard indicator names.
    """
    df = smartcare.copy()
    
    # Ensure service column is standardized
    if 'service' in df.columns:
        df['service'] = df['service'].astype(str).str.lower().str.strip()
    
    # Rename columns to match QOE_INDICATORS keys
    for service, mapping in SMARTCARE_TO_QOE_MAP.items():
        for sc_col, qoe_col in mapping.items():
            if sc_col in df.columns and qoe_col not in df.columns:
                df[qoe_col] = df[sc_col]
    
    # Ensure eligible_events column
    if 'eligible_events' not in df.columns:
        # Count non-null indicators per row per service
        indicator_cols = []
        for mapping in SMARTCARE_TO_QOE_MAP.values():
            indicator_cols.extend(mapping.values())
        indicator_cols = list(set(indicator_cols))
        available = [c for c in indicator_cols if c in df.columns]
        if available:
            df['eligible_events'] = df[available].notna().sum(axis=1)
        else:
            df['eligible_events'] = 1
    
    return df


def compute_daily_customer_qoe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily QoE scores per customer per service.
    """
    results = []
    
    for (cust_id, date, service), group in df.groupby([CUSTOMER_ID_COL, DATE_COL, 'service']):
        # Aggregate indicators for the day (mean)
        indicators = {}
        for indicator in QOE_INDICATORS.get(service, {}).keys():
            if indicator in group.columns:
                val = group[indicator].mean()
                if pd.notna(val):
                    indicators[indicator] = val
        
        eligible_events = int(group['eligible_events'].sum()) if 'eligible_events' in group.columns else 0
        
        # Compute service score
        score = compute_service_qoe_score(indicators, service, eligible_events)
        
        result = {
            CUSTOMER_ID_COL: cust_id,
            DATE_COL: date,
            'service': service,
            f'{service}_qoe_score': score,
            f'{service}_eligible_events': eligible_events,
        }
        # Add individual indicator values
        for ind, val in indicators.items():
            result[ind] = val
        
        results.append(result)
    
    return pd.DataFrame(results)


def compute_monthly_customer_qoe(daily_qoe: pd.DataFrame) -> pd.DataFrame:
    """
    Compute monthly QoE scores per customer per service.
    Average of daily scores weighted by eligible events.
    """
    daily_qoe = daily_qoe.copy()
    daily_qoe['month'] = pd.to_datetime(daily_qoe[DATE_COL]).dt.to_period('M').dt.to_timestamp()
    
    results = []
    
    for (cust_id, month, service), group in daily_qoe.groupby([CUSTOMER_ID_COL, 'month', 'service']):
        score_col = f'{service}_qoe_score'
        events_col = f'{service}_eligible_events'
        
        # Weighted average by eligible events
        valid = group[[score_col, events_col]].dropna()
        if len(valid) == 0:
            monthly_score = NA_VALUE
            total_events = 0
        else:
            monthly_score = np.average(valid[score_col], weights=valid[events_col])
            total_events = int(valid[events_col].sum())
        
        result = {
            CUSTOMER_ID_COL: cust_id,
            DATE_COL: month,
            'service': service,
            f'{service}_qoe_score': clip_score(monthly_score),
            f'{service}_eligible_events': total_events,
        }
        results.append(result)
    
    return pd.DataFrame(results)


def compute_overall_customer_qoe(monthly_qoe: pd.DataFrame) -> pd.DataFrame:
    """
    Compute overall QoE per customer per month (across services).
    """
    # Pivot to have service scores as columns
    score_cols = [c for c in monthly_qoe.columns if c.endswith('_qoe_score')]
    
    pivot = monthly_qoe.pivot_table(
        index=[CUSTOMER_ID_COL, DATE_COL],
        columns='service',
        values=score_cols,
        aggfunc='first'
    )
    
    # Flatten columns
    pivot.columns = [f'{col[0]}_{col[1]}' if col[1] else col[0] for col in pivot.columns]
    pivot = pivot.reset_index()
    
    # Compute overall QoE
    def calc_overall(row):
        service_scores = {}
        for service in QOE_SERVICE_WEIGHTS.keys():
            col = f'{service}_qoe_score'
            if col in row.index and pd.notna(row[col]):
                service_scores[service] = row[col]
        
        if not service_scores:
            return NA_VALUE
        
        return compute_overall_qoe(service_scores)
    
    pivot['overall_qoe_score'] = pivot.apply(calc_overall, axis=1)
    pivot['overall_qoe_score'] = pivot['overall_qoe_score'].apply(clip_score)
    
    return pivot


def enrich_with_customer_info(qoe_df: pd.DataFrame, client_bss: pd.DataFrame) -> pd.DataFrame:
    """Enrich QoE with customer geography and offer info."""
    # Get latest customer info per month
    client_bss = client_bss.copy()
    client_bss['month'] = pd.to_datetime(client_bss[DATE_COL]).dt.to_period('M').dt.to_timestamp()
    
    # Select relevant columns
    info_cols = [CUSTOMER_ID_COL, 'month', GOVERNORATE_COL, DELEGATION_COL, 'offer_type', 'offer_name', 'status']
    available = [c for c in info_cols if c in client_bss.columns]
    cust_info = client_bss[available].drop_duplicates(subset=[CUSTOMER_ID_COL, 'month'])
    
    # Merge
    qoe_df = qoe_df.copy()
    qoe_df['month'] = pd.to_datetime(qoe_df[DATE_COL]).dt.to_period('M').dt.to_timestamp()
    
    merged = qoe_df.merge(cust_info, on=[CUSTOMER_ID_COL, 'month'], how='left')
    merged = merged.drop(columns=['month'])
    
    return merged


# =============================================================================
# MAIN M3 FUNCTION
# =============================================================================

def run_m3_qoe_score(
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    save_outputs: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Run Module 3: QoE Score per customer.
    
    Returns:
        Dictionary with output DataFrames:
        - daily_customer_qoe
        - monthly_customer_qoe
        - overall_customer_qoe (with geography)
    """
    with PipelineLogger("M3: QoE Score") as pl:
        # Use DATA_PROCESSED for loading cleaned data regardless of passed input_dir
        processed_dir = DATA_PROCESSED
        output_dir = output_dir or DATA_OUTPUT
        ensure_directory(output_dir)
        
        # ---------------------------------------------------------------------
        # LOAD DATA
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Loading Smartcare QoE data")
        
        smartcare = load_dataset("clean_smartcare_daily", path=processed_dir)
        client_bss = load_dataset("clean_client_bss_monthly", path=processed_dir)
        
        if len(smartcare) == 0:
            logger.error("No smartcare_daily data found!")
            return {}
        
        pl.log_dataframe_info("smartcare_daily", smartcare)
        
        # ---------------------------------------------------------------------
        # PREPARE INDICATORS
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Preparing QoE indicators")
        smartcare = prepare_qoe_indicators(smartcare)
        
        # ---------------------------------------------------------------------
        # DAILY CUSTOMER QOE
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Computing daily QoE per customer per service")
        daily_qoe = compute_daily_customer_qoe(smartcare)
        pl.log_dataframe_info("Daily customer QoE", daily_qoe)
        
        # ---------------------------------------------------------------------
        # MONTHLY CUSTOMER QOE
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Aggregating to monthly QoE per customer per service")
        monthly_qoe = compute_monthly_customer_qoe(daily_qoe)
        pl.log_dataframe_info("Monthly customer QoE", monthly_qoe)
        
        # ---------------------------------------------------------------------
        # OVERALL CUSTOMER QOE
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Computing overall QoE per customer")
        overall_qoe = compute_overall_customer_qoe(monthly_qoe)
        pl.log_dataframe_info("Overall customer QoE", overall_qoe)
        
        # ---------------------------------------------------------------------
        # ENRICH WITH CUSTOMER INFO
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Enriching with customer geography & offer info")
        overall_qoe = enrich_with_customer_info(overall_qoe, client_bss)
        
        # ---------------------------------------------------------------------
        # AGGREGATE TO HIGHER LEVELS
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Aggregating to governorate/delegation/national")
        
        score_cols = [c for c in overall_qoe.columns if c.endswith('_qoe_score') or c == 'overall_qoe_score']
        score_cols = [c for c in score_cols if c in overall_qoe.columns]
        
        # Need to have DATE_COL for aggregation
        agg_df = overall_qoe.copy()
        
        gov_monthly = aggregate_by_level(agg_df, 'governorate', score_cols)
        del_monthly = aggregate_by_level(agg_df, 'delegation', score_cols)
        nat_monthly = aggregate_by_level(agg_df, 'national', score_cols)
        
        # ---------------------------------------------------------------------
        # SAVE OUTPUTS
        # ---------------------------------------------------------------------
        outputs = {
            'daily_customer_qoe': daily_qoe,
            'monthly_customer_qoe': monthly_qoe,
            'overall_customer_qoe': overall_qoe,
            'governorate_monthly_qoe': gov_monthly,
            'delegation_monthly_qoe': del_monthly,
            'national_monthly_qoe': nat_monthly,
        }
        
        if save_outputs:
            pl.log_metric("Step", "Saving outputs")
            for name, df in outputs.items():
                if len(df) > 0:
                    save_output(df, f"m3_{name}", output_dir, formats=EXPORT_FORMATS)
            
            save_multiple_to_database(
                {f"m3_{k}": v for k, v in outputs.items() if len(v) > 0},
                db_type='duckdb'
            )
        
        pl.log_metric("Completed", f"{len(outputs)} output tables generated")
    
    return outputs


if __name__ == "__main__":
    outputs = run_m3_qoe_score()
    print("M3 completed")
    for name, df in outputs.items():
        print(f"  {name}: {df.shape}")