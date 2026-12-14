"""
CX Pulse 2026 - Module 9: Curative Actions
Detect degraded zones below 65 threshold with recurrence tracking, recommend actions.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
from datetime import timedelta

from config.settings import (
    DATA_PROCESSED, DATA_OUTPUT, EXPORT_FORMATS, COMPRESSION,
    SITE_ID_COL, DATE_COL, GOVERNORATE_COL, DELEGATION_COL,
    NA_VALUE, ACTION_THRESHOLD, CURATIVE_CONFIG, DB_CONFIG
)
from src.utils.io import load_dataset, save_output, save_multiple_to_database
from src.utils.logging import get_logger, PipelineLogger
from src.utils.helpers import (
    ensure_directory, get_month_start, clip_score
)

logger = get_logger('m9_curative_actions')


# =============================================================================
# DEGRADATION DETECTION
# =============================================================================

def detect_degraded_zones(
    site_scores: pd.DataFrame,
    customer_base: pd.DataFrame,
    recurrence_weeks: int = 4,
    threshold: float = ACTION_THRESHOLD,
) -> pd.DataFrame:
    """
    Detect sites below threshold with recurrence tracking.
    
    Args:
        site_scores: Site-level QoS/Global scores per month.
        customer_base: Customer count per site per month.
        recurrence_weeks: Lookback window in weeks.
        threshold: Score threshold (default 65).
    
    Returns:
        DataFrame with degraded zones and recurrence info.
    """
    df = site_scores.copy()
    df = df.sort_values([SITE_ID_COL, DATE_COL])
    
    # Ensure month column
    df['month'] = pd.to_datetime(df[DATE_COL]).dt.to_period('M').dt.to_timestamp()
    
    # Determine score column
    score_cols = [c for c in df.columns if c.endswith('_score') and 'qos' not in c.lower()]
    if 'global_score' in df.columns:
        score_col = 'global_score'
    elif 'cell_qos_score' in df.columns:
        score_col = 'cell_qos_score'
    elif score_cols:
        score_col = score_cols[0]
    else:
        logger.warning("No score column found in site_scores")
        return pd.DataFrame()
    
    # Flag degraded months
    df['is_degraded'] = df[score_col] < threshold
    
    # Recurrence: consecutive degraded months
    df['degraded_streak'] = df.groupby(SITE_ID_COL)['is_degraded'].transform(
        lambda x: x.astype(int).groupby((x != x.shift()).cumsum()).cumsum()
    )
    
    # Weeks below threshold in last recurrence_weeks
    # Approximate: months * 4.33
    lookback_months = max(1, recurrence_weeks // 4)
    
    df['weeks_below_threshold'] = df.groupby(SITE_ID_COL)['is_degraded'].transform(
        lambda x: x.rolling(lookback_months, min_periods=1).sum() * 4.33
    )
    
    # Current status
    latest = df.sort_values('month').groupby(SITE_ID_COL).tail(1).copy()
    
    # Merge customer base
    if len(customer_base) > 0:
        customer_base = customer_base.copy()
        customer_base['month'] = pd.to_datetime(customer_base[DATE_COL]).dt.to_period('M').dt.to_timestamp()
        cust_latest = customer_base.sort_values('month').groupby(SITE_ID_COL).tail(1)[[SITE_ID_COL, 'customer_base']]
        latest = latest.merge(cust_latest, on=SITE_ID_COL, how='left')
    
    # Filter currently degraded
    degraded = latest[latest['is_degraded']].copy()
    
    if len(degraded) == 0:
        return pd.DataFrame()
    
    # Add severity
    degraded['severity'] = threshold - degraded[score_col]
    degraded['severity'] = degraded['severity'].clip(lower=0)
    
    # Recurrence category
    def categorize_recurrence(weeks):
        if weeks >= recurrence_weeks:
            return 'Chronic'
        elif weeks >= recurrence_weeks / 2:
            return 'Recurring'
        else:
            return 'New'
    
    degraded['recurrence_category'] = degraded['weeks_below_threshold'].apply(categorize_recurrence)
    
    return degraded


def determine_root_cause(site_scores: pd.DataFrame, site_id: str) -> str:
    """Determine dominant root cause for a site."""
    # Get latest root cause scores
    latest = site_scores[site_scores[SITE_ID_COL] == site_id].sort_values(DATE_COL).tail(1)
    
    if len(latest) == 0:
        return 'Unknown'
    
    rc_cols = [c for c in latest.columns if c.startswith('rc_') and c.endswith('_score')]
    if not rc_cols:
        return 'Unknown'
    
    scores = latest[rc_cols].iloc[0]
    max_cause = scores.idxmax()
    max_score = scores.max()
    
    if max_score < 10:
        return 'Mixed'
    
    cause_map = {
        'rc_saturation_score': 'Saturation',
        'rc_availability_score': 'Availability',
        'rc_coverage_score': 'Coverage',
    }
    
    return cause_map.get(max_cause, 'Unknown')


# =============================================================================
# ACTION RECOMMENDATION
# =============================================================================

def recommend_curative_action(
    row: pd.Series,
    action_config: Dict = None,
) -> Tuple[str, str, int]:
    """
    Recommend curative action based on root cause and severity.
    
    Returns:
        (action_type, action_description, estimated_impact_days)
    """
    action_config = action_config or CURATIVE_CONFIG
    
    root_cause = row.get('root_cause', 'Unknown')
    severity = row.get('severity', 0)
    recurrence = row.get('recurrence_category', 'New')
    qos_score = row.get('cell_qos_score', row.get('global_score', 0))
    
    # Determine action type
    if root_cause == 'Saturation' or (root_cause == 'Mixed' and qos_score < 50):
        action_type = 'capacity_expansion'
    elif root_cause == 'Coverage':
        action_type = 'coverage_improvement'
    elif root_cause == 'Availability':
        action_type = 'network_optimization'
    else:
        # Default based on severity
        if severity > 20 or recurrence == 'Chronic':
            action_type = 'network_optimization'
        else:
            action_type = 'customer_care'
    
    action_def = action_config['action_types'].get(action_type, {})
    actions = action_def.get('actions', ['Investigate and optimize'])
    estimated_days = action_def.get('estimated_impact_days', 14)
    
    # Select specific action based on context
    if action_type == 'capacity_expansion':
        if severity > 30:
            action = 'Capacity upgrade + Carrier addition'
        else:
            action = 'Parameter tuning + Sector split'
    elif action_type == 'coverage_improvement':
        if recurrence == 'Chronic':
            action = 'New site deployment'
        else:
            action = 'Antenna tilt optimization + Repeater evaluation'
    elif action_type == 'network_optimization':
        action = 'Parameter tuning + Interference analysis'
    else:
        action = 'Proactive customer outreach + Compensation offer'
    
    return action_type, action, estimated_days


def generate_curative_actions(
    degraded_zones: pd.DataFrame,
    site_scores: pd.DataFrame,
    action_config: Dict = None,
) -> pd.DataFrame:
    """
    Generate curative action recommendations for degraded zones.
    """
    action_config = action_config or CURATIVE_CONFIG
    
    results = []
    
    for _, row in degraded_zones.iterrows():
        site_id = row[SITE_ID_COL]
        
        # Determine root cause
        root_cause = determine_root_cause(site_scores, site_id)
        
        # Recommend action
        action_type, action_desc, impact_days = recommend_curative_action(
            row.assign(root_cause=root_cause), action_config
        )
        
        # Priority score
        impacted = row.get('customer_base', 0)
        severity = row.get('severity', 0)
        weeks_below = row.get('weeks_below_threshold', 0)
        
        priority = impacted * (1 + severity / 100) * (1 + weeks_below / 4)
        
        results.append({
            SITE_ID_COL: site_id,
            GOVERNORATE_COL: row.get(GOVERNORATE_COL, ''),
            DELEGATION_COL: row.get(DELEGATION_COL, ''),
            'detection_date': row[DATE_COL],
            'weeks_below_threshold': round(weeks_below, 1),
            'current_score': row.get('cell_qos_score', row.get('global_score', NA_VALUE)),
            'root_cause': root_cause,
            'recurrence_category': row.get('recurrence_category', 'New'),
            'recommended_action': action_desc,
            'action_type': action_type,
            'estimated_impact_days': impact_days,
            'impacted_customers': int(impacted) if pd.notna(impacted) else 0,
            'severity': round(severity, 1),
            'priority_score': round(priority, 1),
        })
    
    return pd.DataFrame(results)


# =============================================================================
# MAIN M9 FUNCTION
# =============================================================================

def run_m9_curative_actions(
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    save_outputs: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Run Module 9: Curative Actions.
    
    Returns:
        Dictionary with output DataFrames:
        - degraded_zones
        - curative_actions
    """
    with PipelineLogger("M9: Curative Actions") as pl:
        # M1 outputs in DATA_PROCESSED, M2/M4 outputs in DATA_OUTPUT
        output_dir = output_dir or DATA_OUTPUT
        ensure_directory(output_dir)
        
        # ---------------------------------------------------------------------
        # LOAD DATA
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Loading site scores and customer base")
        
        site_qos = load_dataset("m2_site_monthly_scores", path=DATA_OUTPUT)
        site_overall = load_dataset("m2_site_overall_scores", path=DATA_OUTPUT)
        global_scores = load_dataset("m4_global_customer_scores", path=DATA_OUTPUT)
        client_bss = load_dataset("clean_client_bss_monthly", path=DATA_PROCESSED)
        
        # Use site overall scores (all technologies combined)
        site_scores = site_overall if len(site_overall) > 0 else site_qos
        
        if len(site_scores) == 0:
            logger.error("No site scores found!")
            return {}
        
        pl.log_dataframe_info("Site scores", site_scores)
        
        # Customer base per site
        if len(client_bss) > 0:
            client_bss = client_bss.copy()
            client_bss['month'] = pd.to_datetime(client_bss[DATE_COL]).dt.to_period('M').dt.to_timestamp()
            customer_base = client_bss.groupby(['month', SITE_ID_COL])[CUSTOMER_ID_COL].nunique().reset_index()
            customer_base = customer_base.rename(columns={CUSTOMER_ID_COL: 'customer_base'})
            pl.log_dataframe_info("Customer base", customer_base)
        else:
            customer_base = pd.DataFrame()
        
        # ---------------------------------------------------------------------
        # DETECT DEGRADED ZONES
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Detecting degraded zones with recurrence")
        
        recurrence_weeks = CURATIVE_CONFIG['recurrence_weeks']
        threshold = CURATIVE_CONFIG['degradation_threshold']
        
        degraded_zones = detect_degraded_zones(
            site_scores, customer_base, recurrence_weeks, threshold
        )
        
        pl.log_metric("Degraded zones found", len(degraded_zones))
        if len(degraded_zones) > 0:
            pl.log_metric("Recurrence distribution", degraded_zones['recurrence_category'].value_counts().to_dict())
        
        # ---------------------------------------------------------------------
        # GENERATE CURATIVE ACTIONS
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Generating curative action recommendations")
        
        curative_actions = generate_curative_actions(degraded_zones, site_scores)
        
        pl.log_dataframe_info("Curative actions", curative_actions)
        
        # ---------------------------------------------------------------------
        # SAVE OUTPUTS
        # ---------------------------------------------------------------------
        outputs = {
            'degraded_zones': degraded_zones,
            'curative_actions': curative_actions,
        }
        
        if save_outputs:
            pl.log_metric("Step", "Saving outputs")
            for name, df in outputs.items():
                if len(df) > 0:
                    save_output(df, f"m9_{name}", output_dir, formats=EXPORT_FORMATS)
            
            save_multiple_to_database(
                {f"m9_{k}": v for k, v in outputs.items() if len(v) > 0},
                db_type='duckdb'
            )
        
        pl.log_metric("Completed", f"{len(curative_actions)} curative actions recommended")
    
    return outputs


if __name__ == "__main__":
    outputs = run_m9_curative_actions()
    print("M9 completed")
    for name, df in outputs.items():
        print(f"  {name}: {df.shape}")