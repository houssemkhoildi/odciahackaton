"""
CX Pulse 2026 - Module 10: Prioritization
Rank sites and customers for treatment based on severity, churn risk, value, recurrence.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

from config.settings import (
    DATA_PROCESSED, DATA_OUTPUT, EXPORT_FORMATS, COMPRESSION,
    CUSTOMER_ID_COL, SITE_ID_COL, DATE_COL, GOVERNORATE_COL, DELEGATION_COL,
    NA_VALUE, ACTION_THRESHOLD, PRIORITIZATION_CONFIG, DB_CONFIG
)
from src.utils.io import load_dataset, save_output, save_multiple_to_database
from src.utils.logging import get_logger, PipelineLogger
from src.utils.helpers import (
    ensure_directory, clip_score
)

logger = get_logger('m10_prioritization')


# =============================================================================
# SITE PRIORITIZATION
# =============================================================================

def compute_site_priority(
    site_scores: pd.DataFrame,
    curative_actions: pd.DataFrame,
    churn_predictions: pd.DataFrame,
    customer_base: pd.DataFrame,
    config: Dict = None,
) -> pd.DataFrame:
    """
    Compute site priority score.
    
    Formula: Priority = Impacted_Customers * Severity * (1 + Recurrence) * Churn_Risk_Factor
    """
    config = config or PRIORITIZATION_CONFIG
    site_config = config['site_priority_formula']
    
    # Get latest site scores
    latest_scores = site_scores.sort_values(DATE_COL).groupby(SITE_ID_COL).tail(1).copy()
    
    # Determine score column
    score_cols = [c for c in latest_scores.columns if c.endswith('_score')]
    score_col = 'global_score' if 'global_score' in latest_scores.columns else \
                ('cell_qos_score' if 'cell_qos_score' in latest_scores.columns else score_cols[0] if score_cols else None)
    
    if score_col is None:
        logger.warning("No score column found for site prioritization")
        return pd.DataFrame()
    
    # Severity: 65 - score (only for degraded sites)
    latest_scores['severity'] = (ACTION_THRESHOLD - latest_scores[score_col]).clip(lower=0)
    
    # Merge curative actions for recurrence info
    if len(curative_actions) > 0:
        action_latest = curative_actions.sort_values('detection_date').groupby(SITE_ID_COL).tail(1)
        action_cols = [SITE_ID_COL, 'weeks_below_threshold', 'recurrence_category', 'root_cause', 'priority_score']
        available_action = [c for c in action_cols if c in action_latest.columns]
        latest_scores = latest_scores.merge(action_latest[available_action], on=SITE_ID_COL, how='left')
    
    # Recurrence factor
    if 'weeks_below_threshold' in latest_scores.columns:
        latest_scores['recurrence_factor'] = 1 + latest_scores['weeks_below_threshold'] / 4
    else:
        latest_scores['recurrence_factor'] = 1.0
    
    # Customer base (impacted customers)
    if len(customer_base) > 0:
        cust_latest = customer_base.sort_values(DATE_COL).groupby(SITE_ID_COL).tail(1)[[SITE_ID_COL, 'customer_base']]
        latest_scores = latest_scores.merge(cust_latest, on=SITE_ID_COL, how='left')
    else:
        latest_scores['customer_base'] = 0
    
    latest_scores['impacted_customers'] = latest_scores['customer_base'].fillna(0)
    
    # Churn risk factor (average churn probability of customers on this site)
    if len(churn_predictions) > 0:
        # Need customer->site mapping; simplified: use overall average
        avg_churn_risk = churn_predictions['churn_probability'].mean()
        latest_scores['churn_risk_factor'] = 1 + avg_churn_risk * site_config.get('churn_risk_weight', 1.0)
    else:
        latest_scores['churn_risk_factor'] = 1.0
    
    # Compute priority
    latest_scores['priority_score'] = (
        latest_scores['impacted_customers'] * site_config['impacted_customers_weight'] *
        latest_scores['severity'] * site_config['severity_weight'] *
        latest_scores['recurrence_factor'] * site_config['recurrence_weight'] *
        latest_scores['churn_risk_factor']
    )
    
    # Rank
    latest_scores = latest_scores.sort_values('priority_score', ascending=False).reset_index(drop=True)
    latest_scores['rank'] = range(1, len(latest_scores) + 1)
    
    # Add recommended action from curative actions
    if 'recommended_action' in curative_actions.columns:
        action_map = curative_actions.drop_duplicates(SITE_ID_COL).set_index(SITE_ID_COL)['recommended_action']
        latest_scores['recommended_action'] = latest_scores[SITE_ID_COL].map(action_map)
    else:
        latest_scores['recommended_action'] = 'Investigate and optimize'
    
    # Select output columns
    output_cols = [
        SITE_ID_COL, GOVERNORATE_COL, DELEGATION_COL,
        'rank', 'priority_score', 'severity', 'recurrence_factor',
        'impacted_customers', 'churn_risk_factor', 'recommended_action',
        score_col, 'root_cause'
    ]
    available_output = [c for c in output_cols if c in latest_scores.columns]
    
    return latest_scores[available_output]


# =============================================================================
# CUSTOMER PRIORITIZATION
# =============================================================================

def compute_customer_priority(
    global_scores: pd.DataFrame,
    churn_predictions: pd.DataFrame,
    client_bss: pd.DataFrame,
    complaints: pd.DataFrame,
    config: Dict = None,
) -> pd.DataFrame:
    """
    Compute customer priority score.
    
    Formula: Priority = Severity * Churn_Prob * Customer_Value * (1 + Recurrence)
    """
    config = config or PRIORITIZATION_CONFIG
    cust_config = config['customer_priority_formula']
    
    # Get latest global scores per customer
    latest_scores = global_scores.sort_values(DATE_COL).groupby(CUSTOMER_ID_COL).tail(1).copy()
    
    # Severity: 65 - global_score
    latest_scores['severity'] = (ACTION_THRESHOLD - latest_scores['global_score']).clip(lower=0)
    
    # Merge churn predictions
    if len(churn_predictions) > 0:
        churn_latest = churn_predictions.sort_values('prediction_date').groupby(CUSTOMER_ID_COL).tail(1)[[CUSTOMER_ID_COL, 'churn_probability']]
        latest_scores = latest_scores.merge(churn_latest, on=CUSTOMER_ID_COL, how='left')
    else:
        latest_scores['churn_probability'] = 0
    
    latest_scores['churn_probability'] = latest_scores['churn_probability'].fillna(0)
    
    # Customer value (normalized ARPU)
    if len(client_bss) > 0:
        client_bss = client_bss.copy()
        client_bss['month'] = pd.to_datetime(client_bss[DATE_COL]).dt.to_period('M').dt.to_timestamp()
        arpu_latest = client_bss.sort_values('month').groupby(CUSTOMER_ID_COL).tail(1)[[CUSTOMER_ID_COL, 'arpu']]
        
        # Normalize ARPU to 0-1 scale
        if len(arpu_latest) > 0 and arpu_latest['arpu'].max() > 0:
            arpu_latest['customer_value'] = arpu_latest['arpu'] / arpu_latest['arpu'].max()
        else:
            arpu_latest['customer_value'] = 0.5
        
        latest_scores = latest_scores.merge(arpu_latest[[CUSTOMER_ID_COL, 'customer_value']], on=CUSTOMER_ID_COL, how='left')
    else:
        latest_scores['customer_value'] = 0.5
    
    latest_scores['customer_value'] = latest_scores['customer_value'].fillna(0.5)
    
    # Recurrence (complaint history)
    if len(complaints) > 0:
        complaints = complaints.copy()
        complaints['month'] = pd.to_datetime(complaints[DATE_COL]).dt.to_period('M').dt.to_timestamp()
        
        # Count recurring complaints per customer in last 4 months
        max_month = complaints['month'].max()
        recent_complaints = complaints[complaints['month'] >= max_month - pd.DateOffset(months=4)]
        
        recur_count = recent_complaints.groupby(CUSTOMER_ID_COL).apply(
            lambda x: x.sort_values('month').groupby('typology')['month'].apply(
                lambda y: (y.diff().dt.days <= 35).sum()
            ).sum()
        ).reset_index(name='recurrence_count')
        
        latest_scores = latest_scores.merge(recur_count, on=CUSTOMER_ID_COL, how='left')
    else:
        latest_scores['recurrence_count'] = 0
    
    latest_scores['recurrence_count'] = latest_scores['recurrence_count'].fillna(0)
    latest_scores['recurrence_factor'] = 1 + latest_scores['recurrence_count'] * cust_config.get('recurrence_weight', 1.0) / 10
    
    # Compute priority
    latest_scores['priority_score'] = (
        latest_scores['severity'] * cust_config['severity_weight'] *
        latest_scores['churn_probability'] * cust_config['churn_probability_weight'] *
        latest_scores['customer_value'] * cust_config['customer_value_weight'] *
        latest_scores['recurrence_factor']
    )
    
    # Rank
    latest_scores = latest_scores.sort_values('priority_score', ascending=False).reset_index(drop=True)
    latest_scores['rank'] = range(1, len(latest_scores) + 1)
    
    # Recommended action based on profile
    def recommend_customer_action(row):
        if row['churn_probability'] > 0.7:
            return 'Urgent retention offer + dedicated support'
        elif row['severity'] > 20:
            return 'Technical investigation + compensation'
        elif row['recurrence_count'] > 2:
            return 'Root cause resolution + follow-up'
        else:
            return 'Proactive care call'
    
    latest_scores['recommended_action'] = latest_scores.apply(recommend_customer_action, axis=1)
    
    # Select output columns
    output_cols = [
        CUSTOMER_ID_COL, GOVERNORATE_COL, DELEGATION_COL,
        'rank', 'priority_score', 'severity', 'churn_probability',
        'customer_value', 'recurrence_count', 'recommended_action',
        'global_score', 'rating', 'segment'
    ]
    available_output = [c for c in output_cols if c in latest_scores.columns]
    
    return latest_scores[available_output]


# =============================================================================
# MAIN M10 FUNCTION
# =============================================================================

def run_m10_prioritization(
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    save_outputs: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Run Module 10: Prioritization.
    
    Returns:
        Dictionary with output DataFrames:
        - site_priority
        - customer_priority
        - top_sites
        - top_customers
    """
    with PipelineLogger("M10: Prioritization") as pl:
        # M1 outputs in DATA_PROCESSED, M2/M4/M6/M9 outputs in DATA_OUTPUT
        output_dir = output_dir or DATA_OUTPUT
        ensure_directory(output_dir)
        
        # ---------------------------------------------------------------------
        # LOAD DATA
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Loading scores, predictions, and base data")
        
        site_scores = load_dataset("m2_site_overall_scores", path=DATA_OUTPUT)
        if len(site_scores) == 0:
            site_scores = load_dataset("m2_site_monthly_scores", path=DATA_OUTPUT)
        
        global_scores = load_dataset("m4_global_customer_scores", path=DATA_OUTPUT)
        churn_predictions = load_dataset("m6_churn_predictions", path=DATA_OUTPUT)
        curative_actions = load_dataset("m9_curative_actions", path=DATA_OUTPUT)
        client_bss = load_dataset("clean_client_bss_monthly", path=DATA_PROCESSED)
        complaints = load_dataset("clean_reclamations_monthly", path=DATA_PROCESSED)
        
        if len(global_scores) == 0:
            logger.error("No global customer scores found!")
            return {}
        
        pl.log_dataframe_info("Site scores", site_scores)
        pl.log_dataframe_info("Global scores", global_scores)
        pl.log_dataframe_info("Churn predictions", churn_predictions)
        
        # ---------------------------------------------------------------------
        # CUSTOMER BASE PER SITE
        # ---------------------------------------------------------------------
        customer_base = pd.DataFrame()
        if len(client_bss) > 0:
            client_bss = client_bss.copy()
            client_bss['month'] = pd.to_datetime(client_bss[DATE_COL]).dt.to_period('M').dt.to_timestamp()
            customer_base = client_bss.groupby(['month', SITE_ID_COL])[CUSTOMER_ID_COL].nunique().reset_index()
            customer_base = customer_base.rename(columns={CUSTOMER_ID_COL: 'customer_base'})
        
        # ---------------------------------------------------------------------
        # SITE PRIORITIZATION
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Computing site priorities")
        
        site_priority = compute_site_priority(
            site_scores, curative_actions, churn_predictions, customer_base
        )
        
        pl.log_dataframe_info("Site priority", site_priority)
        
        # Top N sites
        top_n_sites = PRIORITIZATION_CONFIG['top_n_sites']
        top_sites = site_priority.head(top_n_sites).copy()
        pl.log_metric(f"Top {top_n_sites} sites", top_sites[SITE_ID_COL].tolist())
        
        # ---------------------------------------------------------------------
        # CUSTOMER PRIORITIZATION
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Computing customer priorities")
        
        customer_priority = compute_customer_priority(
            global_scores, churn_predictions, client_bss, complaints
        )
        
        pl.log_dataframe_info("Customer priority", customer_priority)
        
        # Top N customers
        top_n_customers = PRIORITIZATION_CONFIG['top_n_customers']
        top_customers = customer_priority.head(top_n_customers).copy()
        pl.log_metric(f"Top {top_n_customers} customers", top_customers[CUSTOMER_ID_COL].tolist()[:10])
        
        # ---------------------------------------------------------------------
        # SAVE OUTPUTS
        # ---------------------------------------------------------------------
        outputs = {
            'site_priority': site_priority,
            'customer_priority': customer_priority,
            'top_sites': top_sites,
            'top_customers': top_customers,
        }
        
        if save_outputs:
            pl.log_metric("Step", "Saving outputs")
            for name, df in outputs.items():
                if len(df) > 0:
                    save_output(df, f"m10_{name}", output_dir, formats=EXPORT_FORMATS)
            
            save_multiple_to_database(
                {f"m10_{k}": v for k, v in outputs.items() if len(v) > 0},
                db_type='duckdb'
            )
        
        pl.log_metric("Completed", f"Ranked {len(site_priority)} sites, {len(customer_priority)} customers")
    
    return outputs


if __name__ == "__main__":
    outputs = run_m10_prioritization()
    print("M10 completed")
    for name, df in outputs.items():
        print(f"  {name}: {df.shape}")