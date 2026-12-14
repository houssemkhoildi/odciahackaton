"""
CX Pulse 2026 - Module 5: Complaints Analysis
Aggregate by family, rate per 1000, detect multi-complainants and recurring/unresolved.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

from config.settings import (
    DATA_PROCESSED, DATA_OUTPUT, EXPORT_FORMATS, COMPRESSION,
    CUSTOMER_ID_COL, DATE_COL, GOVERNORATE_COL, DELEGATION_COL, SITE_ID_COL,
    NA_VALUE, COMPLAINT_FAMILIES, MULTI_COMPLAINANT_THRESHOLD, RECURRENCE_MONTHS,
    DB_CONFIG
)
from src.utils.io import load_dataset, save_output, save_multiple_to_database
from src.utils.logging import get_logger, PipelineLogger
from src.utils.helpers import (
    ensure_directory, aggregate_by_level, get_month_start
)

logger = get_logger('m5_complaints')


# =============================================================================
# COMPLAINT FAMILY CLASSIFICATION
# =============================================================================

def classify_complaint_family(typology: str, reason: str = "") -> str:
    """
    Classify complaint into family: Technical, Commercial, Cancellation.
    """
    text = f"{typology} {reason}".lower()
    
    for family, keywords in COMPLAINT_FAMILIES.items():
        for kw in keywords:
            if kw.lower() in text:
                return family
    
    # Default classification based on common patterns
    if any(kw in text for kw in ['cancel', 'resili', 'port', 'unsub']):
        return 'Cancellation'
    elif any(kw in text for kw in ['bill', 'factur', 'charge', 'promo', 'topup', 'recharge']):
        return 'Commercial'
    else:
        return 'Technical'


def enrich_complaints_with_family(df: pd.DataFrame) -> pd.DataFrame:
    """Add family column to complaints."""
    df = df.copy()
    
    if 'family' not in df.columns:
        df['family'] = df.apply(
            lambda row: classify_complaint_family(
                row.get('typology', ''), row.get('reason', '')
            ), axis=1
        )
    
    # Ensure month column
    if 'month' not in df.columns and DATE_COL in df.columns:
        df['month'] = pd.to_datetime(df[DATE_COL]).dt.to_period('M').dt.to_timestamp()
    
    return df


# =============================================================================
# MULTI-COMPLAINANT DETECTION
# =============================================================================

def detect_multi_complainants(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect multi-complainants: >= 3 calls for same complaint type within same month.
    Returns flags per (customer, month, typology).
    """
    df = df.copy()
    
    # Count complaints per customer per month per typology
    complaint_counts = df.groupby([
        CUSTOMER_ID_COL, 'month', 'typology'
    ]).size().reset_index(name='complaint_count')
    
    # Flag multi-complainants (per customer, month, typology)
    complaint_counts['is_multi_complainant'] = (
        complaint_counts['complaint_count'] >= MULTI_COMPLAINANT_THRESHOLD
    )
    
    # Keep typology dimension - we need it for merging later
    multi_flags = complaint_counts[complaint_counts['is_multi_complainant']].copy()
    multi_flags['multi_complainant_flag'] = True
    
    return multi_flags


# =============================================================================
# RECURRING/UNRESOLVED COMPLAINTS
# =============================================================================

def detect_recurring_complaints(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect recurring complaints: same typology 2+ consecutive months.
    Also detect unresolved: complaint not resolved and customer calls back.
    """
    df = df.copy()
    
    # Sort by customer, typology, month
    df = df.sort_values([CUSTOMER_ID_COL, 'typology', 'month'])
    
    # Check for consecutive months with same typology
    df['prev_month'] = df.groupby([CUSTOMER_ID_COL, 'typology'])['month'].shift(1)
    df['month_diff'] = (df['month'] - df['prev_month']).dt.days
    
    # Consecutive months (approx 28-31 days)
    df['is_recurring'] = (df['month_diff'] <= 35) & (df['month_diff'] >= 25)
    
    # Recurring flag per customer-month-typology
    recurring = df[df['is_recurring']].groupby([CUSTOMER_ID_COL, 'month', 'typology']).size() \
        .reset_index(name='recurrence_count')
    recurring['is_recurring_complaint'] = True
    
    # Unresolved: complaint not resolved AND customer calls back for same typology
    if 'resolved' in df.columns:
        unresolved = df[~df['resolved']].copy()
        # Check if same customer has same typology in next month
        unresolved['next_month'] = unresolved.groupby([CUSTOMER_ID_COL, 'typology'])['month'].shift(-1)
        unresolved['next_month_diff'] = (unresolved['next_month'] - unresolved['month']).dt.days
        unresolved['is_unresolved_recurring'] = (unresolved['next_month_diff'] <= 35) & (unresolved['next_month_diff'] >= 25)
        
        unresolved_flags = unresolved[unresolved['is_unresolved_recurring']] \
            .groupby([CUSTOMER_ID_COL, 'month', 'typology']).size() \
            .reset_index(name='unresolved_recurrence_count')
        unresolved_flags['is_unresolved_recurring'] = True
    else:
        unresolved_flags = pd.DataFrame(columns=[CUSTOMER_ID_COL, 'month', 'typology', 'is_unresolved_recurring'])
    
    return recurring, unresolved_flags


# =============================================================================
# AGGREGATION FUNCTIONS
# =============================================================================

def aggregate_complaints_by_geography(
    df: pd.DataFrame,
    multi_flags: pd.DataFrame,
    recurring_flags: pd.DataFrame,
    unresolved_flags: pd.DataFrame,
    customer_base: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """
    Aggregate complaints by geography level with rates per 1000 customers.
    """
    df = enrich_complaints_with_family(df)
    
    # Customer base per geography per month (for rate calculation)
    customer_base = customer_base.copy()
    customer_base['month'] = pd.to_datetime(customer_base[DATE_COL]).dt.to_period('M').dt.to_timestamp()
    
    geo_cols = [GOVERNORATE_COL, DELEGATION_COL, SITE_ID_COL]
    available_geo = [c for c in geo_cols if c in df.columns]
    
    # Merge flags into main df
    df = df.merge(multi_flags, on=[CUSTOMER_ID_COL, 'month', 'typology'], how='left')
    df['multi_complainant_flag'] = df['multi_complainant_flag'].fillna(False)
    
    df = df.merge(recurring_flags, on=[CUSTOMER_ID_COL, 'month', 'typology'], how='left')
    df['is_recurring_complaint'] = df['is_recurring_complaint'].fillna(False)
    
    if len(unresolved_flags) > 0:
        df = df.merge(unresolved_flags, on=[CUSTOMER_ID_COL, 'month', 'typology'], how='left')
        df['is_unresolved_recurring'] = df['is_unresolved_recurring'].fillna(False)
    else:
        df['is_unresolved_recurring'] = False
    
    results = {}
    
    for level in ['national', 'governorate', 'delegation', 'site']:
        if level == 'national':
            group_cols = ['month', 'family']
        elif level == 'governorate':
            group_cols = ['month', GOVERNORATE_COL, 'family']
        elif level == 'delegation':
            group_cols = ['month', GOVERNORATE_COL, DELEGATION_COL, 'family']
        else:  # site
            group_cols = ['month', GOVERNORATE_COL, DELEGATION_COL, SITE_ID_COL, 'family']
        
        # Check if all group columns exist
        if not all(c in df.columns for c in group_cols):
            continue
        
        # Aggregate complaints
        agg = df.groupby(group_cols).agg(
            complaint_count=('typology', 'count'),
            multi_complainant_count=('multi_complainant_flag', 'sum'),
            recurring_complaint_count=('is_recurring_complaint', 'sum'),
            unresolved_recurring_count=('is_unresolved_recurring', 'sum'),
            resolved_count=('resolved', 'sum') if 'resolved' in df.columns else ('typology', 'count'),
        ).reset_index()
        
        # Customer base for rate per 1000
        if level == 'national':
            base_cols = ['month']
        elif level == 'governorate':
            base_cols = ['month', GOVERNORATE_COL]
        elif level == 'delegation':
            base_cols = ['month', GOVERNORATE_COL, DELEGATION_COL]
        else:
            base_cols = ['month', GOVERNORATE_COL, DELEGATION_COL, SITE_ID_COL]
        
        available_base = [c for c in base_cols if c in customer_base.columns]
        if len(available_base) == len(base_cols):
            cust_counts = customer_base.groupby(available_base)[CUSTOMER_ID_COL].nunique().reset_index()
            cust_counts = cust_counts.rename(columns={CUSTOMER_ID_COL: 'customer_base'})
            
            agg = agg.merge(cust_counts, on=available_base, how='left')
            agg['rate_per_1000'] = np.where(
                agg['customer_base'] > 0,
                agg['complaint_count'] / agg['customer_base'] * 1000,
                0
            )
            agg['unresolved_rate'] = np.where(
                agg['complaint_count'] > 0,
                agg['unresolved_recurring_count'] / agg['complaint_count'] * 100,
                0
            )
        else:
            agg['rate_per_1000'] = NA_VALUE
            agg['unresolved_rate'] = NA_VALUE
        
        results[level] = agg
    
    return results


def aggregate_customer_complaints(
    df: pd.DataFrame,
    multi_flags: pd.DataFrame,
    recurring_flags: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate complaint metrics per customer per month.
    """
    df = enrich_complaints_with_family(df)
    
    # Merge flags
    df = df.merge(multi_flags, on=[CUSTOMER_ID_COL, 'month', 'typology'], how='left')
    df['multi_complainant_flag'] = df['multi_complainant_flag'].fillna(False)
    
    df = df.merge(recurring_flags, on=[CUSTOMER_ID_COL, 'month', 'typology'], how='left')
    df['is_recurring_complaint'] = df['is_recurring_complaint'].fillna(False)
    
    # Per customer per month
    cust_agg = df.groupby([CUSTOMER_ID_COL, 'month']).agg(
        total_complaints=('typology', 'count'),
        technical_complaints=('family', lambda x: (x == 'Technical').sum()),
        commercial_complaints=('family', lambda x: (x == 'Commercial').sum()),
        cancellation_complaints=('family', lambda x: (x == 'Cancellation').sum()),
        multi_complainant_incidents=('multi_complainant_flag', 'sum'),
        recurring_complaints=('is_recurring_complaint', 'sum'),
        resolved_rate=('resolved', 'mean') if 'resolved' in df.columns else ('typology', lambda x: 0),
    ).reset_index()
    
    # Multi-complainant flag (any typology with >=3 in month)
    cust_agg['is_multi_complainant'] = cust_agg['multi_complainant_incidents'] > 0
    
    return cust_agg


# =============================================================================
# MAIN M5 FUNCTION
# =============================================================================

def run_m5_complaints_analysis(
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    save_outputs: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Run Module 5: Complaints Analysis.
    
    Returns:
        Dictionary with output DataFrames:
        - complaints_enriched
        - multi_complainants
        - recurring_complaints
        - unresolved_complaints
        - customer_complaint_summary
        - geography_aggregations (national, governorate, delegation, site)
    """
    with PipelineLogger("M5: Complaints Analysis") as pl:
        # Use DATA_PROCESSED for loading cleaned data regardless of passed input_dir
        processed_dir = DATA_PROCESSED
        output_dir = output_dir or DATA_OUTPUT
        ensure_directory(output_dir)
        
        # ---------------------------------------------------------------------
        # LOAD DATA
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Loading complaints & customer data")
        
        complaints = load_dataset("clean_reclamations_monthly", path=DATA_PROCESSED)
        client_bss = load_dataset("clean_client_bss_monthly", path=DATA_PROCESSED)
        
        if len(complaints) == 0:
            logger.error("No reclamations_monthly data found!")
            return {}
        
        pl.log_dataframe_info("Complaints", complaints)
        
        # ---------------------------------------------------------------------
        # ENRICH & CLASSIFY
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Classifying complaint families")
        complaints = enrich_complaints_with_family(complaints)
        
        # ---------------------------------------------------------------------
        # DETECT MULTI-COMPLAINANTS
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Detecting multi-complainants")
        multi_flags = detect_multi_complainants(complaints)
        pl.log_metric("Multi-complainant incidents", len(multi_flags))
        
        # ---------------------------------------------------------------------
        # DETECT RECURRING & UNRESOLVED
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Detecting recurring & unresolved complaints")
        recurring_flags, unresolved_flags = detect_recurring_complaints(complaints)
        pl.log_metric("Recurring complaints", len(recurring_flags))
        pl.log_metric("Unresolved recurring", len(unresolved_flags))
        
        # ---------------------------------------------------------------------
        # AGGREGATE BY GEOGRAPHY
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Aggregating by geography")
        geo_aggs = aggregate_complaints_by_geography(
            complaints, multi_flags, recurring_flags, unresolved_flags, client_bss
        )
        
        # ---------------------------------------------------------------------
        # AGGREGATE PER CUSTOMER
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Aggregating per customer")
        customer_complaints = aggregate_customer_complaints(
            complaints, multi_flags, recurring_flags
        )
        pl.log_dataframe_info("Customer complaint summary", customer_complaints)
        
        # ---------------------------------------------------------------------
        # SAVE OUTPUTS
        # ---------------------------------------------------------------------
        outputs = {
            'complaints_enriched': complaints,
            'multi_complainants': multi_flags,
            'recurring_complaints': recurring_flags,
            'unresolved_complaints': unresolved_flags,
            'customer_complaint_summary': customer_complaints,
        }
        
        # Add geography aggregations
        for level, df in geo_aggs.items():
            outputs[f'{level}_complaints'] = df
        
        if save_outputs:
            pl.log_metric("Step", "Saving outputs")
            for name, df in outputs.items():
                if len(df) > 0:
                    save_output(df, f"m5_{name}", output_dir, formats=EXPORT_FORMATS)
            
            save_multiple_to_database(
                {f"m5_{k}": v for k, v in outputs.items() if len(v) > 0},
                db_type='duckdb'
            )
        
        pl.log_metric("Completed", f"{len(outputs)} output tables generated")
    
    return outputs


if __name__ == "__main__":
    outputs = run_m5_complaints_analysis()
    print("M5 completed")
    for name, df in outputs.items():
        print(f"  {name}: {df.shape}")