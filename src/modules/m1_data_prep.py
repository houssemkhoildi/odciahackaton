"""
CX Pulse 2026 - Module 1: Data Preparation & Quality
Import, cleaning, joins, and data quality report generation.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional
import logging

from config.settings import (
    DATA_RAW, DATA_PROCESSED, DATA_OUTPUT,
    CUSTOMER_ID_COL, SITE_ID_COL, CELL_ID_COL, DATE_COL,
    DELEGATION_COL, GOVERNORATE_COL, TECHNOLOGY_COL,
    NA_VALUE, EXPORT_FORMATS, COMPRESSION, DB_CONFIG
)
from src.utils.io import load_dataset, save_output, save_to_database, save_multiple_to_database
from src.utils.logging import get_logger, PipelineLogger
from src.utils.validation import (
    DataQualityChecker, validate_dataframe, generate_quality_report, save_quality_report
)
from src.utils.helpers import (
    get_month_start, fill_forward_by_group, interpolate_by_group, ensure_directory
)

logger = get_logger('m1_data_prep')


# =============================================================================
# COLUMN MAPPING & STANDARDIZATION
# =============================================================================

# Expected column mappings for each dataset (handle variations in source data)
COLUMN_MAPPINGS = {
    'kpi_reseau_daily': {
        'site_id': SITE_ID_COL,
        'cell_id': CELL_ID_COL,
        'date': DATE_COL,
        'tech': TECHNOLOGY_COL,
        'technology': TECHNOLOGY_COL,
    },
    'kpi_reseau_hourly': {
        'site_id': SITE_ID_COL,
        'cell_id': CELL_ID_COL,
        'datetime': 'datetime',
        'tech': TECHNOLOGY_COL,
        'technology': TECHNOLOGY_COL,
    },
    'client_bss_monthly': {
        'customer_id': CUSTOMER_ID_COL,
        'msisdn': CUSTOMER_ID_COL,
        'month': DATE_COL,
        'date': DATE_COL,
        'site_id': SITE_ID_COL,
        'governorate': GOVERNORATE_COL,
        'delegation': DELEGATION_COL,
        'activation_date': 'activation_date',
        'status': 'status',
        'offer': 'offer_name',
        'offer_type': 'offer_type',
    },
    'smartcare_daily': {
        'customer_id': CUSTOMER_ID_COL,
        'msisdn': CUSTOMER_ID_COL,
        'date': DATE_COL,
        'service': 'service',
    },
    'reclamations_monthly': {
        'customer_id': CUSTOMER_ID_COL,
        'msisdn': CUSTOMER_ID_COL,
        'month': DATE_COL,
        'date': DATE_COL,
        'complaint_date': 'complaint_date',
        'reason': 'reason',
        'typology': 'typology',
        'family': 'family',
        'resolved': 'resolved',
    },
    'incidents': {
        'customer_id': CUSTOMER_ID_COL,
        'msisdn': CUSTOMER_ID_COL,
        'date': DATE_COL,
        'service': 'service',
        'type': 'incident_type',
        'severity': 'severity',
        'resolved': 'resolved',
    },
    'site_reference': {
        'site_id': SITE_ID_COL,
        'cell_id': CELL_ID_COL,
        'technology': TECHNOLOGY_COL,
        'delegation': DELEGATION_COL,
        'governorate': GOVERNORATE_COL,
    },
}


REQUIRED_COLUMNS = {
    'kpi_reseau_daily': [SITE_ID_COL, CELL_ID_COL, DATE_COL, TECHNOLOGY_COL],
    'kpi_reseau_hourly': [SITE_ID_COL, CELL_ID_COL, 'datetime', TECHNOLOGY_COL],
    'client_bss_monthly': [CUSTOMER_ID_COL, DATE_COL],
    'smartcare_daily': [CUSTOMER_ID_COL, DATE_COL, 'service'],
    'reclamations_monthly': [CUSTOMER_ID_COL, DATE_COL, 'typology'],
    'incidents': [CUSTOMER_ID_COL, DATE_COL, 'service'],
    'site_reference': [SITE_ID_COL, CELL_ID_COL, TECHNOLOGY_COL],
}


KEY_COLUMNS = {
    'kpi_reseau_daily': [SITE_ID_COL, CELL_ID_COL, DATE_COL, TECHNOLOGY_COL],
    'kpi_reseau_hourly': [SITE_ID_COL, CELL_ID_COL, 'datetime', TECHNOLOGY_COL],
    'client_bss_monthly': [CUSTOMER_ID_COL, DATE_COL],
    'smartcare_daily': [CUSTOMER_ID_COL, DATE_COL, 'service'],
    'reclamations_monthly': [CUSTOMER_ID_COL, DATE_COL, 'typology'],
    'incidents': [CUSTOMER_ID_COL, DATE_COL, 'service'],
    'site_reference': [SITE_ID_COL, CELL_ID_COL, TECHNOLOGY_COL],
}


# =============================================================================
# DATA LOADING & STANDARDIZATION
# =============================================================================

def standardize_columns(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Rename columns to standard names."""
    mapping = COLUMN_MAPPINGS.get(dataset_name, {})
    # Only rename columns that exist
    actual_mapping = {k: v for k, v in mapping.items() if k in df.columns}
    return df.rename(columns=actual_mapping)


def parse_dates(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Parse date columns based on dataset."""
    df = df.copy()
    
    if dataset_name == 'kpi_reseau_hourly':
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
            df[DATE_COL] = df['datetime'].dt.date
    else:
        date_cols = [c for c in df.columns if 'date' in c.lower() or c == 'month']
        for col in date_cols:
            df[col] = pd.to_datetime(df[col], errors='coerce')
    
    return df


def clean_kpi_reseau_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Clean daily network KPI data."""
    df = df.copy()
    
    # Ensure technology is standardized
    if TECHNOLOGY_COL in df.columns:
        df[TECHNOLOGY_COL] = df[TECHNOLOGY_COL].astype(str).str.upper().str.strip()
        df[TECHNOLOGY_COL] = df[TECHNOLOGY_COL].replace({
            '2G': '2G', '3G': '3G', '4G': '4G', '5G': '5G',
            'LTE': '4G', 'NR': '5G', 'UMTS': '3G', 'GSM': '2G'
        })
    
    # Numeric KPI columns - ensure numeric
    kpi_cols = [c for c in df.columns if c not in [SITE_ID_COL, CELL_ID_COL, DATE_COL, TECHNOLOGY_COL]]
    for col in kpi_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Remove rows with all NaN KPIs
    df = df.dropna(subset=kpi_cols, how='all')
    
    # Sort
    df = df.sort_values([SITE_ID_COL, CELL_ID_COL, DATE_COL, TECHNOLOGY_COL])
    
    return df


def clean_client_bss_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Clean monthly BSS customer data."""
    df = df.copy()
    
    # Standardize status
    if 'status' in df.columns:
        df['status'] = df['status'].astype(str).str.strip().str.title()
        df['status'] = df['status'].replace({
            'Actif': 'Active', 'Active': 'Active',
            'Suspendu': 'Suspended', 'Suspended': 'Suspended',
            'Resilie': 'Terminated', 'Terminated': 'Terminated', 'Closed': 'Terminated'
        })
    
    # Standardize offer_type
    if 'offer_type' in df.columns:
        df['offer_type'] = df['offer_type'].astype(str).str.strip().str.title()
        df['offer_type'] = df['offer_type'].replace({
            'Mobile': 'Mobile', 'Maxbox': 'Maxbox', 'Fixed': 'Maxbox'
        })
    
    # Numeric columns
    numeric_cols = ['voice_minutes', 'data_volume_gb', 'sms_count', 'session_count',
                    'topup_amount', 'topup_count', 'arpu', 'lifetime_days',
                    'sos_credit_amount']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Ensure lifetime_days is calculated if activation_date exists
    if 'lifetime_days' not in df.columns and 'activation_date' in df.columns and DATE_COL in df.columns:
        df['lifetime_days'] = (df[DATE_COL] - df['activation_date']).dt.days
        df['lifetime_days'] = df['lifetime_days'].clip(lower=0)
    
    # Sort
    df = df.sort_values([CUSTOMER_ID_COL, DATE_COL])
    
    return df


def clean_smartcare_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Clean daily QoE data."""
    df = df.copy()
    
    # Standardize service
    if 'service' in df.columns:
        df['service'] = df['service'].astype(str).str.lower().str.strip()
        df['service'] = df['service'].replace({
            'voice': 'voice', 'call': 'voice', 'voix': 'voice',
            'browsing': 'browsing', 'web': 'browsing', 'navigation': 'browsing', 'data': 'browsing',
            'video': 'video', 'streaming': 'video', 'youtube': 'video', 'netflix': 'video',
            'maxbox': 'maxbox', 'tv': 'maxbox', 'iptv': 'maxbox',
        })
    
    # Numeric QoE columns
    qoe_cols = [c for c in df.columns if c not in [CUSTOMER_ID_COL, DATE_COL, 'service', 'eligible_events']]
    for col in qoe_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Ensure eligible_events
    if 'eligible_events' not in df.columns:
        df['eligible_events'] = 1
    
    df = df.sort_values([CUSTOMER_ID_COL, DATE_COL, 'service'])
    
    return df


def clean_reclamations_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Clean complaints data."""
    df = df.copy()
    
    # Standardize family
    if 'family' in df.columns:
        df['family'] = df['family'].astype(str).str.strip().str.title()
    
    # Standardize resolved
    if 'resolved' in df.columns:
        df['resolved'] = df['resolved'].astype(str).str.lower().map({
            'true': True, 'false': False, '1': True, '0': False,
            'yes': True, 'no': False, 'oui': True, 'non': False
        })
    
    # Ensure resolution_days
    if 'resolution_days' not in df.columns and 'complaint_date' in df.columns:
        if DATE_COL in df.columns:
            df['resolution_days'] = (df[DATE_COL] - df['complaint_date']).dt.days
    
    df = df.sort_values([CUSTOMER_ID_COL, 'complaint_date'])
    
    return df


def clean_incidents(df: pd.DataFrame) -> pd.DataFrame:
    """Clean incidents data."""
    df = df.copy()
    
    # Standardize service
    if 'service' in df.columns:
        df['service'] = df['service'].astype(str).str.lower().str.strip()
        df['service'] = df['service'].replace({
            'voice': 'voice', 'data': 'browsing', 'video': 'video', 'maxbox': 'maxbox'
        })
    
    # Standardize severity
    if 'severity' in df.columns:
        df['severity'] = df['severity'].astype(str).str.strip().str.title()
    
    # Standardize resolved
    if 'resolved' in df.columns:
        df['resolved'] = df['resolved'].astype(str).str.lower().map({
            'true': True, 'false': False, '1': True, '0': False
        })
    
    df = df.sort_values([CUSTOMER_ID_COL, DATE_COL])
    
    return df


def clean_site_reference(df: pd.DataFrame) -> pd.DataFrame:
    """Clean site reference table."""
    df = df.copy()
    
    # Standardize technology
    if TECHNOLOGY_COL in df.columns:
        df[TECHNOLOGY_COL] = df[TECHNOLOGY_COL].astype(str).str.upper().str.strip()
    
    # Ensure geographic hierarchy
    for col in [GOVERNORATE_COL, DELEGATION_COL]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()
    
    # Remove duplicates
    df = df.drop_duplicates(subset=[SITE_ID_COL, CELL_ID_COL, TECHNOLOGY_COL])
    
    return df


CLEANING_FUNCTIONS = {
    'kpi_reseau_daily': clean_kpi_reseau_daily,
    'client_bss_monthly': clean_client_bss_monthly,
    'smartcare_daily': clean_smartcare_daily,
    'reclamations_monthly': clean_reclamations_monthly,
    'incidents': clean_incidents,
    'site_reference': clean_site_reference,
    'kpi_reseau_hourly': clean_kpi_reseau_daily,  # Similar cleaning
}


# =============================================================================
# DATA JOINS
# =============================================================================

def build_customer_site_mapping(
    client_bss: pd.DataFrame,
    site_ref: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build customer -> site -> cell -> delegation -> governorate mapping.
    Uses latest record per customer from client_bss.
    """
    # Handle empty DataFrame
    if len(client_bss) == 0 or DATE_COL not in client_bss.columns or CUSTOMER_ID_COL not in client_bss.columns:
        return pd.DataFrame()
    
    # Get latest month per customer
    latest = client_bss.sort_values(DATE_COL).groupby(CUSTOMER_ID_COL).tail(1)
    
    # Select relevant columns
    mapping_cols = [CUSTOMER_ID_COL, SITE_ID_COL, GOVERNORATE_COL, DELEGATION_COL, 'offer_type']
    available_cols = [c for c in mapping_cols if c in latest.columns]
    customer_site = latest[available_cols].copy()
    
    # If site_id missing, try to infer from site_reference (not typical, but fallback)
    if SITE_ID_COL not in customer_site.columns and SITE_ID_COL in site_ref.columns:
        logger.warning("site_id not in client_bss, cannot join to site_reference")
    
    return customer_site


def enrich_with_geography(df: pd.DataFrame, site_ref: pd.DataFrame,
                          site_col: str = SITE_ID_COL) -> pd.DataFrame:
    """Enrich DataFrame with governorate/delegation from site_reference."""
    if site_col not in df.columns:
        return df
    
    geo_cols = [site_col, GOVERNORATE_COL, DELEGATION_COL]
    available_geo = [c for c in geo_cols if c in site_ref.columns]
    
    if len(available_geo) < 3:
        logger.warning(f"Missing geography columns in site_reference: {available_geo}")
        return df
    
    geo_df = site_ref[available_geo].drop_duplicates(subset=[site_col])
    
    # Merge
    merged = df.merge(geo_df, on=site_col, how='left', suffixes=('', '_site'))
    
    # Fill missing geography from site_ref if not already present
    for col in [GOVERNORATE_COL, DELEGATION_COL]:
        site_col_name = f"{col}_site"
        if site_col_name in merged.columns:
            if col in merged.columns:
                merged[col] = merged[col].fillna(merged[site_col_name])
            else:
                merged[col] = merged[site_col_name]
            merged = merged.drop(columns=[site_col_name])
    
    return merged


# =============================================================================
# MAIN M1 FUNCTION
# =============================================================================

def run_m1_data_preparation(
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    save_outputs: bool = True,
) -> Tuple[Dict[str, pd.DataFrame], Dict]:
    """
    Run Module 1: Data Preparation & Quality.
    
    Args:
        input_dir: Directory with raw data (defaults to DATA_RAW).
        output_dir: Directory for outputs (defaults to DATA_PROCESSED).
        save_outputs: Whether to save cleaned datasets.
    
    Returns:
        Tuple of (cleaned_datasets, quality_report).
    """
    with PipelineLogger("M1: Data Preparation & Quality") as pl:
        input_dir = input_dir or DATA_RAW
        # Use DATA_PROCESSED for intermediate storage regardless of passed output_dir
        processed_dir = DATA_PROCESSED
        ensure_directory(processed_dir)
        
        # ---------------------------------------------------------------------
        # LOAD RAW DATASETS
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Loading raw datasets")
        
        parse_dates_map = {
            'kpi_reseau_daily': [DATE_COL],
            'kpi_reseau_hourly': ['datetime'],
            'client_bss_monthly': [DATE_COL, 'activation_date'],
            'smartcare_daily': [DATE_COL],
            'reclamations_monthly': [DATE_COL, 'complaint_date'],
            'incidents': [DATE_COL],
        }
        
        raw_datasets = {}
        dataset_names = [
            'kpi_reseau_daily', 'kpi_reseau_hourly', 'client_bss_monthly',
            'smartcare_daily', 'reclamations_monthly', 'incidents', 'site_reference'
        ]
        
        for name in dataset_names:
            try:
                dates_to_parse = parse_dates_map.get(name)
                df = load_dataset(name, path=input_dir / f"{name}.parquet" if (input_dir / f"{name}.parquet").exists() else None,
                                parse_dates=dates_to_parse)
                raw_datasets[name] = df
                pl.log_dataframe_info(f"Raw {name}", df)
            except FileNotFoundError:
                logger.warning(f"Dataset {name} not found, creating empty DataFrame")
                raw_datasets[name] = pd.DataFrame()
        
        # ---------------------------------------------------------------------
        # STANDARDIZE & CLEAN
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Standardizing & cleaning")
        
        cleaned = {}
        for name, df in raw_datasets.items():
            if len(df) == 0:
                cleaned[name] = df
                continue
            
            # Standardize columns
            df = standardize_columns(df, name)
            
            # Parse dates
            df = parse_dates(df, name)
            
            # Validate required columns
            req_cols = REQUIRED_COLUMNS.get(name, [])
            val_report = validate_dataframe(df, req_cols, name, KEY_COLUMNS.get(name))
            if not val_report['valid']:
                logger.error(f"Validation failed for {name}: {val_report['errors']}")
            
            # Clean
            clean_func = CLEANING_FUNCTIONS.get(name)
            if clean_func:
                df = clean_func(df)
            
            cleaned[name] = df
            pl.log_dataframe_info(f"Cleaned {name}", df)
        
        # ---------------------------------------------------------------------
        # BUILD REFERENCE TABLES & JOINS
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Building reference joins")
        
        site_ref = cleaned.get('site_reference', pd.DataFrame())
        client_bss = cleaned.get('client_bss_monthly', pd.DataFrame())
        
        # Customer -> Site mapping
        customer_site_map = build_customer_site_mapping(client_bss, site_ref)
        
        # Enrich datasets with geography
        for name in ['kpi_reseau_daily', 'kpi_reseau_hourly', 'client_bss_monthly']:
            if name in cleaned and len(cleaned[name]) > 0:
                cleaned[name] = enrich_with_geography(cleaned[name], site_ref)
        
        # Enrich smartcare with customer info (segment, offer_type, etc.)
        if 'smartcare_daily' in cleaned and len(cleaned['smartcare_daily']) > 0:
            cust_info = client_bss[[CUSTOMER_ID_COL, 'offer_type', 'status']].drop_duplicates(CUSTOMER_ID_COL)
            cleaned['smartcare_daily'] = cleaned['smartcare_daily'].merge(
                cust_info, on=CUSTOMER_ID_COL, how='left'
            )
        
        # Enrich reclamations with customer info
        if 'reclamations_monthly' in cleaned and len(cleaned['reclamations_monthly']) > 0:
            cust_info = client_bss[[CUSTOMER_ID_COL, 'offer_type', 'status', GOVERNORATE_COL, DELEGATION_COL]] \
                .drop_duplicates(CUSTOMER_ID_COL)
            cleaned['reclamations_monthly'] = cleaned['reclamations_monthly'].merge(
                cust_info, on=CUSTOMER_ID_COL, how='left'
            )
        
        # Enrich incidents with customer info
        if 'incidents' in cleaned and len(cleaned['incidents']) > 0:
            cust_info = client_bss[[CUSTOMER_ID_COL, 'offer_type', 'status']].drop_duplicates(CUSTOMER_ID_COL)
            cleaned['incidents'] = cleaned['incidents'].merge(
                cust_info, on=CUSTOMER_ID_COL, how='left'
            )
        
        # ---------------------------------------------------------------------
        # DATA QUALITY REPORT
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Generating data quality report")
        
        join_checks = [
            {'left': 'client_bss_monthly', 'right': 'site_reference', 'on': [SITE_ID_COL]},
            {'left': 'smartcare_daily', 'right': 'client_bss_monthly', 'on': [CUSTOMER_ID_COL]},
            {'left': 'reclamations_monthly', 'right': 'client_bss_monthly', 'on': [CUSTOMER_ID_COL]},
            {'left': 'incidents', 'right': 'client_bss_monthly', 'on': [CUSTOMER_ID_COL]},
            {'left': 'kpi_reseau_daily', 'right': 'site_reference', 'on': [SITE_ID_COL, CELL_ID_COL, TECHNOLOGY_COL]},
        ]
        
        quality_report = generate_quality_report(cleaned, join_checks)
        
        # Save quality report
        report_path = save_quality_report(quality_report, DATA_OUTPUT / "data_quality_report.json")
        pl.log_metric("Quality Report", report_path)
        
        # ---------------------------------------------------------------------
        # SAVE CLEANED DATASETS
        # ---------------------------------------------------------------------
        if save_outputs:
            pl.log_metric("Step", "Saving cleaned datasets")
            for name, df in cleaned.items():
                if len(df) > 0:
                    save_output(df, f"clean_{name}", processed_dir, formats=EXPORT_FORMATS)
            
            # Save customer-site mapping
            if len(customer_site_map) > 0:
                save_output(customer_site_map, "clean_customer_site_mapping", processed_dir, formats=EXPORT_FORMATS)
        
        pl.log_metric("Completed", f"{len(cleaned)} datasets cleaned")
    
    # Return as dict for orchestrator compatibility
    return {
        'cleaned_datasets': cleaned,
        'quality_report': quality_report,
        'customer_site_mapping': customer_site_map,
    }


# =============================================================================
# HELPER: Load cleaned data for downstream modules
# =============================================================================

def load_cleaned_data(module_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """Load all cleaned datasets from processed directory."""
    module_dir = module_dir or DATA_PROCESSED
    datasets = {}
    
    for name in ['kpi_reseau_daily', 'kpi_reseau_hourly', 'client_bss_monthly',
                 'smartcare_daily', 'reclamations_monthly', 'incidents', 'site_reference',
                 'customer_site_mapping']:
        try:
            datasets[name] = load_dataset(f"clean_{name}", path=module_dir)
        except FileNotFoundError:
            datasets[name] = pd.DataFrame()
    
    return datasets


if __name__ == "__main__":
    # Test run
    cleaned, report = run_m1_data_preparation()
    print("M1 completed successfully")
    print(f"Datasets: {list(cleaned.keys())}")
    print(f"Quality report keys: {report.keys()}")