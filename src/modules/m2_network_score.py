"""
CX Pulse 2026 - Module 2: Network Score (QoS /100)
Classify KPIs, compute site score, identify root cause.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

from config.settings import (
    DATA_PROCESSED, DATA_OUTPUT, EXPORT_FORMATS, COMPRESSION,
    SITE_ID_COL, CELL_ID_COL, DATE_COL, TECHNOLOGY_COL,
    GOVERNORATE_COL, DELEGATION_COL, NA_VALUE,
    KPI_THRESHOLDS, KPI_WEIGHTS, KPI_ROOT_CAUSE_MAP,
    ROOT_CAUSE_WEIGHTS, DB_CONFIG
)
from src.utils.io import load_dataset, save_output, save_to_database, save_multiple_to_database
from src.utils.logging import get_logger, PipelineLogger
from src.utils.helpers import (
    classify_kpi, kpi_to_score, compute_root_cause, clip_score, weighted_score,
    ensure_directory, aggregate_by_level
)

logger = get_logger('m2_network_score')


# =============================================================================
# KPI LIST PER TECHNOLOGY
# =============================================================================

KPI_COLUMNS = {
    '2G': ['cssr', 'drop_rate', 'ho_sr', 'cell_availability'],
    '3G': ['cssr', 'rrc_sr', 'drop_rate', 'ho_sr', 'cell_availability'],
    '4G': ['cssr', 'rrc_sr', 'erab_sr', 'drop_rate', 'ho_sr',
           'dl_throughput', 'prb_util_dl', 'rsrp', 'rsrq', 'latency'],
    '5G': ['rrc_sr', 'erab_sr', 'drop_rate', 'ho_sr',
           'dl_throughput', 'prb_util_dl', 'rsrp', 'rsrq', 'latency', 'sinr'],
}


# =============================================================================
# CORE SCORING FUNCTIONS
# =============================================================================

def classify_all_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add classification columns for each KPI.
    Creates {kpi}_class columns with values: Good/Degraded/Bad/Not Evaluated.
    """
    df = df.copy()
    
    for tech in ['2G', '3G', '4G', '5G']:
        tech_mask = df[TECHNOLOGY_COL] == tech
        if not tech_mask.any():
            continue
        
        kpis = KPI_COLUMNS.get(tech, [])
        for kpi in kpis:
            if kpi not in df.columns:
                continue
            
            class_col = f"{kpi}_class"
            df.loc[tech_mask, class_col] = df.loc[tech_mask, kpi].apply(
                lambda x: classify_kpi(x, kpi, tech)
            )
    
    return df


def score_all_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add score columns for each KPI (0-100).
    Creates {kpi}_score columns.
    """
    df = df.copy()
    
    for tech in ['2G', '3G', '4G', '5G']:
        tech_mask = df[TECHNOLOGY_COL] == tech
        if not tech_mask.any():
            continue
        
        kpis = KPI_COLUMNS.get(tech, [])
        for kpi in kpis:
            if kpi not in df.columns:
                continue
            
            score_col = f"{kpi}_score"
            df.loc[tech_mask, score_col] = df.loc[tech_mask, kpi].apply(
                lambda x: kpi_to_score(x, kpi, tech)
            )
    
    return df


def compute_cell_qos_score(row: pd.Series) -> Tuple[float, Dict[str, float], str, Dict[str, float]]:
    """
    Compute QoS score for a single cell-row.
    
    Returns:
        (site_qos_score, kpi_scores_dict, root_cause, root_cause_scores)
    """
    tech = row[TECHNOLOGY_COL]
    kpis = KPI_COLUMNS.get(tech, [])
    weights = KPI_WEIGHTS.get(tech, {})
    
    # Collect KPI scores and classifications
    kpi_scores = {}
    kpi_classifications = {}
    
    for kpi in kpis:
        score_col = f"{kpi}_score"
        class_col = f"{kpi}_class"
        
        if score_col in row.index and pd.notna(row[score_col]):
            kpi_scores[kpi] = row[score_col]
        if class_col in row.index and pd.notna(row[class_col]):
            kpi_classifications[kpi] = row[class_col]
    
    if not kpi_scores:
        return NA_VALUE, {}, 'Not Evaluated', {c: 0.0 for c in ROOT_CAUSE_WEIGHTS}
    
    # Weighted QoS score
    qos_score = weighted_score(kpi_scores, weights)
    
    # Root cause
    root_cause, cause_scores = compute_root_cause(kpi_classifications, weights, tech)
    
    return qos_score, kpi_scores, root_cause, cause_scores


def compute_site_daily_qos(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily QoS score per site (aggregating cells).
    """
    # Compute per cell
    results = []
    
    for idx, row in df.iterrows():
        qos_score, kpi_scores, root_cause, cause_scores = compute_cell_qos_score(row)
        
        result = {
            SITE_ID_COL: row[SITE_ID_COL],
            CELL_ID_COL: row[CELL_ID_COL],
            DATE_COL: row[DATE_COL],
            TECHNOLOGY_COL: row[TECHNOLOGY_COL],
            'cell_qos_score': qos_score,
            'root_cause': root_cause,
        }
        # Add KPI scores
        for kpi, score in kpi_scores.items():
            result[f"{kpi}_score"] = score
        # Add root cause scores
        for cause, score in cause_scores.items():
            result[f"rc_{cause.lower()}_score"] = score
        
        # Preserve geography columns if present
        if GOVERNORATE_COL in row.index:
            result[GOVERNORATE_COL] = row[GOVERNORATE_COL]
        if DELEGATION_COL in row.index:
            result[DELEGATION_COL] = row[DELEGATION_COL]
        
        results.append(result)
    
    cell_scores = pd.DataFrame(results)
    
    # Aggregate to site level (average across cells, weighted by traffic if available)
    group_cols = [SITE_ID_COL, DATE_COL, TECHNOLOGY_COL]
    # Include geography columns if present
    if GOVERNORATE_COL in cell_scores.columns:
        group_cols.append(GOVERNORATE_COL)
    if DELEGATION_COL in cell_scores.columns:
        group_cols.append(DELEGATION_COL)
    
    # Weight by traffic_erlang if available, else simple mean
    if 'traffic_erlang' in cell_scores.columns:
        # Weighted average
        def wavg(group):
            result = {}
            for col in group.columns:
                if col in group_cols or col in [SITE_ID_COL, CELL_ID_COL, DATE_COL, TECHNOLOGY_COL]:
                    continue
                if pd.api.types.is_numeric_dtype(group[col]):
                    mask = group[col].notna() & group['traffic_erlang'].notna()
                    if mask.any():
                        result[col] = np.average(group.loc[mask, col], 
                                                 weights=group.loc[mask, 'traffic_erlang'])
                    else:
                        result[col] = group[col].mean()
            # Root cause: take mode
            if 'root_cause' in group.columns:
                result['root_cause'] = group['root_cause'].mode().iloc[0] if not group['root_cause'].mode().empty else 'Not Evaluated'
            return pd.Series(result)
        
        site_daily = cell_scores.groupby(group_cols, as_index=False).apply(wavg).reset_index(drop=True)
    else:
        # Simple mean for numeric, mode for root_cause
        numeric_cols = cell_scores.select_dtypes(include=[np.number]).columns.tolist()
        agg_dict = {col: 'mean' for col in numeric_cols if col not in group_cols}
        agg_dict['root_cause'] = lambda x: x.mode().iloc[0] if not x.mode().empty else 'Not Evaluated'
        
        site_daily = cell_scores.groupby(group_cols, as_index=False).agg(agg_dict)
    
    return site_daily


def compute_site_monthly_qos(site_daily: pd.DataFrame) -> pd.DataFrame:
    """
    Compute monthly QoS score per site (average of daily).
    """
    site_daily = site_daily.copy()
    site_daily['month'] = pd.to_datetime(site_daily[DATE_COL]).dt.to_period('M').dt.to_timestamp()
    
    group_cols = [SITE_ID_COL, 'month', TECHNOLOGY_COL]
    # Include geography columns if present
    if GOVERNORATE_COL in site_daily.columns:
        group_cols.append(GOVERNORATE_COL)
    if DELEGATION_COL in site_daily.columns:
        group_cols.append(DELEGATION_COL)
    
    # Numeric columns to average
    numeric_cols = site_daily.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in group_cols]
    
    agg_dict = {col: 'mean' for col in numeric_cols}
    agg_dict['root_cause'] = lambda x: x.mode().iloc[0] if not x.mode().empty else 'Not Evaluated'
    
    site_monthly = site_daily.groupby(group_cols, as_index=False).agg(agg_dict)
    site_monthly = site_monthly.rename(columns={'month': DATE_COL})
    
    return site_daily, site_monthly


def compute_site_overall_qos(site_monthly: pd.DataFrame) -> pd.DataFrame:
    """
    Compute overall QoS score per site (across technologies).
    Weighted by number of cells or traffic.
    """
    # For each site/month, average across technologies
    group_cols = [SITE_ID_COL, DATE_COL]
    
    numeric_cols = site_monthly.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in group_cols + [TECHNOLOGY_COL]]
    
    # Simple average across technologies for now
    agg_dict = {col: 'mean' for col in numeric_cols}
    agg_dict['root_cause'] = lambda x: x.mode().iloc[0] if not x.mode().empty else 'Not Evaluated'
    
    site_overall = site_monthly.groupby(group_cols, as_index=False).agg(agg_dict)
    site_overall[TECHNOLOGY_COL] = 'Overall'
    
    return site_overall


# =============================================================================
# MAIN M2 FUNCTION
# =============================================================================

def run_m2_network_score(
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    save_outputs: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Run Module 2: Network Score (QoS /100).
    
    Args:
        input_dir: Directory with cleaned data from M1.
        output_dir: Directory for outputs.
        save_outputs: Whether to save output files.
    
    Returns:
        Dictionary with output DataFrames:
        - cell_daily_scores
        - site_daily_scores
        - site_monthly_scores
        - site_overall_scores
    """
    with PipelineLogger("M2: Network Score (QoS)") as pl:
        # Use DATA_PROCESSED for loading cleaned data regardless of passed input_dir
        processed_dir = DATA_PROCESSED
        output_dir = output_dir or DATA_OUTPUT
        ensure_directory(output_dir)
        
        # ---------------------------------------------------------------------
        # LOAD CLEANED DATA
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Loading cleaned network KPI data")
        
        kpi_daily = load_dataset("clean_kpi_reseau_daily", path=processed_dir)
        site_ref = load_dataset("clean_site_reference", path=processed_dir)
        
        if len(kpi_daily) == 0:
            logger.error("No kpi_reseau_daily data found!")
            return {}
        
        pl.log_dataframe_info("kpi_reseau_daily", kpi_daily)
        
        # Enrich with geography if not already done
        if GOVERNORATE_COL not in kpi_daily.columns or DELEGATION_COL not in kpi_daily.columns:
            kpi_daily = enrich_with_geography(kpi_daily, site_ref)
        
        # ---------------------------------------------------------------------
        # CLASSIFY & SCORE KPIs
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Classifying KPIs (Good/Degraded/Bad)")
        kpi_daily = classify_all_kpis(kpi_daily)
        
        pl.log_metric("Step", "Scoring KPIs (0-100)")
        kpi_daily = score_all_kpis(kpi_daily)
        
        # ---------------------------------------------------------------------
        # COMPUTE CELL DAILY SCORES
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Computing cell daily QoS scores")
        cell_daily = compute_site_daily_qos(kpi_daily)  # Actually returns cell-level
        pl.log_dataframe_info("Cell daily scores", cell_daily)
        
        # ---------------------------------------------------------------------
        # COMPUTE SITE DAILY SCORES
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Aggregating to site daily scores")
        site_daily = compute_site_daily_qos(kpi_daily)
        pl.log_dataframe_info("Site daily scores", site_daily)
        
        # ---------------------------------------------------------------------
        # COMPUTE SITE MONTHLY SCORES
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Aggregating to site monthly scores")
        _, site_monthly = compute_site_monthly_qos(site_daily)
        pl.log_dataframe_info("Site monthly scores", site_monthly)
        
        # ---------------------------------------------------------------------
        # COMPUTE SITE OVERALL (ACROSS TECHNOLOGIES)
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Computing overall site scores (all tech)")
        site_overall = compute_site_overall_qos(site_monthly)
        pl.log_dataframe_info("Site overall scores", site_overall)
        
        # ---------------------------------------------------------------------
        # AGGREGATE TO HIGHER LEVELS
        # ---------------------------------------------------------------------
        pl.log_metric("Step", "Aggregating to governorate/delegation/national")
        
        value_cols = [c for c in site_monthly.columns if c.endswith('_score') or c == 'cell_qos_score']
        value_cols = [c for c in value_cols if pd.api.types.is_numeric_dtype(site_monthly[c])]
        
        # Governorate level
        gov_monthly = aggregate_by_level(site_monthly, 'governorate', value_cols)
        gov_monthly[TECHNOLOGY_COL] = site_monthly[TECHNOLOGY_COL].iloc[0] if len(site_monthly) > 0 else '4G'
        
        # Delegation level
        del_monthly = aggregate_by_level(site_monthly, 'delegation', value_cols)
        del_monthly[TECHNOLOGY_COL] = site_monthly[TECHNOLOGY_COL].iloc[0] if len(site_monthly) > 0 else '4G'
        
        # National level
        nat_monthly = aggregate_by_level(site_monthly, 'national', value_cols)
        nat_monthly[TECHNOLOGY_COL] = site_monthly[TECHNOLOGY_COL].iloc[0] if len(site_monthly) > 0 else '4G'
        
        # ---------------------------------------------------------------------
        # SAVE OUTPUTS
        # ---------------------------------------------------------------------
        outputs = {
            'cell_daily_scores': cell_daily,
            'site_daily_scores': site_daily,
            'site_monthly_scores': site_monthly,
            'site_overall_scores': site_overall,
            'governorate_monthly_scores': gov_monthly,
            'delegation_monthly_scores': del_monthly,
            'national_monthly_scores': nat_monthly,
        }
        
        if save_outputs:
            pl.log_metric("Step", "Saving outputs")
            for name, df in outputs.items():
                if len(df) > 0:
                    save_output(df, f"m2_{name}", output_dir, formats=EXPORT_FORMATS)
            
            # Save to database
            save_multiple_to_database(
                {f"m2_{k}": v for k, v in outputs.items() if len(v) > 0},
                db_type='duckdb'
            )
        
        pl.log_metric("Completed", f"{len(outputs)} output tables generated")
    
    return outputs


def enrich_with_geography(df: pd.DataFrame, site_ref: pd.DataFrame) -> pd.DataFrame:
    """Enrich with governorate/delegation from site_reference."""
    if SITE_ID_COL not in df.columns:
        return df
    
    geo_cols = [SITE_ID_COL, GOVERNORATE_COL, DELEGATION_COL]
    available_geo = [c for c in geo_cols if c in site_ref.columns]
    
    if len(available_geo) < 3:
        return df
    
    geo_df = site_ref[available_geo].drop_duplicates(subset=[SITE_ID_COL])
    return df.merge(geo_df, on=SITE_ID_COL, how='left', suffixes=('', '_site'))


if __name__ == "__main__":
    outputs = run_m2_network_score()
    print("M2 completed")
    for name, df in outputs.items():
        print(f"  {name}: {df.shape}")