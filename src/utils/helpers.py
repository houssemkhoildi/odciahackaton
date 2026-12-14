"""
CX Pulse 2026 - Helper Functions
Common utilities for scoring, classification, and data manipulation.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Tuple
from functools import wraps
import time
from contextlib import contextmanager

from config.settings import (
    NA_VALUE, SCORE_MIN, SCORE_MAX, KPI_THRESHOLDS, KPI_ROOT_CAUSE_MAP,
    ROOT_CAUSE_WEIGHTS, RATING_THRESHOLDS, ACTION_THRESHOLD,
    GLOBAL_SCORE_WEIGHTS, QOE_SERVICE_WEIGHTS, MIN_ELIGIBLE_EVENTS,
    DATE_COL
)


# =============================================================================
# BASIC UTILITIES
# =============================================================================

def safe_divide(numerator: Union[float, pd.Series], denominator: Union[float, pd.Series],
                fill_value: float = NA_VALUE) -> Union[float, pd.Series]:
    """
    Safe division that returns NA_VALUE instead of inf/NaN for division by zero.
    """
    if isinstance(numerator, pd.Series) or isinstance(denominator, pd.Series):
        result = numerator / denominator
        result = result.replace([np.inf, -np.inf], np.nan)
        return result.fillna(fill_value)
    else:
        if denominator == 0:
            return fill_value
        return numerator / denominator


def ensure_directory(path: Union[str, Path]) -> Path:
    """Ensure directory exists, create if needed."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def timer(name: str, logger=None):
    """Context manager to time code blocks."""
    start = time.time()
    try:
        yield
    finally:
        elapsed = time.time() - start
        msg = f"{name} completed in {elapsed:.2f}s"
        if logger:
            logger.info(msg)
        else:
            print(msg)


# =============================================================================
# SCORE CALCULATIONS
# =============================================================================

def weighted_score(values: Dict[str, float], weights: Dict[str, float],
                   fill_missing: float = NA_VALUE) -> float:
    """
    Compute weighted average, handling NaN values by re-weighting.
    
    Args:
        values: Dict of {component: score}.
        weights: Dict of {component: weight}.
        fill_missing: Value to use for missing components (default NaN).
    
    Returns:
        Weighted score or NaN if all values are NaN.
    """
    # Filter out NaN values
    valid_items = {k: v for k, v in values.items() 
                   if k in weights and pd.notna(v) and v != fill_missing}
    
    if not valid_items:
        return NA_VALUE
    
    # Re-weight
    total_weight = sum(weights[k] for k in valid_items.keys())
    if total_weight == 0:
        return NA_VALUE
    
    score = sum(v * weights[k] / total_weight for k, v in valid_items.items())
    return np.clip(score, SCORE_MIN, SCORE_MAX)


def reweight_for_nan(weights: Dict[str, float], available: List[str]) -> Dict[str, float]:
    """
    Re-normalize weights for available components only.
    
    Args:
        weights: Original weights dict.
        available: List of component names that have valid values.
    
    Returns:
        Renormalized weights dict.
    """
    available_weights = {k: v for k, v in weights.items() if k in available}
    total = sum(available_weights.values())
    if total == 0:
        return {}
    return {k: v / total for k, v in available_weights.items()}


def clip_score(score: Union[float, pd.Series]) -> Union[float, pd.Series]:
    """Clip score to [0, 100] range, preserving NaN."""
    if isinstance(score, pd.Series):
        return score.clip(SCORE_MIN, SCORE_MAX)
    if pd.isna(score):
        return NA_VALUE
    return np.clip(score, SCORE_MIN, SCORE_MAX)


# =============================================================================
# KPI CLASSIFICATION (M2)
# =============================================================================

def classify_kpi(value: float, kpi_name: str, technology: str) -> str:
    """
    Classify a KPI value as Good / Degraded / Bad based on thresholds.
    
    Args:
        value: KPI value.
        kpi_name: Name of KPI (e.g., 'cssr', 'drop_rate').
        technology: Technology ('2G', '3G', '4G', '5G').
    
    Returns:
        'Good', 'Degraded', 'Bad', or 'Not Evaluated' if NaN.
    """
    if pd.isna(value):
        return 'Not Evaluated'
    
    thresholds = KPI_THRESHOLDS.get(kpi_name, {}).get(technology)
    if not thresholds:
        return 'Not Evaluated'
    
    # Higher is better KPIs (have good_min / degraded_min)
    if 'good_min' in thresholds:
        if value >= thresholds['good_min']:
            return 'Good'
        elif value >= thresholds['degraded_min']:
            return 'Degraded'
        else:
            return 'Bad'
    
    # Lower is better KPIs (have good_max / degraded_max)
    elif 'good_max' in thresholds:
        if value <= thresholds['good_max']:
            return 'Good'
        elif value <= thresholds['degraded_max']:
            return 'Degraded'
        else:
            return 'Bad'
    
    return 'Not Evaluated'


def kpi_to_score(value: float, kpi_name: str, technology: str) -> float:
    """
    Convert KPI value to 0-100 score based on classification.
    Good=100, Degraded=50, Bad=0, Not Evaluated=NaN.
    """
    classification = classify_kpi(value, kpi_name, technology)
    score_map = {'Good': 100.0, 'Degraded': 50.0, 'Bad': 0.0, 'Not Evaluated': NA_VALUE}
    return score_map.get(classification, NA_VALUE)


def compute_root_cause(kpi_classifications: Dict[str, str],
                       kpi_weights: Dict[str, float],
                       technology: str) -> Tuple[str, Dict[str, float]]:
    """
    Determine probable root cause from KPI classifications.
    
    Args:
        kpi_classifications: {kpi_name: 'Good'/'Degraded'/'Bad'/'Not Evaluated'}.
        kpi_weights: {kpi_name: weight} for the technology.
        technology: Technology type.
    
    Returns:
        (root_cause, {cause: score}) where root_cause is the dominant cause.
    """
    cause_scores = {cause: 0.0 for cause in ROOT_CAUSE_WEIGHTS.keys()}
    total_weight = 0.0
    
    for kpi, classification in kpi_classifications.items():
        if classification == 'Not Evaluated':
            continue
        
        weight = kpi_weights.get(kpi, 0)
        cause = KPI_ROOT_CAUSE_MAP.get(kpi)
        if not cause:
            continue
        
        # Bad contributes fully, Degraded contributes half
        if classification == 'Bad':
            contribution = weight
        elif classification == 'Degraded':
            contribution = weight * 0.5
        else:
            contribution = 0
        
        cause_scores[cause] += contribution
        total_weight += weight
    
    # Normalize
    if total_weight > 0:
        cause_scores = {k: v / total_weight * 100 for k, v in cause_scores.items()}
    
    # Determine dominant cause
    max_cause = max(cause_scores, key=cause_scores.get)
    max_score = cause_scores[max_cause]
    
    if max_score < 10:  # Threshold for "Mixed" or "Not Evaluated"
        if all(v < 10 for v in cause_scores.values()):
            return 'Not Evaluated', cause_scores
        return 'Mixed', cause_scores
    
    return max_cause, cause_scores


# =============================================================================
# QoE SCORE CALCULATION (M3)
# =============================================================================

def compute_service_qoe_score(
    indicators: Dict[str, float],
    service: str,
    eligible_events: int,
) -> float:
    """
    Compute QoE score for a single service using the indicative formula:
    100 * (good + 0.5 * degraded) / eligible_events
    
    Args:
        indicators: Dict of indicator_name -> value.
        service: Service type ('voice', 'browsing', 'video', 'maxbox').
        eligible_events: Number of eligible events for this service.
    
    Returns:
        QoE score 0-100 or NaN if not enough events.
    """
    from config.settings import QOE_INDICATORS
    
    if eligible_events < MIN_ELIGIBLE_EVENTS.get(service, 1):
        return NA_VALUE
    
    thresholds = QOE_INDICATORS.get(service, {})
    if not thresholds:
        return NA_VALUE
    
    good_count = 0
    degraded_count = 0
    evaluated_count = 0
    
    for indicator, value in indicators.items():
        if pd.isna(value):
            continue
        
        evaluated_count += 1
        thresh = thresholds.get(indicator)
        if not thresh:
            continue
        
        # Classify indicator
        if 'good_min' in thresh:  # Higher is better
            if value >= thresh['good_min']:
                good_count += 1
            elif value >= thresh['degraded_min']:
                degraded_count += 1
        elif 'good_max' in thresh:  # Lower is better
            if value <= thresh['good_max']:
                good_count += 1
            elif value <= thresh['degraded_max']:
                degraded_count += 1
    
    if evaluated_count == 0:
        return NA_VALUE
    
    # Formula: 100 * (good + 0.5 * degraded) / eligible_events
    # Note: Using eligible_events as denominator per spec
    score = 100.0 * (good_count + 0.5 * degraded_count) / eligible_events
    return clip_score(score)


def compute_overall_qoe(service_scores: Dict[str, float]) -> float:
    """
    Compute overall QoE as weighted average of service scores.
    Re-weights if some services are NaN.
    """
    return weighted_score(service_scores, QOE_SERVICE_WEIGHTS)


# =============================================================================
# BEHAVIORAL SCORING (M4)
# =============================================================================

def compute_trend_score(current: float, reference: float,
                        higher_is_better: bool = True) -> float:
    """
    Compute trend score based on current vs reference (e.g., 3-month average).
    Returns 0-100 score.
    """
    if pd.isna(current) or pd.isna(reference) or reference == 0:
        return NA_VALUE
    
    pct_change = (current - reference) / abs(reference) * 100
    
    if higher_is_better:
        # Positive change -> good, negative -> bad
        if pct_change >= 10:
            return 100.0
        elif pct_change >= 0:
            return 70.0 + pct_change * 3  # 70-100
        elif pct_change >= -20:
            return 50.0 + (pct_change + 20) * 1  # 50-70
        elif pct_change >= -50:
            return 20.0 + (pct_change + 50) * 1  # 20-50
        else:
            return max(0.0, 20.0 + pct_change * 0.4)
    else:
        # Lower is better (e.g., complaints, drop rate)
        if pct_change <= -10:
            return 100.0
        elif pct_change <= 0:
            return 70.0 - pct_change * 3
        elif pct_change <= 20:
            return 50.0 - (pct_change - 0) * 1
        elif pct_change <= 50:
            return 20.0 - (pct_change - 20) * 1
        else:
            return max(0.0, 20.0 - (pct_change - 50) * 0.4)


def segment_customer(row: pd.Series) -> str:
    """
    Segment customer based on rules from config.
    Returns segment name.
    """
    from config.settings import SEGMENT_DEFINITIONS
    
    lifetime = row.get('lifetime_days', 0)
    topup_trend = row.get('topup_trend_pct', 0)
    usage_trend = row.get('usage_trend_pct', 0)
    sos_freq = row.get('sos_frequency_pct', 0)
    avg_topup = row.get('avg_monthly_topup', 0)
    avg_usage = row.get('avg_monthly_usage', 0)
    
    # Check in priority order
    # New customer
    if lifetime <= SEGMENT_DEFINITIONS['new']['max_lifetime_days']:
        return 'New'
    
    # SOS Credit Dependent
    if sos_freq >= SEGMENT_DEFINITIONS['sos_credit_dependent']['sos_frequency_pct']:
        return 'SOS Credit Dependent'
    
    # Fragile (significant drops)
    if (topup_trend <= -SEGMENT_DEFINITIONS['fragile']['topup_drop_pct'] or
        usage_trend <= -SEGMENT_DEFINITIONS['fragile']['usage_drop_pct']):
        return 'Fragile'
    
    # High Value (would need percentiles computed globally)
    # This is a simplified version - in practice, compute percentiles first
    # For now, use absolute thresholds as proxy
    if avg_topup > 100 and avg_usage > 10:  # Placeholder thresholds
        return 'High Value'
    
    # Loyal
    if (lifetime >= SEGMENT_DEFINITIONS['loyal']['min_lifetime_days'] and
        row.get('topup_consistency', 0) >= SEGMENT_DEFINITIONS['loyal']['min_topup_consistency']):
        return 'Loyal'
    
    return 'Fragile'  # Default fallback


# =============================================================================
# GLOBAL SCORE & RATING (M4)
# =============================================================================

def compute_global_score(qoe: float, behavioral: float, qos: float) -> Tuple[float, Dict[str, float]]:
    """
    Compute global customer score with proportional re-weighting for NaN.
    
    Returns:
        (global_score, weights_used)
    """
    scores = {'qoe': qoe, 'behavioral': behavioral, 'qos': qos}
    available = {k: v for k, v in scores.items() if pd.notna(v) and v != NA_VALUE}
    
    if not available:
        return NA_VALUE, {}
    
    weights_used = reweight_for_nan(GLOBAL_SCORE_WEIGHTS, list(available.keys()))
    global_score = sum(v * weights_used[k] for k, v in available.items())
    
    return clip_score(global_score), weights_used


def rating_from_score(score: float) -> str:
    """Convert numeric score to rating label."""
    if pd.isna(score) or score == NA_VALUE:
        return 'Not Evaluated'
    
    if score >= RATING_THRESHOLDS['very_good']:
        return 'Very Good'
    elif score >= RATING_THRESHOLDS['satisfactory']:
        return 'Satisfactory'
    elif score >= RATING_THRESHOLDS['degraded']:
        return 'Degraded'
    elif score >= RATING_THRESHOLDS['heavily_degraded']:
        return 'Heavily Degraded'
    else:
        return 'Critical'


def action_needed(score: float) -> bool:
    """Check if score is below action threshold."""
    if pd.isna(score) or score == NA_VALUE:
        return False
    return score < ACTION_THRESHOLD


# =============================================================================
# AGGREGATION HELPERS
# =============================================================================

def aggregate_by_level(df: pd.DataFrame, level: str,
                       value_cols: List[str],
                       weight_col: Optional[str] = None) -> pd.DataFrame:
    """
    Aggregate DataFrame by geographic/administrative level.
    
    Args:
        df: Input DataFrame.
        level: 'national', 'governorate', 'delegation', 'site'.
        value_cols: Columns to aggregate.
        weight_col: Optional column for weighted average.
    
    Returns:
        Aggregated DataFrame.
    """
    group_cols = {
        'national': [],
        'governorate': ['governorate'],
        'delegation': ['governorate', 'delegation'],
        'site': ['governorate', 'delegation', 'site_id'],
    }.get(level, [])
    
    if not group_cols and level != 'national':
        raise ValueError(f"Unknown aggregation level: {level}")
    
    if weight_col and weight_col in df.columns:
        # Weighted average
        def wavg(group):
            result = {}
            for col in value_cols:
                if col in group.columns:
                    mask = group[col].notna() & group[weight_col].notna()
                    if mask.any():
                        result[col] = np.average(group.loc[mask, col], 
                                                 weights=group.loc[mask, weight_col])
                    else:
                        result[col] = NA_VALUE
            return pd.Series(result)
        
        if group_cols:
            return df.groupby(group_cols, as_index=False).apply(wavg).reset_index(drop=True)
        else:
            return pd.DataFrame([wavg(df)])
    else:
        # Simple mean
        if group_cols:
            return df.groupby(group_cols, as_index=False)[value_cols].mean()
        else:
            return pd.DataFrame([df[value_cols].mean()])


# =============================================================================
# DATE/TIME HELPERS
# =============================================================================

def get_month_start(date_val: Union[pd.Timestamp, datetime, str]) -> pd.Timestamp:
    """Get first day of month for a date."""
    return pd.Timestamp(date_val).to_period('M').to_timestamp()


def get_month_end(date_val: Union[pd.Timestamp, datetime, str]) -> pd.Timestamp:
    """Get last day of month for a date."""
    return pd.Timestamp(date_val).to_period('M').to_timestamp(how='end')


def months_between(start: pd.Timestamp, end: pd.Timestamp) -> int:
    """Calculate number of months between two dates."""
    return (end.year - start.year) * 12 + (end.month - start.month)


# =============================================================================
# MISSING DATA HANDLING
# =============================================================================

def fill_forward_by_group(df: pd.DataFrame, group_col: str, 
                          cols: List[str], max_gap: int = 3) -> pd.DataFrame:
    """
    Forward fill missing values within groups, with max gap limit.
    """
    df = df.copy()
    df = df.sort_values([group_col, DATE_COL])
    
    for col in cols:
        if col in df.columns:
            df[col] = df.groupby(group_col)[col].transform(
                lambda x: x.fillna(method='ffill', limit=max_gap)
            )
    
    return df


def interpolate_by_group(df: pd.DataFrame, group_col: str,
                         cols: List[str], method: str = 'linear') -> pd.DataFrame:
    """Interpolate missing values within groups."""
    df = df.copy()
    df = df.sort_values([group_col, DATE_COL])
    
    for col in cols:
        if col in df.columns:
            df[col] = df.groupby(group_col)[col].transform(
                lambda x: x.interpolate(method=method, limit_direction='both')
            )
    
    return df