"""
CX Pulse 2026 - Comparison Tool
Compares two zones or two time periods side-by-side.
"""

import json
import logging
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
from pathlib import Path

from agent.schemas.tool_schemas import (
    CompareZonesOrPeriodsInput, ComparisonOutput,
    MetricType, ZoneLevel, Period
)

logger = logging.getLogger(__name__)

MOCK_DATA_PATH = Path("/home/houssem/Desktop/ODC/cx_pulse_2026/frontend/public/mock-data")


def load_json_data(filename: str) -> Any:
    """Load JSON data from mock data directory."""
    mock_path = MOCK_DATA_PATH / f"{filename}.json"
    if mock_path.exists():
        with open(mock_path) as f:
            return json.load(f)
    return []


def get_zone_metric(zone_name: str, level: ZoneLevel, metric: MetricType, 
                    period: Period = Period.MONTH) -> Optional[float]:
    """Get a specific metric for a zone."""
    if level == ZoneLevel.GOVERNORATE:
        data = load_json_data("governorateMetrics")
        for item in data:
            if item.get("governorateName") == zone_name or item.get("governorateId") == zone_name:
                return _extract_metric(item, metric)
    elif level == ZoneLevel.DELEGATION:
        data = load_json_data("delegationMetrics")
        for item in data:
            if item.get("delegationName") == zone_name or item.get("delegationId") == zone_name:
                return _extract_metric(item, metric)
    elif level == ZoneLevel.SITE:
        data = load_json_data("siteMetrics")
        for item in data:
            if item.get("siteName") == zone_name or item.get("siteId") == zone_name:
                return _extract_metric(item, metric)
    elif level == ZoneLevel.NATIONAL:
        data = load_json_data("nationalMetrics")
        if data:
            return _extract_metric(data[0], metric)
    return None


def _extract_metric(metrics: Dict, metric: MetricType) -> Optional[float]:
    """Extract specific metric from zone metrics dict."""
    metric_map = {
        MetricType.GLOBAL_SCORE: "avgScore",
        MetricType.QOE_SCORE: "avgQoeScore",
        MetricType.QOS_SCORE: "avgQosScore",
        MetricType.BEHAVIORAL_SCORE: "avgBehavioralScore",
        MetricType.CHURN_PROBABILITY: "avgChurnProbability",
        MetricType.COMPLAINT_RATE: "complaintRate",
        MetricType.PCT_BELOW_65: "pctBelow65",
        MetricType.IMPACTED_CUSTOMERS: "impactedCustomers",
    }
    key = metric_map.get(metric)
    if key and key in metrics:
        val = metrics[key]
        return float(val) if val is not None else None
    return None


def get_period_metric(period_str: str, metric: MetricType) -> Optional[float]:
    """Get metric for a specific period (simplified for mock)."""
    # In real implementation, query time-series data
    # For mock, return a plausible value based on period
    base_values = {
        MetricType.GLOBAL_SCORE: 72.5,
        MetricType.QOE_SCORE: 75.0,
        MetricType.QOS_SCORE: 70.0,
        MetricType.BEHAVIORAL_SCORE: 68.0,
        MetricType.CHURN_PROBABILITY: 0.23,
        MetricType.COMPLAINT_RATE: 12.5,
        MetricType.PCT_BELOW_65: 18.3,
        MetricType.IMPACTED_CUSTOMERS: 15420,
    }
    return base_values.get(metric)


def get_zone_context(zone_name: str, level: ZoneLevel) -> Dict[str, Any]:
    """Get contextual information about a zone."""
    if level == ZoneLevel.GOVERNORATE:
        data = load_json_data("governorateMetrics")
        for item in data:
            if item.get("governorateName") == zone_name:
                return {
                    "level": "governorate",
                    "evaluated_customers": item.get("evaluatedCustomers", 0),
                    "impacted_customers": item.get("impactedCustomers", 0),
                    "coverage_pct": item.get("coverage", 0),
                    "root_cause": item.get("rootCause", "Unknown")
                }
    return {"level": level.value, "zone": zone_name}


def compare_zones_or_periods(input_data: CompareZonesOrPeriodsInput) -> ComparisonOutput:
    """
    Compare two zones or two time periods on a specific metric.
    
    Supports:
    - Zone vs Zone (e.g., "Sfax" vs "Tunis" at governorate level)
    - Period vs Period (e.g., "2026-01" vs "2026-02" or "last month" vs "this month")
    """
    logger.info(f"Comparing {input_data.entity_1} vs {input_data.entity_2} on {input_data.metric.value}")
    
    # Determine if comparing zones or periods
    is_period_comparison = _is_period_entity(input_data.entity_1) and _is_period_entity(input_data.entity_2)
    
    if is_period_comparison:
        return _compare_periods(input_data)
    else:
        return _compare_zones(input_data)


def _is_period_entity(entity: str) -> bool:
    """Check if entity string represents a time period."""
    period_indicators = ["2026", "2025", "month", "week", "day", "jan", "feb", "mar", "apr", "may", "jun", 
                         "jul", "aug", "sep", "oct", "nov", "dec", "q1", "q2", "q3", "q4"]
    return any(ind in entity.lower() for ind in period_indicators)


def _compare_periods(input_data: CompareZonesOrPeriodsInput) -> ComparisonOutput:
    """Compare two time periods."""
    metric = input_data.metric
    
    val1 = get_period_metric(input_data.entity_1, metric)
    val2 = get_period_metric(input_data.entity_2, metric)
    
    diff, diff_pct = _calculate_diff(val1, val2)
    interpretation = _interpret_diff(diff, diff_pct, metric)
    significance = _assess_significance(diff_pct)
    
    return ComparisonOutput(
        entity_1=input_data.entity_1,
        entity_2=input_data.entity_2,
        metric=metric.value,
        level=input_data.level.value,
        period=input_data.period.value,
        value_1=val1,
        value_2=val2,
        difference=round(diff, 2) if diff is not None else None,
        difference_pct=round(diff_pct, 1) if diff_pct is not None else None,
        entity_1_context={"period": input_data.entity_1, "type": "period"},
        entity_2_context={"period": input_data.entity_2, "type": "period"},
        interpretation=interpretation,
        significance=significance,
        data_sources=["Calculation Engine - Time Series Aggregations"],
        data_period=datetime.now().strftime("%Y-%m"),
        confidence="MEDIUM"
    )


def _compare_zones(input_data: CompareZonesOrPeriodsInput) -> ComparisonOutput:
    """Compare two geographic zones."""
    metric = input_data.metric
    level = input_data.level
    
    val1 = get_zone_metric(input_data.entity_1, level, metric, input_data.period)
    val2 = get_zone_metric(input_data.entity_2, level, metric, input_data.period)
    
    diff, diff_pct = _calculate_diff(val1, val2)
    interpretation = _interpret_diff(diff, diff_pct, metric)
    significance = _assess_significance(diff_pct)
    
    ctx1 = get_zone_context(input_data.entity_1, level)
    ctx2 = get_zone_context(input_data.entity_2, level)
    
    return ComparisonOutput(
        entity_1=input_data.entity_1,
        entity_2=input_data.entity_2,
        metric=metric.value,
        level=level.value,
        period=input_data.period.value,
        value_1=val1,
        value_2=val2,
        difference=round(diff, 2) if diff is not None else None,
        difference_pct=round(diff_pct, 1) if diff_pct is not None else None,
        entity_1_context=ctx1,
        entity_2_context=ctx2,
        interpretation=interpretation,
        significance=significance,
        data_sources=[
            "M2: Network Score /100",
            "M3: QoE Score /100", 
            "M4: Global Score /100",
            "M6: Churn Prediction"
        ],
        data_period=datetime.now().strftime("%Y-%m"),
        confidence="HIGH"
    )


def _calculate_diff(val1: Optional[float], val2: Optional[float]) -> tuple:
    """Calculate difference and percentage difference."""
    if val1 is None or val2 is None:
        return None, None
    
    diff = val1 - val2
    if val2 != 0:
        diff_pct = (diff / abs(val2)) * 100
    else:
        diff_pct = 100.0 if diff > 0 else -100.0 if diff < 0 else 0.0
    
    return diff, diff_pct


def _interpret_diff(diff: Optional[float], diff_pct: Optional[float], metric: MetricType) -> str:
    """Generate human-readable interpretation of the difference."""
    if diff is None or diff_pct is None:
        return "Cannot compare: one or both entities have no data (not evaluated)."
    
    # Determine direction
    higher_is_better = metric in [
        MetricType.GLOBAL_SCORE, MetricType.QOE_SCORE, MetricType.QOS_SCORE,
        MetricType.BEHAVIORAL_SCORE
    ]
    
    entity_1_better = diff > 0 if higher_is_better else diff < 0
    direction = "better" if entity_1_better else "worse"
    
    magnitude = abs(diff_pct)
    if magnitude < 5:
        mag_str = "slightly"
    elif magnitude < 15:
        mag_str = "moderately"
    elif magnitude < 30:
        mag_str = "significantly"
    else:
        mag_str = "substantially"
    
    metric_label = metric.value.replace("_", " ").title()
    
    return f"{input_data.entity_1} is {mag_str} {direction} than {input_data.entity_2} on {metric_label} ({diff_pct:+.1f}% difference)."


def _assess_significance(diff_pct: Optional[float]) -> str:
    """Assess statistical/practical significance of difference."""
    if diff_pct is None:
        return "not_evaluated"
    
    abs_pct = abs(diff_pct)
    if abs_pct >= 20:
        return "significant"
    elif abs_pct >= 10:
        return "moderate"
    elif abs_pct >= 5:
        return "minimal"
    else:
        return "negligible"


# Need to access input_data in _interpret_diff - fix by passing entities
def _interpret_diff(diff: Optional[float], diff_pct: Optional[float], metric: MetricType, 
                    entity_1: str = "Entity 1", entity_2: str = "Entity 2") -> str:
    """Generate human-readable interpretation of the difference."""
    if diff is None or diff_pct is None:
        return "Cannot compare: one or both entities have no data (not evaluated)."
    
    higher_is_better = metric in [
        MetricType.GLOBAL_SCORE, MetricType.QOE_SCORE, MetricType.QOS_SCORE,
        MetricType.BEHAVIORAL_SCORE
    ]
    
    entity_1_better = diff > 0 if higher_is_better else diff < 0
    direction = "better" if entity_1_better else "worse"
    
    magnitude = abs(diff_pct)
    if magnitude < 5:
        mag_str = "slightly"
    elif magnitude < 15:
        mag_str = "moderately"
    elif magnitude < 30:
        mag_str = "significantly"
    else:
        mag_str = "substantially"
    
    metric_label = metric.value.replace("_", " ").title()
    
    return f"{entity_1} is {mag_str} {direction} than {entity_2} on {metric_label} ({diff_pct:+.1f}% difference)."