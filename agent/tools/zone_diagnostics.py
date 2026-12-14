"""
CX Pulse 2026 - Zone Diagnostics Tool
Fetches comprehensive diagnostics for a geographic zone from the Calculation Engine outputs.
"""

import json
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path

from agent.schemas.tool_schemas import (
    GetZoneDiagnosticsInput, ZoneDiagnosticsOutput,
    ZoneLevel, Period, ProductLine, CustomerSegment, UsageType
)

logger = logging.getLogger(__name__)

# Data paths
DATA_OUTPUT = Path("/home/houssem/Desktop/ODC/cx_pulse_2026/data/output")
MOCK_DATA_PATH = Path("/home/houssem/Desktop/ODC/cx_pulse_2026/frontend/public/mock-data")


def load_json_data(filename: str) -> Any:
    """Load JSON data from mock data directory or processed output."""
    # Try mock data first (for development)
    mock_path = MOCK_DATA_PATH / f"{filename}.json"
    if mock_path.exists():
        with open(mock_path) as f:
            return json.load(f)
    
    # Try processed output
    output_path = DATA_OUTPUT / f"{filename}.parquet"
    if output_path.exists():
        import pandas as pd
        return pd.read_parquet(output_path).to_dict('records')
    
    # Try CSV
    csv_path = DATA_OUTPUT / f"{filename}.csv"
    if csv_path.exists():
        import pandas as pd
        return pd.read_csv(csv_path).to_dict('records')
    
    logger.warning(f"Data file not found: {filename}")
    return []


def get_mock_zone_metrics(zone_name: str, level: ZoneLevel) -> Optional[Dict]:
    """Get zone metrics from mock data."""
    if level == ZoneLevel.GOVERNORATE:
        data = load_json_data("governorateMetrics")
        for item in data:
            if item.get("governorateName") == zone_name or item.get("governorateId") == zone_name:
                return item
    elif level == ZoneLevel.DELEGATION:
        data = load_json_data("delegationMetrics")
        for item in data:
            if item.get("delegationName") == zone_name or item.get("delegationId") == zone_name:
                return item
    elif level == ZoneLevel.SITE:
        data = load_json_data("siteMetrics")
        for item in data:
            if item.get("siteName") == zone_name or item.get("siteId") == zone_name:
                return item
    elif level == ZoneLevel.NATIONAL:
        data = load_json_data("nationalMetrics")
        if data:
            return data[0]
    return None


def filter_by_criteria(metrics: Dict, product_line: ProductLine, 
                       segment: CustomerSegment, usage: UsageType) -> Dict:
    """Apply filters to metrics (simplified for mock data)."""
    # In real implementation, this would re-query with filters
    # For mock, we return the metrics as-is with filter info
    return metrics


def get_zone_diagnostics(input_data: GetZoneDiagnosticsInput) -> ZoneDiagnosticsOutput:
    """
    Fetch comprehensive diagnostics for a geographic zone.
    
    This tool queries the Calculation Engine's aggregated outputs to provide:
    - Customer counts and scores
    - Top degraded usages
    - Probable network root cause
    - Critical alerts
    - Worst sub-zones
    """
    logger.info(f"Getting diagnostics for {input_data.level.value}: {input_data.zone_name}")
    
    # Load metrics from data
    metrics = get_mock_zone_metrics(input_data.zone_name, input_data.level)
    
    if not metrics:
        # Return not found response
        return ZoneDiagnosticsOutput(
            zone_name=input_data.zone_name,
            level=input_data.level.value,
            period=input_data.period.value,
            filters_applied={
                "product_line": input_data.product_line.value,
                "segment": input_data.segment.value,
                "usage": input_data.usage.value
            },
            evaluated_customers=0,
            impacted_customers=0,
            pct_below_65=0.0,
            avg_global_score=None,
            avg_qoe_score=None,
            avg_qos_score=None,
            avg_behavioral_score=None,
            coverage_pct=0.0,
            trend_vs_previous_pct=None,
            top_degraded_usages=[],
            root_cause="Unknown",
            root_cause_details={},
            critical_alerts=[f"Zone '{input_data.zone_name}' not found at {input_data.level.value} level"],
            worst_sub_zones=[],
            data_sources=["Calculation Engine - Aggregated Outputs"],
            data_period=datetime.now().strftime("%Y-%m"),
            confidence="LOW",
            ui_action={
                "type": "error",
                "message": f"Zone '{input_data.zone_name}' not found at {input_data.level.value} level"
            }
        )
    
    # Apply filters (in real implementation, this would re-aggregate)
    filtered = filter_by_criteria(metrics, input_data.product_line, input_data.segment, input_data.usage)
    
    # Build response
    evaluated = filtered.get("evaluatedCustomers", 0)
    impacted = filtered.get("impactedCustomers", 0)
    pct_below = filtered.get("pctBelow65", 0.0)
    avg_score = filtered.get("avgScore")
    
    # Determine critical alerts
    alerts = []
    if pct_below >= 35:
        alerts.append(f"CRITICAL: {pct_below:.1f}% of customers below threshold (65)")
    elif pct_below >= 20:
        alerts.append(f"WARNING: {pct_below:.1f}% of customers below threshold (65)")
    
    # Build root cause details
    root_cause = filtered.get("rootCause", "Mixed")
    root_cause_details = {}
    for cause in ["Saturation", "Availability", "Coverage"]:
        key = f"rc_{cause.lower()}_score"
        if key in filtered:
            root_cause_details[cause] = filtered[key]
    
    # Build top degraded usages
    top_usages = filtered.get("topDegradedUsages", [])
    
    # Build worst sub-zones
    worst_sub = filtered.get("worstSites", [])
    
    # Determine confidence based on coverage
    coverage = filtered.get("coverage", 0.0)
    confidence = "HIGH" if coverage >= 80 else "MEDIUM" if coverage >= 50 else "LOW"
    
    # Data sources
    data_sources = [
        "M1: Data Preparation & Quality (joined customer-site-governorate)",
        "M2: Network Score /100 (radio KPIs from kpi_reseau_daily)",
        "M3: QoE Score /100 (SmartCare daily per customer per service)",
        "M4: Behavior & Value + Global Score (client_bss_monthly + complaints)",
        "M5: Complaints Analysis (reclamations_monthly)"
    ]
    
    return ZoneDiagnosticsOutput(
        zone_name=input_data.zone_name,
        level=input_data.level.value,
        period=input_data.period.value,
        filters_applied={
            "product_line": input_data.product_line.value,
            "segment": input_data.segment.value,
            "usage": input_data.usage.value
        },
        evaluated_customers=evaluated,
        impacted_customers=impacted,
        pct_below_65=round(pct_below, 1),
        avg_global_score=round(avg_score, 1) if avg_score is not None else None,
        avg_qoe_score=round(filtered.get("avgQoeScore", 0), 1) if filtered.get("avgQoeScore") else None,
        avg_qos_score=round(filtered.get("avgQosScore", 0), 1) if filtered.get("avgQosScore") else None,
        avg_behavioral_score=round(filtered.get("avgBehavioralScore", 0), 1) if filtered.get("avgBehavioralScore") else None,
        coverage_pct=round(coverage, 1),
        trend_vs_previous_pct=round(filtered.get("trend", 0), 1) if filtered.get("trend") else None,
        top_degraded_usages=top_usages,
        root_cause=root_cause,
        root_cause_details=root_cause_details,
        critical_alerts=alerts,
        worst_sub_zones=worst_sub[:5],
        data_sources=data_sources,
        data_period=datetime.now().strftime("%Y-%m"),
        confidence=confidence,
        ui_action={
            "type": "zone_diagnostics",
            "zone": input_data.zone_name,
            "level": input_data.level.value,
            "data": {
                "evaluated": evaluated,
                "impacted": impacted,
                "pct_below_65": round(pct_below, 1),
                "avg_score": round(avg_score, 1) if avg_score else None,
                "root_cause": root_cause
            }
        }
    )