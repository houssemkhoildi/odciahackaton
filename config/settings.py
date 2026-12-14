"""
CX Pulse 2026 - Configuration Settings
Centralized configuration for all modules, thresholds, weights, and constants.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import os
from pathlib import Path

# =============================================================================
# PROJECT PATHS
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_OUTPUT = PROJECT_ROOT / "data" / "output"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure directories exist
for d in [DATA_PROCESSED, DATA_OUTPUT, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# =============================================================================
# GLOBAL CONSTANTS
# =============================================================================
CUSTOMER_ID_COL = "customer_id"
SITE_ID_COL = "site_id"
CELL_ID_COL = "cell_id"
DELEGATION_COL = "delegation"
GOVERNORATE_COL = "governorate"
DATE_COL = "date"
TECHNOLOGY_COL = "technology"  # 2G, 3G, 4G, 5G

# Score bounds
SCORE_MIN = 0.0
SCORE_MAX = 100.0
NA_VALUE = float("nan")  # "Not Evaluated" - never 0 or 100

# Global Customer Score Weights (must sum to 1.0)
GLOBAL_SCORE_WEIGHTS = {
    "qoe": 0.4,
    "behavioral": 0.4,
    "qos": 0.2,
}

# Rating Grid Thresholds
RATING_THRESHOLDS = {
    "very_good": 90.0,
    "satisfactory": 80.0,
    "degraded": 65.0,
    "heavily_degraded": 50.0,
    "critical": 0.0,
}

ACTION_THRESHOLD = 65.0  # Below this -> action needed

# =============================================================================
# M2: NETWORK SCORE (QoS) THRESHOLDS
# =============================================================================
# KPI Classification thresholds per technology
# Format: {kpi_name: {tech: {"good_max": val, "degraded_max": val}}}
# Good: value <= good_max, Degraded: good_max < value <= degraded_max, Bad: value > degraded_max
# For "higher is better" KPIs, use negative logic (good_min, degraded_min)
KPI_THRESHOLDS = {
    # Accessibility / Availability
    "cssr": {  # Call Setup Success Rate (%) - higher is better
        "2G": {"good_min": 98.0, "degraded_min": 95.0},
        "3G": {"good_min": 99.0, "degraded_min": 97.0},
        "4G": {"good_min": 99.5, "degraded_min": 98.5},
        "5G": {"good_min": 99.5, "degraded_min": 98.5},
    },
    "rrc_sr": {  # RRC Setup Success Rate (%) - higher is better
        "4G": {"good_min": 98.0, "degraded_min": 95.0},
        "5G": {"good_min": 98.0, "degraded_min": 95.0},
    },
    "erab_sr": {  # ERAB Setup Success Rate (%) - higher is better
        "4G": {"good_min": 99.0, "degraded_min": 97.0},
        "5G": {"good_min": 99.0, "degraded_min": 97.0},
    },
    # Retainability
    "drop_rate": {  # Call Drop Rate (%) - lower is better
        "2G": {"good_max": 1.0, "degraded_max": 2.0},
        "3G": {"good_max": 0.5, "degraded_max": 1.0},
        "4G": {"good_max": 0.3, "degraded_max": 0.6},
        "5G": {"good_max": 0.2, "degraded_max": 0.5},
    },
    "ho_sr": {  # Handover Success Rate (%) - higher is better
        "2G": {"good_min": 97.0, "degraded_min": 94.0},
        "3G": {"good_min": 98.0, "degraded_min": 95.0},
        "4G": {"good_min": 99.0, "degraded_min": 97.0},
        "5G": {"good_min": 99.0, "degraded_min": 97.0},
    },
    # Throughput / Capacity
    "dl_throughput": {  # Downlink Throughput (Mbps) - higher is better
        "4G": {"good_min": 30.0, "degraded_min": 15.0},
        "5G": {"good_min": 200.0, "degraded_min": 100.0},
    },
    "ul_throughput": {  # Uplink Throughput (Mbps) - higher is better
        "4G": {"good_min": 10.0, "degraded_min": 5.0},
        "5G": {"good_min": 50.0, "degraded_min": 25.0},
    },
    "prb_util_dl": {  # PRB Utilization DL (%) - lower is better (saturation indicator)
        "4G": {"good_max": 60.0, "degraded_max": 80.0},
        "5G": {"good_max": 60.0, "degraded_max": 80.0},
    },
    "prb_util_ul": {  # PRB Utilization UL (%) - lower is better
        "4G": {"good_max": 50.0, "degraded_max": 70.0},
        "5G": {"good_max": 50.0, "degraded_max": 70.0},
    },
    # Coverage
    "rsrp": {  # Reference Signal Received Power (dBm) - higher (less negative) is better
        "4G": {"good_min": -95.0, "degraded_min": -105.0},
        "5G": {"good_min": -95.0, "degraded_min": -105.0},
    },
    "rsrq": {  # Reference Signal Received Quality (dB) - higher is better
        "4G": {"good_min": -10.0, "degraded_min": -15.0},
        "5G": {"good_min": -10.0, "degraded_min": -15.0},
    },
    "sinr": {  # Signal to Interference Noise Ratio (dB) - higher is better
        "4G": {"good_min": 15.0, "degraded_min": 5.0},
        "5G": {"good_min": 15.0, "degraded_min": 5.0},
    },
    # Latency
    "latency": {  # Latency (ms) - lower is better
        "4G": {"good_max": 50.0, "degraded_max": 100.0},
        "5G": {"good_max": 20.0, "degraded_max": 50.0},
    },
    "jitter": {  # Jitter (ms) - lower is better
        "4G": {"good_max": 30.0, "degraded_max": 50.0},
        "5G": {"good_max": 10.0, "degraded_max": 30.0},
    },
    # Availability
    "cell_availability": {  # Cell Availability (%) - higher is better
        "2G": {"good_min": 99.5, "degraded_min": 98.0},
        "3G": {"good_min": 99.5, "degraded_min": 98.0},
        "4G": {"good_min": 99.7, "degraded_min": 99.0},
        "5G": {"good_min": 99.7, "degraded_min": 99.0},
    },
}

# KPI Weights for Site Score Calculation (per technology)
KPI_WEIGHTS = {
    "2G": {
        "cssr": 0.30,
        "drop_rate": 0.25,
        "ho_sr": 0.20,
        "cell_availability": 0.25,
    },
    "3G": {
        "cssr": 0.25,
        "rrc_sr": 0.15,
        "drop_rate": 0.20,
        "ho_sr": 0.20,
        "cell_availability": 0.20,
    },
    "4G": {
        "cssr": 0.10,
        "rrc_sr": 0.15,
        "erab_sr": 0.15,
        "drop_rate": 0.15,
        "ho_sr": 0.10,
        "dl_throughput": 0.10,
        "prb_util_dl": 0.10,
        "rsrp": 0.05,
        "rsrq": 0.05,
        "latency": 0.05,
    },
    "5G": {
        "rrc_sr": 0.15,
        "erab_sr": 0.15,
        "drop_rate": 0.10,
        "ho_sr": 0.10,
        "dl_throughput": 0.15,
        "prb_util_dl": 0.10,
        "rsrp": 0.05,
        "rsrq": 0.05,
        "latency": 0.05,
        "sinr": 0.10,
    },
}

# Root Cause Mapping: KPI -> Root Cause Category
KPI_ROOT_CAUSE_MAP = {
    "cssr": "Availability",
    "rrc_sr": "Availability",
    "erab_sr": "Availability",
    "drop_rate": "Availability",
    "ho_sr": "Coverage",
    "dl_throughput": "Saturation",
    "ul_throughput": "Saturation",
    "prb_util_dl": "Saturation",
    "prb_util_ul": "Saturation",
    "rsrp": "Coverage",
    "rsrq": "Coverage",
    "sinr": "Coverage",
    "latency": "Saturation",
    "jitter": "Saturation",
    "cell_availability": "Availability",
}

ROOT_CAUSE_WEIGHTS = {
    "Saturation": 1.0,
    "Availability": 1.0,
    "Coverage": 1.0,
}

# =============================================================================
# M3: QoE SCORE THRESHOLDS
# =============================================================================
# QoE Indicators per service
QOE_INDICATORS = {
    "voice": {
        "mos": {"good_min": 4.0, "degraded_min": 3.0},  # MOS score
        "call_setup_time": {"good_max": 5.0, "degraded_max": 10.0},  # seconds
        "drop_rate": {"good_max": 1.0, "degraded_max": 2.0},  # %
    },
    "browsing": {
        "page_load_time": {"good_max": 3.0, "degraded_max": 6.0},  # seconds
        "success_rate": {"good_min": 98.0, "degraded_min": 95.0},  # %
        "throughput": {"good_min": 5.0, "degraded_min": 2.0},  # Mbps
    },
    "video": {
        "start_time": {"good_max": 2.0, "degraded_max": 5.0},  # seconds
        "rebuffer_ratio": {"good_max": 0.5, "degraded_max": 2.0},  # %
        "resolution_quality": {"good_min": 0.8, "degraded_min": 0.5},  # ratio HD/4K
        "throughput": {"good_min": 10.0, "degraded_min": 5.0},  # Mbps
    },
    "maxbox": {
        "startup_time": {"good_max": 3.0, "degraded_max": 6.0},  # seconds
        "freeze_ratio": {"good_max": 0.5, "degraded_max": 2.0},  # %
        "bitrate": {"good_min": 15.0, "degraded_min": 8.0},  # Mbps
        "availability": {"good_min": 99.5, "degraded_min": 98.0},  # %
    },
}

QOE_SERVICE_WEIGHTS = {
    "voice": 0.25,
    "browsing": 0.30,
    "video": 0.30,
    "maxbox": 0.15,
}

# Minimum eligible events per service to compute score
MIN_ELIGIBLE_EVENTS = {
    "voice": 5,
    "browsing": 10,
    "video": 5,
    "maxbox": 3,
}

# =============================================================================
# M4: BEHAVIOR & VALUE SEGMENTATION
# =============================================================================
SEGMENT_DEFINITIONS = {
    "new": {
        "max_lifetime_days": 90,
        "description": "Customers with lifetime <= 90 days",
    },
    "fragile": {
        "topup_drop_pct": 30.0,  # Top-up dropped >= 30% vs 3M avg
        "usage_drop_pct": 20.0,  # Usage dropped >= 20% vs 3M avg
        "description": "Significant drop in top-ups or usage",
    },
    "loyal": {
        "min_lifetime_days": 365,
        "min_topup_consistency": 0.8,  # 80% months with top-up
        "description": "Long-term, consistent customers",
    },
    "high_value": {
        "topup_percentile": 0.8,  # Top 20% by avg monthly top-up
        "usage_percentile": 0.7,  # Top 30% by usage
        "description": "High spenders with high usage",
    },
    "sos_credit_dependent": {
        "sos_frequency_pct": 0.3,  # SOS credit in >= 30% of months
        "description": "Frequently uses SOS/emergency credit",
    },
}

BEHAVIORAL_SCORE_WEIGHTS = {
    "usage_trend": 0.30,
    "topup_trend": 0.25,
    "lifetime_score": 0.15,
    "sos_dependency": 0.15,
    "complaint_history": 0.15,
}

# =============================================================================
# M5: COMPLAINTS ANALYSIS
# =============================================================================
COMPLAINT_FAMILIES = {
    "Technical": [
        "network", "coverage", "speed", "drop", "voice_quality",
        "data_not_working", "slow_internet", "no_signal"
    ],
    "Commercial": [
        "billing", "overcharge", "plan_change", "promo_not_applied",
        "topup_issue", "refund", "contract"
    ],
    "Cancellation": [
        "cancel_request", "port_out", "termination", "unsubscribe"
    ],
}

MULTI_COMPLAINANT_THRESHOLD = 3  # >= 3 calls same type same month
RECURRENCE_MONTHS = 2  # 2+ consecutive months same typology

# =============================================================================
# M6: CHURN PREDICTION
# =============================================================================
CHURN_CONFIG = {
    "mobile": {
        "target_col": "churn_mobile",
        "definition_days": 60,  # No activity for 60 days = churn
        "observation_window_months": 6,
        "prediction_horizon_days": 30,
    },
    "maxbox": {
        "target_col": "churn_maxbox",
        "definition_days": 90,
        "observation_window_months": 6,
        "prediction_horizon_days": 60,
    },
}

MODEL_CONFIG = {
    "test_size": 0.2,
    "random_state": 42,
    "n_estimators": 500,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "early_stopping_rounds": 50,
    "eval_metric": "auc",
    "n_splits_cv": 5,
}

FEATURE_GROUPS = {
    "demographic": ["age", "gender", "governorate", "delegation", "segment"],
    "usage": ["voice_minutes", "data_volume_gb", "sms_count", "session_count"],
    "financial": ["avg_monthly_topup", "topup_frequency", "arpu", "sos_count"],
    "network": ["avg_qos_score", "site_availability", "coverage_quality"],
    "qoe": ["voice_qoe", "data_qoe", "video_qoe", "maxbox_qoe", "overall_qoe"],
    "behavioral": ["tenure_days", "topup_trend", "usage_trend", "complaint_count"],
    "complaints": ["tech_complaints", "comm_complaints", "cancel_complaints", "multi_complainant_flag"],
}

# =============================================================================
# M7: SERVICE DEGRADATION PREDICTION
# =============================================================================
DEGRADATION_CONFIG = {
    "lookback_days": 90,
    "prediction_horizon_days": 14,
    "min_samples_per_site": 30,
    "event_windows": {
        "ramadan": {"days_before": 7, "days_after": 30},
        "eid": {"days_before": 3, "days_after": 7},
        "sports_match": {"days_before": 1, "days_after": 2},
        "national_holiday": {"days_before": 1, "days_after": 1},
    },
}

# =============================================================================
# M8: PREDICTIVE CX KPIs
# =============================================================================
PREDICTIVE_KPI_CONFIG = {
    "horizons": [30, 90],  # days
    "aggregation_levels": ["site", "delegation", "governorate", "offer", "national"],
    "kpis": [
        "complaint_rate_per_1000",
        "repeat_complaint_rate",
        "churn_rate",
    ],
    "confidence_level": 0.95,
    "min_history_months": 6,
}

# =============================================================================
# M9: CURATIVE ACTIONS
# =============================================================================
CURATIVE_CONFIG = {
    "recurrence_weeks": 4,
    "degradation_threshold": ACTION_THRESHOLD,  # 65
    "action_types": {
        "network_optimization": {
            "trigger": "qos_score < 65",
            "actions": ["Parameter tuning", "Capacity upgrade", "Antenna tilt adjustment", "Carrier addition"],
            "estimated_impact_days": 7,
        },
        "coverage_improvement": {
            "trigger": "coverage_root_cause_dominant",
            "actions": ["New site deployment", "Repeater installation", "Small cell deployment"],
            "estimated_impact_days": 60,
        },
        "capacity_expansion": {
            "trigger": "saturation_root_cause_dominant",
            "actions": ["Sector split", "Bandwidth upgrade", "Massive MIMO", "Carrier aggregation"],
            "estimated_impact_days": 30,
        },
        "customer_care": {
            "trigger": "qoe_score < 65 AND behavioral_score < 65",
            "actions": ["Proactive outreach", "Compensation offer", "Plan optimization", "Device check"],
            "estimated_impact_days": 3,
        },
    },
}

# =============================================================================
# M10: PRIORITIZATION
# =============================================================================
PRIORITIZATION_CONFIG = {
    "site_priority_formula": {
        "impacted_customers_weight": 1.0,
        "severity_weight": 1.5,  # (65 - score) normalized
        "recurrence_weight": 1.2,  # weeks below threshold in last 4
        "churn_risk_weight": 1.3,
    },
    "customer_priority_formula": {
        "severity_weight": 1.5,  # (65 - global_score)
        "churn_probability_weight": 2.0,
        "customer_value_weight": 1.0,  # normalized ARPU
        "recurrence_weight": 1.2,
    },
    "top_n_sites": 50,
    "top_n_customers": 200,
}

# =============================================================================
# DATABASE CONFIG
# =============================================================================
DB_CONFIG = {
    "duckdb_path": str(DATA_OUTPUT / "cx_pulse.duckdb"),
    "sqlite_path": str(DATA_OUTPUT / "cx_pulse.sqlite"),
    "tables": {
        "national_kpis": "national_kpis",
        "governorate_kpis": "governorate_kpis",
        "delegation_kpis": "delegation_kpis",
        "site_kpis": "site_kpis",
        "customer_scores": "customer_scores",
        "site_priority": "site_priority",
        "customer_priority": "customer_priority",
        "churn_predictions": "churn_predictions",
        "degradation_predictions": "degradation_predictions",
        "predictive_kpis": "predictive_kpis",
        "curative_actions": "curative_actions",
        "data_quality_report": "data_quality_report",
    },
}

# =============================================================================
# EXPORT FORMATS
# =============================================================================
EXPORT_FORMATS = ["parquet", "csv"]
COMPRESSION = "snappy"