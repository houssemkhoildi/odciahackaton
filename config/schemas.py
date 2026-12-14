"""
CX Pulse 2026 - Data Schemas
Pydantic models for data validation and documentation of expected columns.
"""

from typing import Optional, List, Literal
from pydantic import BaseModel, Field
from datetime import date, datetime
from enum import Enum


class Technology(str, Enum):
    G2 = "2G"
    G3 = "3G"
    G4 = "4G"
    G5 = "5G"


class ServiceType(str, Enum):
    VOICE = "voice"
    BROWSING = "browsing"
    VIDEO = "video"
    MAXBOX = "maxbox"


class ComplaintFamily(str, Enum):
    TECHNICAL = "Technical"
    COMMERCIAL = "Commercial"
    CANCELLATION = "Cancellation"


class CustomerSegment(str, Enum):
    NEW = "New"
    FRAGILE = "Fragile"
    LOYAL = "Loyal"
    HIGH_VALUE = "High Value"
    SOS_DEPENDENT = "SOS Credit Dependent"


class Rating(str, Enum):
    VERY_GOOD = "Very Good"
    SATISFACTORY = "Satisfactory"
    DEGRADED = "Degraded"
    HEAVILY_DEGRADED = "Heavily Degraded"
    CRITICAL = "Critical"


# =============================================================================
# INPUT DATA SCHEMAS
# =============================================================================

class KpiReseauDaily(BaseModel):
    """Daily network KPI per site/cell (12 months)"""
    date: date
    site_id: str
    cell_id: str
    technology: Technology
    # Accessibility
    cssr: Optional[float] = None
    rrc_sr: Optional[float] = None
    erab_sr: Optional[float] = None
    # Retainability
    drop_rate: Optional[float] = None
    ho_sr: Optional[float] = None
    # Throughput/Capacity
    dl_throughput: Optional[float] = None
    ul_throughput: Optional[float] = None
    prb_util_dl: Optional[float] = None
    prb_util_ul: Optional[float] = None
    # Coverage
    rsrp: Optional[float] = None
    rsrq: Optional[float] = None
    sinr: Optional[float] = None
    # Latency
    latency: Optional[float] = None
    jitter: Optional[float] = None
    # Availability
    cell_availability: Optional[float] = None
    # Volume
    traffic_erlang: Optional[float] = None
    connected_users: Optional[int] = None


class KpiReseauHourly(BaseModel):
    """Hourly network KPI per site/cell (4 months, 4G/5G)"""
    datetime: datetime
    site_id: str
    cell_id: str
    technology: Literal[Technology.G4, Technology.G5]
    # Same KPIs as daily but hourly granularity
    cssr: Optional[float] = None
    rrc_sr: Optional[float] = None
    erab_sr: Optional[float] = None
    drop_rate: Optional[float] = None
    ho_sr: Optional[float] = None
    dl_throughput: Optional[float] = None
    ul_throughput: Optional[float] = None
    prb_util_dl: Optional[float] = None
    prb_util_ul: Optional[float] = None
    rsrp: Optional[float] = None
    rsrq: Optional[float] = None
    sinr: Optional[float] = None
    latency: Optional[float] = None
    jitter: Optional[float] = None
    cell_availability: Optional[float] = None
    connected_users: Optional[int] = None


class ClientBssMonthly(BaseModel):
    """Monthly BSS customer data (11 months)"""
    customer_id: str
    month: date  # First day of month
    # Identification
    site_id: Optional[str] = None  # Main site
    governorate: str
    delegation: str
    offer_name: str
    offer_type: Literal["Mobile", "Maxbox"]
    # Status
    status: Literal["Active", "Suspended", "Terminated"]
    activation_date: date
    lifetime_days: int
    # Usage
    voice_minutes: float
    data_volume_gb: float
    sms_count: int
    session_count: int
    # Financial
    topup_amount: float
    topup_count: int
    arpu: float
    # Options & SOS
    active_options: List[str] = []
    sos_credit_used: bool = False
    sos_credit_amount: float = 0.0


class SmartcareDaily(BaseModel):
    """Daily QoE per customer per service (15/7 days)"""
    date: date
    customer_id: str
    service: ServiceType
    # Voice
    mos: Optional[float] = None
    call_setup_time: Optional[float] = None
    call_drop_rate: Optional[float] = None
    # Browsing
    page_load_time: Optional[float] = None
    browsing_success_rate: Optional[float] = None
    browsing_throughput: Optional[float] = None
    # Video
    video_start_time: Optional[float] = None
    rebuffer_ratio: Optional[float] = None
    resolution_quality: Optional[float] = None
    video_throughput: Optional[float] = None
    # Maxbox
    maxbox_startup_time: Optional[float] = None
    freeze_ratio: Optional[float] = None
    bitrate: Optional[float] = None
    availability: Optional[float] = None
    # Volume
    eligible_events: int = 0


class ReclamationsMonthly(BaseModel):
    """Monthly complaints per customer (11 months since Jan 2026)"""
    customer_id: str
    month: date
    complaint_date: date
    reason: str
    typology: str
    family: ComplaintFamily
    resolved: bool
    resolution_days: Optional[int] = None


class Incidents(BaseModel):
    """Incidents per customer and service (11 months)"""
    customer_id: str
    date: date
    service: ServiceType
    incident_type: str
    severity: Literal["Low", "Medium", "High", "Critical"]
    duration_minutes: Optional[int] = None
    resolved: bool


class SiteReference(BaseModel):
    """Site/Cell -> Delegation -> Governorate reference"""
    site_id: str
    cell_id: str
    technology: Technology
    site_name: str
    delegation: str
    governorate: str
    latitude: float
    longitude: float
    azimuth: Optional[float] = None
    height: Optional[float] = None
    bands: List[str] = []


# =============================================================================
# OUTPUT SCHEMAS
# =============================================================================

class NetworkScoreOutput(BaseModel):
    """M2 Output: Network Score per site"""
    site_id: str
    governorate: str
    delegation: str
    date: date
    technology: Technology
    kpi_scores: dict  # {kpi_name: score_0_100}
    kpi_classifications: dict  # {kpi_name: "Good"/"Degraded"/"Bad"}
    site_qos_score: float  # /100
    root_cause: Literal["Saturation", "Availability", "Coverage", "Mixed", "Not Evaluated"]
    root_cause_scores: dict  # {cause: score}


class QoeScoreOutput(BaseModel):
    """M3 Output: QoE Score per customer"""
    customer_id: str
    date: date
    voice_score: Optional[float] = None
    browsing_score: Optional[float] = None
    video_score: Optional[float] = None
    maxbox_score: Optional[float] = None
    overall_qoe_score: Optional[float] = None
    service_eligible_events: dict  # {service: count}


class BehavioralScoreOutput(BaseModel):
    """M4 Output: Behavioral Score & Segment per customer"""
    customer_id: str
    month: date
    segment: CustomerSegment
    usage_trend_score: float
    topup_trend_score: float
    lifetime_score: float
    sos_dependency_score: float
    complaint_history_score: float
    behavioral_score: float  # /100


class GlobalScoreOutput(BaseModel):
    """M4 Output: Global Customer Score"""
    customer_id: str
    month: date
    qoe_score: Optional[float] = None
    behavioral_score: Optional[float] = None
    qos_score: Optional[float] = None
    global_score: float  # /100
    rating: Rating
    action_needed: bool
    weights_used: dict  # Actual weights after re-weighting for NaN


class ComplaintsAggOutput(BaseModel):
    """M5 Output: Complaints aggregated"""
    governorate: str
    delegation: Optional[str] = None
    site_id: Optional[str] = None
    month: date
    family: ComplaintFamily
    complaint_count: int
    rate_per_1000: float
    multi_complainant_count: int
    recurring_complaint_count: int
    unresolved_rate: float


class ChurnPredictionOutput(BaseModel):
    """M6 Output: Churn predictions with SHAP"""
    customer_id: str
    prediction_date: date
    churn_probability: float
    model_version: str
    shap_values: dict  # {feature: shap_value}
    top_risk_factors: List[str]


class DegradationPredictionOutput(BaseModel):
    """M7 Output: Service degradation prediction per site"""
    site_id: str
    prediction_date: date
    horizon_days: int
    predicted_qos_score: float
    current_qos_score: float
    degradation_probability: float
    key_drivers: List[str]
    event_impact: Optional[dict] = None


class PredictiveKpiOutput(BaseModel):
    """M8 Output: Predictive CX KPIs"""
    aggregation_level: str
    aggregation_key: str  # site_id, governorate, etc.
    prediction_date: date
    horizon_days: int
    kpi_name: str
    predicted_value: float
    observed_value: Optional[float] = None
    variance: Optional[float] = None
    ci_lower: float
    ci_upper: float
    confidence_level: float


class CurativeActionOutput(BaseModel):
    """M9 Output: Recommended curative actions"""
    site_id: str
    governorate: str
    delegation: str
    detection_date: date
    weeks_below_threshold: int
    current_global_score: float
    root_cause: str
    recommended_action: str
    action_type: str
    estimated_impact_days: int
    impacted_customers: int
    priority_score: float


class PriorityOutput(BaseModel):
    """M10 Output: Prioritized sites/customers"""
    entity_type: Literal["site", "customer"]
    entity_id: str
    governorate: str
    delegation: Optional[str] = None
    priority_score: float
    rank: int
    severity: float
    churn_risk: float
    customer_value: float
    recurrence: int
    impacted_customers: int  # For sites
    recommended_action: str


# =============================================================================
# DATA QUALITY REPORT SCHEMA
# =============================================================================

class DataQualityMetric(BaseModel):
    dataset: str
    total_rows: int
    total_columns: int
    missing_rate_pct: float
    duplicate_rows: int
    join_rate_pct: Optional[float] = None
    date_range: Optional[dict] = None
    column_stats: dict  # {col: {dtype, missing_pct, unique_count, min, max, mean}}


class DataQualityReport(BaseModel):
    timestamp: datetime
    datasets: List[DataQualityMetric]
    overall_join_rates: dict
    critical_issues: List[str]
    warnings: List[str]