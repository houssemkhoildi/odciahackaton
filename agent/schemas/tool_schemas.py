"""
CX Pulse 2026 - Agent Tool Schemas
OpenAI/Gemini/LangChain compatible function calling definitions
"""

from typing import Dict, List, Optional, Any, Literal
from pydantic import BaseModel, Field
from datetime import date
from enum import Enum


# =============================================================================
# ENUMS & TYPES
# =============================================================================

class ZoneLevel(str, Enum):
    NATIONAL = "national"
    GOVERNORATE = "governorate"
    DELEGATION = "delegation"
    SITE = "site"


class Period(str, Enum):
    DAY = "Day"
    WEEK = "Week"
    MONTH = "Month"


class ProductLine(str, Enum):
    ALL = "All"
    MOBILE_PREPAID = "Mobile Prepaid"
    MOBILE_HYBRID = "Mobile Hybrid"
    MAXBOX = "Maxbox"


class CustomerSegment(str, Enum):
    ALL = "All"
    NEW = "New"
    FRAGILE = "Fragile"
    LOYAL = "Loyal"
    HIGH_VALUE = "High Value"
    SOS_DEPENDENT = "SOS Credit Dependent"


class UsageType(str, Enum):
    ALL = "All"
    VOICE = "Voice"
    DATA = "Data"
    STREAMING = "Streaming"
    MAXBOX_ACCESS = "Maxbox Access"


class ActionType(str, Enum):
    NETWORK_OPTIMIZATION = "network_optimization"
    COVERAGE_IMPROVEMENT = "coverage_improvement"
    CAPACITY_EXPANSION = "capacity_expansion"
    CUSTOMER_CARE = "customer_care"


class MetricType(str, Enum):
    GLOBAL_SCORE = "global_score"
    QOE_SCORE = "qoe_score"
    QOS_SCORE = "qos_score"
    BEHAVIORAL_SCORE = "behavioral_score"
    CHURN_PROBABILITY = "churn_probability"
    COMPLAINT_RATE = "complaint_rate"
    PCT_BELOW_65 = "pct_below_65"
    IMPACTED_CUSTOMERS = "impacted_customers"


# =============================================================================
# TOOL INPUT SCHEMAS
# =============================================================================

class GetZoneDiagnosticsInput(BaseModel):
    zone_name: str = Field(..., description="Name of the zone (e.g., 'Kasserine', 'Tunis', 'Site_KSR-014')")
    level: ZoneLevel = Field(..., description="Administrative level of the zone")
    period: Period = Field(default=Period.MONTH, description="Analysis period")
    product_line: ProductLine = Field(default=ProductLine.ALL, description="Product line filter")
    segment: CustomerSegment = Field(default=CustomerSegment.ALL, description="Customer segment filter")
    usage: UsageType = Field(default=UsageType.ALL, description="Usage type filter")


class ExplainClientChurnInput(BaseModel):
    client_id: str = Field(..., description="Pseudonymized customer ID (e.g., 'CUST_001234')")
    include_shap: bool = Field(default=True, description="Include SHAP feature importance breakdown")


class CompareZonesOrPeriodsInput(BaseModel):
    entity_1: str = Field(..., description="First entity identifier (zone name or period)")
    entity_2: str = Field(..., description="Second entity identifier (zone name or period)")
    metric: MetricType = Field(..., description="Metric to compare")
    level: ZoneLevel = Field(default=ZoneLevel.GOVERNORATE, description="Administrative level for zone comparison")
    period: Period = Field(default=Period.MONTH, description="Period for zone comparison")


class FilterMapViewInput(BaseModel):
    gouvernorat: Optional[str] = Field(None, description="Governorate name to zoom to")
    product_line: ProductLine = Field(default=ProductLine.ALL, description="Product line filter")
    segment: CustomerSegment = Field(default=CustomerSegment.ALL, description="Customer segment filter")
    usage: UsageType = Field(default=UsageType.ALL, description="Usage type filter")
    map_layer: Optional[str] = Field(None, description="Map layer to activate: qoe, qos, churn, complaints, technologies")


class PreparePopulationExportInput(BaseModel):
    zone_name: str = Field(..., description="Zone name to export from")
    level: ZoneLevel = Field(default=ZoneLevel.GOVERNORATE, description="Administrative level")
    min_churn_risk: float = Field(default=0.5, ge=0.0, le=1.0, description="Minimum churn probability threshold (0-1)")
    segment: CustomerSegment = Field(default=CustomerSegment.ALL, description="Customer segment filter")
    product_line: ProductLine = Field(default=ProductLine.ALL, description="Product line filter")
    include_shap: bool = Field(default=False, description="Include SHAP explanations in export")


class CreateCurativeActionInput(BaseModel):
    site_id: str = Field(..., description="Site identifier (e.g., 'SITE_014')")
    action_type: ActionType = Field(..., description="Type of curative action")
    description: str = Field(..., min_length=10, max_length=500, description="Detailed action description")
    estimated_impact_days: int = Field(default=14, ge=1, le=365, description="Estimated days to see impact")
    priority_score: Optional[float] = Field(None, ge=0, description="Optional priority score")


# =============================================================================
# TOOL OUTPUT SCHEMAS
# =============================================================================

class ZoneDiagnosticsOutput(BaseModel):
    zone_name: str
    level: str
    period: str
    filters_applied: Dict[str, str]
    
    # Core metrics
    evaluated_customers: int
    impacted_customers: int  # score < 65
    pct_below_65: float
    avg_global_score: Optional[float]
    avg_qoe_score: Optional[float]
    avg_qos_score: Optional[float]
    avg_behavioral_score: Optional[float]
    coverage_pct: float
    
    # Trend
    trend_vs_previous_pct: Optional[float]
    
    # Degraded usages
    top_degraded_usages: List[Dict[str, Any]]
    
    # Root cause
    root_cause: str
    root_cause_details: Dict[str, float]
    
    # Critical alerts
    critical_alerts: List[str]
    
    # Worst performing sub-zones
    worst_sub_zones: List[Dict[str, Any]]
    
    # Data provenance
    data_sources: List[str]
    data_period: str
    confidence: str = "HIGH"
    
    # For frontend actions
    ui_action: Optional[Dict[str, Any]] = None


class ClientChurnExplanationOutput(BaseModel):
    client_id: str
    global_score: Optional[float]
    rating: str
    
    # Component scores
    qoe_score: Optional[float]
    qos_score: Optional[float]
    behavioral_score: Optional[float]
    weights_used: Dict[str, float]
    
    # Churn prediction
    churn_probability: Optional[float]
    churn_risk_level: str
    model_auc: Optional[float]
    model_version: str
    
    # SHAP feature importance (top drivers)
    shap_drivers: List[Dict[str, Any]]
    
    # Profile context
    segment: str
    offer: str
    tenure_days: int
    arpu: float
    sos_credit_dependent: bool
    
    # Complaint history
    total_complaints: int
    recent_complaints: int
    is_multi_complainant: bool
    is_recurring_complainant: bool
    
    # Usage scores
    usage_scores: Dict[str, Optional[float]]
    
    # Data provenance
    data_sources: List[str]
    data_period: str
    confidence: str = "HIGH"
    
    # For frontend actions
    ui_action: Optional[Dict[str, Any]] = None


class ComparisonOutput(BaseModel):
    entity_1: str
    entity_2: str
    metric: str
    level: str
    period: str
    
    # Values
    value_1: Optional[float]
    value_2: Optional[float]
    difference: Optional[float]
    difference_pct: Optional[float]
    
    # Context
    entity_1_context: Dict[str, Any]
    entity_2_context: Dict[str, Any]
    
    # Interpretation
    interpretation: str
    significance: str  # "significant", "moderate", "minimal", "not_evaluated"
    
    # Data provenance
    data_sources: List[str]
    data_period: str
    confidence: str = "HIGH"


class FilterMapOutput(BaseModel):
    success: bool
    message: str
    filters_applied: Dict[str, Any]
    ui_command: Dict[str, Any]  # Frontend command to execute


class PopulationExportOutput(BaseModel):
    zone_name: str
    level: str
    filters_applied: Dict[str, Any]
    
    # Summary
    total_matching_customers: int
    total_evaluated_customers: int
    estimated_file_size_mb: float
    estimated_rows: int
    columns: List[str]
    
    # Preview (first 5 rows)
    preview: List[Dict[str, Any]]
    
    # Confirmation required
    requires_confirmation: bool = True
    confirmation_message: str
    
    # Export ID for confirmation
    export_id: str


class CurativeActionOutput(BaseModel):
    success: bool
    action_id: str
    site_id: str
    action_type: str
    description: str
    estimated_impact_days: int
    priority_score: float
    status: str = "To validate"
    created_at: str
    requires_confirmation: bool = True
    confirmation_message: str


# =============================================================================
# FUNCTION CALLING DEFINITIONS (OpenAI/Gemini compatible)
# =============================================================================

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_zone_diagnostics",
            "description": "Fetch comprehensive diagnostics for a geographic zone (governorate, delegation, site, or national). Returns scores, impacted customer counts, top degraded usages, probable network root cause, critical alerts, and worst sub-zones. Use this to explain why a zone is red/orange/yellow on the map.",
            "parameters": {
                "type": "object",
                "properties": {
                    "zone_name": {"type": "string", "description": "Name of the zone (e.g., 'Kasserine', 'Tunis', 'Site_KSR-014')"},
                    "level": {"type": "string", "enum": ["national", "governorate", "delegation", "site"], "description": "Administrative level of the zone"},
                    "period": {"type": "string", "enum": ["Day", "Week", "Month"], "default": "Month", "description": "Analysis period"},
                    "product_line": {"type": "string", "enum": ["All", "Mobile Prepaid", "Mobile Hybrid", "Maxbox"], "default": "All", "description": "Product line filter"},
                    "segment": {"type": "string", "enum": ["All", "New", "Fragile", "Loyal", "High Value", "SOS Credit Dependent"], "default": "All", "description": "Customer segment filter"},
                    "usage": {"type": "string", "enum": ["All", "Voice", "Data", "Streaming", "Maxbox Access"], "default": "All", "description": "Usage type filter"}
                },
                "required": ["zone_name", "level"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "explain_client_churn",
            "description": "Fetch detailed churn risk explanation for a specific pseudonymized customer. Returns QoE/QoS/Behavioral component scores, global score with weights, churn probability with model AUC, top 3 SHAP feature drivers, complaint history, segment, tenure, ARPU, and usage scores. Use this to explain individual customer risk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "client_id": {"type": "string", "description": "Pseudonymized customer ID (e.g., 'CUST_001234')"},
                    "include_shap": {"type": "boolean", "default": True, "description": "Include SHAP feature importance breakdown"}
                },
                "required": ["client_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "compare_zones_or_periods",
            "description": "Compare two zones (governorates/sites) or two time periods side-by-side on a specific metric. Returns values for both entities, difference, percentage difference, context, and interpretation. Use for 'compare Sfax vs Tunis' or 'compare this month vs last month'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_1": {"type": "string", "description": "First entity identifier (zone name or period)"},
                    "entity_2": {"type": "string", "description": "Second entity identifier (zone name or period)"},
                    "metric": {"type": "string", "enum": ["global_score", "qoe_score", "qos_score", "behavioral_score", "churn_probability", "complaint_rate", "pct_below_65", "impacted_customers"], "description": "Metric to compare"},
                    "level": {"type": "string", "enum": ["national", "governorate", "delegation", "site"], "default": "governorate", "description": "Administrative level for zone comparison"},
                    "period": {"type": "string", "enum": ["Day", "Week", "Month"], "default": "Month", "description": "Period for zone comparison"}
                },
                "required": ["entity_1", "entity_2", "metric"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "filter_map_view",
            "description": "Update the interactive map view by applying filters and optionally zooming to a governorate. Returns a UI command that the frontend executes to update the map. Use this when the user says 'show me Sfax' or 'filter for Maxbox customers'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "gouvernorat": {"type": "string", "description": "Governorate name to zoom to (e.g., 'Sfax', 'Tunis')"},
                    "product_line": {"type": "string", "enum": ["All", "Mobile Prepaid", "Mobile Hybrid", "Maxbox"], "default": "All", "description": "Product line filter"},
                    "segment": {"type": "string", "enum": ["All", "New", "Fragile", "Loyal", "High Value", "SOS Credit Dependent"], "default": "All", "description": "Customer segment filter"},
                    "usage": {"type": "string", "enum": ["All", "Voice", "Data", "Streaming", "Maxbox Access"], "default": "All", "description": "Usage type filter"},
                    "map_layer": {"type": "string", "description": "Map layer to activate: qoe, qos, churn, complaints, technologies"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_population_export",
            "description": "Query customers matching criteria (zone, churn risk threshold, segment) and return a summary with preview. DOES NOT generate the CSV yet - requires explicit user confirmation first. Returns export_id for subsequent confirmation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "zone_name": {"type": "string", "description": "Zone name to export from"},
                    "level": {"type": "string", "enum": ["national", "governorate", "delegation", "site"], "default": "governorate", "description": "Administrative level"},
                    "min_churn_risk": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5, "description": "Minimum churn probability threshold (0-1)"},
                    "segment": {"type": "string", "enum": ["All", "New", "Fragile", "Loyal", "High Value", "SOS Credit Dependent"], "default": "All", "description": "Customer segment filter"},
                    "product_line": {"type": "string", "enum": ["All", "Mobile Prepaid", "Mobile Hybrid", "Maxbox"], "default": "All", "description": "Product line filter"},
                    "include_shap": {"type": "boolean", "default": False, "description": "Include SHAP explanations in export"}
                },
                "required": ["zone_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_curative_action",
            "description": "Log a new curative action into the prioritized action plan for a specific site. REQUIRES explicit user confirmation before creation. Returns action details for confirmation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "site_id": {"type": "string", "description": "Site identifier (e.g., 'SITE_014')"},
                    "action_type": {"type": "string", "enum": ["network_optimization", "coverage_improvement", "capacity_expansion", "customer_care"], "description": "Type of curative action"},
                    "description": {"type": "string", "minLength": 10, "maxLength": 500, "description": "Detailed action description"},
                    "estimated_impact_days": {"type": "integer", "minimum": 1, "maximum": 365, "default": 14, "description": "Estimated days to see impact"},
                    "priority_score": {"type": "number", "minimum": 0, "description": "Optional priority score"}
                },
                "required": ["site_id", "action_type", "description"]
            }
        }
    }
]

# =============================================================================
# AGENT RESPONSE SCHEMA
# =============================================================================

class AgentResponse(BaseModel):
    """Structured response from the agent including both text and UI actions."""
    message: str = Field(..., description="Markdown response to display to user")
    ui_actions: List[Dict[str, Any]] = Field(default_factory=list, description="Frontend commands to execute")
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list, description="Tool calls made during this turn")
    requires_confirmation: bool = Field(default=False, description="Whether user confirmation is needed before proceeding")
    confirmation_context: Optional[Dict[str, Any]] = Field(default=None, description="Context for pending confirmation")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")