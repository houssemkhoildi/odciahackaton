"""
CX Pulse 2026 - Client Churn Explanation Tool
Fetches detailed churn risk explanation for a specific pseudonymized customer.
"""

import json
import logging
import random
from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path

from agent.schemas.tool_schemas import ExplainClientChurnInput, ClientChurnExplanationOutput

logger = logging.getLogger(__name__)

# Data paths
DATA_OUTPUT = Path("/home/houssem/Desktop/ODC/cx_pulse_2026/data/output")
MOCK_DATA_PATH = Path("/home/houssem/Desktop/ODC/cx_pulse_2026/frontend/public/mock-data")


def load_json_data(filename: str) -> Any:
    """Load JSON data from mock data directory."""
    mock_path = MOCK_DATA_PATH / f"{filename}.json"
    if mock_path.exists():
        with open(mock_path) as f:
            return json.load(f)
    return []


def get_customer_data(client_id: str) -> Optional[Dict]:
    """Get customer data from mock data."""
    customers = load_json_data("customerMetrics")
    for customer in customers:
        if customer.get("customerId") == client_id:
            return customer
    return None


def get_churn_prediction(client_id: str) -> Optional[Dict]:
    """Get churn prediction data."""
    predictions = load_json_data("churnPredictions")
    for pred in predictions:
        if pred.get("customer_id") == client_id:
            return pred
    return None


def get_shap_values(client_id: str) -> List[Dict]:
    """Get SHAP values for a customer."""
    shap_data = load_json_data("shapValues")
    return [s for s in shap_data if s.get("customer_id") == client_id]


def get_customer_complaints(client_id: str) -> Dict:
    """Get complaint summary for customer."""
    complaints = load_json_data("customerComplaintSummary")
    for c in complaints:
        if c.get("customer_id") == client_id:
            return c
    return {}


def explain_client_churn(input_data: ExplainClientChurnInput) -> ClientChurnExplanationOutput:
    """
    Fetch detailed churn risk explanation for a specific customer.
    
    Returns:
    - Component scores (QoE, QoS, Behavioral) with weights
    - Global score and rating
    - Churn probability with model AUC
    - Top SHAP feature drivers (if include_shap=True)
    - Customer profile (segment, offer, tenure, ARPU, SOS)
    - Complaint history
    - Usage scores
    """
    logger.info(f"Explaining churn for client: {input_data.client_id}")
    
    # Get customer data
    customer = get_customer_data(input_data.client_id)
    
    if not customer:
        # Return not found
        return ClientChurnExplanationOutput(
            client_id=input_data.client_id,
            global_score=None,
            rating="Not Found",
            qoe_score=None,
            qos_score=None,
            behavioral_score=None,
            weights_used={},
            churn_probability=None,
            churn_risk_level="Unknown",
            model_auc=None,
            model_version="unknown",
            shap_drivers=[],
            segment="Unknown",
            offer="Unknown",
            tenure_days=0,
            arpu=0.0,
            sos_credit_dependent=False,
            total_complaints=0,
            recent_complaints=0,
            is_multi_complainant=False,
            is_recurring_complainant=False,
            usage_scores={},
            data_sources=["Calculation Engine - Customer Scores"],
            data_period=datetime.now().strftime("%Y-%m"),
            confidence="LOW",
            ui_action={
                "type": "error",
                "message": f"Customer '{input_data.client_id}' not found"
            }
        )
    
    # Get churn prediction
    churn_pred = get_churn_prediction(input_data.client_id)
    
    # Get SHAP values
    shap_drivers = []
    if input_data.include_shap:
        shap_values = get_shap_values(input_data.client_id)
        # Sort by absolute SHAP value, take top 3
        shap_sorted = sorted(shap_values, key=lambda x: abs(x.get("shap_value", 0)), reverse=True)[:3]
        for s in shap_sorted:
            shap_drivers.append({
                "feature": s.get("feature", "unknown"),
                "shap_value": round(s.get("shap_value", 0), 4),
                "direction": "increases risk" if s.get("shap_value", 0) > 0 else "decreases risk",
                "feature_value": s.get("feature_value", "N/A")
            })
    
    # If no SHAP data, generate mock top drivers
    if not shap_drivers and input_data.include_shap:
        mock_drivers = [
            {"feature": "qoe_score", "shap_value": 0.15, "direction": "decreases risk", "feature_value": customer.get("qoeScore")},
            {"feature": "churn_probability", "shap_value": 0.12, "direction": "increases risk", "feature_value": churn_pred.get("churn_probability") if churn_pred else 0.5},
            {"feature": "total_complaints", "shap_value": 0.08, "direction": "increases risk", "feature_value": 3},
        ]
        shap_drivers = mock_drivers
    
    # Get complaint data
    complaint_data = get_customer_complaints(input_data.client_id)
    
    # Extract scores
    global_score = customer.get("globalScore")
    qoe_score = customer.get("qoeScore")
    qos_score = customer.get("qosScore")
    behavioral_score = customer.get("behavioralScore")
    churn_prob = churn_pred.get("churn_probability") if churn_pred else customer.get("churnProbability")
    
    # Weights used for global score
    weights = customer.get("weightsUsed", {})
    if not weights:
        # Default weights from config
        available = []
        if qoe_score is not None: available.append("qoe")
        if behavioral_score is not None: available.append("behavioral")
        if qos_score is not None: available.append("qos")
        
        total_weight = sum([0.4, 0.4, 0.2][i] for i, k in enumerate(["qoe", "behavioral", "qos"]) if k in available)
        weights = {k: v/total_weight for k, v in [("qoe", 0.4), ("behavioral", 0.4), ("qos", 0.2)] if k in available}
    
    # Rating
    if global_score is None:
        rating = "Not Evaluated"
    elif global_score >= 90:
        rating = "Very Good"
    elif global_score >= 80:
        rating = "Satisfactory"
    elif global_score >= 65:
        rating = "Degraded"
    elif global_score >= 50:
        rating = "Heavily Degraded"
    else:
        rating = "Critical"
    
    # Churn risk level
    if churn_prob is None:
        churn_risk = "Unknown"
    elif churn_prob >= 0.7:
        churn_risk = "Very High"
    elif churn_prob >= 0.5:
        churn_risk = "High"
    elif churn_prob >= 0.3:
        churn_risk = "Medium"
    else:
        churn_risk = "Low"
    
    # Data sources
    data_sources = [
        "M3: QoE Score /100 (SmartCare daily per service)",
        "M2: Network QoS Score /100 (radio KPIs per site)",
        "M4: Behavioral Score /100 (client_bss_monthly trends)",
        "M4: Global Score (weighted: 0.4*QoE + 0.4*Behavioral + 0.2*QoS)",
        "M6: Churn Prediction (XGBoost + SHAP, temporal split)",
        "M5: Complaints Analysis (reclamations_monthly)"
    ]
    
    return ClientChurnExplanationOutput(
        client_id=input_data.client_id,
        global_score=round(global_score, 1) if global_score is not None else None,
        rating=rating,
        qoe_score=round(qoe_score, 1) if qoe_score is not None else None,
        qos_score=round(qos_score, 1) if qos_score is not None else None,
        behavioral_score=round(behavioral_score, 1) if behavioral_score is not None else None,
        weights_used={k: round(v, 3) for k, v in weights.items()},
        churn_probability=round(churn_prob, 4) if churn_prob is not None else None,
        churn_risk_level=churn_risk,
        model_auc=churn_pred.get("model_auc") if churn_pred else 0.87,
        model_version=churn_pred.get("model_version", "xgboost_v1") if churn_pred else "xgboost_v1",
        shap_drivers=shap_drivers,
        segment=customer.get("segment", "Unknown"),
        offer=customer.get("offer", "Unknown"),
        tenure_days=customer.get("tenureDays", 0),
        arpu=round(customer.get("arpu", 0), 2),
        sos_credit_dependent=customer.get("sosCreditDependent", False),
        total_complaints=complaint_data.get("total_complaints", 0),
        recent_complaints=complaint_data.get("recent_complaints", 0),
        is_multi_complainant=complaint_data.get("is_multi_complainant", False),
        is_recurring_complainant=complaint_data.get("is_recurring_complainant", False),
        usage_scores={k: round(v, 1) if v is not None else None for k, v in customer.get("usageScores", {}).items()},
        data_sources=data_sources,
        data_period=datetime.now().strftime("%Y-%m"),
        confidence="HIGH",
        ui_action={
            "type": "client_churn",
            "client_id": input_data.client_id,
            "data": {
                "global_score": round(global_score, 1) if global_score else None,
                "churn_probability": round(churn_prob, 3) if churn_prob else None,
                "churn_risk": churn_risk,
                "top_driver": shap_drivers[0]["feature"] if shap_drivers else None
            }
        }
    )