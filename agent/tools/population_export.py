"""
CX Pulse 2026 - Population Export Tool
Prepares and exports customer populations matching criteria.
REQUIRES explicit user confirmation before generating CSV.
"""

import json
import logging
import uuid
from typing import Dict, List, Any, Optional
from datetime import datetime
from pathlib import Path

from agent.schemas.tool_schemas import (
    PreparePopulationExportInput, PopulationExportOutput,
    ZoneLevel, ProductLine, CustomerSegment
)

logger = logging.getLogger(__name__)

MOCK_DATA_PATH = Path("/home/houssem/Desktop/ODC/cx_pulse_2026/frontend/public/mock-data")

# In-memory storage for pending exports (in production, use Redis/database)
_pending_exports: Dict[str, Dict] = {}


def load_json_data(filename: str) -> Any:
    """Load JSON data from mock data directory."""
    mock_path = MOCK_DATA_PATH / f"{filename}.json"
    if mock_path.exists():
        with open(mock_path) as f:
            return json.load(f)
    return []


def get_customers_in_zone(zone_name: str, level: ZoneLevel) -> List[Dict]:
    """Get all customers in a zone."""
    customers = load_json_data("customers")
    
    if level == ZoneLevel.GOVERNORATE:
        return [c for c in customers if c.get("governorateId") == zone_name or 
                c.get("governorate") == zone_name]
    elif level == ZoneLevel.DELEGATION:
        return [c for c in customers if c.get("delegationId") == zone_name]
    elif level == ZoneLevel.SITE:
        return [c for c in customers if c.get("siteId") == zone_name]
    elif level == ZoneLevel.NATIONAL:
        return customers
    return []


def filter_customers(customers: List[Dict], 
                     min_churn_risk: float,
                     segment: CustomerSegment,
                     product_line: ProductLine) -> List[Dict]:
    """Apply filters to customer list."""
    filtered = []
    
    for c in customers:
        # Churn risk filter
        churn_prob = c.get("churnProbability")
        if churn_prob is not None and churn_prob < min_churn_risk:
            continue
        
        # Segment filter
        if segment != CustomerSegment.ALL and c.get("segment") != segment.value:
            continue
        
        # Product line filter (simplified)
        if product_line != ProductLine.ALL:
            offer = c.get("offer", "")
            pl_map = {
                ProductLine.MOBILE_PREPAID: "Mobile Prepaid",
                ProductLine.MOBILE_HYBRID: "Mobile Hybrid", 
                ProductLine.MAXBOX: "Maxbox"
            }
            if pl_map.get(product_line) not in offer:
                continue
        
        filtered.append(c)
    
    return filtered


def prepare_population_export(input_data: PreparePopulationExportInput) -> PopulationExportOutput:
    """
    Query customers matching criteria and return a summary with preview.
    DOES NOT generate the CSV yet - requires explicit user confirmation first.
    Returns an export_id for subsequent confirmation.
    """
    logger.info(f"Preparing export for {input_data.zone_name} ({input_data.level.value}) "
                f"with churn_risk>={input_data.min_churn_risk}, segment={input_data.segment.value}")
    
    # Get customers in zone
    all_customers = get_customers_in_zone(input_data.zone_name, input_data.level)
    
    if not all_customers:
        return PopulationExportOutput(
            zone_name=input_data.zone_name,
            level=input_data.level.value,
            filters_applied={
                "min_churn_risk": input_data.min_churn_risk,
                "segment": input_data.segment.value,
                "product_line": input_data.product_line.value,
            },
            total_matching_customers=0,
            total_evaluated_customers=0,
            estimated_file_size_mb=0.0,
            estimated_rows=0,
            columns=[],
            preview=[],
            requires_confirmation=True,
            confirmation_message=f"No customers found in zone '{input_data.zone_name}' at {input_data.level.value} level",
            export_id=""
        )
    
    # Apply filters
    matching = filter_customers(all_customers, input_data.min_churn_risk, 
                               input_data.segment, input_data.product_line)
    
    evaluated = [c for c in matching if c.get("globalScore") is not None]
    
    # Define export columns
    base_columns = [
        "customer_id", "site_id", "governorate", "delegation", 
        "segment", "offer", "status", "tenure_days",
        "global_score", "qoe_score", "qos_score", "behavioral_score",
        "churn_probability", "arpu", "sos_credit_dependent",
        "total_complaints", "is_multi_complainant", "is_recurring_complainant"
    ]
    
    if input_data.include_shap:
        base_columns.extend(["shap_top_driver_1", "shap_top_driver_2", "shap_top_driver_3"])
    
    # Generate preview (first 5)
    preview = []
    for c in matching[:5]:
        row = {
            "customer_id": c.get("customerId"),
            "site_id": c.get("siteId"),
            "governorate": c.get("governorate"),
            "delegation": c.get("delegation"),
            "segment": c.get("segment"),
            "offer": c.get("offer"),
            "status": c.get("status"),
            "tenure_days": c.get("tenureDays"),
            "global_score": c.get("globalScore"),
            "qoe_score": c.get("qoeScore"),
            "qos_score": c.get("qosScore"),
            "behavioral_score": c.get("behavioralScore"),
            "churn_probability": c.get("churnProbability"),
            "arpu": c.get("arpu"),
            "sos_credit_dependent": c.get("sosCreditDependent"),
            "total_complaints": c.get("totalComplaints", 0),
            "is_multi_complainant": c.get("isMultiComplainant", False),
            "is_recurring_complainant": c.get("isRecurringComplainant", False),
        }
        preview.append(row)
    
    # Estimate file size (rough: ~200 bytes per row for CSV)
    estimated_size_mb = (len(matching) * 200) / (1024 * 1024)
    
    # Generate export ID
    export_id = str(uuid.uuid4())[:8]
    
    # Store for confirmation
    _pending_exports[export_id] = {
        "zone_name": input_data.zone_name,
        "level": input_data.level.value,
        "filters": {
            "min_churn_risk": input_data.min_churn_risk,
            "segment": input_data.segment.value,
            "product_line": input_data.product_line.value,
            "include_shap": input_data.include_shap,
        },
        "customers": matching,
        "columns": base_columns,
        "created_at": datetime.now().isoformat()
    }
    
    confirmation_msg = (
        f"Ready to export {len(matching):,} customers from {input_data.zone_name} "
        f"({input_data.level.value}) with churn risk ≥ {input_data.min_churn_risk:.0%}. "
        f"Estimated CSV size: {estimated_size_mb:.1f} MB. "
        f"Confirm to generate and download?"
    )
    
    return PopulationExportOutput(
        zone_name=input_data.zone_name,
        level=input_data.level.value,
        filters_applied={
            "min_churn_risk": input_data.min_churn_risk,
            "segment": input_data.segment.value,
            "product_line": input_data.product_line.value,
        },
        total_matching_customers=len(matching),
        total_evaluated_customers=len(evaluated),
        estimated_file_size_mb=round(estimated_size_mb, 2),
        estimated_rows=len(matching),
        columns=base_columns,
        preview=preview,
        requires_confirmation=True,
        confirmation_message=confirmation_msg,
        export_id=export_id
    )


def confirm_population_export(export_id: str, confirmed: bool) -> Dict[str, Any]:
    """
    Confirm or cancel a pending population export.
    If confirmed, generates the CSV and returns it.
    """
    if export_id not in _pending_exports:
        return {
            "success": False,
            "message": f"Export ID '{export_id}' not found or expired",
            "data": None
        }
    
    export_data = _pending_exports[export_id]
    
    if not confirmed:
        del _pending_exports[export_id]
        return {
            "success": True,
            "message": "Export cancelled by user",
            "data": None
        }
    
    # Generate CSV
    customers = export_data["customers"]
    columns = export_data["columns"]
    
    import csv
    import io
    
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=columns, extrasaction='ignore')
    writer.writeheader()
    
    for c in customers:
        row = {col: c.get(col.replace("_", ""), "") for col in columns}
        # Handle nested fields
        row["customer_id"] = c.get("customerId", "")
        row["site_id"] = c.get("siteId", "")
        row["governorate"] = c.get("governorate", "")
        row["delegation"] = c.get("delegation", "")
        row["segment"] = c.get("segment", "")
        row["offer"] = c.get("offer", "")
        row["status"] = c.get("status", "")
        row["tenure_days"] = c.get("tenureDays", 0)
        row["global_score"] = c.get("globalScore")
        row["qoe_score"] = c.get("qoeScore")
        row["qos_score"] = c.get("qosScore")
        row["behavioral_score"] = c.get("behavioralScore")
        row["churn_probability"] = c.get("churnProbability")
        row["arpu"] = c.get("arpu", 0)
        row["sos_credit_dependent"] = c.get("sosCreditDependent", False)
        row["total_complaints"] = c.get("totalComplaints", 0)
        row["is_multi_complainant"] = c.get("isMultiComplainant", False)
        row["is_recurring_complainant"] = c.get("isRecurringComplainant", False)
        writer.writerow(row)
    
    csv_content = output.getvalue()
    output.close()
    
    # Clean up
    del _pending_exports[export_id]
    
    return {
        "success": True,
        "message": f"Export generated: {len(customers):,} customers",
        "data": {
            "csv_content": csv_content,
            "filename": f"cx_pulse_export_{export_data['zone_name']}_{export_id}_{datetime.now().strftime('%Y%m%d')}.csv",
            "row_count": len(customers),
            "columns": columns
        }
    }


def get_pending_export(export_id: str) -> Optional[Dict]:
    """Get pending export details."""
    return _pending_exports.get(export_id)