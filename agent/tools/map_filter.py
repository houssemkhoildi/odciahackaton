"""
CX Pulse 2026 - Map Filter Tool
Updates the interactive map view by applying filters and zooming.
"""

import json
import logging
from typing import Dict, Any, Optional
from pathlib import Path

from agent.schemas.tool_schemas import FilterMapViewInput, FilterMapOutput, ProductLine, CustomerSegment, UsageType

logger = logging.getLogger(__name__)

MOCK_DATA_PATH = Path("/home/houssem/Desktop/ODC/cx_pulse_2026/frontend/public/mock-data")


def load_json_data(filename: str) -> Any:
    """Load JSON data from mock data directory."""
    mock_path = MOCK_DATA_PATH / f"{filename}.json"
    if mock_path.exists():
        with open(mock_path) as f:
            return json.load(f)
    return []


def validate_governorate(gouvernorat: str) -> bool:
    """Check if governorate exists in data."""
    govs = load_json_data("governorates")
    return any(g.get("name", "").lower() == gouvernorat.lower() or 
               g.get("id", "").lower() == gouvernorat.lower() for g in govs)


def filter_map_view(input_data: FilterMapViewInput) -> FilterMapOutput:
    """
    Update the interactive map view by applying filters and optionally zooming.
    
    Returns a UI command that the frontend executes to:
    - Update global filters
    - Zoom to governorate if specified
    - Activate specific map layer
    """
    logger.info(f"Filtering map view: gouvernorat={input_data.gouvernorat}, "
                f"product_line={input_data.product_line.value}, "
                f"segment={input_data.segment.value}, "
                f"usage={input_data.usage.value}")
    
    # Validate governorate if provided
    if input_data.gouvernorat and not validate_governorate(input_data.gouvernorat):
        return FilterMapOutput(
            success=False,
            message=f"Governorate '{input_data.gouvernorat}' not found in data",
            filters_applied={},
            ui_command={"type": "error", "message": f"Governorate '{input_data.gouvernorat}' not found"}
        )
    
    # Build filters applied
    filters_applied = {
        "product_line": input_data.product_line.value,
        "segment": input_data.segment.value,
        "usage": input_data.usage.value,
    }
    
    if input_data.gouvernorat:
        filters_applied["gouvernorat"] = input_data.gouvernorat
    
    if input_data.map_layer:
        filters_applied["map_layer"] = input_data.map_layer
    
    # Build UI command for frontend
    ui_command = {
        "type": "filter_map",
        "action": "apply_filters",
        "filters": {
            "period": "Month",  # Default, could be passed in
            "productLine": input_data.product_line.value,
            "offer": "",
            "segment": input_data.segment.value,
            "usage": input_data.usage.value,
        }
    }
    
    # Add zoom command if governorate specified
    if input_data.gouvernorat:
        # Get governorate bounds
        govs = load_json_data("governorates")
        target_gov = next((g for g in govs if g.get("name", "").lower() == input_data.gouvernorat.lower()), None)
        
        if target_gov:
            ui_command["zoom"] = {
                "bounds": target_gov.get("bounds"),
                "center": target_gov.get("center"),
                "zoom": 9
            }
            ui_command["breadcrumb"] = [
                {"level": "national", "id": "national", "label": "Tunisia"},
                {"level": "governorate", "id": target_gov.get("id"), "label": target_gov.get("name")}
            ]
    
    # Add map layer change if specified
    if input_data.map_layer:
        ui_command["map_layer"] = input_data.map_layer
    
    message = f"Applied filters: {input_data.product_line.value}, {input_data.segment.value}, {input_data.usage.value}"
    if input_data.gouvernorat:
        message += f" | Zoomed to {input_data.gouvernorat}"
    if input_data.map_layer:
        message += f" | Activated {input_data.map_layer} layer"
    
    return FilterMapOutput(
        success=True,
        message=message,
        filters_applied=filters_applied,
        ui_command=ui_command
    )