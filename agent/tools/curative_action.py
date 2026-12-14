"""
CX Pulse 2026 - Curative Action Tool
Logs new curative actions into the prioritized action plan.
REQUIRES explicit user confirmation before creation.
"""

import json
import logging
import uuid
from typing import Dict, Any, Optional
from datetime import datetime
from pathlib import Path

from agent.schemas.tool_schemas import (
    CreateCurativeActionInput, CurativeActionOutput,
    ActionType
)

logger = logging.getLogger(__name__)

MOCK_DATA_PATH = Path("/home/houssem/Desktop/ODC/cx_pulse_2026/frontend/public/mock-data")

# In-memory storage for pending actions (in production, use database)
_pending_actions: Dict[str, Dict] = {}


def load_json_data(filename: str) -> Any:
    """Load JSON data from mock data directory."""
    mock_path = MOCK_DATA_PATH / f"{filename}.json"
    if mock_path.exists():
        with open(mock_path) as f:
            return json.load(f)
    return []


def validate_site(site_id: str) -> bool:
    """Check if site exists."""
    sites = load_json_data("sites")
    return any(s.get("siteId") == site_id or s.get("id") == site_id for s in sites)


def get_site_info(site_id: str) -> Optional[Dict]:
    """Get site information."""
    sites = load_json_data("sites")
    for s in sites:
        if s.get("siteId") == site_id or s.get("id") == site_id:
            return s
    return None


def create_curative_action(input_data: CreateCurativeActionInput) -> CurativeActionOutput:
    """
    Log a new curative action into the prioritized action plan.
    REQUIRES explicit user confirmation before creation.
    Returns action details for confirmation.
    """
    logger.info(f"Creating curative action for site {input_data.site_id}: {input_data.action_type.value}")
    
    # Validate site exists
    if not validate_site(input_data.site_id):
        return CurativeActionOutput(
            success=False,
            action_id="",
            site_id=input_data.site_id,
            action_type=input_data.action_type.value,
            description=input_data.description,
            estimated_impact_days=input_data.estimated_impact_days,
            priority_score=0.0,
            status="Failed",
            created_at=datetime.now().isoformat(),
            requires_confirmation=False,
            confirmation_message=f"Site '{input_data.site_id}' not found in network inventory"
        )
    
    # Get site info for context
    site_info = get_site_info(input_data.site_id)
    
    # Calculate priority score if not provided
    priority_score = input_data.priority_score
    if priority_score is None:
        # Base score on action type and estimated impact
        type_weights = {
            ActionType.CAPACITY_EXPANSION: 1.3,
            ActionType.COVERAGE_IMPROVEMENT: 1.2,
            ActionType.NETWORK_OPTIMIZATION: 1.0,
            ActionType.CUSTOMER_CARE: 0.8,
        }
        base = type_weights.get(input_data.action_type, 1.0)
        # Inverse relationship with impact days (faster impact = higher priority)
        time_factor = max(0.5, 1.0 - (input_data.estimated_impact_days / 365) * 0.5)
        priority_score = round(base * time_factor * 100, 1)
    
    # Generate action ID
    action_id = f"ACT-{datetime.now().strftime('%Y%m%d')}-{str(uuid.uuid4())[:6].upper()}"
    
    # Store for confirmation
    _pending_actions[action_id] = {
        "site_id": input_data.site_id,
        "action_type": input_data.action_type.value,
        "description": input_data.description,
        "estimated_impact_days": input_data.estimated_impact_days,
        "priority_score": priority_score,
        "site_info": site_info,
        "created_at": datetime.now().isoformat()
    }
    
    confirmation_msg = (
        f"Create new curative action for site {input_data.site_id}?\n\n"
        f"**Action Type:** {input_data.action_type.value.replace('_', ' ').title()}\n"
        f"**Description:** {input_data.description}\n"
        f"**Estimated Impact:** {input_data.estimated_impact_days} days\n"
        f"**Calculated Priority Score:** {priority_score}\n"
        f"**Action ID:** {action_id}\n\n"
        f"Confirm to add to prioritized action plan?"
    )
    
    return CurativeActionOutput(
        success=True,
        action_id=action_id,
        site_id=input_data.site_id,
        action_type=input_data.action_type.value,
        description=input_data.description,
        estimated_impact_days=input_data.estimated_impact_days,
        priority_score=priority_score,
        status="To validate",
        created_at=datetime.now().isoformat(),
        requires_confirmation=True,
        confirmation_message=confirmation_msg
    )


def confirm_create_action(action_id: str, confirmed: bool) -> Dict[str, Any]:
    """
    Confirm or cancel a pending curative action creation.
    If confirmed, adds to the action plan.
    """
    if action_id not in _pending_actions:
        return {
            "success": False,
            "message": f"Action ID '{action_id}' not found or expired",
            "data": None
        }
    
    action_data = _pending_actions[action_id]
    
    if not confirmed:
        del _pending_actions[action_id]
        return {
            "success": True,
            "message": "Action creation cancelled by user",
            "data": None
        }
    
    # In production: insert into database / prioritized_actions table
    # For now, we simulate by adding to the mock data
    new_action = {
        "actionId": action_id,
        "siteId": action_data["site_id"],
        "governorate": action_data.get("site_info", {}).get("governorate", ""),
        "delegation": action_data.get("site_info", {}).get("delegation", ""),
        "actionType": action_data["action_type"],
        "description": action_data["description"],
        "estimatedImpactDays": action_data["estimated_impact_days"],
        "priorityScore": action_data["priority_score"],
        "status": "To validate",
        "createdAt": action_data["created_at"],
        "createdBy": "CX Pulse AI Agent"
    }
    
    # Log the action (in production, write to database)
    logger.info(f"Action confirmed and added to plan: {action_id}")
    
    # Clean up
    del _pending_actions[action_id]
    
    return {
        "success": True,
        "message": f"Action {action_id} added to prioritized action plan",
        "data": new_action
    }


def get_pending_action(action_id: str) -> Optional[Dict]:
    """Get pending action details."""
    return _pending_actions.get(action_id)