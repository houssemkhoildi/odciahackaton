"""
CX Pulse 2026 - Agent FastAPI Backend
Handles the /chat endpoint with tool-calling loop.
"""

import json
import logging
import os
from typing import Dict, List, Any, Optional
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastapi.responses import StreamingResponse

# Import agent components
from agent.schemas.tool_schemas import (
    AgentResponse, TOOL_DEFINITIONS,
    GetZoneDiagnosticsInput, ExplainClientChurnInput,
    CompareZonesOrPeriodsInput, FilterMapViewInput,
    PreparePopulationExportInput, CreateCurativeActionInput
)
from agent.tools import (
    get_zone_diagnostics, explain_client_churn,
    compare_zones_or_periods, filter_map_view,
    prepare_population_export, confirm_population_export,
    create_curative_action, confirm_create_action
)
from agent.prompts.system_prompt import SYSTEM_PROMPT, SHORT_SYSTEM_PROMPT

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Tool mapping
TOOL_FUNCTIONS = {
    "get_zone_diagnostics": get_zone_diagnostics,
    "explain_client_churn": explain_client_churn,
    "compare_zones_or_periods": compare_zones_or_periods,
    "filter_map_view": filter_map_view,
    "prepare_population_export": prepare_population_export,
    "create_curative_action": create_curative_action,
}

CONFIRMATION_FUNCTIONS = {
    "confirm_population_export": confirm_population_export,
    "confirm_create_action": confirm_create_action,
}

# Pydantic models for API
class ChatMessage(BaseModel):
    role: str  # "user", "assistant", "system"
    content: str
    tool_calls: Optional[List[Dict]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    model: str = "gemini-1.5-pro"  # or gpt-4, claude-3
    temperature: float = 0.1
    max_tokens: int = 4000
    stream: bool = False
    system_prompt_override: Optional[str] = None


class ChatResponse(BaseModel):
    message: str
    ui_actions: List[Dict[str, Any]] = []
    tool_calls: List[Dict[str, Any]] = []
    requires_confirmation: bool = False
    confirmation_context: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = {}


class ConfirmRequest(BaseModel):
    export_id: Optional[str] = None
    action_id: Optional[str] = None
    confirmed: bool


# =============================================================================
# LLM CLIENT ABSTRACTION
# =============================================================================

class LLMClient:
    """Abstract LLM client supporting multiple providers."""
    
    def __init__(self, model: str = "gemini-1.5-pro"):
        self.model = model
        self.provider = self._detect_provider(model)
        self._init_client()
    
    def _detect_provider(self, model: str) -> str:
        if model.startswith("gemini"):
            return "google"
        elif model.startswith("gpt"):
            return "openai"
        elif model.startswith("claude"):
            return "anthropic"
        return "openai"  # default
    
    def _init_client(self):
        if self.provider == "google":
            import google.generativeai as genai
            api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            if api_key:
                genai.configure(api_key=api_key)
                self.client = genai.GenerativeModel(self.model)
            else:
                self.client = None
        elif self.provider == "openai":
            from openai import OpenAI
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                self.client = OpenAI(api_key=api_key)
            else:
                self.client = None
        elif self.provider == "anthropic":
            from anthropic import Anthropic
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if api_key:
                self.client = Anthropic(api_key=api_key)
            else:
                self.client = None
        else:
            self.client = None
    
    async def chat_completion(
        self,
        messages: List[Dict],
        tools: List[Dict],
        temperature: float = 0.1,
        max_tokens: int = 4000
    ) -> Dict:
        """Call LLM with tool support."""
        
        if self.provider == "google":
            return await self._google_chat(messages, tools, temperature, max_tokens)
        elif self.provider == "openai":
            return await self._openai_chat(messages, tools, temperature, max_tokens)
        elif self.provider == "anthropic":
            return await self._anthropic_chat(messages, tools, temperature, max_tokens)
        else:
            # Fallback: simulate tool calling for demo
            return await self._mock_chat(messages, tools)
    
    async def _google_chat(self, messages, tools, temperature, max_tokens):
        """Google Gemini function calling."""
        try:
            # Convert messages to Gemini format
            gemini_messages = []
            for msg in messages:
                if msg["role"] == "system":
                    gemini_messages.append({"role": "user", "parts": [msg["content"]]})
                    gemini_messages.append({"role": "model", "parts": ["Understood."]})
                elif msg["role"] == "user":
                    gemini_messages.append({"role": "user", "parts": [msg["content"]]})
                elif msg["role"] == "assistant":
                    parts = [msg["content"]] if msg["content"] else []
                    if msg.get("tool_calls"):
                        for tc in msg["tool_calls"]:
                            parts.append({
                                "function_call": {
                                    "name": tc["function"]["name"],
                                    "args": json.loads(tc["function"]["arguments"])
                                }
                            })
                    gemini_messages.append({"role": "model", "parts": parts})
                elif msg["role"] == "tool":
                    gemini_messages.append({
                        "role": "user", 
                        "parts": [{
                            "function_response": {
                                "name": msg["name"],
                                "response": {"result": msg["content"]}
                            }
                        }]
                    })
            
            # Convert tools to Gemini format
            gemini_tools = []
            for tool in tools:
                gemini_tools.append({
                    "function_declarations": [{
                        "name": tool["function"]["name"],
                        "description": tool["function"]["description"],
                        "parameters": tool["function"]["parameters"]
                    }]
                })
            
            response = self.client.generate_content(
                gemini_messages,
                tools=gemini_tools,
                generation_config={
                    "temperature": temperature,
                    "max_output_tokens": max_tokens,
                }
            )
            
            # Parse response
            result = {"choices": [{"message": {"content": "", "tool_calls": []}}]}
            
            for part in response.candidates[0].content.parts:
                if part.text:
                    result["choices"][0]["message"]["content"] += part.text
                if hasattr(part, "function_call") and part.function_call:
                    result["choices"][0]["message"].setdefault("tool_calls", []).append({
                        "id": f"call_{hash(str(part.function_call))}",
                        "type": "function",
                        "function": {
                            "name": part.function_call.name,
                            "arguments": json.dumps(dict(part.function_call.args))
                        }
                    })
            
            return result
            
        except Exception as e:
            logger.error(f"Gemini error: {e}")
            return await self._mock_chat([], [])
    
    async def _openai_chat(self, messages, tools, temperature, max_tokens):
        """OpenAI function calling."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            msg = response.choices[0].message
            return {
                "choices": [{
                    "message": {
                        "content": msg.content,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments
                                }
                            } for tc in (msg.tool_calls or [])
                        ]
                    }
                }]
            }
        except Exception as e:
            logger.error(f"OpenAI error: {e}")
            return await self._mock_chat([], [])
    
    async def _anthropic_chat(self, messages, tools, temperature, max_tokens):
        """Anthropic tool use."""
        try:
            # Convert tools to Anthropic format
            anthropic_tools = []
            for tool in tools:
                anthropic_tools.append({
                    "name": tool["function"]["name"],
                    "description": tool["function"]["description"],
                    "input_schema": tool["function"]["parameters"]
                })
            
            # Separate system message
            system_msg = ""
            chat_messages = []
            for msg in messages:
                if msg["role"] == "system":
                    system_msg = msg["content"]
                else:
                    chat_messages.append(msg)
            
            response = self.client.messages.create(
                model=self.model,
                system=system_msg,
                messages=chat_messages,
                tools=anthropic_tools,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            # Parse response
            content = ""
            tool_calls = []
            for block in response.content:
                if block.type == "text":
                    content += block.text
                elif block.type == "tool_use":
                    tool_calls.append({
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": json.dumps(block.input)
                        }
                    })
            
            return {
                "choices": [{
                    "message": {
                        "content": content,
                        "tool_calls": tool_calls
                    }
                }]
            }
        except Exception as e:
            logger.error(f"Anthropic error: {e}")
            return await self._mock_chat([], [])
    
    async def _mock_chat(self, messages, tools):
        """Mock LLM for development without API keys."""
        # Simple keyword-based tool selection for demo
        last_user_msg = ""
        for msg in reversed(messages):
            if msg["role"] == "user":
                last_user_msg = msg["content"].lower()
                break
        
        # Determine which tool to call based on keywords
        tool_call = None
        
        if any(kw in last_user_msg for kw in ["why is", "explain", "diagnose", "what's wrong", "red", "orange", "degraded"]):
            # Extract zone name (simplified)
            import re
            zone_match = re.search(r'(kasserine|tunis|sfax|sousse|kairouan|bizerte|nabeul|site_\w+|ksr-\w+)', last_user_msg, re.IGNORECASE)
            zone_name = zone_match.group(1) if zone_match else "Kasserine"
            level_match = re.search(r'(governorate|delegation|site|national)', last_user_msg, re.IGNORECASE)
            level = level_match.group(1) if level_match else "governorate"
            
            tool_call = {
                "id": "call_mock_1",
                "type": "function",
                "function": {
                    "name": "get_zone_diagnostics",
                    "arguments": json.dumps({
                        "zone_name": zone_name.title(),
                        "level": level,
                        "period": "Month"
                    })
                }
            }
        
        elif any(kw in last_user_msg for kw in ["client", "customer", "cust_", "churn", "why.*risk"]):
            client_match = re.search(r'(cust_\d+)', last_user_msg, re.IGNORECASE)
            client_id = client_match.group(1).upper() if client_match else "CUST_001234"
            
            tool_call = {
                "id": "call_mock_2",
                "type": "function",
                "function": {
                    "name": "explain_client_churn",
                    "arguments": json.dumps({
                        "client_id": client_id,
                        "include_shap": True
                    })
                }
            }
        
        elif any(kw in last_user_msg for kw in ["compare", "vs", "versus", "difference"]):
            tool_call = {
                "id": "call_mock_3",
                "type": "function",
                "function": {
                    "name": "compare_zones_or_periods",
                    "arguments": json.dumps({
                        "entity_1": "Sfax",
                        "entity_2": "Tunis",
                        "metric": "global_score",
                        "level": "governorate"
                    })
                }
            }
        
        elif any(kw in last_user_msg for kw in ["show", "filter", "zoom", "map"]):
            gov_match = re.search(r'(sfax|tunis|sousse|kairouan|bizerte|nabeul|kasserine)', last_user_msg, re.IGNORECASE)
            gov = gov_match.group(1).title() if gov_match else None
            
            tool_call = {
                "id": "call_mock_4",
                "type": "function",
                "function": {
                    "name": "filter_map_view",
                    "arguments": json.dumps({
                        "gouvernorat": gov,
                        "product_line": "All",
                        "segment": "All",
                        "usage": "All"
                    })
                }
            }
        
        elif any(kw in last_user_msg for kw in ["export", "download", "csv", "list"]):
            tool_call = {
                "id": "call_mock_5",
                "type": "function",
                "function": {
                    "name": "prepare_population_export",
                    "arguments": json.dumps({
                        "zone_name": "Sfax",
                        "level": "governorate",
                        "min_churn_risk": 0.5,
                        "segment": "All",
                        "product_line": "All"
                    })
                }
            }
        
        elif any(kw in last_user_msg for kw in ["create action", "add action", "new action", "curative"]):
            tool_call = {
                "id": "call_mock_6",
                "type": "function",
                "function": {
                    "name": "create_curative_action",
                    "arguments": json.dumps({
                        "site_id": "SITE_014",
                        "action_type": "capacity_expansion",
                        "description": "Capacity upgrade + Carrier addition for saturated site",
                        "estimated_impact_days": 30
                    })
                }
            }
        
        if tool_call:
            return {
                "choices": [{
                    "message": {
                        "content": "I'll help you with that. Let me fetch the relevant data.",
                        "tool_calls": [tool_call]
                    }
                }]
            }
        
        # Default response
        return {
            "choices": [{
                "message": {
                    "content": "I'm the CX Pulse 2026 AI Agent. I can help you diagnose zones, explain customer churn, compare metrics, filter the map, export populations, or create curative actions. What would you like to know?",
                    "tool_calls": []
                }
            }]
        }


# =============================================================================
# TOOL EXECUTION
# =============================================================================

async def execute_tool(tool_name: str, arguments: Dict) -> Any:
    """Execute a tool function with arguments."""
    if tool_name in TOOL_FUNCTIONS:
        func = TOOL_FUNCTIONS[tool_name]
        # Convert dict to appropriate Pydantic model
        if tool_name == "get_zone_diagnostics":
            input_data = GetZoneDiagnosticsInput(**arguments)
        elif tool_name == "explain_client_churn":
            input_data = ExplainClientChurnInput(**arguments)
        elif tool_name == "compare_zones_or_periods":
            input_data = CompareZonesOrPeriodsInput(**arguments)
        elif tool_name == "filter_map_view":
            input_data = FilterMapViewInput(**arguments)
        elif tool_name == "prepare_population_export":
            input_data = PreparePopulationExportInput(**arguments)
        elif tool_name == "create_curative_action":
            input_data = CreateCurativeActionInput(**arguments)
        else:
            raise ValueError(f"Unknown tool: {tool_name}")
        
        # Execute
        result = func(input_data)
        return result.dict() if hasattr(result, 'dict') else result
    
    elif tool_name in CONFIRMATION_FUNCTIONS:
        func = CONFIRMATION_FUNCTIONS[tool_name]
        if tool_name == "confirm_population_export":
            return func(arguments.get("export_id"), arguments.get("confirmed"))
        elif tool_name == "confirm_create_action":
            return func(arguments.get("action_id"), arguments.get("confirmed"))
    
    raise ValueError(f"Tool not found: {tool_name}")


# =============================================================================
# FASTAPI APP
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting CX Pulse 2026 Agent API")
    yield
    # Shutdown
    logger.info("Shutting down CX Pulse 2026 Agent API")


app = FastAPI(
    title="CX Pulse 2026 - Explainability & Assistance Agent",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "cx-pulse-agent", "version": "1.0.0"}


@app.get("/tools")
async def list_tools():
    """List available tools."""
    return {
        "tools": TOOL_DEFINITIONS,
        "confirmation_tools": [
            {"name": "confirm_population_export", "description": "Confirm a pending population export"},
            {"name": "confirm_create_action", "description": "Confirm a pending curative action creation"}
        ]
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint with tool-calling loop.
    
    Handles the full conversation flow:
    1. Receives messages
    2. Calls LLM with tools
    3. Executes tool calls
    4. Returns results to LLM
    5. Repeats until final response
    6. Returns structured response with UI actions
    """
    try:
        # Initialize LLM client
        llm = LLMClient(request.model)
        
        # Prepare messages with system prompt
        system_prompt = request.system_prompt_override or SYSTEM_PROMPT
        messages = [
            {"role": "system", "content": system_prompt}
        ]
        
        # Add conversation history
        for msg in request.messages:
            messages.append({
                "role": msg.role,
                "content": msg.content,
                "tool_calls": msg.tool_calls,
                "tool_call_id": msg.tool_call_id,
                "name": msg.name
            })
        
        # Tool calling loop (max 5 iterations)
        all_tool_calls = []
        all_ui_actions = []
        final_message = ""
        requires_confirmation = False
        confirmation_context = None
        
        for iteration in range(5):
            logger.info(f"Chat iteration {iteration + 1}")
            
            # Call LLM
            response = await llm.chat_completion(
                messages=messages,
                tools=TOOL_DEFINITIONS,
                temperature=request.temperature,
                max_tokens=request.max_tokens
            )
            
            choice = response["choices"][0]
            msg = choice["message"]
            content = msg.get("content", "")
            tool_calls = msg.get("tool_calls", [])
            
            # Add assistant message to history
            messages.append({
                "role": "assistant",
                "content": content,
                "tool_calls": tool_calls
            })
            
            if not tool_calls:
                # No more tool calls, this is the final response
                final_message = content
                break
            
            # Execute tool calls
            for tc in tool_calls:
                tool_name = tc["function"]["name"]
                args = json.loads(tc["function"]["arguments"])
                
                logger.info(f"Executing tool: {tool_name} with args: {args}")
                
                try:
                    result = await execute_tool(tool_name, args)
                    
                    # Track tool call
                    all_tool_calls.append({
                        "tool": tool_name,
                        "arguments": args,
                        "result": result
                    })
                    
                    # Check for UI actions
                    if isinstance(result, dict) and "ui_action" in result and result["ui_action"]:
                        all_ui_actions.append(result["ui_action"])
                    
                    # Check for confirmation requirement
                    if isinstance(result, dict) and result.get("requires_confirmation"):
                        requires_confirmation = True
                        confirmation_context = {
                            "tool": tool_name,
                            "export_id": result.get("export_id"),
                            "action_id": result.get("action_id"),
                            "confirmation_message": result.get("confirmation_message")
                        }
                    
                    # Add tool result to messages
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tool_name,
                        "content": json.dumps(result)
                    })
                    
                except Exception as e:
                    logger.error(f"Tool execution error: {e}")
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tool_name,
                        "content": json.dumps({"error": str(e)})
                    })
        
        # If we hit max iterations without final response
        if not final_message:
            final_message = "I've gathered the data but reached the maximum number of tool calls. Here's what I found based on the available information."
        
        return ChatResponse(
            message=final_message,
            ui_actions=all_ui_actions,
            tool_calls=all_tool_calls,
            requires_confirmation=requires_confirmation,
            confirmation_context=confirmation_context,
            metadata={
                "iterations": iteration + 1,
                "model": request.model,
                "timestamp": datetime.now().isoformat()
            }
        )
        
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/confirm")
async def confirm_action(request: ConfirmRequest):
    """Handle user confirmation for exports or actions."""
    try:
        if request.export_id:
            result = await confirm_population_export(request.export_id, request.confirmed)
            return {
                "success": result.get("success", False),
                "message": result.get("message", ""),
                "data": result.get("data"),
                "ui_action": {
                    "type": "export_complete",
                    "data": result.get("data")
                } if result.get("success") and request.confirmed else None
            }
        
        elif request.action_id:
            result = await confirm_create_action(request.action_id, request.confirmed)
            return {
                "success": result.get("success", False),
                "message": result.get("message", ""),
                "data": result.get("data"),
                "ui_action": {
                    "type": "action_created",
                    "data": result.get("data")
                } if result.get("success") and request.confirmed else None
            }
        
        else:
            raise HTTPException(status_code=400, detail "Must provide export_id or action_id")
            
    except Exception as e:
        logger.error(f"Confirmation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# STREAMING CHAT (Optional)
# =============================================================================

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Streaming version of chat endpoint."""
    
    async def generate():
        # For streaming, we'd yield partial responses
        # This is a simplified implementation
        request.stream = True
        response = await chat(request)
        yield f"data: {response.model_dump_json()}\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)