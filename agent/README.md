# CX Pulse 2026 - Explainability & Assistance AI Agent

> **Deliverable 3** for the CX Pulse 2026 Hackathon — Orange Tunisia

An LLM-powered agent with function calling that explains CX scores, churn drivers, and network root causes — and can act inside the dashboard (filter map, compare zones, export populations, create actions).

---

## 🎯 Agent Capabilities

### 🔍 **Explain (Read-Only Tools)**
| Tool | Purpose | Example Query |
|------|---------|---------------|
| `get_zone_diagnostics` | Diagnose why a zone is red/orange | *"Why is Kasserine red?"* |
| `explain_client_churn` | Break down individual churn risk | *"Why is CUST_001234 at risk?"* |
| `compare_zones_or_periods` | Side-by-side comparison | *"Compare Sfax vs Tunis on churn"* |
| `filter_map_view` | Update dashboard filters/map | *"Show me Sfax on the map"* |

### ⚡ **Act (State-Changing Tools — Require Confirmation)**
| Tool | Purpose | Confirmation |
|------|---------|--------------|
| `prepare_population_export` | Query & preview CSV export | ✅ Before download |
| `create_curative_action` | Add action to priority plan | ✅ Before creation |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    FRONTEND (Next.js)                        │
│  ┌─────────────────┐  ┌─────────────────────────────────┐   │
│  │  Dashboard Tabs │  │        AI Agent Chat Panel       │   │
│  │  (Executive/Map)│  │  - Tool call visualization       │   │
│  │                 │  │  - Confirmation dialogs          │   │
│  │                 │  │  - UI action dispatch            │   │
│  └─────────────────┘  └─────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                              │
                    HTTP /api/agent/*
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    AGENT BACKEND (FastAPI)                   │
│  ┌──────────────────┐  ┌────────────────────────────────┐   │
│  │  Tool Executor   │  │      LLM Client (Multi-Provider)│   │
│  │  - Zone Diag     │  │  - Google Gemini               │   │
│  │  - Client Churn  │  │  - OpenAI GPT-4                │   │
│  │  - Comparison    │  │  - Anthropic Claude            │   │
│  │  - Map Filter    │  │  - Mock (dev)                  │   │
│  │  - Export Prep   │  └────────────────────────────────┘   │
│  │  - Action Create │                                       │
│  └──────────────────┘                                       │
└─────────────────────────────────────────────────────────────┘
                              │
                    Queries Calculation Engine Outputs
                              ▼
┌─────────────────────────────────────────────────────────────┐
│              CALCULATION ENGINE OUTPUTS (Parquet/CSV)        │
│  M1-M10 Aggregated Tables: governorateMetrics, siteMetrics, │
│  customerMetrics, churnPredictions, shapValues, etc.        │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+ (for frontend)
- LLM API keys (at least one):
  - `GOOGLE_API_KEY` (Gemini) — **recommended**
  - `OPENAI_API_KEY` (GPT-4)
  - `ANTHROPIC_API_KEY` (Claude)

### Option 1: Docker Compose (Recommended)
```bash
cd cx_pulse_2026
cp .env.example .env  # Add your API keys
docker-compose up --build
```
- Frontend: http://localhost:3000
- Agent API: http://localhost:8000
- Backend runs pipeline on startup

### Option 2: Local Development

**Backend Agent:**
```bash
cd agent
pip install -r requirements.txt
export GOOGLE_API_KEY=your_key  # or OPENAI_API_KEY
uvicorn agent.api.main:app --reload --port 8000
```

**Frontend:**
```bash
cd frontend
npm install
npm run dev
# Runs on http://localhost:3000 with proxy to agent
```

---

## 💬 Usage Examples

### Explain a Zone
> **User:** "Why is Kasserine red?"
> 
> **Agent calls:** `get_zone_diagnostics(zone_name="Kasserine", level="governorate")`
> 
> **Response:**
> > Based on M2 (radio KPIs) and M3 (SmartCare QoE) for November 2026:
> > - **38.2%** of 12,450 evaluated customers below threshold (65)
> > - Avg global score: 58.3/100 (Degraded)
> > - **Root cause:** Saturation (rc_saturation_score: 67.2)
> > - Top degraded usages: Streaming (42%), Data (35%)
> > - Critical alert: >35% customers below 65
> > - Worst sites: SITE_KSR-014 (score 42.1), SITE_KSR-007 (score 48.9)

### Explain Individual Churn
> **User:** "Why is CUST_001234 at risk?"
> 
> **Agent calls:** `explain_client_churn(client_id="CUST_001234")`
> 
> **Response:**
> > **Global Score:** 42.1/100 (Critical) — Weights: QoE 0.4, Behavioral 0.4, QoS 0.2
> > - QoE: 38.5 | QoS: 45.0 | Behavioral: 41.2
> > - **Churn Probability:** 78.3% (AUC: 0.87, XGBoost v1)
> > - **Top SHAP Drivers:**
> >   1. `qoe_score` (+0.15) — Low video QoE increases risk
> >   2. `total_complaints` (+0.12) — 3 recent technical complaints
> >   3. `arpu` (-0.08) — Low ARPU decreases risk (protective)
> > - Segment: Fragile | Tenure: 156 days | ARPU: 8.5 TND
> > - 3 complaints (2 technical, 1 commercial), multi-complainant: Yes

### Compare Zones
> **User:** "Compare Sfax vs Tunis on churn"
> 
> **Agent calls:** `compare_zones_or_periods(entity_1="Sfax", entity_2="Tunis", metric="churn_probability")`
> 
> **Response:**
> > **Sfax** vs **Tunis** on **Churn Probability**:
> > - Sfax: 23.4% | Tunis: 18.7% | **Difference: +4.7 pp (+25%)**
> > - Interpretation: Sfax has significantly higher churn risk than Tunis
> > - Context: Sfax (15,230 eval, 22.1% impacted) vs Tunis (28,450 eval, 15.3% impacted)

### Act: Export Population
> **User:** "Export high-churn customers in Sfax"
> 
> **Agent calls:** `prepare_population_export(zone_name="Sfax", level="governorate", min_churn_risk=0.5)`
> 
> **Response:**
> > **Export Preview:** 1,234 customers match (churn ≥ 50%)
> > - Estimated CSV: 2.1 MB, 1,234 rows
> > - Columns: customer_id, global_score, churn_probability, segment, arpu, complaints...
> > - Preview: [first 5 rows shown]
> > 
> > ⚠️ **Confirmation required:** "Ready to export 1,234 customers from Sfax with churn risk ≥ 50%. Confirm to generate and download?"
> 
> **User confirms** → Agent calls `confirm_population_export` → CSV downloads

---

## 🔧 Configuration

### Environment Variables
| Variable | Required | Description |
|----------|----------|-------------|
| `GOOGLE_API_KEY` | One of | Google Gemini API key (recommended) |
| `OPENAI_API_KEY` | One of | OpenAI GPT-4 API key |
| `ANTHROPIC_API_KEY` | One of | Anthropic Claude API key |
| `AGENT_BACKEND_URL` | No | Backend URL (default: http://localhost:8000) |
| `NEXT_PUBLIC_API_BASE` | No | Frontend proxy target |

### System Prompt
The agent uses a strict system prompt (`agent/prompts/system_prompt.py`) enforcing:
- Zero hallucination (every number from tool calls)
- Data provenance citations (M1-M10)
- Prediction uncertainty disclaimers
- Mandatory confirmation for state-changing actions

---

## 🧪 Testing

```bash
# Run agent tests
cd agent
pytest tests/ -v

# Test specific tool
python -c "
from agent.tools.zone_diagnostics import get_zone_diagnostics
from agent.schemas.tool_schemas import GetZoneDiagnosticsInput, ZoneLevel
result = get_zone_diagnostics(GetZoneDiagnosticsInput(zone_name='Kasserine', level=ZoneLevel.GOVERNORATE))
print(result.json(indent=2))
"
```

---

## 📁 Project Structure

```
agent/
├── api/
│   └── main.py              # FastAPI /chat & /confirm endpoints
├── prompts/
│   └── system_prompt.py     # Strict system prompt
├── schemas/
│   └── tool_schemas.py      # Pydantic models + OpenAI function definitions
├── tools/
│   ├── __init__.py
│   ├── zone_diagnostics.py  # Zone analysis
│   ├── client_churn.py      # Churn explanation + SHAP
│   ├── comparison.py        # Zone/period comparison
│   ├── map_filter.py        # Dashboard map control
│   ├── population_export.py # CSV export with confirmation
│   └── curative_action.py   # Action creation with confirmation
├── requirements.txt
├── Dockerfile.agent
└── README.md
```

---

## 🔒 Security & Compliance

- **No PII exposure:** All customer IDs are pseudonymized (`CUST_XXXXXX`)
- **Confirmation required** for any data export or state modification
- **Audit trail:** All tool calls logged with timestamps
- **Data locality:** Engine outputs never leave Orange infrastructure
- **API keys** stored in environment variables, never in code

---

## 📜 License

Proprietary — Orange Tunisia Hackathon Project