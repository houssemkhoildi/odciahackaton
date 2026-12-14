# CX Pulse 2026 - Complete Hackathon Solution

> **Orange Tunisia — 24-Hour Hackathon**  
> **Senior Data Scientist & Data Engineer + Senior Full-Stack/Visualization Developer + Senior AI Engineer**

A complete, production-ready Customer Experience analytics platform with three deliverables:

| Deliverable | Description | Tech Stack |
|-------------|-------------|------------|
| **1. Calculation Engine** | Reproducible M1-M10 pipeline (scores, ML, predictions) | Python, Pandas, XGBoost, SHAP, DuckDB |
| **2. Interactive Web App** | Executive Dashboard + Interactive Tunisia Map | Next.js 14, Tailwind, Recharts, Leaflet |
| **3. AI Agent** | Explainability & Assistance with function calling | FastAPI, Gemini/GPT-4, React Chat |

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         CX PULSE 2026 PLATFORM                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐     │
│  │  DATA SOURCES    │    │ CALCULATION      │    │  FRONTEND APP    │     │
│  │  (6 datasets)    │───▶│ ENGINE (M1-M10)  │───▶│  (Next.js)       │     │
│  └──────────────────┘    └────────┬─────────┘    └────────┬─────────┘     │
│                                   │                       │                │
│                                   ▼                       ▼                │
│                          ┌──────────────────┐    ┌──────────────────┐     │
│                          │  DUCKDB/SQLITE   │    │  AI AGENT        │     │
│                          │  (Aggregated     │◀───│  (FastAPI +      │     │
│                          │   Tables)        │    │   Gemini/GPT-4)  │     │
│                          └──────────────────┘    └──────────────────┘     │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📦 Repository Structure

```
cx_pulse_2026/
├── cx_pulse_2026/              # Main project root
│   ├── backend/                # Deliverable 1: Calculation Engine
│   │   ├── src/
│   │   │   ├── config/         # Settings, schemas (thresholds, weights)
│   │   │   ├── utils/          # I/O, logging, validation, helpers
│   │   │   ├── modules/        # M1-M10 pipeline modules
│   │   │   │   ├── m1_data_prep.py
│   │   │   │   ├── m2_network_score.py
│   │   │   │   ├── m3_qoe_score.py
│   │   │   │   ├── m4_behavior_value.py
│   │   │   │   ├── m5_complaints.py
│   │   │   │   ├── m6_churn_prediction.py
│   │   │   │   ├── m7_degradation_prediction.py
│   │   │   │   ├── m8_predictive_kpis.py
│   │   │   │   ├── m9_curative_actions.py
│   │   │   │   └── m10_prioritization.py
│   │   │   └── orchestrator/   # Pipeline runner with state management
│   │   ├── data/               # Raw, processed, output data
│   │   ├── tests/              # Unit & integration tests
│   │   ├── main.py             # CLI entry point
│   │   ├── run_pipeline.sh     # Execution script
│   │   └── requirements.txt
│   │
│   ├── frontend/               # Deliverable 2: Web Application
│   │   ├── src/
│   │   │   ├── app/            # Next.js 14 App Router
│   │   │   ├── components/     # React components
│   │   │   │   ├── ui/         # Button, Card, Badge, Select, Input
│   │   │   │   ├── executive/  # KPICard, MatrixHeatmap, NetworkTrendChart, etc.
│   │   │   │   ├── map/        # MapView (Leaflet), MapTab
│   │   │   │   ├── drawer/     # DetailDrawer (zone/site/customer/action)
│   │   │   │   ├── ChatAgent.tsx  # AI Agent chat interface
│   │   │   │   └── Layout.tsx  # Main layout with tabs
│   │   │   ├── hooks/          # Data fetching hooks
│   │   │   ├── store/          # Zustand state management
│   │   │   ├── types/          # TypeScript types matching backend
│   │   │   ├── data/           # Mock data generator
│   │   │   └── lib/            # Utilities
│   │   └── package.json
│   │
│   ├── agent/                  # Deliverable 3: AI Agent
│   │   ├── api/
│   │   │   └── main.py         # FastAPI /chat & /confirm endpoints
│   │   ├── prompts/
│   │   │   └── system_prompt.py  # Strict system prompt
│   │   ├── schemas/
│   │   │   └── tool_schemas.py   # OpenAI function definitions + Pydantic
│   │   ├── tools/
│   │   │   ├── zone_diagnostics.py
│   │   │   ├── client_churn.py
│   │   │   ├── comparison.py
│   │   │   ├── map_filter.py
│   │   │   ├── population_export.py
│   │   │   └── curative_action.py
│   │   ├── requirements.txt
│   │   └── Dockerfile.agent
│   │
│   ├── docker-compose.yml      # Full stack orchestration
│   ├── Dockerfile.backend
│   ├── Dockerfile.frontend
│   └── ROOT_README.md
```

---

## 🚀 Quick Start

### Prerequisites
- Docker & Docker Compose
- OR: Python 3.11+, Node.js 18+, LLM API keys

### Option 1: Full Stack with Docker (Recommended)
```bash
cd cx_pulse_2026
cp .env.example .env  # Add your GOOGLE_API_KEY or OPENAI_API_KEY
docker-compose up --build
```
- **Frontend:** http://localhost:3000
- **Agent API:** http://localhost:8000
- **Backend:** Runs pipeline automatically

### Option 2: Individual Components

**Backend Pipeline:**
```bash
cd cx_pulse_2026
pip install -r requirements.txt
./run_pipeline.sh
# Or: python main.py --modules m1 m2 m3
```

**Agent Backend:**
```bash
cd agent
pip install -r requirements.txt
export GOOGLE_API_KEY=your_key
uvicorn agent.api.main:app --reload --port 8000
```

**Frontend:**
```bash
cd frontend
npm install
npm run generate-mock  # Creates mock data in public/mock-data/
npm run dev
# http://localhost:3000
```

---

## 📊 Deliverable 1: Calculation Engine (M1-M10)

| Module | Purpose | Key Output |
|--------|---------|------------|
| **M1** | Data prep, cleaning, joins, quality report | Cleaned Parquet + JSON quality report |
| **M2** | Network QoS /100 per site/cell | KPI classification, root cause (Saturation/Availability/Coverage) |
| **M3** | QoE /100 per customer/service | Voice, Data, Streaming, Maxbox → Overall QoE |
| **M4** | Behavior & Value + Global Score | Segments (New/Fragile/Loyal/HV/SOS) + Global = 0.4×QoE + 0.4×Beh + 0.2×QoS |
| **M5** | Complaints analysis | Families, multi-complainants (≥3), recurring (≥2 months) |
| **M6** | Churn prediction (Mobile/Maxbox) | XGBoost + SHAP, temporal split, AUC reported |
| **M7** | Degradation prediction | Time-series + events (Ramadan, matches) |
| **M8** | Predictive CX KPIs | 30/90-day forecasts with 95% CI |
| **M9** | Curative actions | Degraded zones (<65) + recurrence tracking + recommendations |
| **M10** | Prioritization | Ranked sites/customers by explicit formula |

**Key Design Principles:**
- ✅ Missing = NaN ("Not Evaluated"), never 0 or 100
- ✅ Proportional re-weighting for Global Score
- ✅ Temporal train/test splits (no leakage)
- ✅ Confidence intervals on all predictions
- ✅ Outputs: Parquet/CSV + DuckDB/SQLite

---

## 🖥️ Deliverable 2: Interactive Web Application

### Tab 1: Executive View
- **4 KPI Cards:** Voice, Data, Streaming, Maxbox — Score, Status, Trend, %<65, Coverage
- **Product × Usage Heatmap:** Prepaid/Hybrid/Maxbox × Voice/Data/Streaming/Access (grey = n.e.)
- **Network Trend Chart:** 12 months + 4 weeks forecast, threshold line (65), event annotations
- **Action Table:** Top degraded zones, sortable, expandable, status badges
- **Predictive KPIs:** Complaint rate, Repeat rate, Churn rate with 95% CI + Model AUC

### Tab 2: Interactive Map of Tunisia
- **Administrative boundaries:** 24 governorates → delegations → site GPS
- **5 Layers:** QoE, QoS, Churn Risk, Complaints, Technologies
- **Color coding:** Green (<10%), Yellow (10-20%), Orange (20-35%), Red (≥35%), **Grey (n.e.)**
- **Drill-down:** National → Governorate → Delegation → Site → Customer list
- **Breadcrumb trail:** Always visible, clickable
- **Detail Drawer:** Scores, alerts, top degraded usages, worst sites, root cause, metadata
- **Search:** By governorate, delegation, site ID, customer ID
- **Comparison Mode:** Two zones or two periods side-by-side
- **Actions:** Export CSV, Create Action, Save View

---

## 🤖 Deliverable 3: AI Agent

### Tools (Function Calling)

| Tool | Type | Description |
|------|------|-------------|
| `get_zone_diagnostics` | Explain | Scores, impacted counts, top degraded usages, root cause, alerts |
| `explain_client_churn` | Explain | Component scores, weights, churn prob + AUC, top 3 SHAP drivers, profile |
| `compare_zones_or_periods` | Explain | Side-by-side values, diff, %, interpretation |
| `filter_map_view` | Act | Update dashboard filters, zoom map, activate layer |
| `prepare_population_export` | Act | Query preview + export_id (requires confirmation) |
| `create_curative_action` | Act | Log action to priority plan (requires confirmation) |

### Strict Constraints Enforced
- 🚫 **Zero Hallucination:** Every number from tool calls
- 📚 **Data Provenance:** Must cite M1-M10 modules
- ⚠️ **Prediction Disclaimers:** CI + AUC always shown
- ✅ **Human-in-the-Loop:** Export/Action require explicit confirmation

### Example Conversations

> **User:** "Why is Kasserine red?"
> 
> **Agent:** *Calls `get_zone_diagnostics`...*  
> "Based on M2 (radio KPIs) and M3 (SmartCare QoE) for Nov 2026: 38.2% of 12,450 customers below 65, avg score 58.3. Root cause: **Saturation**. Top degraded: Streaming 42%, Data 35%. Worst site: KSR-014 (score 42.1)."

> **User:** "Export high-churn Maxbox customers in Sfax"
> 
> **Agent:** *Calls `prepare_population_export`...*  
> "1,234 customers match (churn ≥ 50%). Estimated 2.1 MB CSV. **Confirm to download?**"
> 
> **User:** "Yes" → Agent calls `confirm_population_export` → CSV downloads

---

## 🔧 Configuration

### Key Files
| File | Purpose |
|------|---------|
| `backend/config/settings.py` | All thresholds, weights, constants |
| `backend/config/schemas.py` | Pydantic data models |
| `agent/prompts/system_prompt.py` | Strict agent instructions |
| `frontend/src/types/index.ts` | TypeScript types matching backend |

### Environment Variables
```bash
# Backend Agent
GOOGLE_API_KEY=          # Google Gemini (recommended)
OPENAI_API_KEY=          # OpenAI GPT-4
ANTHROPIC_API_KEY=       # Anthropic Claude

# Frontend
NEXT_PUBLIC_API_BASE=http://localhost:8000
AGENT_BACKEND_URL=http://localhost:8000
```

---

## 🧪 Testing

```bash
# Backend tests
cd cx_pulse_2026
pytest tests/ -v

# Frontend tests
cd frontend
npm test

# Agent tests
cd agent
pytest tests/ -v
```

---

## 📦 Deployment

### Production Build
```bash
# Backend
docker build -f Dockerfile.backend -t cx-pulse-backend .

# Agent
docker build -f agent/Dockerfile.agent -t cx-pulse-agent .

# Frontend
docker build -f frontend/Dockerfile.frontend -t cx-pulse-frontend .
```

### Kubernetes (Outline)
```yaml
# Backend: Batch job for pipeline
# Agent: Deployment with HPA (CPU/memory)
# Frontend: Deployment with ingress
# Shared: PVC for data, ConfigMap for settings
```

---

## 📋 Hackathon Deliverables Checklist

- [x] **Deliverable 1:** Complete M1-M10 pipeline with orchestrator
- [x] **Deliverable 2:** Next.js app with Executive View + Interactive Map
- [x] **Deliverable 3:** FastAPI agent with 6 tools + React chat
- [x] **Mock Data Generator:** 50K customers, 24 gov, sites, all metrics
- [x] **Docker Compose:** Full stack orchestration
- [x] **Documentation:** README for each component + root README

---

## 👥 Team

**Senior Data Scientist & Data Engineer** — Calculation Engine (M1-M10)  
**Senior Full-Stack & Visualization Developer** — Web Application  
**Senior AI Engineer (LLM Agents/XAI)** — Explainability Agent  

---

## 📄 License

Proprietary — Orange Tunisia CX Pulse 2026 Hackathon Project