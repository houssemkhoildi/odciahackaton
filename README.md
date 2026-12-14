# CX Pulse 2026 - Calculation Engine

> **24-hour Hackathon Project for Orange Tunisia**  
> Senior Data Scientist & Data Engineer Deliverable

A reproducible, well-justified calculation engine for telecom customer experience analytics, built with Python (Pandas, Scikit-learn, XGBoost/LightGBM, SHAP).

## 🎯 Project Overview

This engine processes 6 telecommunications datasets to compute comprehensive CX scores, predict churn and degradation, and prioritize curative actions across Orange Tunisia's mobile and Maxbox customer base.

### Input Datasets (6)
| Dataset | Period | Granularity | Scope |
|---------|--------|-------------|-------|
| `kpi_reseau_daily` | 12 months | Daily per site/cell | 2G/3G/4G/5G |
| `kpi_reseau_hourly` | 4 months | Hourly per site/cell | 4G/5G |
| `client_bss_monthly` | 11 months | Monthly per customer | Mobile + Maxbox |
| `smartcare_daily` | 15/7 days | Daily per customer/service | Voice, Data, Video, Maxbox |
| `reclamations_monthly` | 11 months | Monthly per customer | All complaint types |
| `incidents` | 11 months | Per customer/service | Technical incidents |
| `site_reference` | Static | Per site/cell | Governorate → Delegation → Site → Cell |

---

## 🏗️ Pipeline Architecture (Modules M1-M10)

```
┌─────────────────────────────────────────────────────────────────────┐
│                        CX PULSE PIPELINE                            │
├─────────────────────────────────────────────────────────────────────┤
│ M1  Data Preparation & Quality    → Clean, join, quality report    │
│ M2  Network Score (QoS /100)      → KPI classification, root cause │
│ M3  QoE Score (/100/customer)     → Per-service & overall QoE      │
│ M4  Behavior & Value (/100)       → Segmentation, global score     │
│ M5  Complaints Analysis           → Families, multi-complainants   │
│ M6  Churn Prediction              → ML + SHAP explainability       │
│ M7  Service Degradation Prediction → Time-series forecasting       │
│ M8  Predictive CX KPIs            → 30/90-day forecasts with CI    │
│ M9  Curative Actions              → Degraded zone detection        │
│ M10 Prioritization                → Ranked sites & customers       │
└─────────────────────────────────────────────────────────────────────┘
```

### Key Design Principles

1. **Missing Data = NaN ("Not Evaluated")** - Never 0 or 100
2. **Strict Temporal Splits** - No data leakage in ML
3. **Proportional Re-weighting** - Global score adjusts for missing components
4. **Confidence Intervals** - Predictions never presented as certainty
5. **Reproducibility** - Full state management, Parquet/CSV + DuckDB/SQLite output

---

## 📁 Project Structure

```
cx_pulse_2026/
├── config/
│   ├── settings.py      # All thresholds, weights, constants
│   └── schemas.py       # Pydantic data models
├── data/
│   ├── raw/             # Input datasets (not in git)
│   ├── processed/       # Intermediate cleaned data
│   └── output/          # Final results (Parquet, CSV, DuckDB)
├── src/
│   ├── utils/
│   │   ├── io.py           # Load/save, database
│   │   ├── logging.py      # Structured logging
│   │   ├── validation.py   # Data quality checks
│   │   └── helpers.py      # Scoring, classification utilities
│   ├── modules/
│   │   ├── m1_data_prep.py
│   │   ├── m2_network_score.py
│   │   ├── m3_qoe_score.py
│   │   ├── m4_behavior_value.py
│   │   ├── m5_complaints.py
│   │   ├── m6_churn_prediction.py
│   │   ├── m7_degradation_prediction.py
│   │   ├── m8_predictive_kpis.py
│   │   ├── m9_curative_actions.py
│   │   └── m10_prioritization.py
│   └── orchestrator/
│       └── pipeline.py     # Main pipeline runner
├── main.py               # CLI entry point
├── run_pipeline.sh       # Execution script
├── requirements.txt      # Dependencies
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd cx_pulse_2026
pip install -r requirements.txt
```

### 2. Prepare Input Data

Place your 6 datasets (+ site_reference) in `data/raw/` as Parquet files:

```
data/raw/
├── kpi_reseau_daily.parquet
├── kpi_reseau_hourly.parquet
├── client_bss_monthly.parquet
├── smartcare_daily.parquet
├── reclamations_monthly.parquet
├── incidents.parquet
└── site_reference.parquet
```

Expected columns documented in `config/schemas.py`.

### 3. Run Pipeline

```bash
# Full pipeline
./run_pipeline.sh

# Or with Python directly
python main.py

# Specific modules only
python main.py --modules m1 m2 m3

# Resume from failure
python main.py --resume

# Continue on module failure
python main.py --skip-failed
```

### 4. Access Results

Outputs in `data/output/`:
- **Parquet/CSV** files per module
- **DuckDB** database: `cx_pulse.duckdb`
- **SQLite** database: `cx_pulse.sqlite`
- **Data quality report**: `data_quality_report.json`

---

## 📊 Output Tables (Ready for Frontend/API)

### Aggregation Levels
| Level | Tables |
|-------|--------|
| **National** | `national_kpis`, `national_monthly_qoe`, `national_monthly_scores` |
| **Governorate** | `governorate_kpis`, `governorate_monthly_qoe`, `governorate_complaints` |
| **Delegation** | `delegation_kpis`, `delegation_monthly_qoe`, `delegation_complaints` |
| **Site** | `site_kpis`, `site_monthly_scores`, `site_priority`, `curative_actions` |
| **Customer** | `customer_scores`, `customer_priority`, `churn_predictions` |

### Key Views (DuckDB/SQLite)
```sql
-- Customer 360 view
SELECT * FROM customer_scores 
JOIN churn_predictions USING (customer_id)
JOIN customer_priority USING (customer_id);

-- Site health dashboard
SELECT * FROM site_kpis 
JOIN site_priority USING (site_id)
JOIN curative_actions USING (site_id);

-- Predictive KPIs with confidence intervals
SELECT * FROM predictive_kpis 
WHERE prediction_type = 'forecast' AND horizon_days = 30;
```

---

## ⚙️ Configuration

All thresholds, weights, and constants in `config/settings.py`:

### Global Score Weights
```python
GLOBAL_SCORE_WEIGHTS = {
    "qoe": 0.4,
    "behavioral": 0.4,
    "qos": 0.2,
}
# Re-weighted proportionally if any component is NaN
```

### Rating Grid
| Score | Rating | Action |
|-------|--------|--------|
| ≥ 90 | Very Good | Monitor |
| 80-90 | Satisfactory | Monitor |
| 65-80 | Degraded | **Action Needed** |
| 50-65 | Heavily Degraded | **Urgent Action** |
| < 50 | Critical | **Emergency Action** |

### QoE Formula (Indicative)
```
QoE = 100 × (good_events + 0.5 × degraded_events) / eligible_events
```

### Prioritization Formula
```
Site_Priority = Impacted_Customers × Severity × (1 + Recurrence) × Churn_Risk
Customer_Priority = Severity × Churn_Prob × Customer_Value × (1 + Recurrence)
```

---

## 🔬 Module Details

### M1: Data Preparation & Quality
- Column standardization across datasets
- Pseudonymized customer ID joins
- Geographic hierarchy: Customer → Site → Cell → Delegation → Governorate
- JSON quality report: volumes, missing rates, duplicates, join rates

### M2: Network Score (QoS /100)
- KPI classification: Good / Degraded / Bad (tech-specific thresholds)
- Weighted site score per technology
- Root cause identification: Saturation / Availability / Coverage

### M3: QoE Score (/100)
- Per-service: Voice, Browsing, Video, Maxbox
- Overall QoE: weighted average (re-weighted for missing services)
- Strict: missing data = NaN, minimum eligible events enforced

### M4: Behavior & Value + Global Score
- Segments: New, Fragile, Loyal, High Value, SOS Credit Dependent
- Behavioral score: usage trend, topup trend, lifetime, SOS dependency, complaints
- Global Score = 0.4×QoE + 0.4×Behavioral + 0.2×QoS (proportional re-weighting)

### M5: Complaints Analysis
- Families: Technical, Commercial, Cancellation
- Rate per 1,000 customers
- Multi-complainants (≥3 same type/month)
- Recurring (≥2 consecutive months same typology)
- Unresolved recurring

### M6: Churn Prediction
- Separate models: Mobile (60d inactivity) / Maxbox (90d)
- Temporal train/test split (no leakage)
- XGBoost/LightGBM with early stopping
- SHAP values per customer for explainability
- Test AUC reported

### M7: Service Degradation Prediction
- Time-series regression per site
- Features: KPI history, connected users, usage type, events
- Event analysis: Ramadan, Eid, sports matches, holidays
- Before/after impact quantification

### M8: Predictive CX KPIs
- 30-day / 90-day horizons
- KPIs: Complaint rate, Repeat complaint rate, Churn rate
- Levels: Site, Region, Offer, National
- Confidence intervals (95%), variance vs observed

### M9: Curative Actions
- Detect zones < 65 threshold with 4-week recurrence tracking
- Action types: Network optimization, Coverage improvement, Capacity expansion, Customer care
- Estimated impact timelines

### M10: Prioritization
- Explicit formulas for sites and customers
- Top-N ranked outputs for immediate action
- Recommended action per entity

---

## 🛠️ Development

### Running Tests
```bash
pytest tests/ -v
```

### Code Quality
```bash
mypy src/
black src/
```

### Adding a Module
1. Create `src/modules/m11_new_module.py`
2. Register in `src/modules/__init__.py`
3. Add to `MODULE_REGISTRY` in `src/orchestrator/pipeline.py`
4. Define dependencies in `MODULE_DEPENDENCIES`

---

## 📝 Hackathon Deliverable Checklist

- [x] **Complete Python project** with modular structure
- [x] **M1-M10 modules** fully implemented
- [x] **Main orchestrator** with state management
- [x] **Configuration-driven** (thresholds, weights in `config/`)
- [x] **Data quality report** (JSON)
- [x] **Missing = NaN** handling throughout
- [x] **Temporal ML splits** (no leakage)
- [x] **SHAP explainability** for churn
- [x] **Confidence intervals** for predictions
- [x] **Parquet/CSV + DuckDB/SQLite** outputs
- [x] **Aggregated tables** at all geographic levels
- [x] **Documentation** (README, docstrings, comments)

---

## 👥 Team

**Senior Data Scientist & Data Engineer**  
CX Pulse 2026 Hackathon - Orange Tunisia

---

## 📄 License

Proprietary - Orange Tunisia Hackathon Project