# CX Pulse 2026 - Frontend Application

> **Interactive Web Application for Telecom Customer Experience Analytics**
> Built for the CX Pulse 2026 Hackathon - Orange Tunisia

## 🎯 Overview

A modern, responsive React/Next.js application that visualizes the aggregated CX scores and predictions from the calculation engine. Features two main views: **Executive Dashboard** and **Interactive Map of Tunisia** with synchronized filters and drill-down capabilities.

## 🚀 Tech Stack

| Layer | Technology |
|-------|------------|
| Framework | **Next.js 14** (App Router) |
| Styling | **Tailwind CSS** |
| Charts | **Recharts** |
| Maps | **Leaflet + React-Leaflet** |
| State | **Zustand** (with persistence) |
| Data Fetching | **TanStack Query** |
| Language | **TypeScript** |
| Icons | **Lucide React** |

## 📁 Project Structure

```
frontend/
├── public/
│   └── mock-data/           # Generated mock JSON files
├── src/
│   ├── app/                 # Next.js App Router pages
│   │   ├── globals.css      # Global styles + Tailwind
│   │   ├── layout.tsx       # Root layout
│   │   ├── page.tsx         # Main page
│   │   └── providers.tsx    # React Query provider
│   ├── components/
│   │   ├── ui/              # Base UI components (Button, Card, Badge, etc.)
│   │   ├── executive/       # Executive view components
│   │   │   ├── KPICard.tsx
│   │   │   ├── MatrixHeatmap.tsx
│   │   │   ├── NetworkTrendChart.tsx
│   │   │   ├── ActionTable.tsx
│   │   │   └── PredictiveKPIsWidget.tsx
│   │   ├── map/             # Map view components
│   │   │   ├── MapTab.tsx
│   │   │   └── MapView.tsx
│   │   ├── drawer/          # Detail drawer
│   │   │   └── DetailDrawer.tsx
│   │   ├── Layout.tsx       # Main layout with tabs
│   │   └── FilterBar.tsx    # Global synchronized filters
│   ├── data/
│   │   ├── mockDataGenerator.ts  # Comprehensive mock data generator
│   │   └── index.ts
│   ├── hooks/
│   │   └── useData.ts       # Data fetching hooks
│   ├── lib/
│   │   └── utils.ts         # Utility functions
│   ├── store/
│   │   └── index.ts         # Zustand store
│   ├── types/
│   │   └── index.ts         # TypeScript types matching backend
│   └── scripts/
│       └── generate-mock-data.ts  # Mock data generation script
├── package.json
├── tsconfig.json
├── tailwind.config.ts
├── next.config.js
└── README.md
```

## 🛠️ Getting Started

### Prerequisites
- Node.js 18+
- npm or yarn

### Installation

```bash
cd frontend
npm install
```

### Generate Mock Data

```bash
npm run generate-mock
```

This creates realistic mock data in `public/mock-data/` matching the exact backend schema.

### Development

```bash
npm run dev
```

Open http://localhost:3000

### Production Build

```bash
npm run build
npm start
```

## 🔌 Connecting to Real Backend Data

The frontend expects the calculation engine to output aggregated tables as Parquet/CSV files or via API endpoints.

### Option 1: API Endpoints (Recommended)

Create API routes that serve the aggregated data:

```
GET /api/data/governorate-metrics
GET /api/data/delegation-metrics
GET /api/data/site-metrics
GET /api/data/customer-metrics
GET /api/data/prioritized-actions
GET /api/data/usage-kpis
GET /api/data/matrix-cells
GET /api/data/network-trend
GET /api/data/predictive-kpis
```

Each endpoint should accept query parameters for the global filters:
- `period`: Day|Week|Month
- `productLine`: All|Mobile Prepaid|Mobile Hybrid|Maxbox
- `segment`: All|New|Fragile|Loyal|High Value|SOS Credit Dependent
- `usage`: All|Voice|Data|Streaming|Maxbox Access
- `startDate`, `endDate`: ISO date strings

### Option 2: Static Files

Place Parquet/CSV files in `public/data/` and modify `useData.ts` to fetch them directly.

### Environment Variables

Create `.env.local`:

```env
NEXT_PUBLIC_API_BASE=http://localhost:8000
NEXT_PUBLIC_USE_MOCK=false
```

Then in `hooks/useData.ts`, set `USE_MOCK = false`.

## 📊 Features

### Tab 1: Executive View
- **4 Usage KPI Cards**: Voice, Data, Streaming, Maxbox Access with scores, trends, coverage
- **Product Line × Usage Matrix Heatmap**: Cross-tab with n.e. handling (grey cells)
- **Network Trend Chart**: 12 months + 4 weeks forecast with threshold line (65) and event annotations
- **Prioritized Action Table**: Top degraded zones with sorting, expandable rows, status badges
- **Predictive KPIs Widget**: Complaint rate, repeat complaint rate, churn rate with 95% CI and model AUC

### Tab 2: Interactive Map of Tunisia
- **Administrative Boundaries**: 24 governorates → delegations → sites (GPS)
- **5 Toggleable Layers**: QoE, QoS, Churn Risk, Complaints, Technologies
- **Strict Color Coding**: Green (<10%), Yellow (10-20%), Orange (20-35%), Red (≥35%), Grey (n.e.)
- **Drill-Down Navigation**: National → Governorate → Delegation → Site → Customer
- **Breadcrumb Trail**: Always visible, clickable
- **Right-Side Detail Drawer**: All zone/site/customer metrics, alerts, root cause, metadata
- **Search**: By governorate, delegation, site ID, customer ID
- **Comparison Mode**: Side-by-side zone or period comparison
- **Actions**: Export CSV, Create Action, Save View

## 🎨 Design System

### Color Palette
- **Primary**: Blue (#0ea5e9) - Orange brand
- **Score Colors**: Green (≥90), Lime (80-90), Amber (65-80), Orange (50-65), Red (<50), Grey (n.e.)
- **Map Colors**: Green (<10%), Yellow (10-20%), Orange (20-35%), Red (≥35%), Grey (n.e.)

### Components
All UI components in `components/ui/` follow consistent patterns:
- `variant`: primary|secondary|outline|ghost|danger
- `size`: sm|md|lg
- Full TypeScript support
- Accessible (ARIA attributes, keyboard navigation)

## 🔧 Configuration

### Tailwind Config
Custom colors, animations, and fonts in `tailwind.config.ts`

### TypeScript
Strict mode enabled. Types in `src/types/index.ts` match backend schemas exactly.

### Zustand Store
Persisted state: filters, map layer, zoom, center, sidebar

## 📝 Scripts

```bash
npm run dev          # Development server
npm run build        # Production build
npm run start        # Production server
npm run lint         # ESLint
npm run generate-mock # Generate mock data
```

## 🧪 Testing

```bash
npm test             # Run tests (when added)
```

## 📦 Deployment

### Vercel (Recommended)
```bash
vercel deploy
```

### Docker
```dockerfile
FROM node:18-alpine
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
RUN npm run build
EXPOSE 3000
CMD ["npm", "start"]
```

## 🔗 Backend Integration Checklist

- [ ] API endpoints for all 9 data types
- [ ] Filter parameter handling
- [ ] Parquet/CSV file serving (if static)
- [ ] Authentication/authorization
- [ ] CORS configuration
- [ ] Rate limiting
- [ ] Health check endpoint

## 📄 License

Proprietary - Orange Tunisia Hackathon Project