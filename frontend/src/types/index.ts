/**
 * CX Pulse 2026 - TypeScript Types
 * Matches the backend calculation engine output schemas
 */

// =============================================================================
// ENUMS & CONSTANTS
// =============================================================================

export type Period = 'Day' | 'Week' | 'Month';
export type ProductLine = 'All' | 'Mobile Prepaid' | 'Mobile Hybrid' | 'Maxbox';
export type Offer = string;
export type CustomerSegment = 'All' | 'New' | 'Fragile' | 'Loyal' | 'High Value' | 'SOS Credit Dependent';
export type UsageType = 'All' | 'Voice' | 'Data' | 'Streaming' | 'Maxbox Access';
export type Rating = 'Very Good' | 'Satisfactory' | 'Degraded' | 'Heavily Degraded' | 'Critical' | 'Not Evaluated';
export type ActionStatus = 'To validate' | 'In progress' | 'Done' | 'Blocked';

export const RATING_COLORS: Record<Rating, string> = {
  'Very Good': '#10b981',
  'Satisfactory': '#22c55e',
  'Degraded': '#f59e0b',
  'Heavily Degraded': '#f97316',
  'Critical': '#ef4444',
  'Not Evaluated': '#9ca3af',
};

export const RATING_THRESHOLDS = {
  'Very Good': 90,
  'Satisfactory': 80,
  'Degraded': 65,
  'Heavily Degraded': 50,
  'Critical': 0,
} as const;

// =============================================================================
// FILTER STATE
// =============================================================================

export interface GlobalFilters {
  period: Period;
  productLine: ProductLine;
  offer: Offer;
  segment: CustomerSegment;
  usage: UsageType;
  dateRange: {
    start: Date;
    end: Date;
  };
}

// =============================================================================
// KPI DATA STRUCTURES
// =============================================================================

export interface UsageKPI {
  name: UsageType;
  score: number | null; // null = not evaluated
  rating: Rating;
  variation: number | null; // vs previous period
  pctBelow65: number;
  coverage: number; // % of customers with data
}

export interface UsageKPICardProps {
  kpi: UsageKPI;
  isLoading?: boolean;
}

export interface MatrixCell {
  productLine: ProductLine;
  usage: UsageType;
  score: number | null;
  rating: Rating;
  customerCount: number;
}

export interface NetworkTrendPoint {
  date: string;
  score: number;
  forecast?: number;
  lowerBound?: number;
  upperBound?: number;
  event?: {
    type: 'Match' | 'Ramadan' | 'Incident' | 'Holiday';
    label: string;
  };
}

export interface PrioritizedAction {
  rank: number;
  siteId: string;
  governorate: string;
  delegation: string;
  impactedCustomers: number;
  score: number;
  recurrence: string; // e.g., "4 wks/4"
  rootCause: 'Saturation' | 'Availability' | 'Coverage' | 'Mixed';
  proposedAction: string;
  status: ActionStatus;
  estimatedImpactDays: number;
}

export interface PredictiveKPI {
  name: 'Complaint Rate' | 'Repeat Complaint Rate' | 'Churn Rate';
  predicted: number;
  observed: number | null;
  variance: number | null;
  confidenceInterval: [number, number];
  horizon: 30 | 90;
  modelAUC?: number;
}

// =============================================================================
// GEOGRAPHIC DATA
// =============================================================================

export interface Governorate {
  id: string;
  name: string;
  nameAr: string;
  bounds: [[number, number], [number, number]]; // [[minLat, minLng], [maxLat, maxLng]]
  center: [number, number];
}

export interface Delegation {
  id: string;
  name: string;
  governorateId: string;
  bounds: [[number, number], [number, number]];
  center: [number, number];
}

export interface Site {
  id: string;
  name: string;
  governorateId: string;
  delegationId: string;
  lat: number;
  lng: number;
  technologies: ('2G' | '3G' | '4G' | '5G')[];
  cellIds: string[];
}

export interface Customer {
  id: string;
  siteId: string;
  governorateId: string;
  delegationId: string;
  segment: CustomerSegment;
  offer: string;
  globalScore: number | null;
  qoeScore: number | null;
  behavioralScore: number | null;
  qosScore: number | null;
  churnProbability: number | null;
  status: 'Active' | 'Suspended' | 'Terminated';
}

// =============================================================================
// AGGREGATED METRICS PER LEVEL
// =============================================================================

export interface BaseMetrics {
  evaluatedCustomers: number;
  impactedCustomers: number; // score < 65
  avgScore: number | null;
  pctBelow65: number;
  coverage: number;
  trend: number | null; // vs previous period
}

export interface GovernorateMetrics extends BaseMetrics {
  governorateId: string;
  governorateName: string;
  delegations: DelegationMetrics[];
  criticalAlerts: string[];
  topDegradedUsages: { usage: UsageType; pctImpacted: number }[];
  worstSites: { siteId: string; score: number; impacted: number }[];
  rootCause: 'Saturation' | 'Availability' | 'Coverage' | 'Mixed';
}

export interface DelegationMetrics extends BaseMetrics {
  delegationId: string;
  delegationName: string;
  governorateId: string;
  sites: SiteMetrics[];
  criticalAlerts: string[];
  topDegradedUsages: { usage: UsageType; pctImpacted: number }[];
  worstSites: { siteId: string; score: number; impacted: number }[];
  rootCause: 'Saturation' | 'Availability' | 'Coverage' | 'Mixed';
}

export interface SiteMetrics extends BaseMetrics {
  siteId: string;
  siteName: string;
  delegationId: string;
  governorateId: string;
  lat: number;
  lng: number;
  technologies: string[];
  criticalAlerts: string[];
  topDegradedUsages: { usage: UsageType; pctImpacted: number }[];
  rootCause: 'Saturation' | 'Availability' | 'Coverage' | 'Mixed';
  customerIds: string[];
}

export interface CustomerMetrics {
  customerId: string;
  siteId: string;
  governorateId: string;
  delegationId: string;
  segment: CustomerSegment;
  globalScore: number | null;
  qoeScore: number | null;
  behavioralScore: number | null;
  qosScore: number | null;
  churnProbability: number | null;
  usageScores: Record<UsageType, number | null>;
  criticalAlerts: string[];
}

// =============================================================================
// MAP LAYERS
// =============================================================================

export type MapLayer = 
  | 'qoe' 
  | 'qos' 
  | 'churn' 
  | 'complaints' 
  | 'technologies';

export interface MapLayerConfig {
  id: MapLayer;
  label: string;
  colorScale: string[];
  tooltip: (metrics: BaseMetrics) => string;
}

export const MAP_LAYERS: MapLayerConfig[] = [
  {
    id: 'qoe',
    label: 'Customer QoE Score',
    colorScale: ['#dc2626', '#f97316', '#eab308', '#16a34a'],
    tooltip: (m) => `QoE: ${m.avgScore?.toFixed(1) || 'n.e.'} | Impacted: ${m.impactedCustomers}/${m.evaluatedCustomers}`,
  },
  {
    id: 'qos',
    label: 'Site Network Score (QoS)',
    colorScale: ['#dc2626', '#f97316', '#eab308', '#16a34a'],
    tooltip: (m) => `QoS: ${m.avgScore?.toFixed(1) || 'n.e.'} | Impacted: ${m.impactedCustomers}/${m.evaluatedCustomers}`,
  },
  {
    id: 'churn',
    label: 'Churn Risk',
    colorScale: ['#16a34a', '#eab308', '#f97316', '#dc2626'], // inverted
    tooltip: (m) => `Avg Churn Prob: ${(m.avgScore ? (100-m.avgScore).toFixed(1) : 'n.e.')}%`,
  },
  {
    id: 'complaints',
    label: 'Complaint Volume',
    colorScale: ['#16a34a', '#eab308', '#f97316', '#dc2626'],
    tooltip: (m) => `Complaints: ${m.impactedCustomers} | Rate: ${m.pctBelow65.toFixed(1)}%`,
  },
  {
    id: 'technologies',
    label: 'Active Technologies',
    colorScale: ['#0ea5e9', '#22c55e', '#f59e0b', '#ef4444'], // 5G, 4G, 3G, 2G
    tooltip: (m) => `Technologies: ${m.criticalAlerts.join(', ')}`,
  },
];

// =============================================================================
// MAP COLOR THRESHOLDS
// =============================================================================

export interface ColorThreshold {
  min: number;
  max: number;
  color: string;
  label: string;
}

export const MAP_COLOR_THRESHOLDS: ColorThreshold[] = [
  { min: 0, max: 10, color: '#16a34a', label: '< 10%' },
  { min: 10, max: 20, color: '#eab308', label: '10-20%' },
  { min: 20, max: 35, color: '#f97316', label: '20-35%' },
  { min: 35, max: 100, color: '#dc2626', label: '≥ 35%' },
];

export const NOT_EVALUATED_COLOR = '#9ca3af';

// =============================================================================
// COMPARISON MODE
// =============================================================================

export interface ComparisonState {
  enabled: boolean;
  mode: 'zones' | 'periods';
  zoneA: GovernorateMetrics | DelegationMetrics | SiteMetrics | null;
  zoneB: GovernorateMetrics | DelegationMetrics | SiteMetrics | null;
  periodA: { start: Date; end: Date } | null;
  periodB: { start: Date; end: Date } | null;
}

// =============================================================================
// DRAWER STATE
// =============================================================================

export type DrawerType = 'zone' | 'site' | 'customer' | 'action' | null;

export interface DrawerState {
  isOpen: boolean;
  type: DrawerType;
  data: GovernorateMetrics | DelegationMetrics | SiteMetrics | CustomerMetrics | PrioritizedAction | null;
  previousData: GovernorateMetrics | DelegationMetrics | SiteMetrics | CustomerMetrics | PrioritizedAction | null; // for comparison
}

// =============================================================================
// BREADCRUMB
// =============================================================================

export interface BreadcrumbItem {
  level: 'national' | 'governorate' | 'delegation' | 'site' | 'customer';
  id: string;
  label: string;
  metrics?: BaseMetrics;
}

// =============================================================================
// API RESPONSE TYPES
// =============================================================================

export interface APIResponse<T> {
  data: T;
  meta: {
    timestamp: string;
    filters: GlobalFilters;
    totalRecords: number;
  };
}

export interface HealthCheck {
  status: 'healthy' | 'degraded' | 'down';
  lastUpdate: string;
  dataFreshness: string;
}

// =============================================================================
// EXPORT UTILITIES
// =============================================================================

export interface ExportOptions {
  format: 'csv' | 'xlsx' | 'json';
  filename: string;
  filters: GlobalFilters;
}