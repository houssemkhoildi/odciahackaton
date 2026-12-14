/**
 * CX Pulse 2026 - Mock Data Generator
 * Generates realistic mock data matching the exact backend schema
 * Run with: npm run generate-mock
 */

import {
  Governorate,
  Delegation,
  Site,
  Customer,
  UsageKPI,
  MatrixCell,
  NetworkTrendPoint,
  PrioritizedAction,
  PredictiveKPI,
  GovernorateMetrics,
  DelegationMetrics,
  SiteMetrics,
  CustomerMetrics,
  GlobalFilters,
  Rating,
  UsageType,
  ProductLine,
  CustomerSegment,
} from '@/types';

// =============================================================================
// TUNISIA GEOGRAPHIC DATA
// =============================================================================

const TUNISIA_GOVERNORATES: Omit<Governorate, 'bounds' | 'center'>[] = [
  { id: 'tunis', name: 'Tunis', nameAr: 'تونس' },
  { id: 'ariana', name: 'Ariana', nameAr: 'أريانة' },
  { id: 'ben_arous', name: 'Ben Arous', nameAr: 'بن عروس' },
  { id: 'manouba', name: 'Manouba', nameAr: 'المنستير' },
  { id: 'nabeul', name: 'Nabeul', nameAr: 'نابل' },
  { id: 'zaghouan', name: 'Zaghouan', nameAr: 'زغوان' },
  { id: 'bizerte', name: 'Bizerte', nameAr: 'بنزرت' },
  { id: 'beja', name: 'Béja', nameAr: 'باجة' },
  { id: 'jendouba', name: 'Jendouba', nameAr: 'جندوبة' },
  { id: 'kef', name: 'Le Kef', nameAr: 'الكاف' },
  { id: 'siliana', name: 'Siliana', nameAr: 'سليانة' },
  { id: 'sousse', name: 'Sousse', nameAr: 'سوسة' },
  { id: 'monastir', name: 'Monastir', nameAr: 'المهدية' },
  { id: 'mahdia', name: 'Mahdia', nameAr: 'المهدية' },
  { id: 'sfax', name: 'Sfax', nameAr: 'صفاقس' },
  { id: 'kairouan', name: 'Kairouan', nameAr: 'القيروان' },
  { id: 'kasserine', name: 'Kasserine', nameAr: 'القصرين' },
  { id: 'sidi_bouzid', name: 'Sidi Bouzid', nameAr: 'سيدي بوزيد' },
  { id: 'gabes', name: 'Gabès', nameAr: 'قابس' },
  { id: 'medenine', name: 'Medenine', nameAr: 'مدنين' },
  { id: 'tataouine', name: 'Tataouine', nameAr: 'تطاوين' },
  { id: 'gafsa', name: 'Gafsa', nameAr: 'قفصة' },
  { id: 'tozeur', name: 'Tozeur', nameAr: 'توزر' },
  { id: 'kebili', name: 'Kébili', nameAr: 'قبلي' },
];

// Approximate bounds for each governorate (simplified for demo)
const GOVERNORATE_BOUNDS: Record<string, [[number, number], [number, number]]> = {
  tunis: [[36.72, 10.05], [36.90, 10.25]],
  ariana: [[36.80, 10.05], [36.95, 10.20]],
  ben_arous: [[36.55, 10.10], [36.85, 10.40]],
  manouba: [[36.70, 9.90], [36.90, 10.15]],
  nabeul: [[36.25, 10.45], [37.10, 11.10]],
  zaghouan: [[36.15, 10.00], [36.55, 10.40]],
  bizerte: [[36.95, 8.95], [37.35, 9.95]],
  beja: [[36.55, 8.95], [37.00, 9.55]],
  jendouba: [[36.35, 8.15], [37.00, 9.05]],
  kef: [[35.85, 8.15], [36.45, 9.05]],
  siliana: [[35.70, 9.15], [36.20, 9.85]],
  sousse: [[35.65, 10.30], [36.10, 10.75]],
  monastir: [[35.45, 10.55], [35.85, 10.95]],
  mahdia: [[35.20, 10.70], [35.75, 11.15]],
  sfax: [[34.50, 10.15], [35.25, 11.10]],
  kairouan: [[35.15, 9.25], [35.90, 10.15]],
  kasserine: [[34.85, 8.20], [35.60, 9.25]],
  sidi_bouzid: [[34.70, 9.20], [35.40, 10.10]],
  gabes: [[33.60, 9.45], [34.30, 10.45]],
  medenine: [[33.00, 10.10], [33.80, 11.20]],
  tataouine: [[32.20, 9.50], [33.20, 11.00]],
  gafsa: [[34.15, 8.40], [34.75, 9.40]],
  tozeur: [[33.70, 7.95], [34.15, 8.45]],
  kebili: [[33.20, 8.30], [34.10, 9.30]],
};

const GOVERNORATE_CENTERS: Record<string, [number, number]> = {
  tunis: [36.81, 10.15],
  ariana: [36.87, 10.12],
  ben_arous: [36.70, 10.25],
  manouba: [36.80, 10.02],
  nabeul: [36.45, 10.73],
  zaghouan: [36.35, 10.20],
  bizerte: [37.17, 9.87],
  beja: [36.73, 9.18],
  jendouba: [36.50, 8.78],
  kef: [36.17, 8.70],
  siliana: [35.95, 9.50],
  sousse: [35.83, 10.55],
  monastir: [35.77, 10.77],
  mahdia: [35.50, 11.00],
  sfax: [34.74, 10.76],
  kairouan: [35.45, 10.00],
  kasserine: [35.17, 8.83],
  sidi_bouzid: [35.05, 9.65],
  gabes: [33.95, 10.05],
  medenine: [33.40, 10.50],
  tataouine: [32.93, 10.45],
  gafsa: [34.42, 8.78],
  tozeur: [33.92, 8.13],
  kebili: [33.70, 8.97],
};

// =============================================================================
// UTILITY FUNCTIONS
// =============================================================================

const random = (min: number, max: number) => Math.random() * (max - min) + min;
const randomInt = (min: number, max: number) => Math.floor(Math.random() * (max - min + 1)) + min;
const randomChoice = <T>(arr: T[]): T => arr[randomInt(0, arr.length - 1)];
const randomWeighted = <T>(items: T[], weights: number[]): T => {
  const total = weights.reduce((a, b) => a + b, 0);
  let r = Math.random() * total;
  for (let i = 0; i < items.length; i++) {
    r -= weights[i];
    if (r <= 0) return items[i];
  }
  return items[items.length - 1];
};

const getRating = (score: number | null): Rating => {
  if (score === null) return 'Not Evaluated';
  if (score >= 90) return 'Very Good';
  if (score >= 80) return 'Satisfactory';
  if (score >= 65) return 'Degraded';
  if (score >= 50) return 'Heavily Degraded';
  return 'Critical';
};

const maybeNull = (probability: number = 0.05): boolean => Math.random() < probability;

// =============================================================================
// GENERATE GOVERNORATES
// =============================================================================

export function generateGovernorates(): Governorate[] {
  return TUNISIA_GOVERNORATES.map(g => ({
    ...g,
    bounds: GOVERNORATE_BOUNDS[g.id]!,
    center: GOVERNORATE_CENTERS[g.id]!,
  }));
}

// =============================================================================
// GENERATE DELEGATIONS
// =============================================================================

export function generateDelegations(governorates: Governorate[]): Delegation[] {
  const delegations: Delegation[] = [];
  
  governorates.forEach(gov => {
    const nDelegations = randomInt(3, 8);
    for (let i = 0; i < nDelegations; i++) {
      const angle = (i / nDelegations) * 2 * Math.PI;
      const radius = 0.15;
      const centerLat = gov.center[0];
      const centerLng = gov.center[1];
      
      const lat = centerLat + radius * Math.cos(angle) * random(0.5, 1);
      const lng = centerLng + radius * Math.sin(angle) * random(0.5, 1);
      
      const delta = 0.08;
      delegations.push({
        id: `${gov.id}_del_${i + 1}`,
        name: `Délégation ${i + 1}`,
        governorateId: gov.id,
        bounds: [[lat - delta, lng - delta], [lat + delta, lng + delta]],
        center: [lat, lng],
      });
    }
  });
  
  return delegations;
}

// =============================================================================
// GENERATE SITES
// =============================================================================

export function generateSites(delegations: Delegation[]): Site[] {
  const sites: Site[] = [];
  const techOptions = ['2G', '3G', '4G', '5G'] as const;
  
  delegations.forEach(del => {
    const nSites = randomInt(2, 6);
    for (let i = 0; i < nSites; i++) {
      const angle = (i / nSites) * 2 * Math.PI;
      const radius = 0.05;
      
      const lat = del.center[0] + radius * Math.cos(angle) * random(0.3, 1);
      const lng = del.center[1] + radius * Math.sin(angle) * random(0.3, 1);
      
      const nTechs = randomInt(2, 4);
      const technologies = techOptions.slice(0, nTechs).sort(() => Math.random() - 0.5);
      
      sites.push({
        id: `${del.id}_site_${i + 1}`,
        name: `Site ${del.name} ${i + 1}`,
        governorateId: del.governorateId,
        delegationId: del.id,
        lat,
        lng,
        technologies,
        cellIds: technologies.map(t => `${del.id}_site_${i + 1}_${t}`),
      });
    }
  });
  
  return sites;
}

// =============================================================================
// GENERATE CUSTOMERS
// =============================================================================

const SEGMENTS: CustomerSegment[] = ['New', 'Fragile', 'Loyal', 'High Value', 'SOS Credit Dependent'];
const SEGMENT_WEIGHTS = [0.15, 0.20, 0.30, 0.20, 0.15];
const OFFERS = ['Mobile Prepaid 10', 'Mobile Prepaid 20', 'Mobile Hybrid 30', 'Mobile Hybrid 50', 'Maxbox Fiber', 'Maxbox 4G'];
const PRODUCT_LINES: ProductLine[] = ['Mobile Prepaid', 'Mobile Hybrid', 'Maxbox'];

export function generateCustomers(sites: Site[], nCustomers: number = 50000): Customer[] {
  const customers: Customer[] = [];
  
  for (let i = 0; i < nCustomers; i++) {
    const site = randomChoice(sites);
    const delegation = delegations.find(d => d.id === site.delegationId)!;
    const governorate = governorates.find(g => g.id === site.governorateId)!;
    
    const segment = randomWeighted(SEGMENTS, SEGMENT_WEIGHTS);
    const offer = randomChoice(OFFERS);
    const productLine = offer.includes('Maxbox') ? 'Maxbox' : offer.includes('Hybrid') ? 'Mobile Hybrid' : 'Mobile Prepaid';
    
    // Score generation based on segment
    let baseScore: number | null = null;
    if (!maybeNull(0.08)) { // 8% not evaluated
      switch (segment) {
        case 'High Value':
          baseScore = random(75, 95);
          break;
        case 'Loyal':
          baseScore = random(70, 90);
          break;
        case 'New':
          baseScore = random(60, 85);
          break;
        case 'Fragile':
          baseScore = random(40, 70);
          break;
        case 'SOS Credit Dependent':
          baseScore = random(30, 65);
          break;
      }
      baseScore = Math.round(baseScore * 10) / 10;
    }
    
    const qoeScore = baseScore !== null ? Math.max(0, Math.min(100, baseScore + random(-10, 10))) : null;
    const behavioralScore = baseScore !== null ? Math.max(0, Math.min(100, baseScore + random(-15, 5))) : null;
    const qosScore = baseScore !== null ? Math.max(0, Math.min(100, baseScore + random(-5, 15))) : null;
    
    const churnProbability = baseScore !== null 
      ? Math.max(0, Math.min(1, (100 - baseScore) / 100 * random(0.5, 1.5)))
      : null;
    
    customers.push({
      id: `CUST_${String(i).padStart(6, '0')}`,
      siteId: site.id,
      governorateId: site.governorateId,
      delegationId: site.delegationId,
      segment,
      offer,
      globalScore: baseScore,
      qoeScore,
      behavioralScore,
      qosScore,
      churnProbability,
      status: randomWeighted(['Active', 'Suspended', 'Terminated'], [0.92, 0.05, 0.03]),
    });
  }
  
  return customers;
}

// =============================================================================
// AGGREGATE METRICS
// =============================================================================

function aggregateMetrics(customers: Customer[]): BaseMetrics {
  const evaluated = customers.filter(c => c.globalScore !== null);
  const impacted = evaluated.filter(c => (c.globalScore ?? 100) < 65);
  
  return {
    evaluatedCustomers: evaluated.length,
    impactedCustomers: impacted.length,
    avgScore: evaluated.length > 0 
      ? Math.round(evaluated.reduce((sum, c) => sum + (c.globalScore ?? 0), 0) / evaluated.length * 10) / 10
      : null,
    pctBelow65: evaluated.length > 0 ? Math.round(impacted.length / evaluated.length * 1000) / 10 : 0,
    coverage: customers.length > 0 ? Math.round(evaluated.length / customers.length * 1000) / 10 : 0,
    trend: random(-5, 5), // mock trend
  };
}

function getTopDegradedUsages(): { usage: UsageType; pctImpacted: number }[] {
  const usages: UsageType[] = ['Voice', 'Data', 'Streaming', 'Maxbox Access'];
  return usages.map(u => ({
    usage: u,
    pctImpacted: Math.round(random(0, 50) * 10) / 10,
  })).sort((a, b) => b.pctImpacted - a.pctImpacted);
}

function getWorstSites(sites: Site[], customers: Customer[]): { siteId: string; score: number; impacted: number }[] {
  return sites
    .map(site => {
      const siteCustomers = customers.filter(c => c.siteId === site.id);
      const metrics = aggregateMetrics(siteCustomers);
      return { siteId: site.id, score: metrics.avgScore ?? 0, impacted: metrics.impactedCustomers };
    })
    .filter(s => s.score > 0)
    .sort((a, b) => a.score - b.score)
    .slice(0, 5);
}

function getRootCause(customers: Customer[]): 'Saturation' | 'Availability' | 'Coverage' | 'Mixed' {
  const causes = ['Saturation', 'Availability', 'Coverage', 'Mixed'] as const;
  return randomChoice(causes);
}

// =============================================================================
// GENERATE GOVERNORATE METRICS
// =============================================================================

export function generateGovernorateMetrics(
  governorates: Governorate[],
  delegations: Delegation[],
  sites: Site[],
  customers: Customer[]
): GovernorateMetrics[] {
  return governorates.map(gov => {
    const govCustomers = customers.filter(c => c.governorateId === gov.id);
    const govDelegations = delegations.filter(d => d.governorateId === gov.id);
    const govSites = sites.filter(s => s.governorateId === gov.id);
    
    const base = aggregateMetrics(govCustomers);
    const delMetrics = govDelegations.map(del => 
      generateDelegationMetrics([del], sites.filter(s => s.delegationId === del.id), 
        customers.filter(c => c.delegationId === del.id))[0]
    );
    
    return {
      ...base,
      governorateId: gov.id,
      governorateName: gov.name,
      delegations: delMetrics,
      criticalAlerts: base.pctBelow65 > 35 ? ['Critical: >35% customers below 65'] : 
                     base.pctBelow65 > 20 ? ['Warning: >20% customers below 65'] : [],
      topDegradedUsages: getTopDegradedUsages(),
      worstSites: getWorstSites(govSites, govCustomers),
      rootCause: getRootCause(govCustomers),
    };
  });
}

// =============================================================================
// GENERATE DELEGATION METRICS
// =============================================================================

export function generateDelegationMetrics(
  delegations: Delegation[],
  sites: Site[],
  customers: Customer[]
): DelegationMetrics[] {
  return delegations.map(del => {
    const delCustomers = customers.filter(c => c.delegationId === del.id);
    const delSites = sites.filter(s => s.delegationId === del.id);
    const base = aggregateMetrics(delCustomers);
    
    const siteMetrics = delSites.map(site => 
      generateSiteMetrics([site], customers.filter(c => c.siteId === site.id))[0]
    );
    
    return {
      ...base,
      delegationId: del.id,
      delegationName: del.name,
      governorateId: del.governorateId,
      sites: siteMetrics,
      criticalAlerts: base.pctBelow65 > 35 ? ['Critical: >35% customers below 65'] : 
                     base.pctBelow65 > 20 ? ['Warning: >20% customers below 65'] : [],
      topDegradedUsages: getTopDegradedUsages(),
      worstSites: getWorstSites(delSites, delCustomers),
      rootCause: getRootCause(delCustomers),
    };
  });
}

// =============================================================================
// GENERATE SITE METRICS
// =============================================================================

export function generateSiteMetrics(
  sites: Site[],
  customers: Customer[]
): SiteMetrics[] {
  return sites.map(site => {
    const siteCustomers = customers.filter(c => c.siteId === site.id);
    const base = aggregateMetrics(siteCustomers);
    
    return {
      ...base,
      siteId: site.id,
      siteName: site.name,
      delegationId: site.delegationId,
      governorateId: site.governorateId,
      lat: site.lat,
      lng: site.lng,
      technologies: site.technologies,
      criticalAlerts: base.pctBelow65 > 35 ? ['Critical: >35% customers below 65'] : 
                     base.pctBelow65 > 20 ? ['Warning: >20% customers below 65'] : [],
      topDegradedUsages: getTopDegradedUsages(),
      rootCause: getRootCause(siteCustomers),
      customerIds: siteCustomers.map(c => c.id),
    };
  });
}

// =============================================================================
// GENERATE CUSTOMER METRICS
// =============================================================================

export function generateCustomerMetrics(customers: Customer[]): CustomerMetrics[] {
  const usages: UsageType[] = ['Voice', 'Data', 'Streaming', 'Maxbox Access'];
  
  return customers.map(c => ({
    customerId: c.id,
    siteId: c.siteId,
    governorateId: c.governorateId,
    delegationId: c.delegationId,
    segment: c.segment,
    globalScore: c.globalScore,
    qoeScore: c.qoeScore,
    behavioralScore: c.behavioralScore,
    qosScore: c.qosScore,
    churnProbability: c.churnProbability,
    usageScores: usages.reduce((acc, u) => {
      if (c.globalScore !== null && !maybeNull(0.1)) {
        acc[u] = Math.max(0, Math.min(100, c.globalScore + random(-15, 15)));
      } else {
        acc[u] = null;
      }
      return acc;
    }, {} as Record<UsageType, number | null>),
    criticalAlerts: c.globalScore !== null && c.globalScore < 50 ? ['Critical score < 50'] :
                     c.globalScore !== null && c.globalScore < 65 ? ['Degraded score < 65'] : [],
  }));
}

// =============================================================================
// GENERATE EXECUTIVE VIEW DATA
// =============================================================================

export function generateUsageKPIs(): UsageKPI[] {
  return [
    {
      name: 'Voice',
      score: Math.round(random(70, 90) * 10) / 10,
      rating: getRating(random(70, 90)),
      variation: Math.round(random(-5, 5) * 10) / 10,
      pctBelow65: Math.round(random(5, 25) * 10) / 10,
      coverage: Math.round(random(85, 98) * 10) / 10,
    },
    {
      name: 'Data',
      score: Math.round(random(65, 88) * 10) / 10,
      rating: getRating(random(65, 88)),
      variation: Math.round(random(-8, 3) * 10) / 10,
      pctBelow65: Math.round(random(10, 30) * 10) / 10,
      coverage: Math.round(random(80, 95) * 10) / 10,
    },
    {
      name: 'Streaming',
      score: Math.round(random(60, 85) * 10) / 10,
      rating: getRating(random(60, 85)),
      variation: Math.round(random(-10, 5) * 10) / 10,
      pctBelow65: Math.round(random(15, 35) * 10) / 10,
      coverage: Math.round(random(70, 90) * 10) / 10,
    },
    {
      name: 'Maxbox Access',
      score: Math.round(random(75, 92) * 10) / 10,
      rating: getRating(random(75, 92)),
      variation: Math.round(random(-3, 5) * 10) / 10,
      pctBelow65: Math.round(random(3, 15) * 10) / 10,
      coverage: Math.round(random(90, 99) * 10) / 10,
    },
  ];
}

export function generateMatrixCells(): MatrixCell[] {
  const productLines: ProductLine[] = ['Mobile Prepaid', 'Mobile Hybrid', 'Maxbox'];
  const usages: UsageType[] = ['Voice', 'Data', 'Streaming', 'Maxbox Access'];
  
  return productLines.flatMap(pl => 
    usages.map(u => {
      const hasData = !maybeNull(0.15);
      const score = hasData ? Math.round(random(40, 95) * 10) / 10 : null;
      return {
        productLine: pl,
        usage: u,
        score,
        rating: getRating(score),
        customerCount: hasData ? randomInt(1000, 50000) : 0,
      };
    })
  );
}

export function generateNetworkTrend(): NetworkTrendPoint[] {
  const points: NetworkTrendPoint[] = [];
  const now = new Date();
  
  // Historical 12 months
  for (let i = 11; i >= 0; i--) {
    const date = new Date(now.getFullYear(), now.getMonth() - i, 1);
    const baseScore = 72 + Math.sin(i * 0.5) * 8 + random(-3, 3);
    
    points.push({
      date: date.toISOString().split('T')[0],
      score: Math.round(Math.max(40, Math.min(95, baseScore)) * 10) / 10,
      event: i === 2 ? { type: 'Ramadan', label: 'Ramadan' } :
             i === 5 ? { type: 'Match', label: 'Tunisia vs Algeria' } :
             i === 8 ? { type: 'Incident', label: 'Fiber Cut - North' } : undefined,
    });
  }
  
  // Forecast 4 weeks
  const lastScore = points[points.length - 1].score;
  for (let i = 1; i <= 4; i++) {
    const date = new Date(now.getFullYear(), now.getMonth() + 1, i * 7);
    const trend = random(-1, 1);
    points.push({
      date: date.toISOString().split('T')[0],
      score: Math.round(Math.max(40, Math.min(95, lastScore + trend * i)) * 10) / 10,
      forecast: Math.round(Math.max(40, Math.min(95, lastScore + trend * i)) * 10) / 10,
      lowerBound: Math.round(Math.max(40, lastScore + trend * i - 5) * 10) / 10,
      upperBound: Math.round(Math.min(95, lastScore + trend * i + 5) * 10) / 10,
    });
  }
  
  return points;
}

export function generatePrioritizedActions(sites: Site[], customers: Customer[]): PrioritizedAction[] {
  const actions = [
    'Capacity upgrade + Carrier addition',
    'Parameter tuning + Sector split',
    'New site deployment',
    'Antenna tilt optimization + Repeater evaluation',
    'Parameter tuning + Interference analysis',
    'Proactive customer outreach + Compensation offer',
    'Massive MIMO deployment',
    'Bandwidth upgrade + Carrier aggregation',
  ];
  
  const causes: ('Saturation' | 'Availability' | 'Coverage' | 'Mixed')[] = 
    ['Saturation', 'Availability', 'Coverage', 'Mixed'];
  
  const statuses: ActionStatus[] = ['To validate', 'In progress', 'Done', 'Blocked'];
  
  return sites
    .filter(() => Math.random() < 0.3) // ~30% of sites need action
    .slice(0, 20)
    .map((site, i) => {
      const siteCustomers = customers.filter(c => c.siteId === site.id);
      const impacted = siteCustomers.filter(c => (c.globalScore ?? 100) < 65).length;
      const score = siteCustomers.length > 0 
        ? Math.round(siteCustomers.reduce((s, c) => s + (c.globalScore ?? 0), 0) / siteCustomers.length * 10) / 10
        : 0;
      
      return {
        rank: i + 1,
        siteId: site.id,
        governorate: governorates.find(g => g.id === site.governorateId)?.name || '',
        delegation: site.delegationId,
        impactedCustomers: impacted,
        score,
        recurrence: `${randomInt(1, 4)} wks/4`,
        rootCause: randomChoice(causes),
        proposedAction: randomChoice(actions),
        status: randomChoice(statuses),
        estimatedImpactDays: randomInt(3, 60),
      };
    })
    .sort((a, b) => b.impactedCustomers - a.impactedCustomers)
    .map((a, i) => ({ ...a, rank: i + 1 }));
}

export function generatePredictiveKPIs(): PredictiveKPI[] {
  return [
    {
      name: 'Complaint Rate',
      predicted: Math.round(random(8, 25) * 10) / 10,
      observed: Math.round(random(7, 22) * 10) / 10,
      variance: Math.round(random(-3, 3) * 10) / 10,
      confidenceInterval: [Math.round(random(6, 20) * 10) / 10, Math.round(random(15, 30) * 10) / 10],
      horizon: 30,
    },
    {
      name: 'Repeat Complaint Rate',
      predicted: Math.round(random(12, 35) * 10) / 10,
      observed: Math.round(random(10, 30) * 10) / 10,
      variance: Math.round(random(-5, 5) * 10) / 10,
      confidenceInterval: [Math.round(random(8, 25) * 10) / 10, Math.round(random(20, 40) * 10) / 10],
      horizon: 30,
    },
    {
      name: 'Churn Rate',
      predicted: Math.round(random(3, 12) * 10) / 10,
      observed: Math.round(random(2, 10) * 10) / 10,
      variance: Math.round(random(-2, 2) * 10) / 10,
      confidenceInterval: [Math.round(random(1, 8) * 10) / 10, Math.round(random(5, 15) * 10) / 10],
      horizon: 90,
      modelAUC: Math.round(random(0.78, 0.92) * 1000) / 1000,
    },
  ];
}

// =============================================================================
// MASTER GENERATOR
// =============================================================================

const governorates = generateGovernorates();
const delegations = generateDelegations(governorates);
const sites = generateSites(delegations);
const customers = generateCustomers(sites, 50000);

export const mockData = {
  governorates,
  delegations,
  sites,
  customers,
  governorateMetrics: generateGovernorateMetrics(governorates, delegations, sites, customers),
  delegationMetrics: generateDelegationMetrics(delegations, sites, customers),
  siteMetrics: generateSiteMetrics(sites, customers),
  customerMetrics: generateCustomerMetrics(customers),
  usageKPIs: generateUsageKPIs(),
  matrixCells: generateMatrixCells(),
  networkTrend: generateNetworkTrend(),
  prioritizedActions: generatePrioritizedActions(sites, customers),
  predictiveKPIs: generatePredictiveKPIs(),
};

// =============================================================================
// EXPORT FOR SCRIPT
// =============================================================================

export function generateAllMockData() {
  return mockData;
}

// Make available globally for script
if (typeof window !== 'undefined') {
  (window as any).mockData = mockData;
}