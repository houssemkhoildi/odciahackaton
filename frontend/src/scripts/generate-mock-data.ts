/**
 * CX Pulse 2026 - Mock Data Generator Script
 * Generates JSON files for development/testing
 * Run with: npm run generate-mock
 */

import { generateAllMockData } from '@/data/mockDataGenerator';
import * as fs from 'fs';
import * as path from 'path';

// Create output directory
const outputDir = path.join(__dirname, '../../public/mock-data');
if (!fs.existsSync(outputDir)) {
  fs.mkdirSync(outputDir, { recursive: true });
}

// Generate data
console.log('Generating mock data...');
const data = generateAllMockData();

// Save each dataset as separate JSON file
const datasets = [
  { name: 'governorates', data: data.governorates },
  { name: 'delegations', data: data.delegations },
  { name: 'sites', data: data.sites },
  { name: 'customers', data: data.customers },
  { name: 'governorateMetrics', data: data.governorateMetrics },
  { name: 'delegationMetrics', data: data.delegationMetrics },
  { name: 'siteMetrics', data: data.siteMetrics },
  { name: 'customerMetrics', data: data.customerMetrics },
  { name: 'usageKPIs', data: data.usageKPIs },
  { name: 'matrixCells', data: data.matrixCells },
  { name: 'networkTrend', data: data.networkTrend },
  { name: 'prioritizedActions', data: data.prioritizedActions },
  { name: 'predictiveKPIs', data: data.predictiveKPIs },
];

datasets.forEach(({ name, data }) => {
  const filePath = path.join(outputDir, `${name}.json`);
  fs.writeFileSync(filePath, JSON.stringify(data, null, 2));
  console.log(`✓ Saved ${name}.json (${Array.isArray(data) ? data.length : 'object'} items)`);
});

// Save combined file
const combinedPath = path.join(outputDir, 'all.json');
fs.writeFileSync(combinedPath, JSON.stringify(data, null, 2));
console.log(`✓ Saved all.json`);

// Generate summary
const summary = {
  generatedAt: new Date().toISOString(),
  counts: {
    governorates: data.governorates.length,
    delegations: data.delegations.length,
    sites: data.sites.length,
    customers: data.customers.length,
    governorateMetrics: data.governorateMetrics.length,
    delegationMetrics: data.delegationMetrics.length,
    siteMetrics: data.siteMetrics.length,
    customerMetrics: data.customerMetrics.length,
  },
  usageKPIs: data.usageKPIs.map(k => ({ name: k.name, score: k.score, rating: k.rating })),
  topActions: data.prioritizedActions.slice(0, 5).map(a => ({ site: a.siteId, impacted: a.impactedCustomers, score: a.score })),
};

fs.writeFileSync(path.join(outputDir, 'summary.json'), JSON.stringify(summary, null, 2));
console.log('\n✓ Mock data generation complete!');
console.log(`Output directory: ${outputDir}`);