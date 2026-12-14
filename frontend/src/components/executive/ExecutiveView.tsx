/**
 * CX Pulse 2026 - Executive View (Management Dashboard)
 */

import { useAppStore } from '@/store';
import { KPICard } from './KPICard';
import { MatrixHeatmap } from './MatrixHeatmap';
import { NetworkTrendChart } from './NetworkTrendChart';
import { ActionTable } from './ActionTable';
import { PredictiveKPIsWidget } from './PredictiveKPIsWidget';
import { Card } from '@/components/ui/Card';

export function ExecutiveView() {
  const { 
    usageKPIs, 
    matrixCells, 
    networkTrend, 
    prioritizedActions, 
    predictiveKPIs,
    isLoading 
  } = useAppStore();

  return (
    <div className="space-y-6 p-4 lg:p-6">
      {/* Section 1: Usage KPI Cards */}
      <section aria-labelledby="kpi-heading">
        <h2 id="kpi-heading" className="text-lg font-semibold text-gray-900 mb-4">
          Usage KPIs Overview
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {usageKPIs.map((kpi, index) => (
            <KPICard key={kpi.name} kpi={kpi} isLoading={isLoading} />
          ))}
        </div>
      </section>

      {/* Section 2: Product Line x Usage Matrix + Network Trend */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <MatrixHeatmap cells={matrixCells} isLoading={isLoading} />
        <NetworkTrendChart data={networkTrend} isLoading={isLoading} threshold={65} />
      </div>

      {/* Section 3: Prioritized Action Plan + Predictive KPIs */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2">
          <ActionTable actions={prioritizedActions} isLoading={isLoading} maxRows={10} />
        </div>
        <PredictiveKPIsWidget kpis={predictiveKPIs} isLoading={isLoading} />
      </div>
    </div>
  );
}