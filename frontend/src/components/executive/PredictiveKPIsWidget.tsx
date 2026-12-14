/**
 * CX Pulse 2026 - Predictive CX KPIs Widget
 */

import { TrendingUp, TrendingDown, Minus, Target, AlertTriangle, CheckCircle } from 'lucide-react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card';
import { Badge } from '@/components/ui/Badge';
import { PredictiveKPI } from '@/types';
import { cn, formatNumber, formatPercent } from '@/lib/utils';

interface PredictiveKPIsWidgetProps {
  kpis: PredictiveKPI[];
  isLoading?: boolean;
}

const getVarianceConfig = (variance: number | null) => {
  if (variance === null) return { icon: Minus, color: '#9ca3af', label: 'N/A' };
  if (variance > 0) return { icon: TrendingUp, color: '#ef4444', label: 'Above prediction' };
  if (variance < 0) return { icon: TrendingDown, color: '#10b981', label: 'Below prediction' };
  return { icon: Minus, color: '#6b7280', label: 'On target' };
};

export function PredictiveKPIsWidget({ kpis, isLoading }: PredictiveKPIsWidgetProps) {
  if (isLoading) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Predictive CX KPIs</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {[...Array(3)].map((_, i) => (
              <div key={i} className="animate-pulse space-y-3">
                <div className="h-8 bg-gray-200 rounded w-1/2" />
                <div className="h-12 bg-gray-200 rounded w-3/4" />
                <div className="h-4 bg-gray-200 rounded w-1/2" />
              </div>
            ))}
          </div>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between">
        <div>
          <CardTitle>Predictive CX KPIs</CardTitle>
          <div className="text-sm text-gray-500 mt-1">
            30/90-day forecasts with 95% confidence intervals
          </div>
        </div>
        <Badge variant="info" size="sm">Model AUC badge shown for Churn</Badge>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {kpis.map((kpi, index) => {
            const varianceConfig = getVarianceConfig(kpi.variance);
            const VarianceIcon = varianceConfig.icon;
            const isChurn = kpi.name === 'Churn Rate';
            
            return (
              <div 
                key={kpi.name} 
                className={cn(
                  'p-4 rounded-xl border transition-all hover:shadow-md',
                  index === 0 && 'border-blue-200 bg-blue-50',
                  index === 1 && 'border-amber-200 bg-amber-50',
                  index === 2 && 'border-red-200 bg-red-50'
                )}
              >
                {/* Header */}
                <div className="flex items-start justify-between mb-3">
                  <div>
                    <h3 className="text-sm font-medium text-gray-500 uppercase tracking-wide">
                      {kpi.name}
                    </h3>
                    <div className="flex items-center gap-2 mt-1">
                      <Badge variant="info" size="sm">{kpi.horizon}d forecast</Badge>
                      {isChurn && kpi.modelAUC && (
                        <Badge variant="success" size="sm">
                          <Target className="w-3 h-3 mr-1" />
                          AUC: {kpi.modelAUC.toFixed(3)}
                        </Badge>
                      )}
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="text-xs text-gray-500">95% CI</div>
                    <div className="text-sm font-mono text-gray-700">
                      [{formatNumber(kpi.confidenceInterval[0])}, {formatNumber(kpi.confidenceInterval[1])}]
                    </div>
                  </div>
                </div>

                {/* Main Values */}
                <div className="space-y-3 mb-4">
                  <div className="flex items-baseline justify-between">
                    <span className="text-gray-500 text-sm">Predicted</span>
                    <span className="text-2xl font-bold text-gray-900">
                      {isChurn ? formatPercent(kpi.predicted) : formatNumber(kpi.predicted)}
                    </span>
                  </div>
                  <div className="flex items-baseline justify-between">
                    <span className="text-gray-500 text-sm">Observed</span>
                    <span className="text-xl font-medium text-gray-700">
                      {kpi.observed !== null 
                        ? (isChurn ? formatPercent(kpi.observed) : formatNumber(kpi.observed))
                        : '—'}
                    </span>
                  </div>
                </div>

                {/* Variance Indicator */}
                <div className={cn(
                  'p-3 rounded-lg flex items-center gap-2 text-sm',
                  varianceConfig.color === '#ef4444' && 'bg-red-50 text-red-700',
                  varianceConfig.color === '#10b981' && 'bg-green-50 text-green-700',
                  varianceConfig.color === '#6b7280' && 'bg-gray-50 text-gray-700',
                  varianceConfig.color === '#9ca3af' && 'bg-gray-50 text-gray-500'
                )}>
                  <VarianceIcon className={cn('w-4 h-4', varianceConfig.color)} />
                  <span className="font-medium">{varianceConfig.label}</span>
                  {kpi.variance !== null && (
                    <span className="ml-auto font-mono font-bold" style={{ color: varianceConfig.color }}>
                      {kpi.variance > 0 ? '+' : ''}{formatNumber(kpi.variance)}
                      {isChurn ? '%' : ''}
                    </span>
                  )}
                </div>

                {/* Confidence Bar */}
                <div className="mt-3">
                  <div className="flex justify-between text-xs text-gray-500 mb-1">
                    <span>Lower: {formatNumber(kpi.confidenceInterval[0])}</span>
                    <span>Upper: {formatNumber(kpi.confidenceInterval[1])}</span>
                  </div>
                  <div className="h-2 bg-gray-100 rounded-full overflow-hidden relative">
                    {/* Predicted position */}
                    <div 
                      className="absolute top-0 bottom-0 w-1 bg-primary-600"
                      style={{ 
                        left: `${((kpi.predicted - kpi.confidenceInterval[0]) / (kpi.confidenceInterval[1] - kpi.confidenceInterval[0])) * 100}%` 
                      }}
                    />
                    {/* Observed position */}
                    {kpi.observed !== null && (
                      <div 
                        className="absolute top-0 bottom-0 w-1 bg-green-600"
                        style={{ 
                          left: `${((kpi.observed - kpi.confidenceInterval[0]) / (kpi.confidenceInterval[1] - kpi.confidenceInterval[0])) * 100}%` 
                        }}
                      />
                    )}
                    {/* CI Bar */}
                    <div className="w-full h-full bg-gradient-to-r from-transparent via-gray-300 to-transparent" />
                  </div>
                </div>
              </div>
            );
          })}
        </div>

        {/* Disclaimer */}
        <div className="mt-4 p-3 bg-gray-50 rounded-lg border border-gray-200">
          <p className="text-xs text-gray-600 flex items-center gap-1">
            <AlertTriangle className="w-3.5 h-3.5 text-amber-600" />
            <span>
              Predictions are probabilistic estimates with 95% confidence intervals. 
              Never present predictions as absolute certainty. Variance shows predicted vs. observed difference.
            </span>
          </p>
        </div>
      </CardContent>
    </Card>
  );
}