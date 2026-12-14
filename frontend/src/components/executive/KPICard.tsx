/**
 * CX Pulse 2026 - Usage KPI Card
 */

import { TrendingUp, TrendingDown, Minus, Users, CheckCircle, AlertTriangle, XCircle } from 'lucide-react';
import { Badge } from '@/components/ui/Badge';
import { Card, CardContent } from '@/components/ui/Card';
import { UsageKPI, Rating, getRatingColor } from '@/types';
import { cn, formatNumber, formatPercent } from '@/lib/utils';

interface KPICardProps {
  kpi: UsageKPI;
  isLoading?: boolean;
  compact?: boolean;
}

export function KPICard({ kpi, isLoading, compact = false }: KPICardProps) {
  if (isLoading) {
    return (
      <Card className="animate-pulse">
        <CardContent className="pt-6">
          <div className="h-8 bg-gray-200 rounded w-3/4 mb-4" />
          <div className="h-12 bg-gray-200 rounded w-1/2 mb-2" />
          <div className="h-4 bg-gray-200 rounded w-1/3" />
        </CardContent>
      </Card>
    );
  }

  const isNotEvaluated = kpi.score === null;
  const scoreColor = isNotEvaluated ? '#9ca3af' : getScoreColor(kpi.score);
  const variationColor = kpi.variation === null ? '#9ca3af' : 
    kpi.variation > 0 ? '#10b981' : kpi.variation < 0 ? '#ef4444' : '#6b7280';
  const variationIcon = kpi.variation === null ? Minus : 
    kpi.variation > 0 ? TrendingUp : TrendingDown;

  const getStatusConfig = (rating: Rating) => {
    switch (rating) {
      case 'Very Good':
      case 'Satisfactory':
        return { icon: CheckCircle, label: rating, color: '#10b981', bg: '#d1fae5' };
      case 'Degraded':
        return { icon: AlertTriangle, label: rating, color: '#f59e0b', bg: '#fef3c7' };
      case 'Heavily Degraded':
      case 'Critical':
        return { icon: XCircle, label: rating, color: '#ef4444', bg: '#fee2e2' };
      default:
        return { icon: Minus, label: 'Not Evaluated', color: '#9ca3af', bg: '#f3f4f6' };
    }
  };

  const status = getStatusConfig(kpi.rating);
  const StatusIcon = status.icon;

  return (
    <Card className={cn('h-full transition-shadow hover:shadow-md', compact && 'p-4')}>
      <CardContent className={cn('pt-6', compact && 'pt-0')}>
        {/* Header */}
        <div className="flex items-start justify-between mb-3">
          <div>
            <h3 className="text-sm font-medium text-gray-500 uppercase tracking-wide">
              {kpi.name}
            </h3>
            <span className={cn('ml-1.5', compact && 'text-xs')}>
              <Badge 
                variant="rating" 
                rating={kpi.rating} 
                size={compact ? 'sm' : 'md'}
                className="mt-1"
              />
            </span>
          </div>
          <div className="text-right">
            <div className="flex items-center justify-end gap-1">
              <StatusIcon className={cn('w-4 h-4', status.color)} />
            </div>
          </div>
        </div>

        {/* Score */}
        <div className="mb-4">
          <div className="flex items-baseline gap-2 mb-1">
            <span className={cn('text-3xl font-bold', compact && 'text-2xl')} style={{ color: scoreColor }}>
              {isNotEvaluated ? 'n.e.' : formatNumber(kpi.score)}
            </span>
            {kpi.variation !== null && (
              <span className={cn('text-sm font-medium flex items-center gap-1', variationColor)}>
                <variationIcon className="w-4 h-4" />
                {kpi.variation > 0 ? '+' : ''}{formatNumber(kpi.variation)}%
              </span>
            )}
          </div>
          
          {/* Progress bar for score */}
          {!isNotEvaluated && (
            <div className="h-2 bg-gray-100 rounded-full overflow-hidden">
              <div 
                className="h-full rounded-full transition-all duration-500"
                style={{ 
                  width: `${Math.min(100, Math.max(0, kpi.score || 0))}%`,
                  backgroundColor: scoreColor 
                }} 
              />
            </div>
          )}
        </div>

        {/* Metrics */}
        <div className="grid grid-cols-2 gap-3 text-sm">
          <div className={cn('p-2 rounded-lg', kpi.pctBelow65 > 20 ? 'bg-red-50' : 'bg-gray-50')}>
            <div className="flex items-center gap-1 text-gray-500 mb-1">
              <Users className="w-3.5 h-3.5" />
              <span>Impacted</span>
            </div>
            <div className="font-semibold text-gray-900">{formatPercent(kpi.pctBelow65)}</div>
          </div>
          <div className="p-2 rounded-lg bg-gray-50">
            <div className="flex items-center gap-1 text-gray-500 mb-1">
              <CheckCircle className="w-3.5 h-3.5" />
              <span>Coverage</span>
            </div>
            <div className="font-semibold text-gray-900">{formatPercent(kpi.coverage)}</div>
          </div>
        </div>

        {/* Threshold indicator */}
        {!isNotEvaluated && !compact && (
          <div className="mt-3 pt-3 border-t border-gray-100">
            <div className="flex items-center justify-between text-xs text-gray-500">
              <span>Threshold (65)</span>
              <span className={cn('font-medium', kpi.score !== null && kpi.score < 65 ? 'text-red-600' : 'text-green-600')}>
                {kpi.score !== null && kpi.score < 65 ? 'BELOW' : 'ABOVE'}
              </span>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

function getScoreColor(score: number | null): string {
  if (score === null) return '#9ca3af';
  if (score >= 90) return '#10b981';
  if (score >= 80) return '#22c55e';
  if (score >= 65) return '#f59e0b';
  if (score >= 50) return '#f97316';
  return '#ef4444';
}