/**
 * CX Pulse 2026 - Right-Side Detail Drawer
 * Opens on click for Zone/Site/Customer/Action details
 */

'use client';

import { useEffect } from 'react';
import { X, ChevronLeft, ChevronRight, Download, Plus, Bookmark, ExternalLink } from 'lucide-react';
import { Button } from '@/components/ui/Button';
import { Badge } from '@/components/ui/Badge';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card';
import { 
  GovernorateMetrics, DelegationMetrics, SiteMetrics, CustomerMetrics, PrioritizedAction,
  DrawerType 
} from '@/types';
import { cn, formatLargeNumber, formatPercent, formatNumber } from '@/lib/utils';

interface DetailDrawerProps {
  isOpen: boolean;
  type: DrawerType;
  data: GovernorateMetrics | DelegationMetrics | SiteMetrics | CustomerMetrics | PrioritizedAction | null;
  previousData: GovernorateMetrics | DelegationMetrics | SiteMetrics | CustomerMetrics | PrioritizedAction | null;
  onClose: () => void;
  onExport?: () => void;
  onCreateAction?: () => void;
  onSaveView?: () => void;
  onNavigateBack?: () => void;
}

const ROOT_CAUSE_COLORS: Record<string, string> = {
  Saturation: '#f97316',
  Availability: '#0ea5e9',
  Coverage: '#8b5cf6',
  Mixed: '#6b7280',
};

export function DetailDrawer({
  isOpen,
  type,
  data,
  previousData,
  onClose,
  onExport,
  onCreateAction,
  onSaveView,
  onNavigateBack,
}: DetailDrawerProps) {
  if (!isOpen || !data) return null;

  const isComparison = !!previousData;

  const getTitle = () => {
    switch (type) {
      case 'zone':
        return data.governorateName || data.delegationName || 'Zone';
      case 'site':
        return data.siteName || data.siteId;
      case 'customer':
        return `Customer ${data.customerId}`;
      case 'action':
        return `Action #${data.rank} - ${data.siteId}`;
      default:
        return 'Details';
    }
  };

  const getSubtitle = () => {
    switch (type) {
      case 'zone':
        return data.governorateName ? 'Governorate' : 'Delegation';
      case 'site':
        return `Site • ${data.technologies?.join(', ')}`;
      case 'customer':
        return `${data.segment} • ${data.offer}`;
      case 'action':
        return `${data.governorate} • ${data.delegation}`;
      default:
        return '';
    }
  };

  const renderZoneContent = (zoneData: GovernorateMetrics | DelegationMetrics) => (
    <>
      {/* Alert Banner */}
      {(zoneData.pctBelow65 >= 35 || zoneData.pctBelow65 >= 20) && (
        <div className={cn(
          'p-3 rounded-lg border mb-4',
          zoneData.pctBelow65 >= 35 ? 'bg-red-50 border-red-200' : 'bg-amber-50 border-amber-200'
        )}>
          <div className="flex items-center gap-2">
            <span className={cn('w-2 h-2 rounded-full', zoneData.pctBelow65 >= 35 ? 'bg-red-500' : 'bg-amber-500')} />
            <span className={cn('font-medium', zoneData.pctBelow65 >= 35 ? 'text-red-700' : 'text-amber-700')}>
              {zoneData.pctBelow65 >= 35 ? 'CRITICAL' : 'WARNING'}: {formatPercent(zoneData.pctBelow65)} customers below threshold
            </span>
          </div>
        </div>
      )}

      {/* Key Metrics Grid */}
      <div className="grid grid-cols-2 gap-3 mb-4">
        <MetricStat 
          label="Evaluated Customers" 
          value={formatLargeNumber(zoneData.evaluatedCustomers)} 
          comparison={isComparison ? formatLargeNumber(previousData?.evaluatedCustomers || 0) : null}
        />
        <MetricStat 
          label="Impacted (<65)" 
          value={formatLargeNumber(zoneData.impactedCustomers)} 
          color="text-red-600"
          comparison={isComparison ? formatLargeNumber(previousData?.impactedCustomers || 0) : null}
        />
        <MetricStat 
          label="Average Score" 
          value={zoneData.avgScore !== null ? zoneData.avgScore.toFixed(1) : 'n.e.'} 
          color={zoneData.avgScore !== null && zoneData.avgScore < 65 ? 'text-red-600' : ''}
          comparison={isComparison && previousData?.avgScore !== null ? previousData.avgScore.toFixed(1) : null}
        />
        <MetricStat 
          label="Coverage" 
          value={formatPercent(zoneData.coverage)} 
          comparison={isComparison ? formatPercent(previousData?.coverage || 0) : null}
        />
      </div>

      {/* Trend */}
      <div className="mb-4 p-3 bg-gray-50 rounded-lg">
        <div className="flex items-center justify-between">
          <span className="text-sm font-medium text-gray-700">Trend vs Previous Period</span>
          <span className={cn('font-bold text-lg', (zoneData.trend ?? 0) < 0 ? 'text-red-600' : 'text-green-600')}>
            {zoneData.trend !== null ? (zoneData.trend > 0 ? '+' : '') + zoneData.trend.toFixed(1) + '%' : 'n.e.'}
          </span>
        </div>
      </div>

      {/* Critical Alerts */}
      {zoneData.criticalAlerts && zoneData.criticalAlerts.length > 0 && (
        <div className="mb-4">
          <h4 className="font-medium text-gray-900 mb-2">Critical Alerts</h4>
          <div className="space-y-1">
            {zoneData.criticalAlerts.map((alert: string, i: number) => (
              <div key={i} className="flex items-center gap-2 text-sm text-red-700 bg-red-50 p-2 rounded">
                <span className="w-4 h-4">⚠</span>
                {alert}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Top Degraded Usages */}
      {zoneData.topDegradedUsages && zoneData.topDegradedUsages.length > 0 && (
        <div className="mb-4">
          <h4 className="font-medium text-gray-900 mb-2">Top Degraded Usages</h4>
          <div className="space-y-1">
            {zoneData.topDegradedUsages.map((item: any, i: number) => (
              <div key={i} className="flex items-center justify-between text-sm p-2 bg-gray-50 rounded">
                <span className="font-medium">{item.usage}</span>
                <Badge variant="warning" size="sm">{formatPercent(item.pctImpacted)}</Badge>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Worst Sites */}
      {zoneData.worstSites && zoneData.worstSites.length > 0 && (
        <div className="mb-4">
          <h4 className="font-medium text-gray-900 mb-2">Worst Performing Sites</h4>
          <div className="space-y-1 max-h-40 overflow-y-auto">
            {zoneData.worstSites.map((site: any, i: number) => (
              <div key={i} className="flex items-center justify-between text-sm p-2 bg-gray-50 rounded">
                <span className="font-mono">{site.siteId}</span>
                <div className="flex items-center gap-2">
                  <Badge 
                    variant="rating" 
                    rating={site.score >= 90 ? 'Very Good' : site.score >= 80 ? 'Satisfactory' : site.score >= 65 ? 'Degraded' : site.score >= 50 ? 'Heavily Degraded' : 'Critical'} 
                    size="sm"
                  />
                  <span className="text-gray-500">{site.impacted} impacted</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Root Cause */}
      <div className="mb-4 p-3 bg-gray-50 rounded-lg">
        <div className="text-sm font-medium text-gray-700 mb-1">Probable Network Root Cause</div>
        <Badge 
          variant="default" 
          size="md"
          className="gap-1"
          style={{ 
            backgroundColor: `${ROOT_CAUSE_COLORS[zoneData.rootCause]}20`,
            color: ROOT_CAUSE_COLORS[zoneData.rootCause]
          }}
        >
          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: ROOT_CAUSE_COLORS[zoneData.rootCause] }} />
          {zoneData.rootCause}
        </Badge>
      </div>

      {/* Metadata */}
      <div className="pt-4 border-t border-gray-100 text-xs text-gray-500 space-y-1">
        <div className="flex justify-between">
          <span>Data Period</span>
          <span>Latest available month</span>
        </div>
        <div className="flex justify-between">
          <span>Source</span>
          <span>CX Pulse Calculation Engine</span>
        </div>
      </div>
    </>
  );

  const renderSiteContent = (siteData: SiteMetrics) => (
    <>
      {/* Alert Banner */}
      {(siteData.pctBelow65 >= 35 || siteData.pctBelow65 >= 20) && (
        <div className={cn(
          'p-3 rounded-lg border mb-4',
          siteData.pctBelow65 >= 35 ? 'bg-red-50 border-red-200' : 'bg-amber-50 border-amber-200'
        )}>
          <div className="flex items-center gap-2">
            <span className={cn('w-2 h-2 rounded-full', siteData.pctBelow65 >= 35 ? 'bg-red-500' : 'bg-amber-500')} />
            <span className={cn('font-medium', siteData.pctBelow65 >= 35 ? 'text-red-700' : 'text-amber-700')}>
              {siteData.pctBelow65 >= 35 ? 'CRITICAL' : 'WARNING'}: {formatPercent(siteData.pctBelow65)} customers below threshold
            </span>
          </div>
        </div>
      )}

      {/* Key Metrics */}
      <div className="grid grid-cols-2 gap-3 mb-4">
        <MetricStat label="Evaluated" value={formatLargeNumber(siteData.evaluatedCustomers)} />
        <MetricStat label="Impacted" value={formatLargeNumber(siteData.impactedCustomers)} color="text-red-600" />
        <MetricStat label="Avg Score" value={siteData.avgScore !== null ? siteData.avgScore.toFixed(1) : 'n.e.'} color={siteData.avgScore !== null && siteData.avgScore < 65 ? 'text-red-600' : ''} />
        <MetricStat label="Coverage" value={formatPercent(siteData.coverage)} />
      </div>

      {/* Technologies */}
      <div className="mb-4 flex flex-wrap gap-1">
        {siteData.technologies?.map(t => (
          <Badge key={t} variant="default" size="sm">{t}</Badge>
        ))}
      </div>

      {/* Critical Alerts */}
      {siteData.criticalAlerts && siteData.criticalAlerts.length > 0 && (
        <div className="mb-4">
          <h4 className="font-medium text-gray-900 mb-2">Critical Alerts</h4>
          <div className="space-y-1">
            {siteData.criticalAlerts.map((alert: string, i: number) => (
              <div key={i} className="flex items-center gap-2 text-sm text-red-700 bg-red-50 p-2 rounded">
                <span>⚠</span> {alert}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Top Degraded Usages */}
      {siteData.topDegradedUsages && siteData.topDegradedUsages.length > 0 && (
        <div className="mb-4">
          <h4 className="font-medium text-gray-900 mb-2">Top Degraded Usages</h4>
          <div className="space-y-1">
            {siteData.topDegradedUsages.map((item: any, i: number) => (
              <div key={i} className="flex items-center justify-between text-sm p-2 bg-gray-50 rounded">
                <span className="font-medium">{item.usage}</span>
                <Badge variant="warning" size="sm">{formatPercent(item.pctImpacted)}</Badge>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Root Cause */}
      <div className="mb-4 p-3 bg-gray-50 rounded-lg">
        <div className="text-sm font-medium text-gray-700 mb-1">Probable Network Root Cause</div>
        <Badge 
          variant="default" 
          size="md"
          className="gap-1"
          style={{ 
            backgroundColor: `${ROOT_CAUSE_COLORS[siteData.rootCause]}20`,
            color: ROOT_CAUSE_COLORS[siteData.rootCause]
          }}
        >
          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: ROOT_CAUSE_COLORS[siteData.rootCause] }} />
          {siteData.rootCause}
        </Badge>
      </div>

      {/* Metadata */}
      <div className="pt-4 border-t border-gray-100 text-xs text-gray-500 space-y-1">
        <div className="flex justify-between"><span>Data Period</span><span>Latest available month</span></div>
        <div className="flex justify-between"><span>Source</span><span>CX Pulse Calculation Engine</span></div>
      </div>
    </>
  );

  const renderCustomerContent = (customerData: CustomerMetrics) => (
    <>
      {/* Scores Grid */}
      <div className="grid grid-cols-2 gap-3 mb-4">
        <MetricStat 
          label="Global Score" 
          value={customerData.globalScore !== null ? customerData.globalScore.toFixed(1) : 'n.e.'} 
          color={customerData.globalScore !== null && customerData.globalScore < 65 ? 'text-red-600' : ''}
        />
        <MetricStat 
          label="QoE Score" 
          value={customerData.qoeScore !== null ? customerData.qoeScore.toFixed(1) : 'n.e.'} 
        />
        <MetricStat 
          label="Behavioral" 
          value={customerData.behavioralScore !== null ? customerData.behavioralScore.toFixed(1) : 'n.e.'} 
        />
        <MetricStat 
          label="QoS Score" 
          value={customerData.qosScore !== null ? customerData.qosScore.toFixed(1) : 'n.e.'} 
        />
      </div>

      {/* Churn Risk */}
      <div className="mb-4 p-3 bg-gray-50 rounded-lg">
        <div className="flex items-center justify-between">
          <span className="text-sm font-medium text-gray-700">Churn Probability</span>
          <span className={cn('font-bold text-lg', (customerData.churnProbability ?? 0) > 0.5 ? 'text-red-600' : 'text-green-600')}>
            {customerData.churnProbability !== null ? formatPercent(customerData.churnProbability * 100) : 'n.e.'}
          </span>
        </div>
      </div>

      {/* Segment & Offer */}
      <div className="mb-4 flex flex-wrap gap-2">
        <Badge variant="info" size="sm">{customerData.segment}</Badge>
        <Badge variant="default" size="sm">{customerData.offer}</Badge>
      </div>

      {/* Usage Scores */}
      <div className="mb-4">
        <h4 className="font-medium text-gray-900 mb-2">Usage Scores</h4>
        <div className="space-y-1">
          {Object.entries(customerData.usageScores).map(([usage, score]) => (
            <div key={usage} className="flex items-center justify-between text-sm p-2 bg-gray-50 rounded">
              <span className="font-medium">{usage}</span>
              <Badge 
                variant={score !== null && score < 65 ? 'danger' : 'default'}
                size="sm"
              >
                {score !== null ? score.toFixed(1) : 'n.e.'}
              </Badge>
            </div>
          ))}
        </div>
      </div>

      {/* Critical Alerts */}
      {customerData.criticalAlerts && customerData.criticalAlerts.length > 0 && (
        <div className="mb-4">
          <h4 className="font-medium text-gray-900 mb-2">Critical Alerts</h4>
          <div className="space-y-1">
            {customerData.criticalAlerts.map((alert: string, i: number) => (
              <div key={i} className="flex items-center gap-2 text-sm text-red-700 bg-red-50 p-2 rounded">
                <span>⚠</span> {alert}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Metadata */}
      <div className="pt-4 border-t border-gray-100 text-xs text-gray-500 space-y-1">
        <div className="flex justify-between"><span>Customer ID</span><span className="font-mono">{customerData.customerId}</span></div>
        <div className="flex justify-between"><span>Site</span><span>{customerData.siteId}</span></div>
        <div className="flex justify-between"><span>Data Period</span><span>Latest available month</span></div>
        <div className="flex justify-between"><span>Source</span><span>CX Pulse Calculation Engine</span></div>
      </div>
    </>
  );

  const renderActionContent = (actionData: PrioritizedAction) => (
    <>
      {/* Status */}
      <div className="mb-4 flex items-center gap-2">
        <Badge 
          variant="default" 
          size="md"
          className="gap-1"
          style={{ backgroundColor: '#e0f2fe', color: '#0ea5e9' }}
        >
          Status: {actionData.status}
        </Badge>
        <Badge variant="info" size="sm">Priority Rank: #{actionData.rank}</Badge>
      </div>

      {/* Key Details */}
      <div className="grid grid-cols-2 gap-3 mb-4">
        <MetricStat label="Impacted Customers" value={formatLargeNumber(actionData.impactedCustomers)} />
        <MetricStat label="Current Score" value={actionData.score.toFixed(1)} color={actionData.score < 65 ? 'text-red-600' : ''} />
        <MetricStat label="Recurrence" value={actionData.recurrence} />
        <MetricStat label="Est. Impact" value={`${actionData.estimatedImpactDays} days`} />
      </div>

      {/* Root Cause */}
      <div className="mb-4 p-3 bg-gray-50 rounded-lg">
        <div className="text-sm font-medium text-gray-700 mb-1">Root Cause</div>
        <Badge 
          variant="default" 
          size="md"
          className="gap-1"
          style={{ 
            backgroundColor: `${ROOT_CAUSE_COLORS[actionData.rootCause]}20`,
            color: ROOT_CAUSE_COLORS[actionData.rootCause]
          }}
        >
          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: ROOT_CAUSE_COLORS[actionData.rootCause] }} />
          {actionData.rootCause}
        </Badge>
      </div>

      {/* Proposed Action */}
      <div className="mb-4">
        <h4 className="font-medium text-gray-900 mb-2">Proposed Action</h4>
        <div className="p-3 bg-blue-50 rounded-lg border border-blue-200">
          <p className="text-blue-800">{actionData.proposedAction}</p>
        </div>
      </div>

      {/* Location */}
      <div className="mb-4 p-3 bg-gray-50 rounded-lg">
        <div className="text-sm font-medium text-gray-700 mb-1">Location</div>
        <div className="text-sm text-gray-600">
          {actionData.governorate} &gt; {actionData.delegation} &gt; {actionData.siteId}
        </div>
      </div>

      {/* Metadata */}
      <div className="pt-4 border-t border-gray-100 text-xs text-gray-500 space-y-1">
        <div className="flex justify-between"><span>Priority Score</span><span>{actionData.priorityScore?.toFixed(1) || 'N/A'}</span></div>
        <div className="flex justify-between"><span>Source</span><span>CX Pulse Prioritization Engine</span></div>
      </div>
    </>
  );

  const renderContent = () => {
    if (!data) return null;
    
    switch (type) {
      case 'zone':
        return renderZoneContent(data as GovernorateMetrics | DelegationMetrics);
      case 'site':
        return renderSiteContent(data as SiteMetrics);
      case 'customer':
        return renderCustomerContent(data as CustomerMetrics);
      case 'action':
        return renderActionContent(data as PrioritizedAction);
      default:
        return null;
    }
  };

  const renderComparisonBadge = () => {
    if (!isComparison) return null;
    return (
      <div className="mb-4 p-2 bg-blue-50 rounded-lg border border-blue-200">
        <div className="flex items-center gap-2 text-sm text-blue-800">
          <span>📊</span>
          <span>Comparison mode active - showing differences from previous selection</span>
        </div>
      </div>
    );
  };

  return (
    <div 
      className={cn(
        'fixed right-0 top-0 bottom-0 z-50 w-full max-w-md lg:max-w-xl bg-white shadow-xl border-l border-gray-200 flex flex-col animate-slide-in'
      )}
      role="dialog"
      aria-modal="true"
      aria-labelledby="drawer-title"
    >
      {/* Backdrop */}
      <div 
        className="fixed inset-0 bg-black/50 z-[-1] lg:hidden"
        onClick={onClose}
        aria-hidden="true"
      />

      {/* Drawer Content */}
      <div className="flex-1 flex flex-col">
        {/* Header */}
        <div className="p-4 border-b border-gray-200 flex items-start justify-between">
          <div className="flex-1 min-w-0">
            <button 
              onClick={onNavigateBack}
              className="text-gray-400 hover:text-gray-600 p-1 -ml-1"
              aria-label="Back"
            >
              <ChevronLeft className="w-5 h-5" />
            </button>
            <h3 id="drawer-title" className="font-semibold text-gray-900 truncate">{getTitle()}</h3>
            <div className="text-sm text-gray-500 mt-0.5">{getSubtitle()}</div>
          </div>
          <div className="flex items-center gap-2 ml-4">
            {renderComparisonBadge()}
            <Button variant="ghost" size="sm" onClick={onClose} aria-label="Close">
              <X className="w-5 h-5" />
            </Button>
          </div>
        </div>

        {/* Content */}
        <div className="flex-1 overflow-y-auto p-4 lg:p-6">
          {renderContent()}
        </div>

        {/* Footer Actions */}
        <div className="p-4 border-t border-gray-100 flex flex-wrap gap-2">
          <Button variant="outline" size="sm" onClick={onExport} className="flex-1 sm:flex-none">
            <Download className="w-4 h-4 mr-1" />
            Export CSV
          </Button>
          <Button variant="outline" size="sm" onClick={onCreateAction} className="flex-1 sm:flex-none">
            <Plus className="w-4 h-4 mr-1" />
            Create Action
          </Button>
          <Button variant="ghost" size="sm" onClick={onSaveView} className="flex-1 sm:flex-none">
            <Bookmark className="w-4 h-4 mr-1" />
            Save View
          </Button>
        </div>
      </div>
    </div>
  );
}

function MetricStat({ 
  label, 
  value, 
  color = '', 
  comparison = null 
}: { 
  label: string; 
  value: string; 
  color?: string; 
  comparison?: string | null;
}) {
  return (
    <div className="p-3 bg-gray-50 rounded-lg">
      <div className="flex items-center gap-1 text-gray-500 text-xs mb-1">{label}</div>
      <div className={cn('font-bold text-lg', color)}>{value}</div>
      {comparison !== null && (
        <div className="text-xs text-gray-500 mt-1 flex items-center gap-1">
          <span>vs prev:</span>
          <span className="font-medium">{comparison}</span>
        </div>
      )}
    </div>
  );
}