/**
 * CX Pulse 2026 - Prioritized Action Plan Table
 */

import { 
  ChevronDown, ChevronUp, MoreHorizontal, AlertTriangle, 
  Users, TrendingUp, MapPin, Clock 
} from 'lucide-react';
import { useState } from 'react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { Badge } from '@/components/ui/Badge';
import { PrioritizedAction, ActionStatus, getStatusBadge } from '@/types';
import { cn, formatLargeNumber } from '@/lib/utils';

interface ActionTableProps {
  actions: PrioritizedAction[];
  isLoading?: boolean;
  maxRows?: number;
}

const STATUS_CONFIG: Record<ActionStatus, { color: string; bg: string; icon: React.ReactNode }> = {
  'To validate': { color: '#f59e0b', bg: '#fef3c7', icon: <Clock className="w-3 h-3" /> },
  'In progress': { color: '#0ea5e9', bg: '#e0f2fe', icon: <TrendingUp className="w-3 h-3" /> },
  'Done': { color: '#10b981', bg: '#d1fae5', icon: <AlertTriangle className="w-3 h-3" /> },
  'Blocked': { color: '#ef4444', bg: '#fee2e2', icon: <AlertTriangle className="w-3 h-3" /> },
};

const ROOT_CAUSE_COLORS: Record<string, string> = {
  Saturation: '#f97316',
  Availability: '#0ea5e9',
  Coverage: '#8b5cf6',
  Mixed: '#6b7280',
};

export function ActionTable({ actions, isLoading, maxRows = 10 }: ActionTableProps) {
  const [sortConfig, setSortConfig] = useState<{ key: keyof PrioritizedAction; direction: 'asc' | 'desc' }>({ 
    key: 'rank', 
    direction: 'asc' 
  });
  const [expandedRow, setExpandedRow] = useState<string | null>(null);
  const displayActions = actions.slice(0, maxRows);

  const handleSort = (key: keyof PrioritizedAction) => {
    setSortConfig(current => ({
      key,
      direction: current.key === key && current.direction === 'asc' ? 'desc' : 'asc',
    }));
  };

  const sortedActions = [...displayActions].sort((a, b) => {
    const aVal = a[sortConfig.key];
    const bVal = b[sortConfig.key];
    
    if (aVal === null || aVal === undefined) return 1;
    if (bVal === null || bVal === undefined) return -1;
    
    if (aVal < bVal) return sortConfig.direction === 'asc' ? -1 : 1;
    if (aVal > bVal) return sortConfig.direction === 'asc' ? 1 : -1;
    return 0;
  });

  const SortIcon = ({ key }: { key: keyof PrioritizedAction }) => {
    if (sortConfig.key !== key) return <ChevronDown className="w-4 h-4 text-gray-400" />;
    return sortConfig.direction === 'asc' 
      ? <ChevronUp className="w-4 h-4 text-primary-600" />
      : <ChevronDown className="w-4 h-4 text-primary-600" />;
  };

  if (isLoading) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Prioritized Action Plan</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="space-y-3">
            {[...Array(5)].map((_, i) => (
              <div key={i} className="h-16 animate-pulse bg-gray-100 rounded" />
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
          <CardTitle>Prioritized Action Plan</CardTitle>
          <div className="text-sm text-gray-500 mt-1">
            Top {actions.length} degraded zones ranked by priority formula
          </div>
        </div>
        <Button variant="ghost" size="sm">Export CSV</Button>
      </CardHeader>
      <CardContent className="p-0">
        <div className="overflow-x-auto">
          <table className="w-full" role="table">
            <thead>
              <tr className="bg-gray-50 border-b border-gray-200">
                <th className="w-12 px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                  Rank
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider cursor-pointer hover:text-gray-700" 
                    onClick={() => handleSort('rank')}>
                  <div className="flex items-center gap-1">Site <SortIcon key="rank" /></div>
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider cursor-pointer hover:text-gray-700"
                    onClick={() => handleSort('governorate')}>
                  <div className="flex items-center gap-1">Governorate <SortIcon key="governorate" /></div>
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider cursor-pointer hover:text-gray-700"
                    onClick={() => handleSort('impactedCustomers')}>
                  <div className="flex items-center gap-1"><Users className="w-3.5 h-3.5" /> Impacted <SortIcon key="impactedCustomers" /></div>
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider cursor-pointer hover:text-gray-700"
                    onClick={() => handleSort('score')}>
                  <div className="flex items-center gap-1">Score <SortIcon key="score" /></div>
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                  Recurrence
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                  Root Cause
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                  Proposed Action
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                  Status
                </th>
                <th className="w-12 px-4 py-3"></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100">
              {sortedActions.map((action, index) => {
                const isExpanded = expandedRow === action.siteId;
                const statusConfig = STATUS_CONFIG[action.status];
                
                return (
                  <>
                    <tr 
                      className={cn('hover:bg-gray-50 transition-colors', isExpanded && 'bg-blue-50')}
                      onClick={() => setExpandedRow(isExpanded ? null : action.siteId)}
                    >
                      <td className="px-4 py-3 text-sm font-bold text-gray-900">
                        #{action.rank}
                      </td>
                      <td className="px-4 py-3">
                        <div className="font-medium text-gray-900">{action.siteId}</td>
                        <div className="text-xs text-gray-500 flex items-center gap-1">
                          <MapPin className="w-3 h-3" />
                          {action.delegation}
                        </div>
                      </td>
                      <td className="px-4 py-3 text-sm font-medium text-gray-900">
                        {action.governorate}
                      </td>
                      <td className="px-4 py-3">
                        <div className="flex items-center gap-1 text-sm text-gray-700">
                          <Users className="w-3.5 h-3.5 text-gray-400" />
                          <span className="font-medium">{formatLargeNumber(action.impactedCustomers)}</span>
                        </div>
                      </td>
                      <td className="px-4 py-3">
                        <div className="flex items-center gap-2">
                          <span className={cn('font-bold text-lg', action.score < 65 ? 'text-red-600' : 'text-gray-900')}>
                            {action.score.toFixed(1)}
                          </span>
                          <Badge 
                            variant="rating" 
                            rating={action.score >= 90 ? 'Very Good' : action.score >= 80 ? 'Satisfactory' : action.score >= 65 ? 'Degraded' : action.score >= 50 ? 'Heavily Degraded' : 'Critical'} 
                            size="sm"
                          />
                        </div>
                      </td>
                      <td className="px-4 py-3 text-sm text-gray-700 font-mono">
                        {action.recurrence}
                      </td>
                      <td className="px-4 py-3">
                        <Badge 
                          variant="default" 
                          size="sm"
                          className="gap-1"
                          style={{ 
                            backgroundColor: `${ROOT_CAUSE_COLORS[action.rootCause]}20`,
                            color: ROOT_CAUSE_COLORS[action.rootCause]
                          }}
                        >
                          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: ROOT_CAUSE_COLORS[action.rootCause] }} />
                          {action.rootCause}
                        </Badge>
                      </td>
                      <td className="px-4 py-3 text-sm text-gray-700 max-w-xs truncate" title={action.proposedAction}>
                        {action.proposedAction}
                      </td>
                      <td className="px-4 py-3">
                        <Badge 
                          variant="default"
                          size="sm"
                          className="gap-1"
                          style={{ backgroundColor: statusConfig.bg, color: statusConfig.color }}
                        >
                          {statusConfig.icon}
                          {action.status}
                        </Badge>
                      </td>
                      <td className="px-4 py-3 text-center">
                        <button 
                          onClick={(e) => { e.stopPropagation(); setExpandedRow(isExpanded ? null : action.siteId); }}
                          className="text-gray-400 hover:text-gray-600 p-1"
                          aria-label={isExpanded ? 'Collapse' : 'Expand'}
                        >
                          {isExpanded ? <ChevronUp className="w-5 h-5" /> : <ChevronDown className="w-5 h-5" />}
                        </button>
                      </td>
                    </tr>
                    
                    {/* Expanded Row */}
                    {isExpanded && (
                      <tr className="bg-blue-50">
                        <td colSpan={10} className="px-4 py-4">
                          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-sm">
                            <div className="p-3 bg-white rounded-lg border">
                              <div className="text-xs text-gray-500 uppercase tracking-wide mb-1">Estimated Impact</div>
                              <div className="flex items-center gap-2">
                                <Clock className="w-4 h-4 text-gray-400" />
                                <span className="font-medium">{action.estimatedImpactDays} days</span>
                              </div>
                            </div>
                            <div className="p-3 bg-white rounded-lg border">
                              <div className="text-xs text-gray-500 uppercase tracking-wide mb-1">Priority Score</div>
                              <div className="font-bold text-lg text-primary-600">{action.priorityScore?.toFixed(1) || 'N/A'}</div>
                            </div>
                            <div className="p-3 bg-white rounded-lg border">
                              <div className="text-xs text-gray-500 uppercase tracking-wide mb-1">Actions</div>
                              <div className="flex gap-2">
                                <Button variant="outline" size="sm">Validate</Button>
                                <Button variant="ghost" size="sm">Details</Button>
                              </div>
                            </div>
                          </div>
                        </td>
                      </tr>
                    )}
                  </>
                );
              })}
            </tbody>
          </table>
        </div>
        
        {actions.length > maxRows && (
          <div className="px-4 py-3 border-t border-gray-100 text-center text-sm text-gray-500">
            Showing {maxRows} of {actions.length} actions. 
            <Button variant="ghost" size="sm" className="ml-2">Load more</Button>
          </div>
        )}
      </CardContent>
    </Card>
  );
}