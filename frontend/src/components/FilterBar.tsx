/**
 * CX Pulse 2026 - Global Synchronized Filter Bar
 */

'use client';

import { useState } from 'react';
import { Calendar, FilterX, ChevronDown, Search } from 'lucide-react';
import { useAppStore, useFilters } from '@/store';
import { Select } from '@/components/ui/Select';
import { Input } from '@/components/ui/Input';
import { Button } from '@/components/ui/Button';
import { Badge } from '@/components/ui/Badge';
import { GlobalFilters, Period, ProductLine, CustomerSegment, UsageType } from '@/types';
import { cn, formatDate } from '@/lib/utils';

const PERIODS: Period[] = ['Day', 'Week', 'Month'];
const PRODUCT_LINES: ProductLine[] = ['All', 'Mobile Prepaid', 'Mobile Hybrid', 'Maxbox'];
const SEGMENTS: CustomerSegment[] = ['All', 'New', 'Fragile', 'Loyal', 'High Value', 'SOS Credit Dependent'];
const USAGES: UsageType[] = ['All', 'Voice', 'Data', 'Streaming', 'Maxbox Access'];

export function FilterBar() {
  const filters = useFilters();
  const setFilters = useAppStore(state => state.setFilters);
  const resetFilters = useAppStore(state => state.resetFilters);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [dateRange, setDateRange] = useState('');

  const activeFilterCount = Object.entries(filters).filter(([key, value]) => {
    if (key === 'dateRange') return false;
    if (key === 'period') return value !== 'Month';
    return value !== 'All' && value !== '';
  }).length;

  const handleDateChange = (start: Date | undefined, end: Date | undefined) => {
    if (start && end) {
      setFilters({ dateRange: { start, end } });
      setDateRange(`${formatDate(start.toISOString())} - ${formatDate(end.toISOString())}`);
    }
  };

  return (
    <div className="sticky top-0 z-40 bg-white border-b border-gray-200 shadow-sm">
      {/* Main Filter Row */}
      <div className="max-w-full mx-auto px-4 py-3">
        <div className="flex flex-col lg:flex-row gap-4 items-start lg:items-center">
          {/* Period Selector */}
          <div className="flex-1 lg:w-32">
            <Select
              label="Period"
              value={filters.period}
              onChange={(e) => setFilters({ period: e.target.value as Period })}
              options={PERIODS.map(p => ({ value: p, label: p }))}
              placeholder="Select period"
            />
          </div>

          {/* Product Line Selector */}
          <div className="flex-1 lg:w-40">
            <Select
              label="Product Line"
              value={filters.productLine}
              onChange={(e) => setFilters({ productLine: e.target.value as ProductLine })}
              options={PRODUCT_LINES.map(p => ({ value: p, label: p }))}
              placeholder="All products"
            />
          </div>

          {/* Offer Search */}
          <div className="flex-1 lg:w-48">
            <Input
              label="Offer"
              placeholder="Search offers..."
              value={filters.offer}
              onChange={(e) => setFilters({ offer: e.target.value })}
              leftIcon={<Search className="w-4 h-4" />}
            />
          </div>

          {/* Segment Selector */}
          <div className="flex-1 lg:w-40">
            <Select
              label="Segment"
              value={filters.segment}
              onChange={(e) => setFilters({ segment: e.target.value as CustomerSegment })}
              options={SEGMENTS.map(s => ({ value: s, label: s }))}
              placeholder="All segments"
            />
          </div>

          {/* Usage Selector */}
          <div className="flex-1 lg:w-40">
            <Select
              label="Usage"
              value={filters.usage}
              onChange={(e) => setFilters({ usage: e.target.value as UsageType })}
              options={USAGES.map(u => ({ value: u, label: u }))}
              placeholder="All usages"
            />
          </div>

          {/* Date Range */}
          <div className="flex-1 lg:w-56 relative">
            <label className="block text-sm font-medium text-gray-700 mb-1.5">Date Range</label>
            <div className="relative">
              <Input
                placeholder="Select date range"
                value={dateRange || `${formatDate(filters.dateRange.start.toISOString())} - ${formatDate(filters.dateRange.end.toISOString())}`}
                readOnly
                leftIcon={<Calendar className="w-4 h-4" />}
                onClick={() => {
                  // In a real app, this would open a date range picker
                  // For now, we'll use a simple prompt
                  const start = prompt('Start date (YYYY-MM-DD):', filters.dateRange.start.toISOString().split('T')[0]);
                  const end = prompt('End date (YYYY-MM-DD):', filters.dateRange.end.toISOString().split('T')[0]);
                  if (start && end) {
                    handleDateChange(new Date(start), new Date(end));
                  }
                }}
              />
            </div>
          </div>

          {/* Actions */}
          <div className="flex items-center gap-2 lg:ml-auto">
            {activeFilterCount > 0 && (
              <Button variant="ghost" size="sm" onClick={resetFilters} className="text-red-600 hover:text-red-700">
                <FilterX className="w-4 h-4 mr-1" />
                Clear filters
                <Badge variant="neutral" size="sm">{activeFilterCount}</Badge>
              </Button>
            )}
            <Button variant="outline" size="sm" onClick={() => setShowAdvanced(!showAdvanced)}>
              <ChevronDown className={cn('w-4 h-4 transition-transform', showAdvanced && 'rotate-180')} />
              Advanced
            </Button>
          </div>
        </div>

        {/* Advanced Filters */}
        {showAdvanced && (
          <div className="mt-4 pt-4 border-t border-gray-100 animate-slide-in">
            <div className="flex flex-wrap gap-4">
              <div className="text-sm text-gray-500 flex items-center gap-2">
                <span className="font-medium text-gray-700">Active filters:</span>
                {filters.productLine !== 'All' && (
                  <Badge variant="info" size="sm">{filters.productLine}</Badge>
                )}
                {filters.segment !== 'All' && (
                  <Badge variant="warning" size="sm">{filters.segment}</Badge>
                )}
                {filters.usage !== 'All' && (
                  <Badge variant="success" size="sm">{filters.usage}</Badge>
                )}
                {filters.offer && (
                  <Badge variant="default" size="sm">{filters.offer}</Badge>
                )}
              </div>
              <div className="text-sm text-gray-500">
                Period: <span className="font-medium text-gray-700">{filters.period}</span>
              </div>
              <div className="text-sm text-gray-500">
                Date: <span className="font-medium text-gray-700">
                  {formatDate(filters.dateRange.start.toISOString())} - {formatDate(filters.dateRange.end.toISOString())}
                </span>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}