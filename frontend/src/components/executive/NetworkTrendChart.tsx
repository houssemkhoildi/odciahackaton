/**
 * CX Pulse 2026 - Network Trend Chart with Forecast
 */

import {
  LineChart, Line, Area, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Legend, ReferenceLine,
  ReferenceDot, Label
} from 'recharts';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card';
import { Badge } from '@/components/ui/Badge';
import { NetworkTrendPoint } from '@/types';
import { cn, formatDateShort } from '@/lib/utils';

interface NetworkTrendChartProps {
  data: NetworkTrendPoint[];
  isLoading?: boolean;
  threshold?: number;
}

const COLORS = {
  actual: '#0ea5e9',
  forecast: '#f59e0b',
  threshold: '#ef4444',
  confidence: 'rgba(245, 158, 11, 0.15)',
};

const EVENT_COLORS: Record<string, string> = {
  Match: '#8b5cf6',
  Ramadan: '#10b981',
  Incident: '#ef4444',
  Holiday: '#f59e0b',
};

const EVENT_ICONS: Record<string, string> = {
  Match: '⚽',
  Ramadan: '☪️',
  Incident: '⚠️',
  Holiday: '🎉',
};

interface CustomTooltipProps {
  active?: boolean;
  payload?: Array<{ value: number; name: string; color: string }>;
  label?: string;
}

function CustomTooltip({ active, payload, label }: CustomTooltipProps) {
  if (!active || !payload || !label) return null;

  const dataPoint = payload.find(p => p.name === 'Actual Score' || p.name === 'Forecast');
  const event = payload.find(p => p.name === 'Event');

  return (
    <div className="bg-white border border-gray-200 rounded-lg shadow-lg p-3 min-w-[200px]">
      <div className="font-medium text-gray-900 mb-2">{formatDateShort(label)}</div>
      {dataPoint && (
        <div className="flex items-center gap-2 mb-1">
          <span className="w-3 h-3 rounded-full" style={{ backgroundColor: dataPoint.color }} />
          <span className="text-sm text-gray-700">
            {dataPoint.name}: <span className="font-medium">{dataPoint.value.toFixed(1)}</span>
          </span>
        </div>
      )}
      {event && (
        <div className="flex items-center gap-1 text-sm text-amber-700 bg-amber-50 px-2 py-1 rounded">
          <span>{EVENT_ICONS[event.payload?.type] || '📍'}</span>
          <span>{event.payload?.label}</span>
        </div>
      )}
    </div>
  );
}

export function NetworkTrendChart({ data, isLoading, threshold = 65 }: NetworkTrendChartChartProps) {
  if (isLoading || data.length === 0) {
    return (
      <Card className="h-[400px]">
        <CardHeader>
          <CardTitle>National Network Score Trend</CardTitle>
        </CardHeader>
        <CardContent className="flex-1 flex items-center justify-center">
          <div className="animate-pulse w-full h-64 bg-gray-100 rounded" />
        </CardContent>
      </Card>
    );
  }

  // Split data into historical and forecast
  const historical = data.filter(d => !d.forecast);
  const forecast = data.filter(d => d.forecast);
  const allDates = [...historical, ...forecast].map(d => d.date);

  return (
    <Card className="h-[450px]">
      <CardHeader className="flex flex-row items-center justify-between">
        <div>
          <CardTitle>National Network Score Trend</CardTitle>
          <div className="text-sm text-gray-500 mt-1 flex flex-wrap gap-4">
            <Badge variant="info" size="sm">12 months historical</Badge>
            <Badge variant="warning" size="sm">4 weeks forecast</Badge>
            <Badge variant="danger" size="sm">Threshold: {threshold}</Badge>
          </div>
        </div>
        <Legend />
      </CardHeader>
      <CardContent className="flex-1">
        <div className="h-[350px]">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart 
              data={data} 
              margin={{ top: 10, right: 30, left: 20, bottom: 0 }}
            >
              <CartesianGrid 
                strokeDasharray="3 3" 
                stroke="#f0f0f0" 
                vertical={false} 
              />
              
              <XAxis 
                dataKey="date" 
                tickFormatter={formatDateShort}
                tick={{ fontSize: 11, fill: '#6b7280' }}
                axisLine={{ stroke: '#e5e7eb' }}
                tickLine={false}
                interval="preserveStartEnd"
              />
              
              <YAxis
                domain={[40, 100]}
                tick={{ fontSize: 11, fill: '#6b7280' }}
                axisLine={false}
                tickLine={false}
                tickFormatter={v => `${v}`}
              />
              
              {/* Threshold line */}
              <ReferenceLine 
                y={threshold} 
                stroke={COLORS.threshold} 
                strokeWidth={2} 
                strokeDasharray="5 5"
                label={{ 
                  value: `Threshold (${threshold})`, 
                  position: 'right', 
                  fill: COLORS.threshold,
                  fontSize: 11,
                  fontWeight: 600,
                  offset: 10,
                }}
              />
              
              {/* Confidence interval area for forecast */}
              {forecast.length > 0 && (
                <Area
                  type="monotone"
                  dataKey="upperBound"
                  data={data}
                  stroke="none"
                  fill={COLORS.confidence}
                  fillOpacity={1}
                />
              )}
              
              {/* Actual Score */}
              <Line
                type="monotone"
                dataKey="score"
                data={historical}
                stroke={COLORS.actual}
                strokeWidth={3}
                dot={{ r: 4, strokeWidth: 2, fill: '#fff' }}
                activeDot={{ r: 6, strokeWidth: 3 }}
                name="Actual Score"
                connectNulls={true}
                isAnimationActive={false}
              />
              
              {/* Forecast Score */}
              {forecast.length > 0 && (
                <Line
                  type="monotone"
                  dataKey="forecast"
                  data={forecast}
                  stroke={COLORS.forecast}
                  strokeWidth={2}
                  strokeDasharray="5 5"
                  dot={{ r: 4, strokeWidth: 2, fill: '#fff' }}
                  activeDot={{ r: 6, strokeWidth: 3 }}
                  name="Forecast"
                  connectNulls={true}
                  isAnimationActive={false}
                />
              )}
              
              {/* Event markers */}
              {data.filter(d => d.event).map((point, index) => (
                <ReferenceDot
                  key={`${point.date}-${index}`}
                  x={point.date}
                  y={point.score || point.forecast || 0}
                  r={8}
                  fill={EVENT_COLORS[point.event?.type] || COLORS.actual}
                  stroke="#fff"
                  strokeWidth={2}
                  alwaysShow
                  label={{
                    value: EVENT_ICONS[point.event?.type] || '📍',
                    position: 'top',
                    offset: 15,
                    fontSize: 14,
                  }}
                />
              ))}
              
              <Tooltip content={<CustomTooltip />} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        {/* Event Legend */}
        <div className="mt-4 flex flex-wrap gap-3">
          {['Match', 'Ramadan', 'Incident', 'Holiday'].map(type => (
            <Badge key={type} variant="default" size="sm" className="gap-1">
              <span style={{ fontSize: '12px' }}>{EVENT_ICONS[type]}</span>
              <span>{type}</span>
              <span 
                className="w-2 h-2 rounded-full" 
                style={{ backgroundColor: EVENT_COLORS[type] }}
              />
            </Badge>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}

// Fix the interface name
interface NetworkTrendChartChartProps extends NetworkTrendChartProps {}