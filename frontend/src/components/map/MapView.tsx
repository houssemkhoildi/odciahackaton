/**
 * CX Pulse 2026 - Interactive Map of Tunisia
 * Uses Leaflet with React Leaflet
 */

'use client';

import { useEffect, useRef, useState, useCallback } from 'react';
import { MapContainer, TileLayer, GeoJSON, CircleMarker, Popup, Marker } from 'react-leaflet';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import { useAppStore } from '@/store';
import { 
  Governorate, Delegation, Site, 
  GovernorateMetrics, DelegationMetrics, SiteMetrics,
  MapLayer, BreadcrumbItem, 
  MAP_LAYERS, MAP_COLOR_THRESHOLDS, NOT_EVALUATED_COLOR 
} from '@/types';
import { cn, getMapColor, getMapColorLegend, formatLargeNumber, formatPercent } from '@/lib/utils';
import { Search, ChevronLeft, MapPin, Users, TrendingUp, AlertTriangle, X, Maximize2, Minimize2 } from 'lucide-react';
import { Button } from '@/components/ui/Button';
import { Badge } from '@/components/ui/Badge';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card';
import { Input } from '@/components/ui/Input';

// Fix Leaflet marker icons
delete (L.Icon.Default.prototype as any)._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon-2x.png',
  iconUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon.png',
  shadowUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png',
});

interface MapViewProps {
  governorates: Governorate[];
  delegations: Delegation[];
  sites: Site[];
  governorateMetrics: GovernorateMetrics[];
  delegationMetrics: DelegationMetrics[];
  siteMetrics: SiteMetrics[];
  breadcrumb: BreadcrumbItem[];
  onNavigate: (level: BreadcrumbItem['level'], id: string) => void;
  onSearch: (query: string) => void;
}

const TUNISIA_CENTER: [number, number] = [34.5, 10.5];
const TUNISIA_ZOOM = 7;

const GOVERNORATE_STYLE = {
  weight: 1.5,
  opacity: 1,
  color: '#ffffff',
  dashArray: '3',
  fillOpacity: 0.8,
};

const HIGHLIGHT_STYLE = {
  weight: 3,
  color: '#0ea5e9',
  dashArray: '',
  fillOpacity: 0.9,
};

export function MapView({
  governorates,
  delegations,
  sites,
  governorateMetrics,
  delegationMetrics,
  siteMetrics,
  breadcrumb,
  onNavigate,
  onSearch,
}: MapViewProps) {
  const { selectedMapLayer, comparison } = useAppStore();
  const [hoveredFeature, setHoveredFeature] = useState<GeoJSON.Feature | null>(null);
  const [selectedFeature, setSelectedFeature] = useState<GeoJSON.Feature | null>(null);
  const [mapInstance, setMapInstance] = useState<L.Map | null>(null);
  const [showComparison, setShowComparison] = useState(false);
  
  const mapRef = useRef<L.Map>(null);
  
  // Get metrics for current layer
  const getMetricsForFeature = useCallback((feature: GeoJSON.Feature) => {
    const { properties } = feature;
    const level = properties?.level;
    const id = properties?.id;
    
    if (!level || !id) return null;
    
    switch (level) {
      case 'governorate':
        return governorateMetrics.find(m => m.governorateId === id) || null;
      case 'delegation':
        return delegationMetrics.find(m => m.delegationId === id) || null;
      case 'site':
        return siteMetrics.find(m => m.siteId === id) || null;
      default:
        return null;
    }
  }, [governorateMetrics, delegationMetrics, siteMetrics]);

  const getFeatureColor = useCallback((feature: GeoJSON.Feature) => {
    const metrics = getMetricsForFeature(feature);
    if (!metrics) return NOT_EVALUATED_COLOR;
    
    // For comparison mode, show different coloring
    if (comparison.enabled && comparison.mode === 'zones') {
      // Could implement comparison coloring here
    }
    
    return getMapColor(metrics.pctBelow65);
  }, [getMetricsForFeature, comparison.enabled, comparison.mode]);

  const getFeatureStyle = useCallback((feature: GeoJSON.Feature) => ({
    ...GOVERNORATE_STYLE,
    fillColor: getFeatureColor(feature),
  }), [getFeatureColor]);

  const handleMouseOver = (e: L.LeafletMouseEvent) => {
    const layer = e.target as L.GeoJSON;
    layer.setStyle(HIGHLIGHT_STYLE);
    layer.bringToFront();
    setHoveredFeature(layer.feature as GeoJSON.Feature);
  };

  const handleMouseOut = (e: L.LeafletMouseEvent) => {
    const layer = e.target as L.GeoJSON;
    const feature = layer.feature as GeoJSON.Feature;
    layer.setStyle(getFeatureStyle(feature));
    setHoveredFeature(null);
  };

  const handleClick = (e: L.LeafletMouseEvent) => {
    const layer = e.target as L.GeoJSON;
    const feature = layer.feature as GeoJSON.Feature;
    setSelectedFeature(feature);
    
    const { properties } = feature;
    if (properties?.level && properties?.id) {
      onNavigate(properties.level, properties.id);
    }
  };

  const handleMapClick = () => {
    setSelectedFeature(null);
  };

  // Generate GeoJSON for current view level
  const getGeoJSONData = useCallback(() => {
    const currentLevel = breadcrumb[breadcrumb.length - 1]?.level || 'national';
    
    switch (currentLevel) {
      case 'national':
        return {
          type: 'FeatureCollection' as const,
          features: governorates.map(gov => ({
            type: 'Feature' as const,
            geometry: {
              type: 'Polygon' as const,
              coordinates: [[
                [gov.bounds[0][1], gov.bounds[0][0]], // [lng, lat]
                [gov.bounds[1][1], gov.bounds[0][0]],
                [gov.bounds[1][1], gov.bounds[1][0]],
                [gov.bounds[0][1], gov.bounds[1][0]],
                [gov.bounds[0][1], gov.bounds[0][0]],
              ]],
            },
            properties: {
              id: gov.id,
              name: gov.name,
              nameAr: gov.nameAr,
              level: 'governorate' as const,
            },
          })),
        };
        
      case 'governorate': {
        const govId = breadcrumb.find(b => b.level === 'governorate')?.id;
        const govDelegations = delegations.filter(d => d.governorateId === govId);
        return {
          type: 'FeatureCollection' as const,
          features: govDelegations.map(del => ({
            type: 'Feature' as const,
            geometry: {
              type: 'Polygon' as const,
              coordinates: [[
                [del.bounds[0][1], del.bounds[0][0]],
                [del.bounds[1][1], del.bounds[0][0]],
                [del.bounds[1][1], del.bounds[1][0]],
                [del.bounds[0][1], del.bounds[1][0]],
                [del.bounds[0][1], del.bounds[0][0]],
              ]],
            },
            properties: {
              id: del.id,
              name: del.name,
              level: 'delegation' as const,
            },
          })),
        };
      }
        
      case 'delegation': {
        const delId = breadcrumb.find(b => b.level === 'delegation')?.id;
        const delSites = sites.filter(s => s.delegationId === delId);
        return {
          type: 'FeatureCollection' as const,
          features: delSites.map(site => ({
            type: 'Feature' as const,
            geometry: {
              type: 'Point' as const,
              coordinates: [site.lng, site.lat],
            },
            properties: {
              id: site.id,
              name: site.name,
              level: 'site' as const,
              technologies: site.technologies,
            },
          })),
        };
      }
        
      default:
        return { type: 'FeatureCollection' as const, features: [] };
    }
  }, [governorates, delegations, sites, breadcrumb]);

  const geoJSONData = getGeoJSONData();
  
  // Current layer config
  const layerConfig = MAP_LAYERS.find(l => l.id === selectedMapLayer);
  
  return (
    <div className="flex-1 relative h-full min-h-[600px]">
      {/* Map Container */}
      <MapContainer
        center={TUNISIA_CENTER}
        zoom={TUNISIA_ZOOM}
        scrollWheelZoom={true}
        zoomControl={false}
        className="w-full h-full"
        onClick={handleMapClick}
        whenCreated={setMapInstance}
      >
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />
        
        {/* GeoJSON Layer */}
        <GeoJSON
          data={geoJSONData}
          style={getFeatureStyle}
          onEachFeature={(feature, layer) => {
            layer.on({
              mouseover: handleMouseOver,
              mouseout: handleMouseOut,
              click: handleClick,
            });
          }}
          pointToLayer={(feature, latlng) => {
            const { properties } = feature;
            const is5G = properties?.technologies?.includes('5G');
            const is4G = properties?.technologies?.includes('4G');
            
            const color = is5G ? '#8b5cf6' : is4G ? '#0ea5e9' : '#22c55e';
            
            return new L.CircleMarker(latlng, {
              radius: 8,
              fillColor: color,
              color: '#fff',
              weight: 2,
              opacity: 1,
              fillOpacity: 0.9,
            });
          }}
        />
        
        {/* Hover Popup */}
        {hoveredFeature && (
          <Popup
            position={hoveredFeature.geometry.type === 'Point' ? 'top' : 'center'}
            closeButton={false}
            autoPan={false}
          >
            <MapFeatureTooltip 
              feature={hoveredFeature} 
              metrics={getMetricsForFeature(hoveredFeature)}
              layerConfig={layerConfig}
            />
          </Popup>
        )}
      </MapContainer>

      {/* Map Controls Overlay */}
      <div className="absolute top-4 left-4 right-4 z-10 flex flex-col gap-3">
        {/* Breadcrumb */}
        <div className="flex items-center gap-1 overflow-x-auto px-2 pb-1">
          {breadcrumb.map((item, index) => (
            <span key={item.id} className="flex items-center gap-1">
              {index > 0 && <ChevronLeft className="w-4 h-4 text-gray-400" />}
              <button
                onClick={() => onNavigate(item.level, item.id)}
                className={cn(
                  'px-2 py-1 rounded text-sm transition-colors',
                  index === breadcrumb.length - 1
                    ? 'bg-primary-100 text-primary-700 font-medium'
                    : 'text-gray-600 hover:bg-gray-100'
                )}
                disabled={index === breadcrumb.length - 1}
              >
                {item.label}
                {item.metrics && (
                  <span className="ml-1 px-1.5 py-0.5 text-xs bg-gray-200 rounded">
                    {item.metrics.impactedCustomers}/{item.metrics.evaluatedCustomers}
                  </span>
                )}
              </button>
            </span>
          ))}
        </div>

        {/* Search & Layer Controls */}
        <div className="flex flex-col sm:flex-row gap-3 px-2">
          <div className="relative flex-1 max-w-md">
            <Input
              placeholder="Search governorate, delegation, site, or customer..."
              leftIcon={<Search className="w-4 h-4" />}
              onChange={(e) => onSearch(e.target.value)}
            />
          </div>
          
          <div className="flex items-center gap-2">
            <select
              value={selectedMapLayer}
              onChange={(e) => useAppStore.getState().setSelectedMapLayer(e.target.value as MapLayer)}
              className="px-3 py-2 text-sm border border-gray-300 rounded-lg bg-white focus:outline-none focus:ring-2 focus:ring-primary-500"
            >
              {MAP_LAYERS.map(layer => (
                <option key={layer.id} value={layer.id}>{layer.label}</option>
              ))}
            </select>
            
            <Button variant="outline" size="sm" onClick={() => setShowComparison(!showComparison)}>
              {showComparison ? <Minimize2 className="w-4 h-4" /> : <Maximize2 className="w-4 h-4" />}
              Compare
            </Button>
          </div>
        </div>
      </div>

      {/* Legend */}
      <div className="absolute bottom-4 left-4 z-10">
        <div className="bg-white rounded-lg shadow-lg border p-3 min-w-[180px]">
          <div className="text-sm font-medium text-gray-900 mb-2 flex items-center gap-1">
            {layerConfig?.label}
            <span className="px-1.5 py-0.5 text-xs bg-gray-100 rounded">% < 65</span>
          </div>
          <div className="space-y-1.5">
            {getMapColorLegend().map((item, index) => (
              <div key={index} className="flex items-center gap-2 text-sm">
                <div 
                  className="w-4 h-4 rounded" 
                  style={{ backgroundColor: item.color }}
                />
                <span className="text-gray-700">{item.label}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Selected Feature Detail Drawer */}
      {selectedFeature && (
        <MapFeatureDrawer
          feature={selectedFeature}
          metrics={getMetricsForFeature(selectedFeature)}
          onClose={() => setSelectedFeature(null)}
        />
      )}
    </div>
  );
}

// =============================================================================
// SUB-COMPONENTS
// =============================================================================

function MapFeatureTooltip({ 
  feature, 
  metrics, 
  layerConfig 
}: { 
  feature: GeoJSON.Feature; 
  metrics: any; 
  layerConfig: any;
}) {
  const { properties } = feature;
  const level = properties?.level;
  const name = properties?.name;
  
  if (!metrics) {
    return (
      <div className="p-2 min-w-[180px]">
        <div className="font-medium text-gray-900">{name}</div>
        <div className="text-sm text-gray-500">{level}</div>
        <div className="text-xs text-gray-400 mt-1">Not evaluated</div>
      </div>
    );
  }

  return (
    <div className="p-2 min-w-[200px]">
      <div className="font-medium text-gray-900">{name}</div>
      <div className="text-xs text-gray-500 capitalize">{level}</div>
      <div className="mt-2 space-y-1 text-sm">
        <div className="flex justify-between">
          <span className="text-gray-500">Evaluated:</span>
          <span className="font-medium">{formatLargeNumber(metrics.evaluatedCustomers)}</span>
        </div>
        <div className="flex justify-between text-red-600">
          <span className="text-gray-500">Impacted (<65):</span>
          <span className="font-medium">{formatLargeNumber(metrics.impactedCustomers)} ({formatPercent(metrics.pctBelow65)})</span>
        </div>
        <div className="flex justify-between">
          <span className="text-gray-500">Avg Score:</span>
          <span className={cn('font-medium', metrics.avgScore !== null && metrics.avgScore < 65 ? 'text-red-600' : 'text-gray-900')}>
            {metrics.avgScore !== null ? metrics.avgScore.toFixed(1) : 'n.e.'}
          </span>
        </div>
        <div className="flex justify-between">
          <span className="text-gray-500">Trend:</span>
          <span className={cn('font-medium', (metrics.trend ?? 0) < 0 ? 'text-red-600' : 'text-green-600')}>
            {metrics.trend !== null ? (metrics.trend > 0 ? '+' : '') + metrics.trend.toFixed(1) + '%' : 'n.e.'}
          </span>
        </div>
      </div>
    </div>
  );
}

function MapFeatureDrawer({ 
  feature, 
  metrics, 
  onClose 
}: { 
  feature: GeoJSON.Feature; 
  metrics: any; 
  onClose: () => void;
}) {
  const { properties } = feature;
  const level = properties?.level;
  const name = properties?.name;
  const technologies = properties?.technologies;
  
  if (!metrics) {
    return null;
  }

  const isCritical = metrics.pctBelow65 >= 35;
  const isWarning = metrics.pctBelow65 >= 20;

  return (
    <div className="absolute right-0 top-0 bottom-0 z-20 w-96 bg-white shadow-xl border-l border-gray-200 flex flex-col animate-slide-in">
      {/* Header */}
      <div className="p-4 border-b border-gray-200 flex items-start justify-between">
        <div>
          <h3 className="font-semibold text-gray-900">{name}</h3>
          <div className="flex items-center gap-2 mt-1">
            <Badge variant="neutral" size="sm">{level}</Badge>
            {technologies && technologies.length > 0 && (
              <span className="flex items-center gap-1 text-xs text-gray-500">
                {technologies.map(t => (
                  <Badge key={t} variant="default" size="sm">{t}</Badge>
                ))}
              </span>
            )}
          </div>
        </div>
        <button onClick={onClose} className="text-gray-400 hover:text-gray-600 p-1">
          <X className="w-5 h-5" />
        </button>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {/* Alert Banner */}
        {(isCritical || isWarning) && (
          <div className={cn(
            'p-3 rounded-lg border',
            isCritical ? 'bg-red-50 border-red-200' : 'bg-amber-50 border-amber-200'
          )}>
            <div className="flex items-center gap-2">
              <AlertTriangle className={cn('w-5 h-5', isCritical ? 'text-red-600' : 'text-amber-600')} />
              <span className={cn('font-medium', isCritical ? 'text-red-700' : 'text-amber-700')}>
                {isCritical ? 'CRITICAL' : 'WARNING'}: {formatPercent(metrics.pctBelow65)} of customers below threshold
              </span>
            </div>
          </div>
        )}

        {/* Key Metrics */}
        <div className="grid grid-cols-2 gap-3">
          <MetricCard label="Evaluated Customers" value={formatLargeNumber(metrics.evaluatedCustomers)} icon={Users} />
          <MetricCard label="Impacted (<65)" value={formatLargeNumber(metrics.impactedCustomers)} color="text-red-600" icon={Users} />
          <MetricCard label="Average Score" value={metrics.avgScore !== null ? metrics.avgScore.toFixed(1) : 'n.e.'} color={metrics.avgScore !== null && metrics.avgScore < 65 ? 'text-red-600' : ''} icon={TrendingUp} />
          <MetricCard label="Coverage" value={formatPercent(metrics.coverage)} icon={TrendingUp} />
        </div>

        {/* Trend */}
        <div className="p-3 bg-gray-50 rounded-lg">
          <div className="text-sm font-medium text-gray-700 mb-1">Trend vs Previous Period</div>
          <div className={cn('font-bold text-lg', (metrics.trend ?? 0) < 0 ? 'text-red-600' : 'text-green-600')}>
            {metrics.trend !== null ? (metrics.trend > 0 ? '+' : '') + metrics.trend.toFixed(1) + '%' : 'n.e.'}
          </div>
        </div>

        {/* Critical Alerts */}
        {metrics.criticalAlerts && metrics.criticalAlerts.length > 0 && (
          <div>
            <h4 className="font-medium text-gray-900 mb-2">Critical Alerts</h4>
            <div className="space-y-1">
              {metrics.criticalAlerts.map((alert: string, i: number) => (
                <div key={i} className="flex items-center gap-2 text-sm text-red-700 bg-red-50 p-2 rounded">
                  <AlertTriangle className="w-4 h-4" />
                  {alert}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Top Degraded Usages */}
        {metrics.topDegradedUsages && metrics.topDegradedUsages.length > 0 && (
          <div>
            <h4 className="font-medium text-gray-900 mb-2">Top Degraded Usages</h4>
            <div className="space-y-1">
              {metrics.topDegradedUsages.map((item: any, i: number) => (
                <div key={i} className="flex items-center justify-between text-sm p-2 bg-gray-50 rounded">
                  <span className="font-medium">{item.usage}</span>
                  <Badge variant="warning" size="sm">{formatPercent(item.pctImpacted)}</Badge>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Worst Sites */}
        {metrics.worstSites && metrics.worstSites.length > 0 && (
          <div>
            <h4 className="font-medium text-gray-900 mb-2">Worst Performing Sites</h4>
            <div className="space-y-1 max-h-40 overflow-y-auto">
              {metrics.worstSites.map((site: any, i: number) => (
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
        <div className="p-3 bg-gray-50 rounded-lg">
          <div className="text-sm font-medium text-gray-700 mb-1">Probable Network Root Cause</div>
          <Badge 
            variant="default" 
            size="md"
            className="gap-1"
            style={{ 
              backgroundColor: `${getRootCauseColor(metrics.rootCause)}20`,
              color: getRootCauseColor(metrics.rootCause)
            }}
          >
            <span className="w-2 h-2 rounded-full" style={{ backgroundColor: getRootCauseColor(metrics.rootCause) }} />
            {metrics.rootCause}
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
      </div>
    </div>
  );
}

function MetricCard({ label, value, color = '', icon: Icon }: { label: string; value: string; color?: string; icon: React.ComponentType<{ className?: string }> }) {
  return (
    <div className="p-3 bg-gray-50 rounded-lg">
      <div className="flex items-center gap-2 text-gray-500 text-xs mb-1">
        <Icon className="w-3.5 h-3.5" />
        <span>{label}</span>
      </div>
      <div className={cn('font-bold text-lg', color)}>{value}</div>
    </div>
  );
}

function getRootCauseColor(rootCause: string): string {
  const colors: Record<string, string> = {
    Saturation: '#f97316',
    Availability: '#0ea5e9',
    Coverage: '#8b5cf6',
    Mixed: '#6b7280',
  };
  return colors[rootCause] || '#6b7280';
}