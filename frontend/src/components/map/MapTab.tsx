/**
 * CX Pulse 2026 - Map Tab
 * Combines Interactive Map with Detail Drawer
 */

'use client';

import { useCallback } from 'react';
import { useAppStore } from '@/store';
import { MapView } from './MapView';
import { DetailDrawer } from '@/components/drawer/DetailDrawer';
import { Governorate, Delegation, Site, BreadcrumbItem } from '@/types';
import { mockData } from '@/data/mockDataGenerator';

export function MapTab() {
  const {
    governorateMetrics,
    delegationMetrics,
    siteMetrics,
    breadcrumb,
    drawer,
    setBreadcrumb,
    pushBreadcrumb,
    popBreadcrumb,
    closeDrawer,
    openDrawer,
    setDrawerComparison,
    comparison,
  } = useAppStore();

  // Initialize with mock data if empty
  const governorates = mockData.governorates;
  const delegations = mockData.delegations;
  const sites = mockData.sites;

  const handleNavigate = useCallback((level: BreadcrumbItem['level'], id: string) => {
    const metricsMap: Record<string, any[]> = {
      governorate: governorateMetrics,
      delegation: delegationMetrics,
      site: siteMetrics,
    };
    
    const metrics = metricsMap[level]?.find(m => 
      m.governorateId === id || m.delegationId === id || m.siteId === id
    );
    
    if (metrics) {
      const labels: Record<string, string> = {
        governorate: metrics.governorateName,
        delegation: metrics.delegationName,
        site: metrics.siteName,
      };
      
      pushBreadcrumb({
        level,
        id,
        label: labels[level] || id,
        metrics: {
          evaluatedCustomers: metrics.evaluatedCustomers,
          impactedCustomers: metrics.impactedCustomers,
        },
      });
      
      // Open drawer with zone/site data
      const drawerType = level === 'governorate' || level === 'delegation' ? 'zone' : 'site';
      openDrawer(drawerType, metrics);
    }
  }, [governorateMetrics, delegationMetrics, siteMetrics, pushBreadcrumb, openDrawer]);

  const handleSearch = useCallback((query: string) => {
    if (!query.trim()) return;
    
    // Search in governorates
    const gov = governorates.find(g => 
      g.name.toLowerCase().includes(query.toLowerCase()) || 
      g.id.toLowerCase().includes(query.toLowerCase())
    );
    if (gov) {
      handleNavigate('governorate', gov.id);
      return;
    }
    
    // Search in delegations
    const del = delegations.find(d => 
      d.name.toLowerCase().includes(query.toLowerCase()) || 
      d.id.toLowerCase().includes(query.toLowerCase())
    );
    if (del) {
      handleNavigate('delegation', del.id);
      return;
    }
    
    // Search in sites
    const site = sites.find(s => 
      s.name.toLowerCase().includes(query.toLowerCase()) || 
      s.id.toLowerCase().includes(query.toLowerCase())
    );
    if (site) {
      handleNavigate('site', site.id);
      return;
    }
    
    // Search in customers (mock)
    // In real app, this would be an API call
  }, [handleNavigate]);

  const handleBackNavigate = useCallback(() => {
    if (breadcrumb.length > 1) {
      const previous = breadcrumb[breadcrumb.length - 2];
      popBreadcrumb(previous.level);
      
      // Re-open drawer with previous data
      const metricsMap: Record<string, any[]> = {
        governorate: governorateMetrics,
        delegation: delegationMetrics,
        site: siteMetrics,
      };
      
      const metrics = metricsMap[previous.level]?.find(m => 
        m.governorateId === previous.id || m.delegationId === previous.id || m.siteId === previous.id
      );
      
      if (metrics) {
        const drawerType = previous.level === 'governorate' || previous.level === 'delegation' ? 'zone' : 'site';
        openDrawer(drawerType, metrics);
      }
    }
  }, [breadcrumb, governorateMetrics, delegationMetrics, siteMetrics, popBreadcrumb, openDrawer]);

  const handleExport = useCallback(() => {
    if (drawer.data) {
      const csv = JSON.stringify(drawer.data, null, 2);
      const blob = new Blob([csv], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${drawer.type}-${Date.now()}.json`;
      a.click();
      URL.revokeObjectURL(url);
    }
  }, [drawer.data]);

  const handleCreateAction = useCallback(() => {
    if (drawer.data && (drawer.type === 'zone' || drawer.type === 'site')) {
      alert('Create Action dialog would open here');
    }
  }, [drawer.data, drawer.type]);

  const handleSaveView = useCallback(() => {
    const viewState = {
      breadcrumb,
      mapLayer: useAppStore.getState().selectedMapLayer,
      mapCenter: useAppStore.getState().mapCenter,
      mapZoom: useAppStore.getState().mapZoom,
      timestamp: new Date().toISOString(),
    };
    
    const blob = new Blob([JSON.stringify(viewState, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `cx-pulse-view-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }, [breadcrumb]);

  return (
    <div className="flex-1 h-full relative">
      <MapView
        governorates={governorates}
        delegations={delegations}
        sites={sites}
        governorateMetrics={governorateMetrics}
        delegationMetrics={delegationMetrics}
        siteMetrics={siteMetrics}
        breadcrumb={breadcrumb}
        onNavigate={handleNavigate}
        onSearch={handleSearch}
      />
      
      <DetailDrawer
        isOpen={drawer.isOpen}
        type={drawer.type}
        data={drawer.data}
        previousData={drawer.previousData}
        onClose={closeDrawer}
        onNavigateBack={handleBackNavigate}
        onExport={handleExport}
        onCreateAction={handleCreateAction}
        onSaveView={handleSaveView}
      />
    </div>
  );
}