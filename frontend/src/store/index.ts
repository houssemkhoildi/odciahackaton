/**
 * CX Pulse 2026 - Global State Store (Zustand)
 */

import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import {
  GlobalFilters,
  GovernorateMetrics,
  DelegationMetrics,
  SiteMetrics,
  CustomerMetrics,
  PrioritizedAction,
  BreadcrumbItem,
  ComparisonState,
  DrawerState,
  MapLayer,
  DrawerType,
} from '@/types';

// =============================================================================
// DEFAULT VALUES
// =============================================================================

const defaultFilters: GlobalFilters = {
  period: 'Month',
  productLine: 'All',
  offer: '',
  segment: 'All',
  usage: 'All',
  dateRange: {
    start: new Date(Date.now() - 30 * 24 * 60 * 60 * 1000),
    end: new Date(),
  },
};

const defaultDrawerState: DrawerState = {
  isOpen: false,
  type: null,
  data: null,
  previousData: null,
};

const defaultComparisonState: ComparisonState = {
  enabled: false,
  mode: 'zones',
  zoneA: null,
  zoneB: null,
  periodA: null,
  periodB: null,
};

// =============================================================================
// STORE DEFINITION
// =============================================================================

interface AppState {
  // Filters
  filters: GlobalFilters;
  setFilters: (filters: Partial<GlobalFilters>) => void;
  resetFilters: () => void;
  
  // Map
  selectedMapLayer: MapLayer;
  setSelectedMapLayer: (layer: MapLayer) => void;
  mapZoom: number;
  setMapZoom: (zoom: number) => void;
  mapCenter: [number, number];
  setMapCenter: (center: [number, number]) => void;
  
  // Navigation / Breadcrumb
  breadcrumb: BreadcrumbItem[];
  setBreadcrumb: (breadcrumb: BreadcrumbItem[]) => void;
  pushBreadcrumb: (item: BreadcrumbItem) => void;
  popBreadcrumb: (level: BreadcrumbItem['level']) => void;
  clearBreadcrumb: () => void;
  
  // Drawer
  drawer: DrawerState;
  openDrawer: (type: DrawerType, data: any, previousData?: any) => void;
  closeDrawer: () => void;
  setDrawerComparison: (previousData: any) => void;
  
  // Comparison Mode
  comparison: ComparisonState;
  toggleComparison: () => void;
  setComparisonMode: (mode: 'zones' | 'periods') => void;
  setComparisonZoneA: (zone: any) => void;
  setComparisonZoneB: (zone: any) => void;
  setComparisonPeriodA: (period: { start: Date; end: Date }) => void;
  setComparisonPeriodB: (period: { start: Date; end: Date }) => void;
  clearComparison: () => void;
  
  // Data (will be populated from API/mock)
  governorateMetrics: GovernorateMetrics[];
  delegationMetrics: DelegationMetrics[];
  siteMetrics: SiteMetrics[];
  customerMetrics: CustomerMetrics[];
  prioritizedActions: PrioritizedAction[];
  usageKPIs: any[];
  matrixCells: any[];
  networkTrend: any[];
  predictiveKPIs: any[];
  
  setData: (data: any) => void;
  
  // Loading states
  isLoading: boolean;
  setIsLoading: (loading: boolean) => void;
  
  // Search
  searchQuery: string;
  setSearchQuery: (query: string) => void;
  
  // UI state
  sidebarOpen: boolean;
  toggleSidebar: () => void;
  setSidebarOpen: (open: boolean) => void;
}

export const useAppStore = create<AppState>()(
  persist(
    (set, get) => ({
      // Filters
      filters: defaultFilters,
      setFilters: (newFilters) => set(state => ({ filters: { ...state.filters, ...newFilters } })),
      resetFilters: () => set({ filters: defaultFilters }),
      
      // Map
      selectedMapLayer: 'qoe',
      setSelectedMapLayer: (layer) => set({ selectedMapLayer: layer }),
      mapZoom: 7,
      setMapZoom: (zoom) => set({ mapZoom: zoom }),
      mapCenter: [34.5, 10.5],
      setMapCenter: (center) => set({ mapCenter: center }),
      
      // Breadcrumb
      breadcrumb: [{ level: 'national', id: 'national', label: 'Tunisia' }],
      setBreadcrumb: (breadcrumb) => set({ breadcrumb }),
      pushBreadcrumb: (item) => set(state => ({ 
        breadcrumb: [...state.breadcrumb.filter(b => b.level !== item.level), item] 
      })),
      popBreadcrumb: (level) => set(state => {
        const levels = ['national', 'governorate', 'delegation', 'site', 'customer'] as const;
        const targetIndex = levels.indexOf(level);
        return { breadcrumb: state.breadcrumb.slice(0, targetIndex + 1) };
      }),
      clearBreadcrumb: () => set({ breadcrumb: [{ level: 'national', id: 'national', label: 'Tunisia' }] }),
      
      // Drawer
      drawer: defaultDrawerState,
      openDrawer: (type, data, previousData) => set({ 
        drawer: { isOpen: true, type, data, previousData: previousData || null } 
      }),
      closeDrawer: () => set({ drawer: defaultDrawerState }),
      setDrawerComparison: (previousData) => set(state => ({ 
        drawer: { ...state.drawer, previousData } 
      })),
      
      // Comparison
      comparison: defaultComparisonState,
      toggleComparison: () => set(state => ({ 
        comparison: { ...state.comparison, enabled: !state.comparison.enabled } 
      })),
      setComparisonMode: (mode) => set(state => ({ 
        comparison: { ...state.comparison, mode } 
      })),
      setComparisonZoneA: (zone) => set(state => ({ 
        comparison: { ...state.comparison, zoneA: zone } 
      })),
      setComparisonZoneB: (zone) => set(state => ({ 
        comparison: { ...state.comparison, zoneB: zone } 
      })),
      setComparisonPeriodA: (period) => set(state => ({ 
        comparison: { ...state.comparison, periodA: period } 
      })),
      setComparisonPeriodB: (period) => set(state => ({ 
        comparison: { ...state.comparison, periodB: period } 
      })),
      clearComparison: () => set({ comparison: defaultComparisonState }),
      
      // Data
      governorateMetrics: [],
      delegationMetrics: [],
      siteMetrics: [],
      customerMetrics: [],
      prioritizedActions: [],
      usageKPIs: [],
      matrixCells: [],
      networkTrend: [],
      predictiveKPIs: [],
      
      setData: (data) => set({
        governorateMetrics: data.governorateMetrics || [],
        delegationMetrics: data.delegationMetrics || [],
        siteMetrics: data.siteMetrics || [],
        customerMetrics: data.customerMetrics || [],
        prioritizedActions: data.prioritizedActions || [],
        usageKPIs: data.usageKPIs || [],
        matrixCells: data.matrixCells || [],
        networkTrend: data.networkTrend || [],
        predictiveKPIs: data.predictiveKPIs || [],
      }),
      
      // Loading
      isLoading: false,
      setIsLoading: (loading) => set({ isLoading: loading }),
      
      // Search
      searchQuery: '',
      setSearchQuery: (query) => set({ searchQuery: query }),
      
      // UI
      sidebarOpen: true,
      toggleSidebar: () => set(state => ({ sidebarOpen: !state.sidebarOpen })),
      setSidebarOpen: (open) => set({ sidebarOpen: open }),
    }),
    {
      name: 'cx-pulse-store',
      partialize: (state) => ({
        filters: state.filters,
        selectedMapLayer: state.selectedMapLayer,
        mapZoom: state.mapZoom,
        mapCenter: state.mapCenter,
        sidebarOpen: state.sidebarOpen,
      }),
    }
  )
);

// =============================================================================
// SELECTORS
// =============================================================================

export const useFilters = () => useAppStore(state => state.filters);
export const useMapLayer = () => useAppStore(state => state.selectedMapLayer);
export const useBreadcrumb = () => useAppStore(state => state.breadcrumb);
export const useDrawer = () => useAppStore(state => state.drawer);
export const useComparison = () => useAppStore(state => state.comparison);
export const useSearchQuery = () => useAppStore(state => state.searchQuery);
export const useIsLoading = () => useAppStore(state => state.isLoading);
export const useSidebarOpen = () => useAppStore(state => state.sidebarOpen);

// Data selectors
export const useGovernorateMetrics = () => useAppStore(state => state.governorateMetrics);
export const useDelegationMetrics = () => useAppStore(state => state.delegationMetrics);
export const useSiteMetrics = () => useAppStore(state => state.siteMetrics);
export const useCustomerMetrics = () => useAppStore(state => state.customerMetrics);
export const usePrioritizedActions = () => useAppStore(state => state.prioritizedActions);
export const useUsageKPIs = () => useAppStore(state => state.usageKPIs);
export const useMatrixCells = () => useAppStore(state => state.matrixCells);
export const useNetworkTrend = () => useAppStore(state => state.networkTrend);
export const usePredictiveKPIs = () => useAppStore(state => state.predictiveKPIs);