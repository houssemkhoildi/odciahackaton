/**
 * CX Pulse 2026 - Data Fetching Hooks
 */

import { useEffect, useCallback } from 'react';
import { useAppStore, useIsLoading } from '@/store';
import { mockData } from '@/data/mockDataGenerator';

const USE_MOCK = true; // Set to false when connecting to real API
const API_BASE = process.env.NEXT_PUBLIC_API_BASE || 'http://localhost:8000';

async function fetchWithTimeout(url: string, options: RequestInit = {}, timeout = 10000) {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeout);
  
  try {
    const response = await fetch(url, {
      ...options,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...options.headers,
      },
    });
    clearTimeout(id);
    
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}: ${response.statusText}`);
    }
    
    return response.json();
  } catch (error) {
    clearTimeout(id);
    throw error;
  }
}

export function useLoadMockData() {
  const setData = useAppStore(state => state.setData);
  const setIsLoading = useAppStore(state => state.setIsLoading);
  
  const loadData = useCallback(async () => {
    setIsLoading(true);
    
    try {
      if (USE_MOCK) {
        // Simulate network delay
        await new Promise(resolve => setTimeout(resolve, 500));
        setData(mockData);
      } else {
        // Real API calls
        const [governorateMetrics, delegationMetrics, siteMetrics, customerMetrics, 
              prioritizedActions, usageKPIs, matrixCells, networkTrend, predictiveKPIs] = await Promise.all([
          fetchWithTimeout(`${API_BASE}/api/data/governorate-metrics`),
          fetchWithTimeout(`${API_BASE}/api/data/delegation-metrics`),
          fetchWithTimeout(`${API_BASE}/api/data/site-metrics`),
          fetchWithTimeout(`${API_BASE}/api/data/customer-metrics`),
          fetchWithTimeout(`${API_BASE}/api/data/prioritized-actions`),
          fetchWithTimeout(`${API_BASE}/api/data/usage-kpis`),
          fetchWithTimeout(`${API_BASE}/api/data/matrix-cells`),
          fetchWithTimeout(`${API_BASE}/api/data/network-trend`),
          fetchWithTimeout(`${API_BASE}/api/data/predictive-kpis`),
        ]);
        
        setData({
          governorateMetrics,
          delegationMetrics,
          siteMetrics,
          customerMetrics,
          prioritizedActions,
          usageKPIs,
          matrixCells,
          networkTrend,
          predictiveKPIs,
        });
      }
    } catch (error) {
      console.error('Failed to load data:', error);
      // Fallback to mock data on error
      setData(mockData);
    } finally {
      setIsLoading(false);
    }
  }, [setData, setIsLoading]);
  
  useEffect(() => {
    loadData();
  }, [loadData]);
  
  return { loadData };
}

export function useFilteredData() {
  const filters = useAppStore(state => state.filters);
  const governorateMetrics = useAppStore(state => state.governorateMetrics);
  const delegationMetrics = useAppStore(state => state.delegationMetrics);
  const siteMetrics = useAppStore(state => state.siteMetrics);
  const customerMetrics = useAppStore(state => state.customerMetrics);
  const prioritizedActions = useAppStore(state => state.prioritizedActions);
  
  // Filter functions would go here based on active filters
  // For now, return all data
  return {
    governorateMetrics,
    delegationMetrics,
    siteMetrics,
    customerMetrics,
    prioritizedActions,
  };
}

export function useMapData(layer: 'qoe' | 'qos' | 'churn' | 'complaints' | 'technologies') {
  const { governorateMetrics, delegationMetrics, siteMetrics } = useFilteredData();
  
  // Return appropriate metrics based on layer
  switch (layer) {
    case 'qoe':
    case 'qos':
    case 'churn':
    case 'complaints':
      return {
        governorates: governorateMetrics,
        delegations: delegationMetrics,
        sites: siteMetrics,
      };
    case 'technologies':
      return {
        governorates: governorateMetrics,
        delegations: delegationMetrics,
        sites: siteMetrics,
      };
    default:
      return { governorates: [], delegations: [], sites: [] };
  }
}