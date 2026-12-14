/**
 * CX Pulse 2026 - Main Layout with Tabs and AI Agent Chat
 */

'use client';

import { useState, useEffect } from 'react';
import { LayoutDashboard, Map, Settings, Bell, HelpCircle, ChevronDown, Menu, X, Sun, Moon, Bot } from 'lucide-react';
import { useAppStore } from '@/store';
import { Button } from '@/components/ui/Button';
import { FilterBar } from '@/components/FilterBar';
import { ExecutiveView } from '@/components/executive/ExecutiveView';
import { MapTab } from '@/components/map/MapTab';
import { ChatAgent } from '@/components/ChatAgent';
import { cn } from '@/lib/utils';

type Tab = 'executive' | 'map';

const TABS: { id: Tab; label: string; icon: React.ReactNode }[] = [
  { id: 'executive', label: 'Executive View', icon: <LayoutDashboard className="w-5 h-5" /> },
  { id: 'map', label: 'Interactive Map', icon: <Map className="w-5 h-5" /> },
];

export function AppLayout() {
  const [activeTab, setActiveTab] = useState<Tab>('executive');
  const [sidebarOpen, setSidebarOpen] = useAppStore(state => state.sidebarOpen);
  const toggleSidebar = useAppStore(state => state.toggleSidebar);
  const isLoading = useAppStore(state => state.isLoading);
  
  const [showUserMenu, setShowUserMenu] = useState(false);
  const [showNotifications, setShowNotifications] = useState(false);
  const [showAgent, setShowAgent] = useState(true);

  // Handle UI actions from agent
  useEffect(() => {
    const handleUIAction = (event: CustomEvent) => {
      const actions = event.detail;
      if (!actions || !Array.isArray(actions)) return;
      
      actions.forEach((action: any) => {
        switch (action.type) {
          case 'filter_map':
            // Apply filters to store
            const { useAppStore } = require('@/store');
            const { setFilters } = useAppStore.getState();
            if (action.filters) {
              setFilters(action.filters);
            }
            if (action.zoom) {
              // Could update map center/zoom here
            }
            if (action.map_layer) {
              useAppStore.getState().setSelectedMapLayer(action.map_layer);
            }
            break;
          case 'zone_diagnostics':
            // Could open drawer with zone data
            break;
          case 'client_churn':
            // Could open drawer with client data
            break;
          case 'export_complete':
            // Handle download
            break;
          case 'action_created':
            // Refresh action table
            break;
        }
      });
      
      window.addEventListener('cx-pulse-ui-action', handleUIAction as EventListener);
      return () => window.removeEventListener('cx-pulse-ui-action', handleUIAction as EventListener);
    }, []);

  return (
    <div className="min-h-screen bg-gray-50 flex flex-col">
      {/* Top Navigation Bar */}
      <header className="sticky top-0 z-30 bg-white border-b border-gray-200 shadow-sm">
        <div className="max-w-full mx-auto px-4">
          <div className="flex items-center justify-between h-16">
            {/* Left: Logo & Title */}
            <div className="flex items-center gap-4">
              <button 
                onClick={toggleSidebar}
                className="lg:hidden p-2 text-gray-500 hover:text-gray-700 hover:bg-gray-100 rounded"
                aria-label="Toggle sidebar"
              >
                <Menu className="w-6 h-6" />
              </button>
              <div className="flex items-center gap-3">
                <div className="w-8 h-8 bg-primary-600 rounded-lg flex items-center justify-center">
                  <span className="text-white font-bold text-lg">CX</span>
                </div>
                <div>
                  <h1 className="text-xl font-bold text-gray-900">CX Pulse 2026</h1>
                  <p className="text-xs text-gray-500">Orange Tunisia</p>
                </div>
              </div>
            </div>

            {/* Center: Tab Navigation */}
            <nav className="hidden md:flex items-center gap-1 bg-gray-50 rounded-lg p-1" aria-label="Main tabs">
              {TABS.map(tab => (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={cn(
                    'flex items-center gap-2 px-4 py-2 rounded-md text-sm font-medium transition-all',
                    activeTab === tab.id
                      ? 'bg-white text-primary-600 shadow-sm'
                      : 'text-gray-600 hover:text-gray-900 hover:bg-white'
                  )}
                  aria-current={activeTab === tab.id ? 'page' : undefined}
                >
                  {tab.icon}
                  {tab.label}
                </button>
              ))}
            </nav>

            {/* Right: Actions */}
            <div className="flex items-center gap-2">
              {/* AI Agent Toggle */}
              <Button
                variant={showAgent ? 'primary' : 'outline'}
                size="sm"
                onClick={() => setShowAgent(!showAgent)}
                className="hidden sm:flex items-center gap-2"
                aria-label={showAgent ? 'Hide AI Agent' : 'Show AI Agent'}
              >
                <Bot className="w-4 h-4" />
                <span>AI Agent</span>
              </Button>

              {/* Loading Indicator */}
              {isLoading && (
                <div className="flex items-center gap-2 text-sm text-gray-500">
                  <div className="w-4 h-4 border-2 border-primary-600 border-t-transparent rounded-full animate-spin" />
                  <span>Loading...</span>
                </div>
              )}

              {/* Notifications */}
              <button
                onClick={() => setShowNotifications(!showNotifications)}
                className="relative p-2 text-gray-500 hover:text-gray-700 hover:bg-gray-100 rounded-lg"
                aria-label="Notifications"
              >
                <Bell className="w-5 h-5" />
                <span className="absolute top-1 right-1 w-2 h-2 bg-red-500 rounded-full" />
              </button>

              {/* Theme Toggle */}
              <button
                className="p-2 text-gray-500 hover:text-gray-700 hover:bg-gray-100 rounded-lg"
                aria-label="Toggle theme"
              >
                <Sun className="w-5 h-5" />
              </button>

              {/* User Menu */}
              <div className="relative">
                <button
                  onClick={() => setShowUserMenu(!showUserMenu)}
                  className="flex items-center gap-2 p-2 text-gray-500 hover:text-gray-700 hover:bg-gray-100 rounded-lg"
                  aria-label="User menu"
                >
                  <div className="w-8 h-8 bg-primary-100 rounded-full flex items-center justify-center">
                    <span className="text-primary-700 text-sm font-medium">DT</span>
                  </div>
                  <span className="hidden sm:block text-sm font-medium text-gray-700">Data Team</span>
                  <ChevronDown className="w-4 h-4" />
                </button>
                
                {showUserMenu && (
                  <div className="absolute right-0 mt-2 w-48 bg-white rounded-lg shadow-lg border border-gray-200 py-1 z-50">
                    <div className="px-4 py-2 border-b border-gray-100">
                      <p className="text-sm font-medium text-gray-900">Data Team</p>
                      <p className="text-xs text-gray-500">data.team@orange.tn</p>
                    </div>
                    <button className="w-full px-4 py-2 text-left text-sm text-gray-700 hover:bg-gray-100">
                      <Settings className="w-4 h-4 inline mr-2" /> Settings
                    </button>
                    <button className="w-full px-4 py-2 text-left text-sm text-gray-700 hover:bg-gray-100">
                      <HelpCircle className="w-4 h-4 inline mr-2" /> Help & Docs
                    </button>
                    <hr className="my-1 border-gray-100" />
                    <button className="w-full px-4 py-2 text-left text-sm text-red-600 hover:bg-gray-100">
                      Sign out
                    </button>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Mobile Tab Navigation */}
        <div className="md:hidden border-t border-gray-200">
          <div className="flex overflow-x-auto px-2 py-2 gap-1" role="tablist">
            {TABS.map(tab => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={cn(
                  'flex items-center gap-2 px-3 py-2 rounded-md text-sm font-medium whitespace-nowrap transition-all',
                  activeTab === tab.id
                    ? 'bg-primary-100 text-primary-700'
                    : 'text-gray-600 hover:text-gray-900'
                )}
                role="tab"
                aria-selected={activeTab === tab.id}
              >
                {tab.icon}
                {tab.label}
              </button>
            ))}
          </div>
        </div>
      </header>

      {/* Filter Bar */}
      <FilterBar />

      {/* Main Content Area */}
      <div className="flex-1 flex relative">
        {/* Main Content */}
        <main className={cn(
          "flex-1 max-w-full mx-auto w-full px-4 lg:px-6 py-6 transition-all duration-300",
          showAgent ? 'pr-96 lg:pr-[400px]' : ''
        )}>
          {activeTab === 'executive' && <ExecutiveView />}
          {activeTab === 'map' && <MapTab />}
        </main>

        {/* AI Agent Chat Panel */}
        {showAgent && (
          <div className="fixed right-0 top-0 bottom-16 z-40 transition-all duration-300">
            <ChatAgent />
          </div>
        )}

        {/* Agent Toggle Button (when hidden) */}
        {!showAgent && (
          <button
            onClick={() => setShowAgent(true)}
            className="fixed bottom-6 right-6 z-40 p-3 bg-primary-600 text-white rounded-full shadow-xl hover:bg-primary-700 transition-all"
            aria-label="Show AI Agent"
          >
            <Bot className="w-6 h-6" />
          </button>
        )}
      </div>

      {/* Notifications Dropdown */}
      {showNotifications && (
        <div className="fixed top-20 right-4 z-40 w-80 bg-white rounded-lg shadow-xl border border-gray-200">
          <div className="p-4 border-b border-gray-200 flex items-center justify-between">
            <h3 className="font-semibold text-gray-900">Notifications</h3>
            <button onClick={() => setShowNotifications(false)} className="text-gray-400 hover:text-gray-600">
              <X className="w-5 h-5" />
            </button>
          </div>
          <div className="max-h-96 overflow-y-auto">
            <div className="p-4 text-center text-gray-500 text-sm">No new notifications</div>
          </div>
        </div>
      )}
    </div>
  );
}