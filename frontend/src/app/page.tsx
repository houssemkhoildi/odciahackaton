'use client';

import { useEffect } from 'react';
import { AppLayout } from '@/components/Layout';
import { useLoadMockData } from '@/hooks/useData';

export default function HomePage() {
  const { loadData } = useLoadMockData();

  useEffect(() => {
    loadData();
  }, [loadData]);

  return <AppLayout />;
}