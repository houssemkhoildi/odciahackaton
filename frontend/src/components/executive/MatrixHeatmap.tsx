/**
 * CX Pulse 2026 - Product Line x Usage Matrix Heatmap
 */

import { Badge } from '@/components/ui/Badge';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card';
import { MatrixCell, ProductLine, UsageType, getRatingColor } from '@/types';
import { cn, formatNumber } from '@/lib/utils';

const PRODUCT_LINES: ProductLine[] = ['Mobile Prepaid', 'Mobile Hybrid', 'Maxbox'];
const USAGES: UsageType[] = ['Voice', 'Data', 'Streaming', 'Maxbox Access'];

interface MatrixHeatmapProps {
  cells: MatrixCell[];
  isLoading?: boolean;
}

export function MatrixHeatmap({ cells, isLoading }: MatrixHeatmapProps) {
  // Create lookup map
  const cellMap = new Map<string, MatrixCell>();
  cells.forEach(cell => {
    cellMap.set(`${cell.productLine}|${cell.usage}`, cell);
  });

  const getCell = (productLine: ProductLine, usage: UsageType): MatrixCell | null => {
    return cellMap.get(`${productLine}|${usage}`) || null;
  };

  const getColor = (score: number | null) => {
    if (score === null) return '#f3f4f6'; // grey for n.e.
    if (score >= 90) return '#d1fae5';
    if (score >= 80) return '#dcfce7';
    if (score >= 65) return '#fef3c7';
    if (score >= 50) return '#fed7aa';
    return '#fee2e2';
  };

  const getTextColor = (score: number | null) => {
    if (score === null) return '#9ca3af';
    if (score >= 80) return '#166534';
    if (score >= 65) return '#854d0e';
    return '#991b1b';
  };

  if (isLoading) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Product Line × Usage Matrix</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="overflow-x-auto">
            <table className="w-full">
              <thead>
                <tr>
                  <th className="w-32"></th>
                  {USAGES.map(() => <th className="w-32"></th>)}
                </tr>
              </thead>
              <tbody>
                {PRODUCT_LINES.map(() => (
                  <tr key={Math.random()}>
                    <td className="h-20"></td>
                    {USAGES.map(() => <td><div className="h-16 bg-gray-200 animate-pulse rounded" /></td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Product Line × Usage Matrix</CardTitle>
        <div className="text-sm text-gray-500 mt-1">
          Scores /100 • Grey = Not Evaluated (n.e.) • Hover for details
        </div>
      </CardHeader>
      <CardContent>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse" role="table">
            <thead>
              <tr className="border-b border-gray-200">
                <th className="w-32 text-left py-2 px-3 text-xs font-medium text-gray-500 uppercase tracking-wide">
                  Product Line \ Usage
                </th>
                {USAGES.map(usage => (
                  <th key={usage} className="w-32 text-center py-2 px-2 text-xs font-medium text-gray-500 uppercase tracking-wide">
                    {usage}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {PRODUCT_LINES.map(productLine => (
                <tr key={productLine} className="border-b border-gray-100 hover:bg-gray-50">
                  <th className="w-32 text-left py-3 px-3 text-sm font-medium text-gray-900 sticky left-0 bg-white z-10">
                    {productLine}
                  </th>
                  {USAGES.map(usage => {
                    const cell = getCell(productLine, usage);
                    const score = cell?.score ?? null;
                    const rating = cell?.rating || 'Not Evaluated';
                    const customerCount = cell?.customerCount || 0;
                    const bgColor = getColor(score);
                    const textColor = getTextColor(score);

                    return (
                      <td 
                        key={usage} 
                        className="w-32 h-20 relative"
                        style={{ backgroundColor: bgColor }}
                      >
                        <div 
                          className="absolute inset-0 flex flex-col items-center justify-center p-2"
                          style={{ color: textColor }}
                        >
                          <div className="text-2xl font-bold" style={{ color: textColor }}>
                            {score === null ? 'n.e.' : formatNumber(score)}
                          </div>
                          <Badge 
                            variant="rating" 
                            rating={rating} 
                            size="sm"
                            className="mt-1"
                          />
                          {customerCount > 0 && (
                            <div className="text-xs mt-1 opacity-70">
                              {customerCount.toLocaleString()} customers
                            </div>
                          )}
                        </div>
                        {/* Tooltip on hover */}
                        <div className="absolute bottom-full left-1/2 -translate-x-1/2 mb-2 px-3 py-2 bg-gray-900 text-white text-xs rounded shadow-lg opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none whitespace-nowrap z-10">
                          <div className="font-medium">{productLine} × {usage}</div>
                          <div>Score: {score === null ? 'n.e.' : formatNumber(score)}</div>
                          <div>Rating: {rating}</div>
                          <div>Customers: {customerCount.toLocaleString()}</div>
                        </div>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Legend */}
        <div className="mt-4 flex flex-wrap gap-4 text-sm">
          <div className="flex items-center gap-2">
            <span className="text-gray-500">Legend:</span>
            <div className="flex items-center gap-1">
              <div className="w-4 h-4 rounded" style={{ backgroundColor: '#d1fae5' }} />
              <span className="text-xs text-gray-600">≥80</span>
            </div>
            <div className="flex items-center gap-1">
              <div className="w-4 h-4 rounded" style={{ backgroundColor: '#fef3c7' }} />
              <span className="text-xs text-gray-600">65-80</span>
            </div>
            <div className="flex items-center gap-1">
              <div className="w-4 h-4 rounded" style={{ backgroundColor: '#fed7aa' }} />
              <span className="text-xs text-gray-600">50-65</span>
            </div>
            <div className="flex items-center gap-1">
              <div className="w-4 h-4 rounded" style={{ backgroundColor: '#fee2e2' }} />
              <span className="text-xs text-gray-600"><50</span>
            </div>
            <div className="flex items-center gap-1">
              <div className="w-4 h-4 rounded bg-gray-200 border" />
              <span className="text-xs text-gray-400">n.e.</span>
            </div>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}