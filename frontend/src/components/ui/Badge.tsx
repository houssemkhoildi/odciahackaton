/**
 * CX Pulse 2026 - Badge Component
 */

import { forwardRef, HTMLAttributes } from 'react';
import { cn } from '@/lib/utils';
import { Rating, getRatingColor } from '@/types';

interface BadgeProps extends HTMLAttributes<HTMLSpanElement> {
  variant?: 'default' | 'success' | 'warning' | 'danger' | 'info' | 'neutral' | 'rating';
  size?: 'sm' | 'md' | 'lg';
  dot?: boolean;
  rating?: Rating;
}

export const Badge = forwardRef<HTMLSpanElement, BadgeProps>(
  ({ className, variant = 'default', size = 'md', dot, rating, children, ...props }, ref) => {
    const variants = {
      default: 'bg-gray-100 text-gray-700',
      success: 'bg-green-100 text-green-700',
      warning: 'bg-amber-100 text-amber-700',
      danger: 'bg-red-100 text-red-700',
      info: 'bg-blue-100 text-blue-700',
      neutral: 'bg-gray-100 text-gray-600',
      rating: 'font-medium',
    };
    
    const sizes = {
      sm: 'px-2 py-0.5 text-xs',
      md: 'px-2.5 py-1 text-xs',
      lg: 'px-3 py-1 text-sm',
    };
    
    let bgColor = '';
    let textColor = '';
    
    if (variant === 'rating' && rating) {
      bgColor = `${getRatingColor(rating)}20`; // 20% opacity
      textColor = getRatingColor(rating);
    }
    
    return (
      <span
        ref={ref}
        className={cn(
          'inline-flex items-center gap-1.5 rounded-full font-medium',
          variants[variant],
          sizes[size],
          className
        )}
        style={{ backgroundColor: bgColor || undefined, color: textColor || undefined }}
        {...props}
      >
        {dot && variant !== 'rating' && (
          <span className={cn('w-1.5 h-1.5 rounded-full', {
            'bg-gray-400': variant === 'default' || variant === 'neutral',
            'bg-green-500': variant === 'success',
            'bg-amber-500': variant === 'warning',
            'bg-red-500': variant === 'danger',
            'bg-blue-500': variant === 'info',
          })} />
        )}
        {variant === 'rating' && rating && (
          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: getRatingColor(rating) }} />
        )}
        {children}
      </span>
    );
  }
);

Badge.displayName = 'Badge';