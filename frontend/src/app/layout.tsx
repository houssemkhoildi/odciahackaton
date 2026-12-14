import type { Metadata } from 'next';
import { Inter } from 'next/font/google';
import './globals.css';
import { Providers } from './providers';

const inter = Inter({ subsets: ['latin'], variable: '--font-inter' });

export const metadata: Metadata = {
  title: 'CX Pulse 2026 - Orange Tunisia',
  description: 'Telecom Customer Experience Analytics Dashboard',
  keywords: ['CX', 'telecom', 'analytics', 'dashboard', 'Orange', 'Tunisia'],
  authors: [{ name: 'CX Pulse 2026 Team' }],
  openGraph: {
    title: 'CX Pulse 2026',
    description: 'Telecom Customer Experience Analytics Dashboard',
    type: 'website',
  },
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className={`${inter.variable} font-sans`}>
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
      </head>
      <body className="min-h-screen bg-gray-50">
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}