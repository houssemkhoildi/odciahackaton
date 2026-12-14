/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  images: {
    domains: ['localhost'],
  },
  async rewrites() {
    return [
      {
        source: '/api/data/:path*',
        destination: 'http://localhost:8000/api/data/:path*',
      },
    ]
  },
}

module.exports = nextConfig