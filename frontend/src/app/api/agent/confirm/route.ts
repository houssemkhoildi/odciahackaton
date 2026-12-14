/**
 * CX Pulse 2026 - Frontend API Route for Agent Confirmations
 * Proxies confirmation requests to the backend agent service
 */

import { NextRequest, NextResponse } from 'next/server';

const AGENT_BACKEND_URL = process.env.AGENT_BACKEND_URL || 'http://localhost:8000';

export async function POST(request: NextRequest) {
  try {
    const body = await request.json();
    
    // Validate required fields
    if (!body.export_id && !body.action_id) {
      return NextResponse.json(
        { error: 'Must provide export_id or action_id' },
        { status: 400 }
      );
    }
    
    // Forward to backend agent
    const response = await fetch(`${AGENT_BACKEND_URL}/confirm`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(body),
    });
    
    if (!response.ok) {
      const error = await response.text();
      return NextResponse.json(
        { error: `Agent backend error: ${error}` },
        { status: response.status }
      );
    }
    
    const data = await response.json();
    return NextResponse.json(data);
    
  } catch (error) {
    console.error('Agent confirm proxy error:', error);
    return NextResponse.json(
      { error: 'Failed to connect to agent backend' },
      { status: 500 }
    );
  }
}