#!/usr/bin/env python3
"""
CX Pulse 2026 - Main Entry Point
Calculation Engine for Telecom Customer Experience Analytics

Usage:
    python main.py                    # Run full pipeline
    python main.py --modules m1 m2    # Run specific modules
    python main.py --resume           # Resume from previous state
    python main.py --list-modules     # List available modules
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.orchestrator.pipeline import main as pipeline_main

if __name__ == "__main__":
    pipeline_main()