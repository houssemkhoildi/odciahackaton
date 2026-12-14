#!/bin/bash
# CX Pulse 2026 - Pipeline Execution Script

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "═══════════════════════════════════════"
echo "  CX PULSE 2026 - CALCULATION ENGINE"
echo "═══════════════════════════════════════"
echo "Project: $PROJECT_DIR"
echo "Date: $(date)"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 not found"
    exit 1
fi

echo "Python: $(python3 --version)"

# Check/install dependencies
if [ -f "requirements.txt" ]; then
    echo ""
    echo "Installing dependencies..."
    pip install -q -r requirements.txt
fi

# Create data directories
mkdir -p data/raw data/processed data/output logs

# Run pipeline
echo ""
echo "Starting pipeline..."
echo "═══════════════════════════════════════"

python3 main.py "$@"

EXIT_CODE=$?

echo ""
echo "═══════════════════════════════════════"
if [ $EXIT_CODE -eq 0 ]; then
    echo "  PIPELINE COMPLETED SUCCESSFULLY"
else
    echo "  PIPELINE FAILED (exit code: $EXIT_CODE)"
fi
echo "═══════════════════════════════════════"
echo "Results in: $PROJECT_DIR/data/output"
echo "Logs in: $PROJECT_DIR/logs"
echo ""

exit $EXIT_CODE