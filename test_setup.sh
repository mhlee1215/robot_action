#!/bin/bash
# Quick setup script to verify installation

echo "Testing my_mujoco setup..."
echo ""

# Check if .venv exists
if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found"
    echo "   Run: uv sync"
    exit 1
fi

echo "✅ Virtual environment found"

# Check if packages are installed
if source .venv/bin/activate && python -c "import mujoco, dm_control, torch" 2>/dev/null; then
    echo "✅ Core packages installed (mujoco, dm_control, torch)"

    # Run simple demo
    echo ""
    echo "Running standalone demo..."
    echo "=========================="
    python examples/simple_imitation_demo.py
else
    echo "❌ Core packages not installed"
    echo "   Run: uv sync"
    exit 1
fi
