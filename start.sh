#!/bin/bash
# VrukshaVed — Start Script
# ════════════════════════════════════════════════════════════

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║          VrukshaVed — Ayurvedic Plant Intelligence        ║"
echo "║                    🌿 वृक्षवेद 🌿                          ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.9+"
    exit 1
fi

PYTHON=$(command -v python3)
echo "✅ Python: $($PYTHON --version)"

# Check model file
MODEL_FILE="./model/leaf80_best_convnext_small.pth"
if [ -f "$MODEL_FILE" ]; then
    SIZE=$(du -sh "$MODEL_FILE" | cut -f1)
    echo "✅ Model file found ($SIZE)"
else
    echo "⚠️  Model file NOT found at $MODEL_FILE"
    echo "   Place leaf80_best_convnext_small.pth in the model/ folder."
    echo "   Server will start in DEMO mode (random predictions)."
fi

echo ""
echo "📦 Installing dependencies..."
$PYTHON -m pip install -r requirements.txt -q

echo ""
echo "🚀 Starting VrukshaVed on http://localhost:8000"
echo "   Press Ctrl+C to stop."
echo ""

$PYTHON -m uvicorn app:app --host 0.0.0.0 --port 8000
