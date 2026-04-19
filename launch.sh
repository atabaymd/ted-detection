#!/bin/bash
# ─────────────────────────────────────────────
#  Quick Launch — TED Detector GUI
#
#  Usage:
#    chmod +x launch.sh
#    ./launch.sh
# ─────────────────────────────────────────────

cd "$(dirname "$0")"

# Check Python
PYTHON=""
if command -v python3 &> /dev/null; then
    PYTHON=python3
elif command -v python &> /dev/null; then
    PYTHON=python
else
    echo "❌ Python not found. Install Python 3.8+ first."
    exit 1
fi

echo "🔍 TED Detector — Starting..."
echo "   Using: $($PYTHON --version)"

# Check required packages
$PYTHON -c "import torch, torchvision, cv2, PIL, sklearn" 2>/dev/null
if [ $? -ne 0 ]; then
    echo ""
    echo "📦 Installing required packages..."
    pip3 install -r requirements.txt --quiet
    pip3 install Pillow --quiet
fi

echo "   Launching GUI..."
$PYTHON gui_app.py
