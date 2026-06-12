#!/bin/bash
# OJ Betting — Launch the WC2026 prediction Streamlit app
# Usage: bash scripts/run_app.sh
#   OR add alias to ~/.zshrc: alias oj='bash /Users/ardaturker/Desktop/OJ-Betting/scripts/run_app.sh'

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

if [ ! -d "scripts/.venv" ]; then
  echo "Virtual environment not found. Creating..."
  python3.12 -m venv scripts/.venv
  scripts/.venv/bin/pip install -q -r scripts/requirements.txt
  echo "Dependencies installed."
fi

source scripts/.venv/bin/activate

echo "⚽ Launching OJ Betting WC2026 Predictor..."
streamlit run scripts/app.py \
  --server.port 8501 \
  --server.headless false \
  --browser.gatherUsageStats false
