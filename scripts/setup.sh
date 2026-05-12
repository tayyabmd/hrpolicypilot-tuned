#!/usr/bin/env bash
# PolicyPilot — Linux/macOS setup script.
set -euo pipefail

PYTHON="${PYTHON:-python3}"

echo "==> Creating virtual environment in .venv"
"$PYTHON" -m venv .venv

# shellcheck disable=SC1091
source .venv/bin/activate

echo "==> Upgrading pip"
pip install --upgrade pip

echo "==> Installing PolicyPilot with dev extras"
pip install -e ".[dev]"

if [ ! -f ".env" ]; then
  echo "==> Copying .env.example -> .env (edit before first run)"
  cp .env.example .env
fi

mkdir -p logs chroma_db

cat <<'EOF'

PolicyPilot is installed.

Next steps:
  1. Edit .env (set LM_STUDIO_MODEL, ADMIN_PASSWORD, API_KEY).
  2. Start LM Studio on localhost:1234 with a model loaded.
  3. Seed sample policies:
       python scripts/seed_sample_data.py
  4. Run the API:
       uvicorn apps.api:app --reload
  5. Run the UI in another terminal:
       streamlit run apps/streamlit_app.py
EOF
