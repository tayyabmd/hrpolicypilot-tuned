# PolicyPilot — Windows PowerShell setup script.
$ErrorActionPreference = "Stop"

Write-Host "==> Creating virtual environment in .venv"
python -m venv .venv

Write-Host "==> Activating virtual environment"
& ".venv\Scripts\Activate.ps1"

Write-Host "==> Upgrading pip"
python -m pip install --upgrade pip

Write-Host "==> Installing PolicyPilot with dev extras"
pip install -e ".[dev]"

if (-not (Test-Path ".env")) {
    Write-Host "==> Copying .env.example -> .env (edit before first run)"
    Copy-Item ".env.example" ".env"
}

New-Item -ItemType Directory -Force -Path "logs" | Out-Null
New-Item -ItemType Directory -Force -Path "chroma_db" | Out-Null

Write-Host @"

PolicyPilot is installed.

Next steps:
  1. Edit .env (set LM_STUDIO_MODEL, ADMIN_PASSWORD, API_KEY).
  2. Start LM Studio on localhost:1234 with a model loaded.
  3. Seed sample policies:
       python scripts\seed_sample_data.py
  4. Run the API:
       uvicorn apps.api:app --reload
  5. Run the UI in another terminal:
       streamlit run apps\streamlit_app.py
"@
