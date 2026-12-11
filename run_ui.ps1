# Launch Agent Composer web UI (Windows).
# Usage:  .\run_ui.ps1
# URL:    http://127.0.0.1:8765/

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
  Write-Host "Creating .venv ..."
  py -3 -m venv .venv
}

Write-Host "Ensuring package is installed into .venv ..."
& $venvPython -m pip install -e ".[dev]" -q

Write-Host "Starting UI at http://127.0.0.1:8765/"
& $venvPython -m agent_composer.web @args
