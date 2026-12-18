$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (!(Test-Path ".venv\Scripts\python.exe")) { throw "Run setup.ps1 first." }
if (!(Test-Path "frontend\dist\index.html")) { throw "Build frontend with npm run build first." }
Write-Host "Open http://127.0.0.1:8000"
& ".venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
