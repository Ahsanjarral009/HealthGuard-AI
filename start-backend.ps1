param([int]$Port = 8000)
$ErrorActionPreference = 'Stop'
$backendPath = Join-Path $PSScriptRoot 'Backend'
$pythonPath = Join-Path $backendPath '.venv/Scripts/python.exe'
if (-not (Test-Path $pythonPath)) {
    throw 'Create Backend/.venv with Python 3.12 and install Backend/requirements.txt first. See README.md.'
}
Push-Location $backendPath
try {
    & $pythonPath -m uvicorn fastapi_app:app --host 0.0.0.0 --port $Port
    if ($LASTEXITCODE -ne 0) { throw "Backend exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
