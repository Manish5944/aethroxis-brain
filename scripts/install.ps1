# Aethroxis Brain - Windows one-time installer
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\install.ps1
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "=== Aethroxis Brain installer ===" -ForegroundColor Cyan
Write-Host "Project root: $Root"

# 1. Python check
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { throw "Python 3.11+ is required and was not found in PATH." }
$ver = & python -c "import sys; print('.'.join(map(str, sys.version_info[:3])))"
Write-Host "Python: $ver ($($py.Source))"
& python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if ($LASTEXITCODE -ne 0) { throw "Python 3.11 or newer is required (found $ver)." }

# 2. Python dependencies
Write-Host "Installing Python dependencies from requirements.txt ..."
& python -m pip install --disable-pip-version-check -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed." }

# 3. Runtime folders
$dirs = @(
    "databases", "databases\vector_database", "logs", ".run",
    "infrastructure\llama", "infrastructure\models",
    "knowledge_domains\coding\documents",
    "knowledge_domains\code_editing\documents",
    "knowledge_domains\cybersecurity\documents"
)
foreach ($d in $dirs) { New-Item -ItemType Directory -Force -Path (Join-Path $Root $d) | Out-Null }

# 4. .env
$envFile = Join-Path $Root ".env"
if (-not (Test-Path $envFile)) {
    Copy-Item (Join-Path $Root ".env.example") $envFile
    Write-Host "Created .env from .env.example (edit it to add API keys)."
} else {
    Write-Host ".env already exists - left untouched."
}

# 5. Report
Write-Host ""
Write-Host "Install complete." -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  1) scripts\setup-model.ps1      # download llama.cpp server + small local model (once)"
Write-Host "  2) scripts\start.ps1            # start model + API + UI"
Write-Host "  3) scripts\health-check.ps1     # verify"
Write-Host "  4) open http://127.0.0.1:8000/ in a browser"
