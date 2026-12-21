# Aethroxis Brain - Windows one-time installer / environment check
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\install.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -CheckOnly
#   powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -SkipDeps
#
# Reports Python, RAM, CPU, GPU, disks and port usage. Directories can be
# redirected with DATA_DIR / DOCUMENTS_ROOT / MODELS_DIR / LLAMA_DIR.
param(
    [switch]$CheckOnly,
    [switch]$SkipDeps
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$envFile = Join-Path $Root ".env"
if (Test-Path $envFile) {
    Get-Content $envFile -Encoding UTF8 | ForEach-Object {
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') {
            $k = $Matches[1]
            $v = $Matches[2].Trim().Trim('"').Trim("'")
            if ($v -and -not [Environment]::GetEnvironmentVariable($k, "Process")) {
                [Environment]::SetEnvironmentVariable($k, $v, "Process")
            }
        }
    }
}

Write-Host "=== Aethroxis Brain installer ===" -ForegroundColor Cyan
Write-Host "Project root: $Root"

# ---------------- environment report ----------------
Write-Host ""
Write-Host "--- environment ---"
Write-Host "OS      : $([System.Environment]::OSVersion.VersionString)"
$cpuCount = [Environment]::ProcessorCount
Write-Host "CPU     : $cpuCount logical processor(s)"
try {
    $cs = Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue
    if ($cs) {
        $ramGb = [Math]::Round($cs.TotalPhysicalMemory / 1GB, 1)
        Write-Host "RAM     : $ramGb GB"
        if ($ramGb -lt 4) { Write-Host "  [warn] less than 4 GB RAM: local models may be slow or fail to load." -ForegroundColor Yellow }
    }
} catch { }
try {
    $gpus = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name -Unique
    if ($gpus) { Write-Host "GPU     : $($gpus -join '; ')" } else { Write-Host "GPU     : none detected (CPU inference only)" }
} catch { Write-Host "GPU     : unknown" }

$driveLetter = (Split-Path -Qualifier $Root).TrimEnd(":")
try {
    $psDrive = Get-PSDrive -Name $driveLetter -ErrorAction Stop
    $freeGb = [Math]::Round($psDrive.Free / 1GB, 1)
    Write-Host "Disk $driveLetter : $freeGb GB free"
    if ($freeGb -lt 3) { Write-Host "  [warn] less than 3 GB free on $driveLetter - needed for database, vectors and model files." -ForegroundColor Yellow }
} catch { }

# ---------------- ports ----------------
function Get-UrlPort([string]$Url, [int]$Default) {
    try { return ([uri]$Url).Port } catch { return $Default }
}
$apiPort = if ($env:API_PORT) { [int]$env:API_PORT } else { 8000 }
$apiHostGui = if ($env:API_HOST) { $env:API_HOST } else { "127.0.0.1" }
if ($apiHostGui -in @("0.0.0.0", "::")) { $apiHostGui = "127.0.0.1" }
$llmPort = Get-UrlPort $env:LLM_BASE_URL 8080
$embedPort = Get-UrlPort $env:EMBED_BASE_URL 8081
foreach ($pair in @(@("API", $apiPort), @("LLM", $llmPort), @("EMBED", $embedPort))) {
    $label = $pair[0]; $port = [int]$pair[1]
    $occupied = $false
    $ownerPid = 0
    try {
        $c = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($c) { $occupied = $true; $ownerPid = [int]$c.OwningProcess }
    } catch { }
    if (-not $occupied) {
        try {
            $line = netstat -ano -p TCP 2>$null | Select-String -Pattern "^\s*TCP\s+\S+:$port\s+\S+\s+LISTENING\s+(\d+)\s*$" | Select-Object -First 1
            if ($line) {
                $occupied = $true
                $m = [regex]::Match($line.Line, 'LISTENING\s+(\d+)\s*$')
                if ($m.Success) { $ownerPid = [int]$m.Groups[1].Value }
            }
        } catch { }
    }
    if (-not $occupied) {
        try {
            $ip = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties()
            $listenerPorts = @($ip.GetActiveTcpListeners() | ForEach-Object { $_.Port })
            $listenerPorts += @($ip.GetActiveTcpConnections() | Where-Object { $_.RemoteEndPoint.Port -eq 0 } | ForEach-Object { $_.LocalEndPoint.Port })
            if ($listenerPorts -contains $port) { $occupied = $true }
        } catch { }
    }
    if ($occupied) {
        $p = if ($ownerPid -gt 0) { Get-Process -Id $ownerPid -ErrorAction SilentlyContinue } else { $null }
        $pname = if ($p) { $p.ProcessName } elseif ($ownerPid -gt 0) { "pid $ownerPid" } else { "another process (pid unavailable)" }
        Write-Host "Port $port ($label): in use by $pname"
    } else {
        Write-Host "Port $port ($label): free"
    }
}

# ---------------- Python ----------------
Write-Host ""
$PythonExe = if ($env:PYTHON_EXE) { $env:PYTHON_EXE } else { "python" }
$py = Get-Command $PythonExe -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Host "Python  : NOT FOUND ('$PythonExe')" -ForegroundColor Red
    if ($CheckOnly) { exit 1 }
    throw "Python 3.11+ is required and was not found in PATH. Install Python 3.11-3.13 and re-run, or set PYTHON_EXE."
}
$ver = & $py.Source -c "import sys; print('.'.join(map(str, sys.version_info[:3])))"
$verOk = $true
& $py.Source -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if ($LASTEXITCODE -ne 0) { $verOk = $false }
$statusText = if ($verOk) { "OK" } else { "TOO OLD - Python 3.11+ required" }
Write-Host "Python  : $ver ($($py.Source)) $statusText"
if (-not $verOk) {
    if ($CheckOnly) { exit 1 }
    throw "Python 3.11 or newer is required (found $ver)."
}

# ---------------- configurable directories ----------------
$dataDir = if ($env:DATA_DIR) { $env:DATA_DIR } else { Join-Path $Root "databases" }
$vectorDir = if ($env:VECTOR_DIR) { $env:VECTOR_DIR } else { Join-Path $dataDir "vector_database" }
$metadataDb = if ($env:METADATA_DB) { $env:METADATA_DB } else { Join-Path $dataDir "metadata.db" }
$documentsRoot = if ($env:DOCUMENTS_ROOT) { $env:DOCUMENTS_ROOT } else { Join-Path $Root "knowledge_domains" }
$modelsDir = if ($env:MODELS_DIR) { $env:MODELS_DIR } else { Join-Path $Root "infrastructure\models" }
$llamaDir = if ($env:LLAMA_DIR) { $env:LLAMA_DIR } else { Join-Path $Root "infrastructure\llama" }

if ($CheckOnly) {
    Write-Host ""
    Write-Host "CheckOnly: no files or packages were changed." -ForegroundColor Green
    Write-Host "  DATA_DIR       = $dataDir"
    Write-Host "  DOCUMENTS_ROOT = $documentsRoot"
    Write-Host "  MODELS_DIR     = $modelsDir"
    exit 0
}

# ---------------- Python dependencies ----------------
if (-not $SkipDeps) {
    Write-Host ""
    Write-Host "Installing Python dependencies from requirements.txt ..."
    & $py.Source -m pip install --disable-pip-version-check --upgrade-strategy only-if-needed -r (Join-Path $Root "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "pip install failed." }
} else {
    Write-Host "Skipping dependency install (-SkipDeps)."
}

# ---------------- runtime folders ----------------
$dirs = @(
    $dataDir, $vectorDir, (Split-Path -Parent $metadataDb),
    (Join-Path $Root "logs"), (Join-Path $Root ".run"),
    $llamaDir, $modelsDir,
    (Join-Path $documentsRoot "coding\documents"),
    (Join-Path $documentsRoot "code_editing\documents"),
    (Join-Path $documentsRoot "cybersecurity\documents")
) | Where-Object { $_ } | Select-Object -Unique
foreach ($d in $dirs) { New-Item -ItemType Directory -Force -Path $d | Out-Null }

# ---------------- .env (never overwritten) ----------------
if (-not (Test-Path $envFile)) {
    Copy-Item (Join-Path $Root ".env.example") $envFile
    Write-Host "Created .env from .env.example (edit it to add API keys / backend URLs)."
} else {
    Write-Host ".env already exists - left untouched."
}

Write-Host ""
Write-Host "Install complete." -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  1) scripts\setup-model.ps1      # download llama.cpp server + small local model (once)"
Write-Host "  2) scripts\start.ps1            # start model + API + UI"
Write-Host "  3) scripts\health-check.ps1     # verify"
Write-Host "  4) open http://${apiHostGui}:$apiPort/ in a browser"
