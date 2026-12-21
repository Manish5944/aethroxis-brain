# Aethroxis Brain - start local model server(s) + FastAPI backend
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\start.ps1 [-NoEmbedder] [-ModelFile <path>]
param(
    [switch]$NoEmbedder,
    [string]$ModelFile = ""
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$RunDir = Join-Path $Root ".run"
$LogDir = Join-Path $RunDir "logs"
New-Item -ItemType Directory -Force -Path $RunDir, $LogDir | Out-Null

# ---- load .env (only fills variables that are not already set) ----
$envFile = Join-Path $Root ".env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') {
            $k = $Matches[1]
            $v = $Matches[2].Trim().Trim('"').Trim("'")
            if ($v -and -not [Environment]::GetEnvironmentVariable($k, "Process")) {
                [Environment]::SetEnvironmentVariable($k, $v, "Process")
            }
        }
    }
}

function Test-Port([int]$Port) {
    $c = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return [bool]$c
}

function Wait-Http([string]$Url, [int]$TimeoutSeconds, [string]$Label) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3
            if ($r.StatusCode -eq 200) { return $true }
        } catch { }
        Start-Sleep -Milliseconds 800
    }
    return $false
}

function Stop-ByPidFile([string]$File) {
    if (Test-Path $File) {
        $procId = (Get-Content $File -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($procId) {
            Stop-Process -Id ([int]$procId) -Force -ErrorAction SilentlyContinue
            Start-Sleep -Milliseconds 500
        }
        Remove-Item $File -Force -ErrorAction SilentlyContinue
    }
}

$LlamaDir = Join-Path $Root "infrastructure\llama"
$ModelDir = Join-Path $Root "infrastructure\models"
$ServerExe = Join-Path $LlamaDir "llama-server.exe"

# ---- locate model file ----
if (-not $ModelFile) {
    foreach ($candidate in @(
        (Join-Path $ModelDir "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
        (Join-Path $ModelDir "qwen2.5-0.5b-instruct-q4_k_m.gguf")
    )) {
        if (Test-Path $candidate) { $ModelFile = $candidate; break }
    }
}
if (-not $ModelFile -or -not (Test-Path $ModelFile)) {
    throw "No model file found. Run: powershell -ExecutionPolicy Bypass -File scripts\setup-model.ps1"
}

# ---- 1. llama-server (chat) on 8080 ----
$llmPort = 8080
if ($env:LLM_BASE_URL) {
    try { $llmPort = ([uri]$env:LLM_BASE_URL).Port } catch { }
}
if (Test-Port $llmPort) {
    Write-Host "[skip] llama-server already listening on port $llmPort"
} else {
    if (-not (Test-Path $ServerExe)) { throw "llama-server.exe not found at $ServerExe. Run scripts\setup-model.ps1" }
    Write-Host "[start] llama-server with $(Split-Path -Leaf $ModelFile) on port $llmPort ..."
    $threads = [Math]::Max(2, [Environment]::ProcessorCount)
    $llamaArgs = @(
        "-m", $ModelFile,
        "--host", "127.0.0.1",
        "--port", "$llmPort",
        "-c", "4096",
        "-t", "$threads",
        "--alias", "local-model",
        "--no-warmup"
    )
    $p = Start-Process -FilePath $ServerExe -ArgumentList $llamaArgs -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "llama-server.out.log") `
        -RedirectStandardError (Join-Path $LogDir "llama-server.err.log")
    Set-Content -Path (Join-Path $RunDir "llama.pid") -Value $p.Id -Encoding ascii
    if (-not (Wait-Http "http://127.0.0.1:$llmPort/health" 240 "llama-server")) {
        Write-Host "llama-server did not become ready in time. See .run\logs\llama-server.err.log" -ForegroundColor Red
        Get-Content (Join-Path $LogDir "llama-server.err.log") -Tail 20 -ErrorAction SilentlyContinue
        throw "llama-server failed to start."
    }
    Write-Host "[ok] llama-server ready on http://127.0.0.1:$llmPort"
    if (-not $env:LLM_MODEL) { $env:LLM_MODEL = "local-model" }
}

# ---- 2. optional embedding server on 8081 ----
$embedPort = 8081
if ($env:EMBED_BASE_URL) {
    try { $embedPort = ([uri]$env:EMBED_BASE_URL).Port } catch { }
}
$embedFiles = @(
    (Join-Path $ModelDir "multilingual-e5-small-q8_0.gguf"),
    (Join-Path $ModelDir "multilingual-e5-small-q4_k_m.gguf")
)
$embedFile = $embedFiles | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $NoEmbedder -and $embedFile -and -not (Test-Port $embedPort) -and (Test-Path $ServerExe)) {
    Write-Host "[start] embedding server with $(Split-Path -Leaf $embedFile) on port $embedPort ..."
    $embedArgs = @(
        "-m", $embedFile,
        "--host", "127.0.0.1",
        "--port", "$embedPort",
        "--embeddings",
        "--pooling", "mean",
        "-c", "512",
        "-t", "2",
        "--alias", $env:EMBED_MODEL
    )
    if (-not $env:EMBED_MODEL) { $embedArgs = $embedArgs[0..($embedArgs.Count-2)] + @("multilingual-e5-small") }
    $ep = Start-Process -FilePath $ServerExe -ArgumentList $embedArgs -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "embed-server.out.log") `
        -RedirectStandardError (Join-Path $LogDir "embed-server.err.log")
    Set-Content -Path (Join-Path $RunDir "embed.pid") -Value $ep.Id -Encoding ascii
    if (Wait-Http "http://127.0.0.1:$embedPort/health" 120 "embed-server") {
        Write-Host "[ok] embedding server ready on http://127.0.0.1:$embedPort"
    } else {
        Write-Host "[warn] embedding server not ready; API will use lexical fallback embedder." -ForegroundColor Yellow
    }
} elseif ($embedFile) {
    Write-Host "[skip] embedding server (already running or disabled)"
} else {
    Write-Host "[info] no embedding model installed - lexical fallback embedder will be used."
}

# ---- 3. FastAPI backend on 8000 ----
$apiPort = 8000
if ($env:API_PORT) { $apiPort = [int]$env:API_PORT }
if (Test-Port $apiPort) {
    Write-Host "[skip] API already listening on port $apiPort"
} else {
    Write-Host "[start] FastAPI (uvicorn) on port $apiPort ..."
    $apiArgs = @("-m", "uvicorn", "apps.api.main:app", "--host", "127.0.0.1", "--port", "$apiPort")
    $ap = Start-Process -FilePath "python" -ArgumentList $apiArgs -PassThru -WindowStyle Hidden -WorkingDirectory $Root `
        -RedirectStandardOutput (Join-Path $LogDir "api.out.log") `
        -RedirectStandardError (Join-Path $LogDir "api.err.log")
    Set-Content -Path (Join-Path $RunDir "api.pid") -Value $ap.Id -Encoding ascii
    if (-not (Wait-Http "http://127.0.0.1:$apiPort/api/v1/live" 90 "api")) {
        Write-Host "API did not become ready. See .run\logs\api.err.log" -ForegroundColor Red
        Get-Content (Join-Path $LogDir "api.err.log") -Tail 25 -ErrorAction SilentlyContinue
        throw "API failed to start."
    }
    Write-Host "[ok] API ready on http://127.0.0.1:$apiPort"
}

Write-Host ""
Write-Host "Aethroxis Brain is running." -ForegroundColor Green
Write-Host "  UI:        http://127.0.0.1:$apiPort/"
Write-Host "  API docs:  http://127.0.0.1:$apiPort/api/docs"
Write-Host "  Health:    http://127.0.0.1:$apiPort/api/v1/health"
Write-Host "  Logs:      $LogDir"
Write-Host "  Stop with: powershell -ExecutionPolicy Bypass -File scripts\stop.ps1"
