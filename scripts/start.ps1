# Aethroxis Brain - start local model server(s) + FastAPI backend
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\start.ps1 [-NoEmbedder] [-NoModel] [-ModelFile <path>]
#
# Environment:
#   LLM_BASE_URL / EMBED_BASE_URL   endpoint URLs (ports are read from them)
#   LLM_MODEL / EMBED_MODEL         aliases reported by llama-server
#   LLM_THREADS / LLM_CTX / LLM_GPU_LAYERS   llama-server tuning
#   API_HOST / API_PORT             FastAPI bind address (default 127.0.0.1:8000)
#   MODELS_DIR / LLAMA_DIR / LLAMA_SERVER_EXE / PYTHON_EXE   custom install paths
#
# Safe port handling: if a port is already used by a process that does not
# belong to this project, the script stops with an actionable error instead of
# talking to (or killing) an unrelated server.
param(
    [switch]$NoEmbedder,
    [switch]$NoModel,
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

function Test-LoopbackHost([string]$HostName) {
    if (-not $HostName) { return $true }
    $h = $HostName.Trim().ToLower()
    return ($h -in @("127.0.0.1", "localhost", "::1") -or $h.StartsWith("127."))
}

function Get-UrlPort([string]$Url, [int]$Default) {
    try { return ([uri]$Url).Port } catch { return $Default }
}

function Get-UrlHost([string]$Url, [string]$Default = "127.0.0.1") {
    try {
        $h = ([uri]$Url).Host
        if ($h) { return $h }
    } catch { }
    return $Default
}

function Get-ListeningPid([int]$Port) {
    # Returns the owning PID when it can be determined, 0 when the port is free,
    # and -1 when the port is occupied but its owner cannot be identified
    # (Get-NetTCPConnection/netstat can be unavailable in restricted sessions).
    try {
        $c = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($c -and $c.OwningProcess) { return [int]$c.OwningProcess }
    } catch { }
    try {
        $pattern = "^\s*TCP\s+\S+:$Port\s+\S+\s+LISTENING\s+(\d+)\s*$"
        $line = netstat -ano -p TCP 2>$null | Select-String -Pattern $pattern | Select-Object -First 1
        if ($line) {
            $m = [regex]::Match($line.Line, 'LISTENING\s+(\d+)\s*$')
            if ($m.Success) { return [int]$m.Groups[1].Value }
        }
    } catch { }
    try {
        $ip = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties()
        $listenerPorts = @($ip.GetActiveTcpListeners() | ForEach-Object { $_.Port })
        $listenerPorts += @($ip.GetActiveTcpConnections() | Where-Object { $_.RemoteEndPoint.Port -eq 0 } | ForEach-Object { $_.LocalEndPoint.Port })
        if ($listenerPorts -contains $Port) { return -1 }
    } catch { }
    return 0
}

function Get-ProcessDetail([int]$ProcId) {
    try {
        return Get-CimInstance Win32_Process -Filter "ProcessId=$ProcId" -ErrorAction SilentlyContinue
    } catch { return $null }
}

function Test-OurProcess([int]$ProcId, [string]$PidFile, [scriptblock]$Check) {
    if (-not $ProcId) { return $false }
    $detail = Get-ProcessDetail $ProcId
    if (-not $detail) { return $false }
    return [bool](& $Check $detail)
}

function Wait-Http([string]$Url, [int]$TimeoutSeconds) {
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

function Stop-OwnedPid([int]$ProcId) {
    if (-not $ProcId) { return }
    try { Stop-Process -Id $ProcId -Force -ErrorAction SilentlyContinue } catch { }
    Start-Sleep -Milliseconds 500
}

# ---- locate Python ----
$PythonExe = if ($env:PYTHON_EXE) { $env:PYTHON_EXE } else { "python" }
$pyCmd = Get-Command $PythonExe -ErrorAction SilentlyContinue
if (-not $pyCmd) {
    throw "Python was not found ('$PythonExe'). Run scripts\install.ps1 or set PYTHON_EXE."
}
$PythonPath = $pyCmd.Source

# ---- locate model server / directories (configurable, never assume a drive) ----
$ModelsDir = if ($env:MODELS_DIR) { $env:MODELS_DIR } else { Join-Path $Root "infrastructure\models" }
$LlamaDir = if ($env:LLAMA_DIR) { $env:LLAMA_DIR } else { Join-Path $Root "infrastructure\llama" }
$ServerExe = if ($env:LLAMA_SERVER_EXE) { $env:LLAMA_SERVER_EXE } else { Join-Path $LlamaDir "llama-server.exe" }

# =====================================================================
# 1. llama-server (chat)
# =====================================================================
$llmBase = if ($env:LLM_BASE_URL) { $env:LLM_BASE_URL } else { "http://127.0.0.1:8080/v1" }
$llmHost = Get-UrlHost $llmBase "127.0.0.1"
$llmPort = Get-UrlPort $llmBase 8080
$localLlm = Test-LoopbackHost $llmHost

if ($NoModel) {
    Write-Host "[skip] local llama-server disabled with -NoModel"
} elseif (-not $localLlm) {
    Write-Host "[info] LLM_BASE_URL points to remote host $llmHost - not starting a local llama-server"
} else {
    if (-not $ModelFile -and $env:LLM_MODEL_PATH) { $ModelFile = $env:LLM_MODEL_PATH }
    if (-not $ModelFile) {
        foreach ($candidate in @(
            (Join-Path $ModelsDir "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
            (Join-Path $ModelsDir "qwen2.5-1.5b-instruct-q4_k_m.gguf")
        )) {
            if (Test-Path $candidate) { $ModelFile = $candidate; break }
        }
    }
    if (-not $ModelFile -and (Test-Path $ModelsDir)) {
        $any = Get-ChildItem -Path $ModelsDir -Filter *.gguf -File -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -notmatch 'e5|embed' } | Select-Object -First 1
        if ($any) { $ModelFile = $any.FullName }
    }
    if (-not $ModelFile -or -not (Test-Path $ModelFile)) {
        throw "No GGUF model file found in '$ModelsDir'. Run scripts\setup-model.ps1, pass -ModelFile <path>, or use -NoModel with a remote backend."
    }

    $ownerPid = Get-ListeningPid $llmPort
    if ($ownerPid -ne 0) {
        $pidFile = Join-Path $RunDir "llama.pid"
        $recorded = if (Test-Path $pidFile) { (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1) } else { "" }
        $recordedPid = if ($recorded -match '^\d+$') { [int]$recorded } else { 0 }
        $llamaCheck = {
            param($d) ($d.Name -in @("llama-server", "llama-server.exe")) -or ($d.CommandLine -match "llama-server")
        }
        if ($ownerPid -gt 0) {
            $isOurs = ($recordedPid -eq $ownerPid) -and (Test-OurProcess $ownerPid $pidFile $llamaCheck)
        } else {
            # Owner PID unavailable: trust only our live recorded process plus a health reply.
            $isOurs = ($recordedPid -gt 0) -and (Test-OurProcess $recordedPid $pidFile $llamaCheck) -and
                (Wait-Http "http://127.0.0.1:$llmPort/health" 3)
        }
        if ($isOurs) {
            $shownPid = if ($ownerPid -gt 0) { $ownerPid } else { $recordedPid }
            Write-Host "[skip] llama-server already listening on port $llmPort (pid $shownPid)"
        } else {
            $detail = if ($ownerPid -gt 0) { Get-ProcessDetail $ownerPid } else { $null }
            $name = if ($detail) { $detail.Name } else { "an unidentified process" }
            $pidText = if ($ownerPid -gt 0) { " (pid $ownerPid)" } else { " (pid could not be determined)" }
            throw "Port $llmPort is already in use by '$name'$pidText, which is not the Aethroxis llama-server started by this project. Stop that process or change LLM_BASE_URL to another port."
        }
    } else {
        if (-not (Test-Path $ServerExe)) {
            throw "llama-server.exe not found at $ServerExe. Run scripts\setup-model.ps1 or set LLAMA_SERVER_EXE."
        }
        $threads = if ($env:LLM_THREADS) { [Math]::Max(1, [int]$env:LLM_THREADS) } else { [Math]::Max(1, [Math]::Min([Environment]::ProcessorCount - 1, 8)) }
        $ctx = if ($env:LLM_CTX) { [int]$env:LLM_CTX } else { 4096 }
        $gpuLayers = if ($env:LLM_GPU_LAYERS) { [int]$env:LLM_GPU_LAYERS } else { 0 }
        $alias = if ($env:LLM_MODEL) { $env:LLM_MODEL } else { "local-model" }
        Write-Host "[start] llama-server with $(Split-Path -Leaf $ModelFile) on port $llmPort (threads=$threads, ctx=$ctx, gpu_layers=$gpuLayers) ..."
        $llamaArgs = @(
            "-m", $ModelFile,
            "--host", "127.0.0.1",
            "--port", "$llmPort",
            "-c", "$ctx",
            "-t", "$threads",
            "-ngl", "$gpuLayers",
            "--alias", $alias,
            "--no-warmup"
        )
        $p = Start-Process -FilePath $ServerExe -ArgumentList $llamaArgs -PassThru -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $LogDir "llama-server.out.log") `
            -RedirectStandardError (Join-Path $LogDir "llama-server.err.log")
        Set-Content -Path (Join-Path $RunDir "llama.pid") -Value $p.Id -Encoding ascii
        if (-not (Wait-Http "http://127.0.0.1:$llmPort/health" 240)) {
            Stop-OwnedPid $p.Id
            Remove-Item (Join-Path $RunDir "llama.pid") -Force -ErrorAction SilentlyContinue
            Write-Host "llama-server did not become ready in time. See .run\logs\llama-server.err.log" -ForegroundColor Red
            Get-Content (Join-Path $LogDir "llama-server.err.log") -Tail 20 -ErrorAction SilentlyContinue
            throw "llama-server failed to start."
        }
        Write-Host "[ok] llama-server ready on http://127.0.0.1:$llmPort"
        if (-not $env:LLM_MODEL) { $env:LLM_MODEL = "local-model" }
    }
    if ((Split-Path -Leaf $ModelFile) -match 'qwen') {
        Write-Host "[info] local model is Qwen2.5 (lightweight CPU development model) - it is reported as $($env:LLM_MODEL), never as DeepSeek." -ForegroundColor DarkGray
    }
}

# =====================================================================
# 2. optional embedding server
# =====================================================================
$embedBase = if ($env:EMBED_BASE_URL) { $env:EMBED_BASE_URL } else { "http://127.0.0.1:8081/v1" }
$embedHost = Get-UrlHost $embedBase "127.0.0.1"
$embedPort = Get-UrlPort $embedBase 8081
$embedFiles = @(
    (Join-Path $ModelsDir "multilingual-e5-small-q8_0.gguf"),
    (Join-Path $ModelsDir "multilingual-e5-small-q4_k_m.gguf")
)
$embedFile = $embedFiles | Where-Object { Test-Path $_ } | Select-Object -First 1

if ($NoEmbedder) {
    Write-Host "[skip] embedding server disabled with -NoEmbedder"
} elseif (-not (Test-LoopbackHost $embedHost)) {
    Write-Host "[info] EMBED_BASE_URL points to remote host $embedHost - not starting a local embedding server"
} elseif (-not $embedFile) {
    Write-Host "[info] no embedding model installed - lexical fallback embedder will be used."
} else {
    $ownerPid = Get-ListeningPid $embedPort
    if ($ownerPid -ne 0) {
        $pidFile = Join-Path $RunDir "embed.pid"
        $recorded = if (Test-Path $pidFile) { (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1) } else { "" }
        $recordedPid = if ($recorded -match '^\d+$') { [int]$recorded } else { 0 }
        $embedCheck = {
            param($d) $d.CommandLine -and ($d.CommandLine -match "--embeddings")
        }
        if ($ownerPid -gt 0) {
            $isOurs = ($recordedPid -eq $ownerPid) -and (Test-OurProcess $ownerPid $pidFile $embedCheck)
        } else {
            $isOurs = ($recordedPid -gt 0) -and (Test-OurProcess $recordedPid $pidFile $embedCheck) -and
                (Wait-Http "http://127.0.0.1:$embedPort/health" 3)
        }
        if ($isOurs) {
            $shownPid = if ($ownerPid -gt 0) { $ownerPid } else { $recordedPid }
            Write-Host "[skip] embedding server already listening on port $embedPort (pid $shownPid)"
        } else {
            $detail = if ($ownerPid -gt 0) { Get-ProcessDetail $ownerPid } else { $null }
            $name = if ($detail) { $detail.Name } else { "an unidentified process" }
            $pidText = if ($ownerPid -gt 0) { " (pid $ownerPid)" } else { " (pid could not be determined)" }
            Write-Host "[warn] port $embedPort is used by '$name'$pidText, not this project's embedder - skipping local embedder." -ForegroundColor Yellow
        }
    } elseif (-not (Test-Path $ServerExe)) {
        Write-Host "[warn] llama-server.exe missing; embedding server not started." -ForegroundColor Yellow
    } else {
        $embedAlias = if ($env:EMBED_MODEL) { $env:EMBED_MODEL } else { "multilingual-e5-small" }
        Write-Host "[start] embedding server with $(Split-Path -Leaf $embedFile) on port $embedPort ..."
        $embedArgs = @(
            "-m", $embedFile,
            "--host", "127.0.0.1",
            "--port", "$embedPort",
            "--embeddings",
            "--pooling", "mean",
            "-c", "512",
            "-t", "2",
            "--alias", $embedAlias
        )
        $ep = Start-Process -FilePath $ServerExe -ArgumentList $embedArgs -PassThru -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $LogDir "embed-server.out.log") `
            -RedirectStandardError (Join-Path $LogDir "embed-server.err.log")
        Set-Content -Path (Join-Path $RunDir "embed.pid") -Value $ep.Id -Encoding ascii
        if (Wait-Http "http://127.0.0.1:$embedPort/health" 120) {
            Write-Host "[ok] embedding server ready on http://127.0.0.1:$embedPort"
        } else {
            Stop-OwnedPid $ep.Id
            Remove-Item (Join-Path $RunDir "embed.pid") -Force -ErrorAction SilentlyContinue
            Write-Host "[warn] embedding server did not become ready; API will use the lexical fallback embedder." -ForegroundColor Yellow
        }
    }
}

# =====================================================================
# 3. FastAPI backend
# =====================================================================
$apiHost = if ($env:API_HOST) { $env:API_HOST } else { "127.0.0.1" }
$apiPort = if ($env:API_PORT) { [int]$env:API_PORT } else { 8000 }
$probeHost = if (Test-LoopbackHost $apiHost) { "127.0.0.1" } else { "127.0.0.1" }

$ownerPid = Get-ListeningPid $apiPort
if ($ownerPid -ne 0) {
    $pidFile = Join-Path $RunDir "api.pid"
    $recorded = if (Test-Path $pidFile) { (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1) } else { "" }
    $recordedPid = if ($recorded -match '^\d+$') { [int]$recorded } else { 0 }
    $apiCheck = {
        param($d) ($d.CommandLine -match "apps\.api\.main:app") -and ($d.CommandLine -like "*$Root*")
    }
    if ($ownerPid -gt 0) {
        $isOurs = ($recordedPid -eq $ownerPid) -and (Test-OurProcess $ownerPid $pidFile $apiCheck)
    } else {
        # Owner PID unavailable: trust only our live recorded process plus a live reply.
        $isOurs = ($recordedPid -gt 0) -and (Test-OurProcess $recordedPid $pidFile $apiCheck) -and
            (Wait-Http "http://${probeHost}:$apiPort/api/v1/live" 3)
    }
    if ($isOurs) {
        $shownPid = if ($ownerPid -gt 0) { $ownerPid } else { $recordedPid }
        Write-Host "[skip] API already listening on port $apiPort (pid $shownPid)"
    } else {
        $detail = if ($ownerPid -gt 0) { Get-ProcessDetail $ownerPid } else { $null }
        $name = if ($detail) { $detail.Name } else { "an unidentified process" }
        $pidText = if ($ownerPid -gt 0) { " (pid $ownerPid)" } else { " (pid could not be determined)" }
        throw "Port $apiPort is already in use by '$name'$pidText, which is not the Aethroxis API started by this project. Stop that process or change API_PORT."
    }
} else {
    Write-Host "[start] FastAPI (uvicorn) on ${apiHost}:${apiPort} ..."
    $apiArgs = "-m uvicorn apps.api.main:app --host $apiHost --port $apiPort --app-dir `"$Root`""
    $ap = Start-Process -FilePath $PythonPath -ArgumentList $apiArgs -PassThru -WindowStyle Hidden -WorkingDirectory $Root `
        -RedirectStandardOutput (Join-Path $LogDir "api.out.log") `
        -RedirectStandardError (Join-Path $LogDir "api.err.log")
    Set-Content -Path (Join-Path $RunDir "api.pid") -Value $ap.Id -Encoding ascii
    if (-not (Wait-Http "http://${probeHost}:$apiPort/api/v1/live" 90)) {
        Stop-OwnedPid $ap.Id
        Remove-Item (Join-Path $RunDir "api.pid") -Force -ErrorAction SilentlyContinue
        Write-Host "API did not become ready. See .run\logs\api.err.log" -ForegroundColor Red
        Get-Content (Join-Path $LogDir "api.err.log") -Tail 25 -ErrorAction SilentlyContinue
        throw "API failed to start."
    }
    Write-Host "[ok] API ready on http://${probeHost}:$apiPort"
}

Write-Host ""
Write-Host "Aethroxis Brain is running." -ForegroundColor Green
Write-Host "  UI:        http://${apiHost}:$apiPort/"
Write-Host "  API docs:  http://${apiHost}:$apiPort/api/docs"
Write-Host "  Health:    http://${apiHost}:$apiPort/api/v1/health"
Write-Host "  Logs:      $LogDir"
Write-Host "  Stop with: powershell -ExecutionPolicy Bypass -File scripts\stop.ps1"
