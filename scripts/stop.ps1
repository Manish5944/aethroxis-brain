# Aethroxis Brain - stop API + llama-server processes started by start.ps1
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\stop.ps1
#
# Safety: a process is only stopped when it can be verified as belonging to
# this project (pid file + command line / executable path). Nothing listening
# on a port is killed blindly; unrelated python/llama processes are untouched.
$ErrorActionPreference = "Continue"

$Root = Split-Path -Parent $PSScriptRoot
$RunDir = Join-Path $Root ".run"
$LogDir = Join-Path $RunDir "logs"

# Pick up custom paths / ports from the environment without overriding them.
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

$ModelsDir = if ($env:MODELS_DIR) { $env:MODELS_DIR } else { Join-Path $Root "infrastructure\models" }
$LlamaDir = if ($env:LLAMA_DIR) { $env:LLAMA_DIR } else { Join-Path $Root "infrastructure\llama" }
$ServerExe = if ($env:LLAMA_SERVER_EXE) { $env:LLAMA_SERVER_EXE } else { Join-Path $LlamaDir "llama-server.exe" }

function Get-ProcessDetail([int]$ProcId) {
    try {
        return Get-CimInstance Win32_Process -Filter "ProcessId=$ProcId" -ErrorAction SilentlyContinue
    } catch { return $null }
}

function Stop-Verified([string]$Name, [int]$ProcId, [string]$Reason) {
    if (-not $ProcId) { return $false }
    $proc = Get-Process -Id $ProcId -ErrorAction SilentlyContinue
    if (-not $proc) {
        Write-Host "[gone]    $Name (pid $ProcId was not running)"
        return $false
    }
    try { Stop-Process -Id $ProcId -Force -ErrorAction Stop } catch {
        Write-Host "[warn] could not stop $Name (pid $ProcId): $($_.Exception.Message)" -ForegroundColor Yellow
        return $false
    }
    Start-Sleep -Milliseconds 400
    if (Get-Process -Id $ProcId -ErrorAction SilentlyContinue) {
        Write-Host "[warn] $Name (pid $ProcId) is still running" -ForegroundColor Yellow
        return $false
    }
    Write-Host "[stopped] $Name (pid $ProcId) $Reason"
    return $true
}

function Stop-FromPidFile([string]$Name, [string]$File, [scriptblock]$Verify) {
    if (-not (Test-Path $File)) { return }
    $raw = Get-Content $File -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($raw -and ($raw -match '^\d+$')) {
        $procId = [int]$raw
        $detail = Get-ProcessDetail $procId
        if ($detail) {
            if (& $Verify $detail) {
                Stop-Verified $Name $procId "from pid file" | Out-Null
            } else {
                Write-Host "[skip]    $Name pid $procId does not look like this project's process (name=$($detail.Name)); not stopping it." -ForegroundColor Yellow
            }
        } else {
            Write-Host "[gone]    $Name (pid $procId was not running)"
        }
    }
    Remove-Item $File -Force -ErrorAction SilentlyContinue
}

function Test-ApiProcess($d) {
    return ($d.CommandLine -and ($d.CommandLine -match "apps\.api\.main:app"))
}
function Test-LlamaProcess($d) {
    if (-not $d.CommandLine) { return $false }
    $exeOk = $false
    if ($d.ExecutablePath) {
        try { $exeOk = ((Resolve-Path $d.ExecutablePath -ErrorAction SilentlyContinue).Path -ieq (Resolve-Path $ServerExe -ErrorAction SilentlyContinue).Path) } catch { $exeOk = $false }
    }
    $modelInProject = ($d.CommandLine -like "*$ModelsDir*") -or ($d.CommandLine -like "*infrastructure\models*")
    return (($d.Name -in @("llama-server", "llama-server.exe")) -and ($exeOk -or $modelInProject) -and ($d.CommandLine -notmatch "--embeddings"))
}
function Test-EmbedProcess($d) {
    if (-not $d.CommandLine) { return $false }
    $modelInProject = ($d.CommandLine -like "*$ModelsDir*") -or ($d.CommandLine -like "*infrastructure\models*")
    return (($d.Name -in @("llama-server", "llama-server.exe")) -and ($d.CommandLine -match "--embeddings") -and $modelInProject)
}

# 1. pid files (verified)
Stop-FromPidFile "api" (Join-Path $RunDir "api.pid") ${function:Test-ApiProcess}
Stop-FromPidFile "embed-server" (Join-Path $RunDir "embed.pid") ${function:Test-EmbedProcess}
Stop-FromPidFile "llama-server" (Join-Path $RunDir "llama.pid") ${function:Test-LlamaProcess}

# 2. leftovers owned by this project (verified by command line / executable path)
try {
    $procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue
} catch { $procs = @() }
foreach ($d in $procs) {
    if ($d.ProcessId -eq $PID) { continue }
    if (Test-ApiProcess $d) {
        $cmd = [string]$d.CommandLine
        if ($cmd -like "*$Root*") {
            Stop-Verified "api (leftover)" ([int]$d.ProcessId) "owned by $Root" | Out-Null
        }
    } elseif (Test-LlamaProcess $d) {
        Stop-Verified "llama-server (leftover)" ([int]$d.ProcessId) "owned by $Root" | Out-Null
    } elseif (Test-EmbedProcess $d) {
        Stop-Verified "embed-server (leftover)" ([int]$d.ProcessId) "owned by $Root" | Out-Null
    }
}

# 3. report any remaining listeners on our ports (informational only - never killed)
function Get-UrlPort([string]$Url, [int]$Default) {
    try { return ([uri]$Url).Port } catch { return $Default }
}
$apiPort = if ($env:API_PORT) { [int]$env:API_PORT } else { 8000 }
$llmPort = Get-UrlPort $env:LLM_BASE_URL 8080
$embedPort = Get-UrlPort $env:EMBED_BASE_URL 8081
foreach ($port in @($apiPort, $llmPort, $embedPort) | Select-Object -Unique) {
    $owners = @()
    try {
        $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
        foreach ($c in $conns) { if ($c.OwningProcess) { $owners += [int]$c.OwningProcess } }
    } catch { }
    if (-not $owners) {
        try {
            $lines = netstat -ano -p TCP 2>$null | Select-String -Pattern "^\s*TCP\s+\S+:($port)\s+\S+\s+LISTENING\s+(\d+)\s*$"
            foreach ($line in $lines) {
                $m = [regex]::Match($line.Line, 'LISTENING\s+(\d+)\s*$')
                if ($m.Success) { $owners += [int]$m.Groups[1].Value }
            }
        } catch { }
    }
    if (-not $owners) {
        try {
            $ip = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties()
            $listenerPorts = @($ip.GetActiveTcpListeners() | ForEach-Object { $_.Port })
            $listenerPorts += @($ip.GetActiveTcpConnections() | Where-Object { $_.RemoteEndPoint.Port -eq 0 } | ForEach-Object { $_.LocalEndPoint.Port })
            if ($listenerPorts -contains $port) { $owners = @(-1) }
        } catch { }
    }
    foreach ($ownerPid in ($owners | Select-Object -Unique)) {
        if ($ownerPid -gt 0) {
            $p = Get-Process -Id $ownerPid -ErrorAction SilentlyContinue
            if ($p) {
                Write-Host "[note] port $port is still listening: $($p.ProcessName) (pid $($p.Id)) - left running because it is not owned by this project." -ForegroundColor Yellow
            } else {
                Write-Host "[note] port $port is still listening (pid $ownerPid) - left running because it is not owned by this project." -ForegroundColor Yellow
            }
        } else {
            Write-Host "[note] port $port is still listening (owner could not be identified) - left running because it is not owned by this project." -ForegroundColor Yellow
        }
    }
}

Write-Host "Aethroxis Brain stopped."
