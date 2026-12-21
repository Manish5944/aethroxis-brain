# Aethroxis Brain - stop API + llama-server processes started by start.ps1
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\stop.ps1
$ErrorActionPreference = "Continue"

$Root = Split-Path -Parent $PSScriptRoot
$RunDir = Join-Path $Root ".run"

function Stop-FromPidFile([string]$Name, [string]$File) {
    if (Test-Path $File) {
        $raw = Get-Content $File -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($raw) {
            $proc = Get-Process -Id ([int]$raw) -ErrorAction SilentlyContinue
            if ($proc) {
                & taskkill /PID ([int]$raw) /T /F 2>$null | Out-Null
                Write-Host "[stopped] $Name (pid $raw)"
            } else {
                Write-Host "[gone]    $Name (pid $raw was not running)"
            }
        }
        Remove-Item $File -Force -ErrorAction SilentlyContinue
    }
}

Stop-FromPidFile "api" (Join-Path $RunDir "api.pid")
Stop-FromPidFile "embed-server" (Join-Path $RunDir "embed.pid")
Stop-FromPidFile "llama-server" (Join-Path $RunDir "llama.pid")

# Fallback: anything still listening on our ports?
$ports = @(8000, 8080, 8081)
foreach ($port in $ports) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        $p = Get-Process -Id $c.OwningProcess -ErrorAction SilentlyContinue
        if ($p -and ($p.ProcessName -match 'python|llama')) {
            & taskkill /PID $p.Id /T /F 2>$null | Out-Null
            Write-Host "[stopped] $($p.ProcessName) on port $port (pid $($p.Id))"
        }
    }
}

Write-Host "Aethroxis Brain stopped."
