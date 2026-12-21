# Aethroxis Brain - health check
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1
# Exit codes: 0 healthy, 2 API up but model backend down (degraded), 1 API unreachable
param([string]$ApiUrl = "http://127.0.0.1:8000")
$ErrorActionPreference = "Stop"

try {
    $h = Invoke-RestMethod -Uri "$ApiUrl/api/v1/health" -TimeoutSec 15
} catch {
    Write-Host "API unreachable at $ApiUrl : $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

Write-Host "=== Aethroxis Brain health ==="
Write-Host "status    : $($h.status)"
Write-Host "uptime    : $($h.uptime_seconds) s"
Write-Host "embedder  : $($h.embedder.active)"
Write-Host ""
Write-Host "model backends:"
foreach ($name in $h.model.backends.PSObject.Properties.Name) {
    $b = $h.model.backends.$name
    $state = if ($b.healthy) { "healthy" } else { "DOWN" }
    Write-Host ("  - {0}: {1} ({2} @ {3})" -f $name, $state, $b.model, $b.base_url)
}
if ($h.model.note) { Write-Host "  note: $($h.model.note)" -ForegroundColor Yellow }
Write-Host ""
Write-Host "knowledge domains:"
foreach ($d in $h.knowledge.domains.PSObject.Properties.Name) {
    $v = $h.knowledge.domains.$d
    Write-Host ("  - {0}: {1} docs, {2} chunks, {3} vectors" -f $d, $v.documents, $v.chunks, $v.vectors)
}

if ($h.status -eq "healthy") {
    Write-Host ""
    Write-Host "RESULT: healthy" -ForegroundColor Green
    exit 0
} else {
    Write-Host ""
    Write-Host "RESULT: degraded (API up, no model backend answering)" -ForegroundColor Yellow
    exit 2
}
