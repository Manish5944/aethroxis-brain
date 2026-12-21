# Aethroxis Brain - health check
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1 [-ApiUrl http://127.0.0.1:8000]
# Exit codes: 0 healthy, 2 degraded (API up, no model backend answering),
#             3 unhealthy (critical component down), 1 API unreachable
param([string]$ApiUrl = "")
$ErrorActionPreference = "Stop"

if (-not $ApiUrl) {
    $ApiUrl = if ($env:API_URL) { $env:API_URL } else {
        $h = if ($env:API_HOST) { $env:API_HOST } else { "127.0.0.1" }
        if ($h -in @("0.0.0.0", "::")) { $h = "127.0.0.1" }
        $p = if ($env:API_PORT) { $env:API_PORT } else { "8000" }
        "http://${h}:${p}"
    }
}
$ApiUrl = $ApiUrl.TrimEnd("/")

try {
    $h = Invoke-RestMethod -Uri "$ApiUrl/api/v1/health" -TimeoutSec 15
} catch {
    Write-Host "API unreachable at $ApiUrl : $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

Write-Host "=== Aethroxis Brain health ==="
Write-Host "status    : $($h.status)"
Write-Host "uptime    : $($h.uptime_seconds) s"
if ($h.error) {
    Write-Host "error     : $($h.error)" -ForegroundColor Red
    Write-Host ""
    Write-Host "RESULT: unavailable" -ForegroundColor Red
    exit 3
}
Write-Host "embedder  : $($h.embedder.active) (neural_available=$($h.embedder.neural_available), dim_valid=$($h.embedder.dimension_valid))"
if ($h.components) {
    Write-Host "metadata  : ok=$($h.components.metadata.ok) schema=$($h.components.metadata.schema_version)"
    Write-Host "vectors   : ok=$($h.components.vector_store.ok)"
    if ($h.components.metadata.error) { Write-Host "  metadata error: $($h.components.metadata.error)" -ForegroundColor Red }
    if ($h.components.vector_store.error) { Write-Host "  vector error  : $($h.components.vector_store.error)" -ForegroundColor Red }
}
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
if ($h.security) {
    Write-Host ""
    Write-Host "security:"
    Write-Host "  auth_mode : $($h.security.auth_mode)"
    foreach ($w in @($h.security.warnings)) {
        if ($w) { Write-Host "  warning   : $w" -ForegroundColor Yellow }
    }
}

Write-Host ""
if ($h.status -eq "healthy") {
    Write-Host "RESULT: healthy" -ForegroundColor Green
    exit 0
} elseif ($h.status -eq "degraded") {
    Write-Host "RESULT: degraded (API up, no model backend answering)" -ForegroundColor Yellow
    exit 2
} else {
    Write-Host "RESULT: $($h.status) (a critical component is down)" -ForegroundColor Red
    exit 3
}
