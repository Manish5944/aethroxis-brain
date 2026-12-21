# Aethroxis Brain - load / manage knowledge in a domain
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain coding
#       -> reindexes the coding documents folder (server-side files)
#   powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain coding -Path C:\my\docs
#       -> uploads every supported file in C:\my\docs into the coding domain
#   powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain coding -List
#   powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain coding -Delete <source>
#   powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain coding -Cleanup
#
# The supported extension list matches knowledge/document_parser.py. If the
# API is not reachable, operations run directly against local storage via
# scripts\ingest_local.py.
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("coding", "code_editing", "cybersecurity")]
    [string]$Domain,
    [string]$Path = "",
    [string]$ApiUrl = "",
    [string]$ApiKey = "",
    [string]$TenantId = "",
    [string]$Delete = "",
    [switch]$Cleanup,
    [switch]$List
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONUTF8 = "1"
$PythonExe = if ($env:PYTHON_EXE) { $env:PYTHON_EXE } else { "python" }

if (-not $ApiUrl) {
    if ($env:API_URL) { $ApiUrl = $env:API_URL }
    else {
        $h = if ($env:API_HOST) { $env:API_HOST } else { "127.0.0.1" }
        if ($h -in @("0.0.0.0", "::")) { $h = "127.0.0.1" }
        $p = if ($env:API_PORT) { $env:API_PORT } else { "8000" }
        $ApiUrl = "http://${h}:${p}"
    }
}
$ApiUrl = $ApiUrl.TrimEnd("/")
if (-not $ApiKey -and $env:API_SECRET_KEY) { $ApiKey = $env:API_SECRET_KEY }

$SupportedExt = @(
    '.txt', '.md', '.pdf', '.json', '.jsonl', '.csv',
    '.py', '.js', '.ts', '.jsx', '.tsx', '.java', '.cpp', '.c', '.h', '.hpp',
    '.rs', '.go', '.rb', '.php', '.cs', '.kt', '.swift', '.sh', '.ps1', '.sql',
    '.html', '.css', '.yml', '.yaml', '.toml', '.ini', '.bat'
)

function Test-Api {
    try {
        $r = Invoke-WebRequest -Uri "$ApiUrl/api/v1/live" -UseBasicParsing -TimeoutSec 5
        return ($r.StatusCode -eq 200)
    } catch { return $false }
}

function Get-AuthHeaders {
    $h = @{}
    if ($ApiKey) { $h["X-API-Key"] = $ApiKey }
    if ($TenantId) { $h["X-Tenant-Id"] = $TenantId }
    return $h
}

function Invoke-ApiJson([string]$Method, [string]$Url, [string]$JsonBody = "") {
    $headers = Get-AuthHeaders
    $curlArgs = @("-sS", "--fail-with-body", "-X", $Method)
    foreach ($k in $headers.Keys) { $curlArgs += @("-H", "${k}: $($headers[$k])") }
    if ($JsonBody) {
        $curlArgs += @("-H", "Content-Type: application/json", "--data-raw", $JsonBody)
    }
    $curlArgs += $Url
    $raw = & curl.exe @curlArgs
    if ($LASTEXITCODE -ne 0) { throw "API request failed ($Method $Url): $raw" }
    return $raw
}

$apiUp = Test-Api

if ($List) {
    if ($apiUp) {
        Write-Host (Invoke-ApiJson "GET" "$ApiUrl/api/v1/knowledge/documents?domain=$Domain")
    } else {
        & $PythonExe (Join-Path $PSScriptRoot "ingest_local.py") list $Domain
    }
} elseif ($Delete) {
    if ($apiUp) {
        $encoded = [uri]::EscapeDataString($Delete)
        Write-Host (Invoke-ApiJson "DELETE" "$ApiUrl/api/v1/knowledge/documents/$Domain/$encoded")
    } else {
        & $PythonExe (Join-Path $PSScriptRoot "ingest_local.py") delete $Domain $Delete
    }
} elseif ($Cleanup) {
    if ($apiUp) {
        Write-Host (Invoke-ApiJson "POST" "$ApiUrl/api/v1/knowledge/cleanup" (@{ domain = $Domain } | ConvertTo-Json))
    } else {
        & $PythonExe (Join-Path $PSScriptRoot "ingest_local.py") cleanup $Domain
    }
} elseif ($Path) {
    if (-not (Test-Path $Path)) { throw "Path not found: $Path" }
    $files = @()
    $item = Get-Item $Path
    if ($item.PSIsContainer) {
        $files = Get-ChildItem -Path $Path -Recurse -File | Where-Object {
            $_.Extension.ToLower() -in $SupportedExt -and $_.FullName -notmatch '\\(\.git|__pycache__|node_modules|\.venv)\\' -and $_.Name -notmatch '^\.'
        }
    } else {
        $files = @($item)
    }
    if (-not $files -or $files.Count -eq 0) { Write-Host "No supported files found in $Path"; exit 0 }

    if ($apiUp) {
        $okCount = 0
        foreach ($f in $files) {
            $curlArgs = @("-sS", "--fail-with-body", "-X", "POST")
            $headers = Get-AuthHeaders
            foreach ($k in $headers.Keys) { $curlArgs += @("-H", "${k}: $($headers[$k])") }
            $curlArgs += @("-F", "domain=$Domain", "-F", "file=@$($f.FullName)", "$ApiUrl/api/v1/knowledge/upload")
            $resp = & curl.exe @curlArgs
            if ($LASTEXITCODE -eq 0) { $okCount++ } else { Write-Host "[warn] upload failed for $($f.Name)" -ForegroundColor Yellow }
            Write-Host "$($f.Name): $resp"
        }
        Write-Host "Uploaded $okCount/$($files.Count) file(s) to $Domain."
        if ($okCount -eq 0) { exit 1 }
    } else {
        Write-Host "API not reachable - ingesting directly with Python ..."
        & $PythonExe (Join-Path $PSScriptRoot "ingest_local.py") upload $Domain @($files | ForEach-Object { $_.FullName })
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
} else {
    if ($apiUp) {
        $body = @{ domain = $Domain } | ConvertTo-Json
        $raw = Invoke-ApiJson "POST" "$ApiUrl/api/v1/knowledge/index" $body
        $resp = $raw | ConvertFrom-Json
        Write-Host ("indexed={0} duplicates={1} scanned={2} removed={3} errors={4}" -f $resp.indexed, $resp.duplicates, $resp.scanned, $resp.removed, ($resp.errors | Measure-Object).Count)
    } else {
        Write-Host "API not reachable - indexing directly with Python ..."
        & $PythonExe (Join-Path $PSScriptRoot "ingest_local.py") index $Domain
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

Write-Host "Done for domain: $Domain"
