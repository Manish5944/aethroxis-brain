# Aethroxis Brain - load knowledge into a domain
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain coding
#       -> reindexes knowledge_domains\coding\documents
#   powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain coding -Path C:\my\docs
#       -> uploads every supported file in C:\my\docs into the coding domain
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("coding", "code_editing", "cybersecurity")]
    [string]$Domain,
    [string]$Path = "",
    [string]$ApiUrl = "http://127.0.0.1:8000",
    [string]$ApiKey = ""
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONUTF8 = "1"

function Test-Api {
    try {
        $r = Invoke-WebRequest -Uri "$ApiUrl/api/v1/live" -UseBasicParsing -TimeoutSec 5
        return ($r.StatusCode -eq 200)
    } catch { return $false }
}

$apiUp = Test-Api

if ($Path) {
    if (-not (Test-Path $Path)) { throw "Path not found: $Path" }
    $files = @()
    $item = Get-Item $Path
    if ($item.PSIsContainer) {
        $files = Get-ChildItem -Path $Path -Recurse -File | Where-Object {
            $_.Extension.ToLower() -in @('.txt', '.md', '.pdf', '.json', '.jsonl', '.csv', '.py', '.js', '.ts', '.java', '.cpp', '.c', '.h', '.rs', '.go', '.sql', '.yml', '.yaml', '.html', '.css', '.sh', '.ps1')
        }
    } else {
        $files = @($item)
    }
    if (-not $files -or $files.Count -eq 0) { Write-Host "No supported files found in $Path"; exit 0 }

    if ($apiUp) {
        foreach ($f in $files) {
            if ($ApiKey) {
                $resp = & curl.exe -s -X POST -H "X-API-Key: $ApiKey" -F "domain=$Domain" -F "file=@$($f.FullName)" "$ApiUrl/api/v1/knowledge/upload"
            } else {
                $resp = & curl.exe -s -X POST -F "domain=$Domain" -F "file=@$($f.FullName)" "$ApiUrl/api/v1/knowledge/upload"
            }
            Write-Host "$($f.Name): $resp"
        }
    } else {
        Write-Host "API not reachable - ingesting directly with Python ..."
        & python (Join-Path $PSScriptRoot "ingest_local.py") upload $Domain @($files | ForEach-Object { $_.FullName })
    }
} else {
    if ($apiUp) {
        $body = @{ domain = $Domain } | ConvertTo-Json
        $headers = @{}
        if ($ApiKey) { $headers["X-API-Key"] = $ApiKey }
        $resp = Invoke-RestMethod -Uri "$ApiUrl/api/v1/knowledge/index" -Method Post -ContentType "application/json" -Headers $headers -Body $body -TimeoutSec 300
        Write-Host ("indexed={0} duplicates={1} scanned={2} errors={3}" -f $resp.indexed, $resp.duplicates, $resp.scanned, ($resp.errors | Measure-Object).Count)
    } else {
        Write-Host "API not reachable - indexing directly with Python ..."
        & python (Join-Path $PSScriptRoot "ingest_local.py") index $Domain
    }
}

Write-Host "Done for domain: $Domain"
