# Aethroxis Brain - download the local inference server and model
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\setup-model.ps1 [-Model 0.5b|1.5b] [-WithEmbedder]
param(
    [ValidateSet("0.5b", "1.5b")]
    [string]$Model = "0.5b",
    [switch]$WithEmbedder
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$LlamaDir = Join-Path $Root "infrastructure\llama"
$ModelDir = Join-Path $Root "infrastructure\models"
$ServerExe = Join-Path $LlamaDir "llama-server.exe"
New-Item -ItemType Directory -Force -Path $LlamaDir, $ModelDir | Out-Null

$Models = @{
    "0.5b" = @{
        File = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
        Url  = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
        Size = "~469 MB"
    }
    "1.5b" = @{
        File = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
        Url  = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
        Size = "~1.07 GB"
    }
}
$EmbedFile = "multilingual-e5-small-q8_0.gguf"
$EmbedUrl = "https://huggingface.co/cstr/multilingual-e5-small-GGUF/resolve/main/multilingual-e5-small-q8_0.gguf"

# 1. llama.cpp CPU server
if (-not (Test-Path $ServerExe)) {
    Write-Host "Downloading llama.cpp CPU server (~26 MB) from GitHub releases ..."
    $Zip = Join-Path $LlamaDir "llama-win-cpu-x64.zip"
    $Url = "https://github.com/ggml-org/llama.cpp/releases/download/b13559/llama-b13559-bin-win-cpu-x64.zip"
    & python (Join-Path $PSScriptRoot "pdownload.py") $Url $Zip 4
    if ($LASTEXITCODE -ne 0) { throw "llama.cpp download failed." }
    Expand-Archive -Path $Zip -DestinationPath $LlamaDir -Force
    if (-not (Test-Path $ServerExe)) { throw "llama-server.exe not found after extraction." }
    Write-Host "llama.cpp installed: $ServerExe"
} else {
    Write-Host "llama-server.exe already present."
}

# 2. Model
$sel = $Models[$Model]
$ModelPath = Join-Path $ModelDir $sel.File
if (-not (Test-Path $ModelPath)) {
    Write-Host "Downloading $($sel.File) ($($sel.Size)) - resumable, may take a while on slow links ..."
    & python (Join-Path $PSScriptRoot "pdownload.py") $sel.Url $ModelPath 8
    if ($LASTEXITCODE -ne 0) { throw "Model download failed or was interrupted. Re-run this script to resume." }
} else {
    Write-Host "Model already present: $ModelPath"
}

# 3. Optional multilingual embedder (better semantic search for Hindi + English)
if ($WithEmbedder) {
    $EmbedPath = Join-Path $ModelDir $EmbedFile
    if (-not (Test-Path $EmbedPath)) {
        Write-Host "Downloading $EmbedFile (~126 MB) ..."
        & python (Join-Path $PSScriptRoot "pdownload.py") $EmbedUrl $EmbedPath 8
        if ($LASTEXITCODE -ne 0) { throw "Embedder download failed. Re-run with -WithEmbedder to resume." }
    } else {
        Write-Host "Embedder already present: $EmbedPath"
    }
}

Write-Host ""
Write-Host "Model setup complete." -ForegroundColor Green
Write-Host "Selected model: $ModelPath"
