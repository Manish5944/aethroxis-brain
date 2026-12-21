# Aethroxis Brain - download the local inference server and model
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\setup-model.ps1 [-Model 0.5b|1.5b] [-WithEmbedder] [-VerifyOnly]
#
# Downloads are resumable (scripts\pdownload.py), checksum-verified when a
# pinned SHA-256 is known, and validated as GGUF before use. Never downloads
# large DeepSeek weights. Custom model directory: MODELS_DIR; custom llama
# directory: LLAMA_DIR.
param(
    [ValidateSet("0.5b", "1.5b")]
    [string]$Model = "0.5b",
    [switch]$WithEmbedder,
    [switch]$VerifyOnly
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$ModelsDir = if ($env:MODELS_DIR) { $env:MODELS_DIR } else { Join-Path $Root "infrastructure\models" }
$LlamaDir = if ($env:LLAMA_DIR) { $env:LLAMA_DIR } else { Join-Path $Root "infrastructure\llama" }
$ServerExe = if ($env:LLAMA_SERVER_EXE) { $env:LLAMA_SERVER_EXE } else { Join-Path $LlamaDir "llama-server.exe" }
$PythonExe = if ($env:PYTHON_EXE) { $env:PYTHON_EXE } else { "python" }
if (-not (Get-Command $PythonExe -ErrorAction SilentlyContinue)) {
    throw "Python not found ('$PythonExe'). Run scripts\install.ps1 first."
}
New-Item -ItemType Directory -Force -Path $LlamaDir, $ModelsDir | Out-Null

# Pinned SHA-256 values are only set where verified. Unknown hashes are
# computed and printed (never silently trusted as pinned).
$Models = @{
    "0.5b" = @{
        File   = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
        Url    = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
        Size   = "~469 MB"
        Sha256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
    }
    "1.5b" = @{
        File   = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
        Url    = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
        Size   = "~1.07 GB"
        Sha256 = ""
    }
}
$EmbedFile = "multilingual-e5-small-q8_0.gguf"
$EmbedUrl = "https://huggingface.co/cstr/multilingual-e5-small-GGUF/resolve/main/multilingual-e5-small-q8_0.gguf"
$EmbedSha = ""   # not pinned here; verify against the publisher's checksum if available
$LlamaZipUrl = "https://github.com/ggml-org/llama.cpp/releases/download/b13559/llama-b13559-bin-win-cpu-x64.zip"

function Test-GgufMagic([string]$Path) {
    $fs = [System.IO.File]::OpenRead($Path)
    try {
        $buf = New-Object byte[] 4
        $n = $fs.Read($buf, 0, 4)
        if ($n -lt 4) { return $false }
        return ([System.Text.Encoding]::ASCII.GetString($buf) -eq "GGUF")
    } finally { $fs.Close() }
}

function Verify-ModelFile([string]$Path, [string]$ExpectedSha, [string]$Label) {
    if (-not (Test-Path $Path)) { throw "$Label missing at $Path" }
    $item = Get-Item $Path
    if ($item.Length -lt 16MB) { throw "$Label is unexpectedly small ($($item.Length) bytes) - download may be incomplete. Re-run setup-model.ps1 to resume." }
    if (-not (Test-GgufMagic $Path)) {
        throw "$Label at $Path is not a valid GGUF file (bad header). Move or delete the corrupt file and re-run setup-model.ps1."
    }
    $hash = (Get-FileHash -Algorithm SHA256 -Path $Path).Hash.ToLower()
    if ($ExpectedSha) {
        if ($hash -ne $ExpectedSha.ToLower()) {
            throw "$Label checksum mismatch (expected $ExpectedSha, got $hash). Move or delete the corrupt file and re-run setup-model.ps1."
        }
        Write-Host "[ok] $Label SHA-256 verified: $hash"
    } elseif ($env:VERIFY_MODEL_SHA256) {
        if ($hash -ne $env:VERIFY_MODEL_SHA256.ToLower()) {
            throw "$Label checksum mismatch against VERIFY_MODEL_SHA256 (got $hash)."
        }
        Write-Host "[ok] $Label SHA-256 matches VERIFY_MODEL_SHA256: $hash"
    } else {
        Write-Host "[info] $Label SHA-256 (unpinned): $hash"
    }
}

# ---- 1. llama.cpp CPU server ----
if ($VerifyOnly) {
    Write-Host "[verify-only] checking existing files ..."
} elseif (-not (Test-Path $ServerExe)) {
    Write-Host "Downloading llama.cpp CPU server (~26 MB) from GitHub releases ..."
    $Zip = Join-Path $LlamaDir "llama-win-cpu-x64.zip"
    & $PythonExe (Join-Path $PSScriptRoot "pdownload.py") $LlamaZipUrl $Zip 4
    if ($LASTEXITCODE -ne 0) { throw "llama.cpp download failed." }
    Expand-Archive -Path $Zip -DestinationPath $LlamaDir -Force
    if (-not (Test-Path $ServerExe)) { throw "llama-server.exe not found after extraction in $LlamaDir." }
    Write-Host "llama.cpp installed: $ServerExe"
} else {
    Write-Host "llama-server.exe already present: $ServerExe"
}

# ---- 2. chat model ----
$sel = $Models[$Model]
$ModelPath = Join-Path $ModelsDir $sel.File
if (-not (Test-Path $ModelPath)) {
    if ($VerifyOnly) { throw "Model not downloaded yet: $ModelPath" }
    Write-Host "Downloading $($sel.File) ($($sel.Size)) - resumable, may take a while on slow links ..."
    $dlArgs = @((Join-Path $PSScriptRoot "pdownload.py"), $sel.Url, $ModelPath, "8")
    if ($sel.Sha256) { $dlArgs += @("--sha256", $sel.Sha256) }
    & $PythonExe @dlArgs
    if ($LASTEXITCODE -ne 0) { throw "Model download failed or was interrupted. Re-run this script to resume." }
} else {
    Write-Host "Model already present: $ModelPath"
}
Verify-ModelFile $ModelPath $sel.Sha256 $sel.File

# ---- 3. optional multilingual embedder ----
if ($WithEmbedder -or $VerifyOnly) {
    $EmbedPath = Join-Path $ModelsDir $EmbedFile
    if (-not (Test-Path $EmbedPath) -and $WithEmbedder -and -not $VerifyOnly) {
        Write-Host "Downloading $EmbedFile (~126 MB) ..."
        $dlArgs = @((Join-Path $PSScriptRoot "pdownload.py"), $EmbedUrl, $EmbedPath, "8")
        if ($EmbedSha) { $dlArgs += @("--sha256", $EmbedSha) }
        & $PythonExe @dlArgs
        if ($LASTEXITCODE -ne 0) { throw "Embedder download failed. Re-run with -WithEmbedder to resume." }
    } elseif (Test-Path $EmbedPath) {
        Write-Host "Embedder already present: $EmbedPath"
    } else {
        Write-Host "Embedder not installed (optional)."
    }
    if (Test-Path $EmbedPath) { Verify-ModelFile $EmbedPath $EmbedSha $EmbedFile }
}

Write-Host ""
Write-Host "Model setup complete." -ForegroundColor Green
Write-Host "Selected model: $ModelPath"
Write-Host "Note: Qwen2.5 models here are lightweight CPU development models, not DeepSeek-V3.2."
