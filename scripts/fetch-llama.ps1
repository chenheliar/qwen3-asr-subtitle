# Download the pinned llama.cpp Windows CUDA 13.5 x64 build plus its CUDA
# runtime DLLs and place everything where Tauri bundles it as resources.
# CUDA only: no Vulkan/CPU build is downloaded or kept.
# Run from the repository root:
#   powershell -ExecutionPolicy Bypass -File scripts/fetch-llama.ps1
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root "src-tauri\binaries\llama"
$required = @(
    "llama-server.exe",
    "llama-server-impl.dll",
    "llama-common.dll",
    "mtmd.dll",
    "llama.dll",
    "ggml.dll",
    "ggml-base.dll",
    "ggml-cuda.dll",
    "libomp.dll",
    "cudart64_13.dll",
    "cublas64_13.dll",
    "cublasLt64_13.dll",
    "msvcp140.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll"
)
$missing = @($required | Where-Object { -not (Test-Path (Join-Path $dest $_)) })
if ($missing.Count -eq 0) {
    Write-Host "llama.cpp CUDA build already present in $dest"
    exit 0
}
New-Item -ItemType Directory -Force -Path $dest | Out-Null

function Get-PinnedFile([string]$Url, [string]$OutFile, [string]$Sha256) {
    if (-not (Test-Path $OutFile) -or ((Get-FileHash -Algorithm SHA256 -Path $OutFile).Hash.ToLower() -ne $Sha256)) {
        Write-Host "Downloading $Url ..."
        Invoke-WebRequest -Uri $Url -OutFile $OutFile
    }
    $actual = (Get-FileHash -Algorithm SHA256 -Path $OutFile).Hash.ToLower()
    if ($actual -ne $Sha256) {
        throw "checksum mismatch for $Url : expected $Sha256, got $actual"
    }
}

# Pinned llama.cpp release with a Windows CUDA 13.5 x64 asset; bump the tag,
# asset names and checksums together.
$llamaTag = "b13729"
$baseUrl = "https://github.com/ggml-org/llama.cpp/releases/download/$llamaTag"
$llamaAsset = "llama-b13729-bin-win-cuda-13.5-x64.zip"
$llamaSha256 = "bcad9b1d3b06ce9bdd490c50f86adc8472035a480cb2d4d342e025524c2276ca"
$cudartAsset = "cudart-llama-bin-win-cuda-13.5-x64.zip"
$cudartSha256 = "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba"

$tmp = Join-Path $env:TEMP "qwen3-asr-llama-cuda"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$llamaZip = Join-Path $tmp $llamaAsset
$cudartZip = Join-Path $tmp $cudartAsset
Get-PinnedFile "$baseUrl/$llamaAsset" $llamaZip $llamaSha256
Get-PinnedFile "$baseUrl/$cudartAsset" $cudartZip $cudartSha256

$llamaExtract = Join-Path $tmp "llama"
$cudartExtract = Join-Path $tmp "cudart"
foreach ($dir in @($llamaExtract, $cudartExtract)) {
    if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
}
Expand-Archive -Path $llamaZip -DestinationPath $llamaExtract
Expand-Archive -Path $cudartZip -DestinationPath $cudartExtract

# Replace the directory so stale Vulkan/CPU files never remain.
if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
New-Item -ItemType Directory -Force -Path $dest | Out-Null
foreach ($zipDir in @($llamaExtract, $cudartExtract)) {
    Get-ChildItem -Path $zipDir -Recurse -File | ForEach-Object {
        Copy-Item $_.FullName (Join-Path $dest $_.Name) -Force
    }
}

# VC++ runtime DLLs required by the bundled binaries.
foreach ($dll in @("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")) {
    $src = Join-Path $env:SystemRoot "System32\$dll"
    if (-not (Test-Path $src)) { throw "Missing VC++ runtime DLL: $src" }
    Copy-Item $src (Join-Path $dest $dll) -Force
}

# Keep only what llama-server needs at runtime; the release archive also
# ships CLI tools and extra backends that would bloat the installer.
$keep = @(
    "llama-server.exe", "llama-server-impl.dll", "llama-common.dll", "mtmd.dll",
    "llama.dll", "ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "libomp.dll",
    "cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll",
    "msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll",
    "LICENSE-LLVM-OpenMP"
)
foreach ($item in Get-ChildItem $dest -File) {
    if ($item.Name -like "ggml-cpu-*.dll") { continue }
    if ($keep -contains $item.Name) { continue }
    Remove-Item $item.FullName -Force
}

foreach ($name in $required) {
    if (-not (Test-Path (Join-Path $dest $name))) { throw "Missing after extract: $name" }
}
Write-Host "llama.cpp CUDA $llamaTag bundled into $dest :"
Get-ChildItem $dest | ForEach-Object { Write-Host "  $($_.Name)" }
