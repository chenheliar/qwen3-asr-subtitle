# Package optional downloadable components into dist/ for GitHub Release assets.
# Run from the repository root after fetch-llama.ps1 and fetch-sherpa.ps1.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$llama = Join-Path $root "src-tauri\binaries\llama"
$sherpa = Join-Path $root "src-tauri\binaries\sherpa"
$dist = Join-Path $root "dist"
New-Item -ItemType Directory -Force -Path $dist | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem

$cudaStage = Join-Path $env:TEMP "qwen3-asr-cuda-pack"
if (Test-Path $cudaStage) { Remove-Item -Recurse -Force $cudaStage }
New-Item -ItemType Directory -Force -Path $cudaStage | Out-Null
foreach ($name in @("ggml-cuda.dll", "cublasLt64_13.dll", "cublas64_13.dll", "cudart64_13.dll")) {
    $src = Join-Path $llama $name
    if (-not (Test-Path $src)) { throw "Missing CUDA component file: $src" }
    Copy-Item $src (Join-Path $cudaStage $name) -Force
}
$cudaZip = Join-Path $dist "qwen3-asr-cuda-win-x64.zip"
if (Test-Path $cudaZip) { Remove-Item $cudaZip -Force }
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    $cudaStage, $cudaZip, [System.IO.Compression.CompressionLevel]::Optimal, $false)

foreach ($name in @("sherpa-onnx-offline-speaker-diarization.exe", "pyannote-segmentation-3-0.onnx", "3dspeaker_eres2net.onnx", "onnxruntime.dll")) {
    $src = Join-Path $sherpa $name
    if (-not (Test-Path $src)) { throw "Missing diarization component file: $src" }
}
$diaZip = Join-Path $dist "qwen3-asr-diarization-win-x64.zip"
if (Test-Path $diaZip) { Remove-Item $diaZip -Force }
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    $sherpa, $diaZip, [System.IO.Compression.CompressionLevel]::Optimal, $false)

$sums = @()
foreach ($name in @("qwen3-asr-cuda-win-x64.zip", "qwen3-asr-diarization-win-x64.zip")) {
    $path = Join-Path $dist $name
    $hash = (Get-FileHash -Algorithm SHA256 -Path $path).Hash.ToLower()
    $sums += "$hash  $name"
    Write-Host ("{0} {1:N1} MB" -f $name, ((Get-Item $path).Length / 1MB))
}
[System.IO.File]::WriteAllText(
    (Join-Path $dist "SHA256SUMS.txt"),
    (($sums -join "`n") + "`n"),
    (New-Object System.Text.UTF8Encoding($false)))
