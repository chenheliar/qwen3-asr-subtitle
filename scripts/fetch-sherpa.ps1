# Fetch the pinned sherpa-onnx speaker diarization CLI, its ONNX models and
# the VC++ runtime DLLs the C++ CLI needs into src-tauri/binaries/sherpa.
# Run from the repository root:
#   powershell -ExecutionPolicy Bypass -File scripts/fetch-sherpa.ps1
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root "src-tauri\binaries\sherpa"
$exeTarget = Join-Path $dest "sherpa-onnx-offline-speaker-diarization.exe"
$segTarget = Join-Path $dest "pyannote-segmentation-3-0.onnx"
$embTarget = Join-Path $dest "3dspeaker_eres2net.onnx"
if ((Test-Path $exeTarget) -and (Test-Path $segTarget) -and (Test-Path $embTarget)) {
    Write-Host "sherpa-onnx diarization already present: $dest"
    exit 0
}
New-Item -ItemType Directory -Force -Path $dest | Out-Null

function Get-PinnedFile([string]$Url, [string]$OutFile, [string]$Sha256) {
    if (-not (Test-Path $OutFile) -or ((Get-FileHash -Algorithm SHA256 -Path $OutFile).Hash.ToLower() -ne $Sha256)) {
        Write-Host "Downloading $Url ..."
        # -sS keeps the progress meter off stderr; --http1.1 +
        # Connection: close avoid the connection staying open after the
        # body is complete (observed in CI: download reaches 100% but
        # curl never exits, then --retry repeats the hang for ~45 min).
        # --max-time/--speed-time bound every attempt.
        & curl.exe -sS -L --fail --http1.1 -H "Connection: close" --retry 2 --retry-delay 5 --connect-timeout 30 --max-time 300 --speed-limit 1024 --speed-time 60 -o $OutFile $Url
        if ($LASTEXITCODE -ne 0) { throw "sherpa-onnx download failed" }
        Write-Host "Downloaded $((Get-Item $OutFile).Length) bytes -> $OutFile"
    }
    $actual = (Get-FileHash -Algorithm SHA256 -Path $OutFile).Hash.ToLower()
    if ($actual -ne $Sha256) {
        throw "checksum mismatch for $Url : expected $Sha256, got $actual"
    }
}

function Expand-TarBz2([string]$Archive, [string]$DestDir) {
    # Windows' bundled tar.exe (bsdtar) can hang forever on bzip2 archives
    # on CI runners (actions/virtual-environments#282); extract with
    # Python's stdlib instead.
    Write-Host "Extracting $Archive ..."
    & python -c "import sys,tarfile; tarfile.open(sys.argv[1],'r:bz2').extractall(sys.argv[2])" $Archive $DestDir
    if ($LASTEXITCODE -ne 0) { throw "tar.bz2 extraction failed: $Archive" }
}

$tmp = Join-Path $env:TEMP "qwen3-asr-sherpa"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

# Pinned sherpa-onnx v2.0.4 Windows x64 shared release (no TTS).
$sherpaArc = Join-Path $tmp "sherpa-win.tar.bz2"
Get-PinnedFile "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.4/sherpa-onnx-v2.0.4-win-x64-shared-MD-Release-no-tts.tar.bz2" $sherpaArc "1499cb2ef70798fec2cd9061ef7d632b4cd437bb6505d253d19f8fa4156bba24"
$sherpaDir = Join-Path $tmp "sherpa-win"
if (Test-Path $sherpaDir) { Remove-Item -Recurse -Force $sherpaDir }
New-Item -ItemType Directory -Force -Path $sherpaDir | Out-Null
Expand-TarBz2 $sherpaArc $sherpaDir
$binDir = Join-Path $sherpaDir "sherpa-onnx-v2.0.4-win-x64-shared-MD-Release-no-tts\bin"
Copy-Item (Join-Path $binDir "sherpa-onnx-offline-speaker-diarization.exe") $exeTarget -Force
Copy-Item (Join-Path $binDir "onnxruntime.dll") $dest -Force
Copy-Item (Join-Path $binDir "onnxruntime_providers_shared.dll") $dest -Force

# VC++ runtime DLLs needed by the C++ CLI.
foreach ($dll in @("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")) {
    $src = Join-Path $env:SystemRoot "System32\$dll"
    if (-not (Test-Path $src)) { throw "Missing VC++ runtime DLL: $src" }
    Copy-Item $src (Join-Path $dest $dll) -Force
}

# Pyannote segmentation model (from the pinned tarball).
$segArc = Join-Path $tmp "pyannote-seg.tar.bz2"
Get-PinnedFile "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2" $segArc "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488"
$segDir = Join-Path $tmp "pyannote-seg"
if (Test-Path $segDir) { Remove-Item -Recurse -Force $segDir }
New-Item -ItemType Directory -Force -Path $segDir | Out-Null
Expand-TarBz2 $segArc $segDir
Copy-Item (Join-Path $segDir "sherpa-onnx-pyannote-segmentation-3-0\model.onnx") $segTarget -Force

# 3D-Speaker embedding model.
$embArc = Join-Path $tmp "3dspeaker_eres2net.onnx"
Get-PinnedFile "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx" $embArc "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498"
Copy-Item $embArc $embTarget -Force

Write-Host "sherpa-onnx diarization bundled into $dest :"
Get-ChildItem $dest | ForEach-Object { Write-Host "  $($_.Name)" }
