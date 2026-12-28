# Fetch sherpa-onnx (speaker diarization + VAD) shared libraries into
# src-tauri/resources/sherpa/ so they ship inside the app bundle.
#
# We use the official prebuilt Windows x64 shared (MD, no-TTS) release.
# The Rust side loads sherpa-onnx-c-api.dll at runtime via libloading,
# so no link-time dependency is needed. The DLLs depend on the MSVC
# runtime (vcruntime140.dll etc.), which the NSIS installer already
# ensures via the VC++ redistributable check, plus onnxruntime.dll
# which is bundled in the same archive.
#
# Also downloads the two small ONNX models used at runtime:
#   - pyannote segmentation-3.0 (speaker segmentation)
#   - 3D-Speaker CAM++ zh-en (speaker embedding)
# Silero VAD model is already committed under resources/models/.
#
# Run before `tauri build` (CI does this; for local dev run manually).
# Idempotent: skips files that already exist.
$ErrorActionPreference = "Stop"

function Log($msg) {
    Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg)
}

function Download($url, $out) {
    Log "Downloading $url ..."
    # curl.exe ships with Windows and is far more reliable than
    # Invoke-WebRequest for large files on CI runners (which has been
    # observed to hang indefinitely). -sS keeps the progress meter off
    # stderr; --http1.1 + Connection: close avoid the connection staying
    # open after the body is complete (observed: download reaches 100%
    # but curl never exits, then --retry repeats the hang).
    # --max-time/--speed-time bound every attempt.
    & curl.exe -sS -L --fail --http1.1 -H "Connection: close" --retry 2 --retry-delay 5 --connect-timeout 30 --max-time 300 --speed-limit 1024 --speed-time 60 -o $out $url
    if ($LASTEXITCODE -ne 0) { throw "curl download failed ($LASTEXITCODE): $url" }
    $size = (Get-Item $out).Length
    if ($size -le 0) { throw "downloaded file is empty: $out" }
    Log "Downloaded $size bytes -> $out"
}

function Extract-TarBz2($archive, $destDir) {
    Log "Extracting $archive ..."
    if (Test-Path $destDir) { Remove-Item -Recurse -Force $destDir }
    New-Item -ItemType Directory -Force -Path $destDir | Out-Null
    # tar ships with Windows 10+.
    & tar.exe -xjf $archive -C $destDir
    if ($LASTEXITCODE -ne 0) { throw "tar extraction failed: $archive" }
    Log "Extracted -> $destDir"
}

$version = "v2.0.4"
$asset = "sherpa-onnx-$version-win-x64-shared-MD-Release-no-tts.tar.bz2"
$url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/$version/$asset"

$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root "src-tauri/resources/sherpa"
New-Item -ItemType Directory -Force -Path $dest | Out-Null

$dll = Join-Path $dest "sherpa-onnx-c-api.dll"
if (Test-Path $dll) {
    Log "sherpa-onnx already present: $dll"
} else {
    $tmp = Join-Path $env:TEMP $asset
    Download $url $tmp
    $extract = Join-Path $env:TEMP "sherpa-onnx-extract"
    Extract-TarBz2 $tmp $extract
    $lib = Get-ChildItem -Path $extract -Recurse -Directory -Filter "lib" | Select-Object -First 1
    if (-not $lib) { throw "lib directory not found in $asset" }
    Copy-Item -Path (Join-Path $lib.FullName "*.dll") -Destination $dest -Force
    Remove-Item -Recurse -Force $extract
    Remove-Item -Force $tmp
    Log "sherpa-onnx DLLs -> $dest"
    Get-ChildItem $dest | ForEach-Object { Write-Host "  $($_.Name)  $($_.Length)" }
}

$models = @{
    "segmentation.onnx" = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
    "embedding.onnx"    = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
}
foreach ($name in $models.Keys) {
    $out = Join-Path $dest $name
    if (Test-Path $out) {
        Log "model already present: $name"
        continue
    }
    $modelUrl = $models[$name]
    if ($modelUrl.EndsWith(".tar.bz2")) {
        # The segmentation model ships as a tar.bz2 containing model.onnx;
        # extract it instead of saving the archive as the .onnx file.
        $tmpArchive = Join-Path $env:TEMP "sherpa-model-$name.tar.bz2"
        Download $modelUrl $tmpArchive
        $modelExtract = Join-Path $env:TEMP "sherpa-model-extract-$name"
        Extract-TarBz2 $tmpArchive $modelExtract
        $onnx = Get-ChildItem -Path $modelExtract -Recurse -File -Filter "*.onnx" | Select-Object -First 1
        if (-not $onnx) { throw "no .onnx file found in $modelUrl" }
        Copy-Item -Path $onnx.FullName -Destination $out -Force
        Remove-Item -Recurse -Force $modelExtract
        Remove-Item -Force $tmpArchive
    } else {
        Download $modelUrl $out
    }
    Log "model -> $out ($((Get-Item $out).Length) bytes)"
}
Log "fetch-sherpa done"
