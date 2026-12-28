# Download a static LGPL ffmpeg build and place it where Tauri expects
# the sidecar binary, so it gets bundled into the installer.
# Run from the repository root:  powershell -ExecutionPolicy Bypass -File scripts/fetch-ffmpeg.ps1
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$binDir = Join-Path $root "src-tauri\binaries"
$target = Join-Path $binDir "ffmpeg-x86_64-pc-windows-msvc.exe"
if (Test-Path $target) {
    Write-Host "ffmpeg already present: $target"
    exit 0
}
New-Item -ItemType Directory -Force -Path $binDir | Out-Null

# Pinned to an immutable BtbN autobuild release; bump URL + checksum together.
$url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-12-26-12-40/ffmpeg-N-130956-g65a7c554fe-win64-lgpl.zip"
$expectedSha256 = "74328c830fc25bf15ba66e94eaa35a28844b3c745f802c687df308e9cc32d425"
$zip = Join-Path $env:TEMP "ffmpeg-win64-lgpl.zip"
$extract = Join-Path $env:TEMP "ffmpeg-win64-lgpl"

Write-Host "Downloading ffmpeg (LGPL static build) ..."
Invoke-WebRequest -Uri $url -OutFile $zip
$actualSha256 = (Get-FileHash -Algorithm SHA256 -Path $zip).Hash.ToLower()
if ($actualSha256 -ne $expectedSha256) {
    throw "ffmpeg archive checksum mismatch: expected $expectedSha256, got $actualSha256"
}
if (Test-Path $extract) { Remove-Item -Recurse -Force $extract }
Expand-Archive -Path $zip -DestinationPath $extract

$ffmpeg = Get-ChildItem -Path $extract -Recurse -Filter "ffmpeg.exe" | Select-Object -First 1
if (-not $ffmpeg) { throw "ffmpeg.exe not found in downloaded archive" }
Copy-Item $ffmpeg.FullName $target -Force
Write-Host "ffmpeg bundled at $target"
& $target -version | Select-Object -First 1
