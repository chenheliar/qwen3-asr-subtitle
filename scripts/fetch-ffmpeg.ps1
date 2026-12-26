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

$url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-lgpl.zip"
$zip = Join-Path $env:TEMP "ffmpeg-win64-lgpl.zip"
$extract = Join-Path $env:TEMP "ffmpeg-win64-lgpl"

Write-Host "Downloading ffmpeg (LGPL static build) ..."
Invoke-WebRequest -Uri $url -OutFile $zip
if (Test-Path $extract) { Remove-Item -Recurse -Force $extract }
Expand-Archive -Path $zip -DestinationPath $extract

$ffmpeg = Get-ChildItem -Path $extract -Recurse -Filter "ffmpeg.exe" | Select-Object -First 1
if (-not $ffmpeg) { throw "ffmpeg.exe not found in downloaded archive" }
Copy-Item $ffmpeg.FullName $target -Force
Write-Host "ffmpeg bundled at $target"
& $target -version | Select-Object -First 1
