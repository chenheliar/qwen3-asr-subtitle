# Download the llama.cpp Windows Vulkan build (runs GGUF models on any
# Vulkan GPU, ~39 MB) and place the server binary + DLLs where Tauri
# bundles them into the installer as resources.
# Run from the repository root:
#   powershell -ExecutionPolicy Bypass -File scripts/fetch-llama.ps1
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root "src-tauri\binaries\llama"
if ((Test-Path (Join-Path $dest "llama-server.exe")) -or
    (Test-Path (Join-Path $dest "llama.exe"))) {
    Write-Host "llama.cpp already present in $dest"
    exit 0
}
New-Item -ItemType Directory -Force -Path $dest | Out-Null

# Resolve the newest llama.cpp nightly build with a Windows Vulkan x64
# asset. (Versioned releases carry no binary assets; the bNNNNN
# prereleases do, and not every one has finished uploading.)
$headers = @{ "User-Agent" = "qwen3-asr-subtitle-build" }
$releases = Invoke-RestMethod -Headers $headers `
    -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
$release = $null
$asset = $null
foreach ($candidate in $releases) {
    $found = $candidate.assets |
        Where-Object { $_.name -like "llama-*-bin-win-vulkan-x64.zip" } |
        Select-Object -First 1
    if ($found) { $release = $candidate; $asset = $found; break }
}
if (-not $asset) { throw "No win-vulkan-x64 asset in recent llama.cpp releases" }

$zip = Join-Path $env:TEMP $asset.name
$extract = Join-Path $env:TEMP "llama-vulkan-extract"
Write-Host "Downloading $($asset.name) ..."
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zip
if (Test-Path $extract) { Remove-Item -Recurse -Force $extract }
Expand-Archive -Path $zip -DestinationPath $extract

# Keep the server binary and every DLL it needs; drop the other tools.
$keep = Get-ChildItem -Path $extract -Recurse -File |
    Where-Object { $_.Extension -eq ".dll" -or $_.Name -in @("llama-server.exe", "llama.exe") }
foreach ($file in $keep) {
    Copy-Item $file.FullName (Join-Path $dest $file.Name) -Force
}
Write-Host "llama.cpp $($release.tag_name) bundled into $dest :"
Get-ChildItem $dest | ForEach-Object { Write-Host "  $($_.Name)" }
