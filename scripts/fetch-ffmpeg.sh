#!/usr/bin/env bash
# Fetch a static ffmpeg for local development on Linux/macOS and place it
# where Tauri expects the sidecar binary. Windows release builds use
# fetch-ffmpeg.ps1 instead.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p src-tauri/binaries

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)  triple="x86_64-unknown-linux-gnu" ;;
  Darwin-arm64)  triple="aarch64-apple-darwin" ;;
  Darwin-x86_64) triple="x86_64-apple-darwin" ;;
  *) echo "Unsupported platform; install ffmpeg manually and copy it to src-tauri/binaries/ffmpeg-<triple>" >&2; exit 1 ;;
esac

target="src-tauri/binaries/ffmpeg-$triple"
if [ -x "$target" ]; then
  echo "ffmpeg already present: $target"
  exit 0
fi

if command -v ffmpeg >/dev/null 2>&1; then
  cp "$(command -v ffmpeg)" "$target"
else
  echo "Downloading static ffmpeg ..."
  tmp="$(mktemp -d)"
  curl -L "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz" \
    -o "$tmp/ffmpeg.tar.xz"
  tar -xf "$tmp/ffmpeg.tar.xz" -C "$tmp"
  cp "$tmp"/*/ffmpeg "$target"
  rm -rf "$tmp"
fi
chmod +x "$target"
"$target" -version | head -1
echo "ffmpeg bundled at $target"
