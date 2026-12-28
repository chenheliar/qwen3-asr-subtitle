#!/usr/bin/env bash
# Fetch a static LGPL ffmpeg for local development on Linux (x86_64) and
# place it where Tauri expects the sidecar binary. macOS uses an ffmpeg
# already installed on PATH (e.g. brew install ffmpeg); Windows release
# builds use fetch-ffmpeg.ps1 instead.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p src-tauri/binaries

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)  triple="x86_64-unknown-linux-gnu" ;;
  Darwin-arm64)  triple="aarch64-apple-darwin" ;;
  Darwin-x86_64) triple="x86_64-apple-darwin" ;;
  *) echo "Unsupported platform; install ffmpeg and copy it to src-tauri/binaries/ffmpeg-<triple>" >&2; exit 1 ;;
esac

target="src-tauri/binaries/ffmpeg-$triple"
if [ -x "$target" ]; then
  echo "ffmpeg already present: $target"
  exit 0
fi

if command -v ffmpeg >/dev/null 2>&1; then
  cp "$(command -v ffmpeg)" "$target"
elif [ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ]; then
  # Pinned to an immutable BtbN autobuild release; bump URL + checksum together.
  url="https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-12-26-12-40/ffmpeg-N-130956-g65a7c554fe-linux64-lgpl.tar.xz"
  expected="a8a5f47af21930eeb8f059b098cffa0137ce3f11969395c72c58aa588a2407e3"
  echo "Downloading static ffmpeg ..."
  tmp="$(mktemp -d)"
  curl -fL "$url" -o "$tmp/ffmpeg.tar.xz"
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$tmp/ffmpeg.tar.xz" | awk '{print $1}')"
  else
    actual="$(shasum -a 256 "$tmp/ffmpeg.tar.xz" | awk '{print $1}')"
  fi
  if [ "$actual" != "$expected" ]; then
    rm -rf "$tmp"
    echo "ffmpeg archive checksum mismatch: expected $expected, got $actual" >&2
    exit 1
  fi
  tar -xf "$tmp/ffmpeg.tar.xz" -C "$tmp"
  cp "$(find "$tmp" -type f -name ffmpeg | head -n 1)" "$target"
  rm -rf "$tmp"
else
  echo "ffmpeg not found on PATH; install it first (e.g. brew install ffmpeg)" >&2
  exit 1
fi
chmod +x "$target"
"$target" -version | head -1
echo "ffmpeg bundled at $target"
