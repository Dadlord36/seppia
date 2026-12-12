#!/usr/bin/env bash
# One-command Linux build (twin of scripts/build.ps1).
# Usage: scripts/build.sh [configure-preset] [build-preset] [targets...]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIGURE_PRESET="${1:-sm89}"
BUILD_PRESET="${2:-sm89-seppia}"
shift 2 || true
cmake --preset "$CONFIGURE_PRESET"
if [ "$#" -gt 0 ]; then
  cmake --build --preset "$BUILD_PRESET" -j "${JOBS:-16}" --target "$@"
else
  cmake --build --preset "$BUILD_PRESET" -j "${JOBS:-16}"
fi
