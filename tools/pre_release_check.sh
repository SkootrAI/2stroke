#!/usr/bin/env bash
# Single-command pre-release verification gate for 2stroke.
# Builds the binary and all host/fuzz-replay tests, runs ctest -L host,
# and optionally runs tools/model_smoke_check.py against a live server.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${1:-$ROOT/build-metal}"
if [ ! -d "$BUILD_DIR" ] && [ -d "$ROOT/build" ]; then
  BUILD_DIR="$ROOT/build"
fi

echo "==> Building 2stroke + host tests in $BUILD_DIR"
cmake --build "$BUILD_DIR" --target 2stroke tests

echo "==> Running host unit tests + all fuzz corpus replays (ctest -L host)"
JOBS=$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)
ctest --test-dir "$BUILD_DIR" -L host -j"$JOBS" --output-on-failure

if [ -n "${SMOKE_URL:-}" ] && [ -n "${SMOKE_MODEL:-}" ]; then
  echo "==> Running live model smoke checks against $SMOKE_URL ($SMOKE_MODEL)"
  EXTRA=()
  if [ -n "${SMOKE_API_KEY_FILE:-}" ]; then
    EXTRA+=(--api-key-file "$SMOKE_API_KEY_FILE")
  fi
  python3 "$ROOT/tools/model_smoke_check.py" --url "$SMOKE_URL" --model "$SMOKE_MODEL" "${EXTRA[@]}"
fi

echo "==> PRE-RELEASE CHECKS PASSED"
