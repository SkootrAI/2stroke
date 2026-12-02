#!/usr/bin/env bash
# Builds blocks/score.hip with the host device layer (clang) and compares it with the host version. usage: run_score.sh OUTDIR
set -euo pipefail
out=${1:?output directory}
cd "$(dirname "$0")/../../.."
mkdir -p "$out"
CXX=${CXX:-clang++}
FL="-std=c++17 -O2 -Wall -Wextra -Wno-deprecated-declarations -Wno-unknown-pragmas -Wno-unused-function -ffp-contract=off -pthread"
$CXX $FL -Itests/blocks/emu -Isrc -x c++ -c src/blocks/score.hip -o "$out/score.o"
$CXX $FL -Itests/blocks/emu -Isrc -Itests tests/test_main.cpp tests/blocks/test_score_emu.cpp tests/lm/host_dense.cpp tests/blocks/emu/emu.cpp \
  src/core/status.cpp src/core/log.cpp src/core/env.cpp src/backend/backend.cpp src/backend/host/host_backend.cpp src/blocks/matrix.cpp src/blocks/attn_decode.cpp src/blocks/attn_prefill.cpp \
  "$out/score.o" -o "$out/score_test"
"$out/score_test"
