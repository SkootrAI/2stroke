#!/usr/bin/env bash
# Builds the block kernels with the host device layer (clang) and runs the record and check processes of the linear tests
# on them, in the WMMA operand forms of gfx12 and gfx11. usage: tests/blocks/emu/run.sh OUTDIR [filter...]
set -euo pipefail
out=${1:?output directory}; shift
cd "$(dirname "$0")/../../.."
mkdir -p "$out"; out=$(cd "$out" && pwd)
CXX=${CXX:-clang++}
FL="-std=c++17 -O2 -Wall -Wextra -Wno-deprecated-declarations -Wno-unknown-pragmas -Wno-unused-function -Wno-pass-failed -ffp-contract=off -pthread"
HOST="tests/test_main.cpp src/core/status.cpp src/core/log.cpp src/core/env.cpp src/core/thread_pool.cpp src/kernels/dense/dense_format.cpp"
REF="src/ref/qwen3.cpp src/ref/parallel.cpp src/ref/gemm.cpp src/weights/safetensors.cpp src/server/json.cpp"
DEV="src/blocks/embed.hip src/blocks/norm.hip src/blocks/gemm_bf16.hip src/blocks/step_end.hip src/kernels/dense/gemv.hip"
DEV+=" src/blocks/nvfp4_gemv.hip src/blocks/nvfp4_gemv_copies.hip src/blocks/nvfp4_gemm.hip src/blocks/nvfp4_gemm_table.hip tests/blocks/nvfp4_table_fixed.hip tests/blocks/linear_fixed_nvfp4.hip tests/blocks/nvfp4_waves.hip"
LIB="src/blocks/linear.cpp src/blocks/mlp.cpp src/blocks/head.cpp src/blocks/matrix.cpp src/backend/host/host_backend.cpp src/backend/backend.cpp tests/blocks/emu/emu.cpp tests/blocks/emu/stubs.cpp"
NV="src/blocks/nvfp4_format.cpp"
for t in linear nvfp4; do
  $CXX $FL -DTS_BLOCKS_RECORD=0 -Isrc -Itests/blocks $HOST $REF $NV src/blocks/matrix.cpp tests/blocks/test_${t}_gpu.cpp -o "$out/check_$t" &
done
wait
for form in 12 11; do
  objs=""
  for f in $DEV; do
    o="$out/$(basename $f).$form.o"
    $CXX $FL -DTS_TILE_GFX$form=1 -Itests/blocks/emu -Isrc -x c++ -c $f -o "$o" &
    objs+=" $o"
  done
  wait
  for t in linear nvfp4; do
    $CXX $FL -DTS_TILE_GFX$form=1 -DTS_BLOCKS_RECORD=1 -DTS_BLOCKS_EMU=1 -Itests/blocks/emu -Isrc -Itests/blocks $HOST $LIB $NV tests/blocks/test_${t}_gpu.cpp $objs -o "$out/record_$t$form"
  done
done
export TWOSTROKE_BLOCKS_SMALL=1
for form in 12 11; do
  echo "== gfx$form operand form"
  export TWOSTROKE_BLOCKS_RECORDS="$out/rec$form"
  for t in linear nvfp4; do
    "$out/record_$t$form" "$@"
    "$out/check_$t" "$@"
  done
done
