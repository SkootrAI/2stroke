#!/usr/bin/env bash
# The decode attention kernels as written, on the host device layer (clang): the record process of the GPU tests and its check.
# usage: tests/blocks/emu_attn/run.sh OUTDIR [filter...]
set -euo pipefail
out=${1:?output directory}; shift
cd "$(dirname "$0")/../../.."
mkdir -p "$out"; out=$(cd "$out" && pwd)
CXX=${CXX:-clang++}
FL="-std=c++17 -O2 -Wall -Wextra -Wno-deprecated-declarations -Wno-unknown-pragmas -Wno-unused-function -Wno-pass-failed -ffp-contract=off -pthread ${EXTRA:-}"
HOST="tests/test_main.cpp src/core/status.cpp src/core/log.cpp src/core/env.cpp src/backend/backend.cpp src/blocks/attn_decode.cpp tests/blocks/test_attn_ref.cpp"
$CXX $FL -DTS_ATTN_RECORD=0 -Isrc -Itests/blocks $HOST tests/blocks/test_attn_gpu.cpp -o "$out/check"
objs=""
for f in src/blocks/attn_decode*.hip tests/blocks/test_attn_*.hip; do
  o="$out/$(basename "$f").o"
  $CXX $FL -Itests/blocks/emu_attn -Itests/blocks/emu -Isrc -Itests/blocks -x c++ -c "$f" -o "$o" &
  objs+=" $o"
done
wait
$CXX $FL -DTS_ATTN_RECORD=1 -DTS_ATTN_EMU=1 -Itests/blocks/emu -Isrc -Itests/blocks $HOST src/backend/host/host_backend.cpp tests/blocks/emu/emu.cpp tests/blocks/test_attn_gpu.cpp $objs -o "$out/record"
export TWOSTROKE_ATTN_REC="$out/rec"
mkdir -p "$TWOSTROKE_ATTN_REC"
[ $# -gt 0 ] || set -- 'attn_gpu_errors*' attn_gpu_repeatable attn_gpu_options attn_gpu_graph attn_gpu_fp16_range attn_gpu_shape_without_class attn_gpu_split_merge
"$out/record" "$@" > "$out/record.log" 2>&1 || { tail -20 "$out/record.log"; exit 1; }
"$out/check" "$@"
