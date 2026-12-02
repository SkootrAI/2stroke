#!/usr/bin/env bash
# The prefill and decode attention kernels as they are, run by the host device layer (clang): builds the record process of
# the prefill tests for both WMMA operand forms, then records and checks. usage: run.sh OUTDIR [--orders N] [filter...]
set -euo pipefail
out=${1:?output directory}; shift
orders=8
[ "${1:-}" = --orders ] && { orders=$2; shift 2; }
cd "$(dirname "$0")/../../.."
mkdir -p "$out"; out=$(cd "$out" && pwd)
CXX=${CXX:-clang++}
FL="-std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -Wno-deprecated-declarations -Wno-unused-function -Wno-pass-failed -ffp-contract=off -pthread"
INC="-Itests/blocks/emu_prefill -Itests/blocks/emu_attn -Itests/blocks/emu -Isrc -Itests/blocks"
HOST="tests/test_main.cpp src/core/status.cpp src/core/log.cpp src/core/env.cpp src/blocks/attn_decode.cpp src/blocks/attn_prefill.cpp tests/blocks/test_attn_ref.cpp tests/blocks/test_attn_prefill.cpp tests/blocks/test_wmma_probe.cpp"
DEV="$(echo src/blocks/attn_prefill*.hip) $(echo src/blocks/attn_decode*.hip) tests/blocks/test_attn_kernels.hip tests/blocks/test_attn_four_chains.hip"
DEV+=" $(echo tests/blocks/test_attn_fixed_*.hip tests/blocks/test_prefill_fixed_*.hip tests/blocks/test_wmma_probe.hip)"
$CXX $FL -DTS_ATTN_RECORD=0 -Isrc -Itests/blocks $HOST src/backend/backend.cpp -o "$out/check"
for form in 12 11; do
  objs=""
  for f in $DEV; do
    o="$out/$(basename $f).$form.o"
    $CXX $FL -DTS_TILE_GFX$form=1 $INC -x c++ -c $f -o "$o" &
    objs+=" $o"
  done
  wait
  $CXX $FL -DTS_TILE_GFX$form=1 -DTS_ATTN_RECORD=1 -DTS_ATTN_EMU=1 $INC $HOST src/backend/backend.cpp src/backend/host/host_backend.cpp tests/blocks/emu/emu.cpp $objs -o "$out/record$form"
done
for form in 12 11; do
  list=$(seq 0 $((orders - 1)))
  [ $form = 11 ] && list="$list 8"  # the step of gfx11 as it is
  for o in $list; do
    echo "== gfx$form operand form, order $o"
    export TWOSTROKE_ATTN_REC="$out/rec$form-$o" TWOSTROKE_EMU_ORDER=$o
    mkdir -p "$TWOSTROKE_ATTN_REC"
    "$out/record$form" "$@" > "$out/record$form-$o.log" 2>&1 || { tail -20 "$out/record$form-$o.log"; exit 1; }
    "$out/check" "$@"
  done
done
