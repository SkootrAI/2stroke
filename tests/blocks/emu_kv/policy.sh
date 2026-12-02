#!/usr/bin/env bash
# FP16 through the KV policy against the FP16 kernels: the records of the decode and prefill tests, made by the host device
# layer with each, must be the same bytes, for both WMMA operand forms. usage: policy.sh OUTDIR [--orders N] [filter...]
set -euo pipefail
out=${1:?output directory}; shift
orders=8
[ "${1:-}" = --orders ] && { orders=$2; shift 2; }
cd "$(dirname "$0")/../../.."
mkdir -p "$out"; out=$(cd "$out" && pwd)
CXX=${CXX:-clang++}
FL="-std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -Wno-deprecated-declarations -Wno-unused-function -Wno-pass-failed -ffp-contract=off -pthread -DTS_KV_WITH_POLICY=1 ${EXTRA:-}"
INC="-Itests/blocks/emu_prefill -Itests/blocks/emu_attn -Itests/blocks/emu -Isrc -Itests/blocks"
HOST="tests/test_main.cpp src/core/status.cpp src/core/log.cpp src/core/env.cpp src/backend/backend.cpp src/backend/host/host_backend.cpp tests/blocks/emu/emu.cpp"
HOST+=" src/blocks/attn_decode.cpp src/blocks/attn_prefill.cpp src/blocks/attn_kv.cpp src/blocks/attn_kv_launch.cpp tests/blocks/test_attn_ref.cpp"
DEV="$(echo src/blocks/attn_prefill*.hip) $(echo src/blocks/attn_decode*.hip) tests/blocks/test_attn_kernels.hip tests/blocks/test_attn_four_chains.hip"
DEV+=" $(echo tests/blocks/test_attn_fixed_*.hip tests/blocks/test_prefill_fixed_*.hip tests/blocks/test_wmma_probe.hip)"
for form in 12 11; do
  objs=""
  : > "$out/list"
  for f in $DEV; do
    o="$out/$(basename "$f").$form.o"
    objs+=" $o"
    printf '%s\0%s\0' "$f" "$o" >> "$out/list"
  done
  xargs -0 -n 2 -P 4 sh -c "$CXX $FL -DTS_TILE_GFX$form=1 $INC -x c++ -c \"\$0\" -o \"\$1\"" < "$out/list"
  for which in fp16 policy; do
    def=""
    [ $which = policy ] && def=-DTS_ATTN_RIG_POLICY=1
    for t in "prefill tests/blocks/test_attn_prefill.cpp tests/blocks/test_wmma_probe.cpp" "decode tests/blocks/test_attn_gpu.cpp"; do
      set_name=${t%% *}
      $CXX $FL $def -DTS_TILE_GFX$form=1 -DTS_ATTN_RECORD=1 -DTS_ATTN_EMU=1 $INC $HOST ${t#* } $objs -o "$out/$set_name-$which-$form"
    done
  done
done
DECODE="attn_gpu_errors* attn_gpu_repeatable attn_gpu_options attn_gpu_graph attn_gpu_fp16_range attn_gpu_shape_without_class attn_gpu_split_merge"
set -f
[ $# -eq 0 ] || DECODE="$*"
compare() {  # name, filters, form, order
  local which
  for which in fp16 policy; do
    export TWOSTROKE_ATTN_REC="$out/rec/$1-$3-$4-$which" TWOSTROKE_EMU_ORDER=$4
    rm -rf "$TWOSTROKE_ATTN_REC"; mkdir -p "$TWOSTROKE_ATTN_REC"
    "$out/$1-$which-$3" $2 > "$out/$1-$which-$3-$4.log" 2>&1 || { tail -20 "$out/$1-$which-$3-$4.log"; exit 1; }
  done
  local n=$(ls "$TWOSTROKE_ATTN_REC" | wc -l)
  [ "$n" -gt 0 ] || { echo "$1: no records: not run"; exit 1; }
  diff -rq "$out/rec/$1-$3-$4-fp16" "$out/rec/$1-$3-$4-policy" || exit 1
  echo "$1, gfx$3 form, order $4: $n records, $(du -sk "$TWOSTROKE_ATTN_REC" | cut -f1) KiB, the same bytes"
  rm -rf "$out/rec"
}
for form in 12 11; do
  list=$(seq 0 $((orders - 1)))
  [ $form = 11 ] && list="$list 8"  # the step of gfx11 as it is
  for o in $list; do
    compare prefill "${PREFILL:-}" $form $o
    [ $o -gt 0 ] || [ $form = 11 ] || compare decode "$DECODE" $form $o  # decode has neither form nor order
  done
done
