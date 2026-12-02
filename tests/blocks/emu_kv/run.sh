#!/usr/bin/env bash
# The attention kernels of the KV formats as they are, run by the host device layer (clang): records and checks test_attn_kv.cpp
# for both WMMA operand forms. usage: run.sh OUTDIR [--orders N] [filter...]
# FORMS="12": one form. REBUILD=text: of the kernels only files with that text in their name are compiled again.
set -euo pipefail
out=${1:?output directory}; shift
orders=8
[ "${1:-}" = --orders ] && { orders=$2; shift 2; }
cd "$(dirname "$0")/../../.."
mkdir -p "$out"; out=$(cd "$out" && pwd)
CXX=${CXX:-clang++}
FL="-std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -Wno-deprecated-declarations -Wno-unused-function -Wno-pass-failed -ffp-contract=off -pthread -DTS_KV_WITH_POLICY=1 ${EXTRA:-}"
INC="-Itests/blocks/emu_prefill -Itests/blocks/emu_attn -Itests/blocks/emu -Isrc -Itests/blocks"
HOST="tests/test_main.cpp src/core/status.cpp src/core/log.cpp src/core/env.cpp src/backend/backend.cpp src/blocks/attn_decode.cpp src/blocks/attn_prefill.cpp"
HOST+=" src/blocks/attn_kv.cpp tests/blocks/test_attn_ref.cpp tests/blocks/test_attn_kv.cpp"
DEV="$(echo src/blocks/attn_prefill*.hip) $(echo src/blocks/attn_decode*.hip) tests/blocks/test_attn_kernels.hip tests/blocks/test_attn_four_chains.hip"
DEV+=" $(echo tests/blocks/test_attn_fixed_*.hip tests/blocks/test_prefill_fixed_*.hip)"
FORMS=${FORMS:-12 11}
$CXX $FL -DTS_ATTN_RECORD=0 -DTS_ATTN_RIG_KV=1 -Isrc -Itests/blocks $HOST -o "$out/check"
for form in $FORMS; do
  : > "$out/list"
  objs=""
  for f in $DEV; do
    o="$out/$(basename "$f").$form.o"
    objs+=" $o"
    [ -n "${REBUILD:-}" ] && [ -f "$o" ] && [[ $f != *"$REBUILD"* ]] && continue
    printf '%s\0%s\0' "$f" "$o" >> "$out/list"
  done
  [ ! -s "$out/list" ] || xargs -0 -n 2 -P 4 sh -c "$CXX $FL -DTS_TILE_GFX$form=1 $INC -x c++ -c \"\$0\" -o \"\$1\"" < "$out/list"
  $CXX $FL -DTS_TILE_GFX$form=1 -DTS_ATTN_RECORD=1 -DTS_ATTN_EMU=1 -DTS_ATTN_RIG_KV=1 $INC $HOST src/blocks/attn_kv_launch.cpp \
    src/backend/host/host_backend.cpp tests/blocks/emu/emu.cpp $objs -o "$out/record$form"
done
for form in $FORMS; do
  list=$(seq 0 $((orders - 1)))
  [ $form = 11 ] && list="$list 8"  # the step of gfx11 as it is
  for o in $list; do
    echo "== gfx$form operand form, order $o"
    export TWOSTROKE_ATTN_REC="$out/rec" TWOSTROKE_EMU_ORDER=$o
    rm -rf "$TWOSTROKE_ATTN_REC"; mkdir -p "$TWOSTROKE_ATTN_REC"
    "$out/record$form" "$@" > "$out/record.log" 2>&1 || { tail -20 "$out/record.log"; exit 1; }
    "$out/check" "$@" | tee "$out/check.log"
    grep -qE "^[1-9][0-9]* passed, 0 failed, 0 skipped" "$out/check.log" || { echo "not every check ran"; exit 1; }
    rm -rf "$TWOSTROKE_ATTN_REC"
  done
done
