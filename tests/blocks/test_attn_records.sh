#!/bin/bash
# The record and check halves of the GPU tests, without a device: emulated records must pass every check; a record that
# is damaged in one way must fail. Records stay in ./attn_records (the next run overwrites them).
# usage: test_attn_records.sh <emu binary> <check binary> [filter ...]
set -u
EMU=$1; CHECK=$2; shift 2
DIR=$PWD/attn_records
mkdir -p "$DIR" || exit 1
export TWOSTROKE_ATTN_REC=$DIR
FILTER=("$@"); [ ${#FILTER[@]} -gt 0 ] || FILTER=(-attn_gpu_deep -attn_gpu_batches -attn_gpu_positions -attn_gpu_free_run)
fail=0
"$EMU" "${FILTER[@]}" > "$DIR/emu.log" 2>&1 || { tail -20 "$DIR/emu.log"; echo "the emulation failed"; exit 1; }
"$CHECK" "${FILTER[@]}" > "$DIR/check.log" 2>&1 || { cat "$DIR/check.log"; echo "a good record failed"; fail=1; }
grep -E "FP32 result|beyond|passed" "$DIR/check.log"
grep -q "SKIP" "$DIR/check.log" && { echo "a check was skipped"; fail=1; }
grep -qE "^[1-9][0-9]* passed" "$DIR/check.log" || { echo "no test ran"; fail=1; }
expect_bad() {  # <what> <test>
  TWOSTROKE_ATTN_MUTATE=$1 "$EMU" "$2" > "$DIR/m.log" 2>&1 || { echo "the emulation failed with '$1'"; fail=1; }
  if "$CHECK" "$2" > "$DIR/m.log" 2>&1; then echo "damage '$1' was NOT found by $2"; fail=1
  elif grep -q "CHECK" "$DIR/m.log"; then echo "damage '$1' found by $2"
  else echo "'$1': $2 ended without a failed check"; fail=1; fi
}
for m in q_record q_code out_code k_code v_code other_slot stray_block no_write table; do expect_bad $m attn_gpu_split_merge; done
for m in inactive_out error_lost error_other_slot stray_block; do expect_bad $m attn_gpu_errors_16x8x128; done
expect_bad error_lost attn_gpu_errors_are_sticky
expect_bad error_lost attn_gpu_fp16_range
# a record that ends early, and one that is too long
"$EMU" attn_gpu_repeatable > "$DIR/m.log" 2>&1
cp "$DIR/repeatable.rec" "$DIR/whole"; head -c 100000 "$DIR/whole" > "$DIR/repeatable.rec"
"$CHECK" attn_gpu_repeatable > "$DIR/m.log" 2>&1 && { echo "a short record passed"; fail=1; }
{ cat "$DIR/whole"; echo; } > "$DIR/repeatable.rec"
"$CHECK" attn_gpu_repeatable > "$DIR/m.log" 2>&1 && { echo "a long record passed"; fail=1; }
exit $fail
