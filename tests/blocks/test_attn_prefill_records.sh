#!/bin/bash
# As test_attn_records.sh, for prefill: emulated records pass, each damaged record fails.
set -u
EMU=$1; CHECK=$2
DIR=$PWD/attn_prefill_records
mkdir -p "$DIR" || exit 1
export TWOSTROKE_ATTN_REC=$DIR
fail=0
"$EMU" > "$DIR/emu.log" 2>&1 || { tail -20 "$DIR/emu.log"; echo "the emulation failed"; exit 1; }
"$CHECK" -attn_prefill_long > "$DIR/check.log" 2>&1 || { cat "$DIR/check.log"; echo "a good record failed"; fail=1; }
grep -E "prefill|passed|two FP16" "$DIR/check.log"
grep -qE "^[1-9][0-9]* passed, 0 failed, 0 skipped" "$DIR/check.log" || { echo "not every check ran"; fail=1; }
expect_bad() {
  TWOSTROKE_ATTN_MUTATE=$1 "$EMU" "$2" > "$DIR/m.log" 2>&1 || { echo "the emulation failed with '$1'"; fail=1; }
  if "$CHECK" "$2" > "$DIR/m.log" 2>&1; then echo "damage '$1' was NOT found by $2"; fail=1
  elif grep -q "CHECK" "$DIR/m.log"; then echo "damage '$1' found by $2"
  else echo "'$1': $2 ended without a failed check"; fail=1; fi
}
for m in q_record k_code v_code out_code f32_1e5 sees_next stray_block past_the_chunk no_write table error_other_slot; do expect_bad $m attn_prefill_rows; done
expect_bad flush attn_prefill_wmma
for m in error_lost sees_next; do expect_bad $m attn_prefill_errors; done
for m in k_code no_write; do expect_bad $m attn_prefill_cuts_and_decode_give_the_same_kv; done
exit $fail
