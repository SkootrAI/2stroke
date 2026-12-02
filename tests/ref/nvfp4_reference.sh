#!/usr/bin/env bash
# Reference rows of an NVFP4 8B from the CPU reference on the same weights (as BF16 values): the rows 2stroke-score takes as --score-dir.
# A CPU job: about an hour and little memory (layer streaming), 16 GB of disk for the expanded weights. Start it when the machine is free.
# usage: nvfp4_reference.sh NVFP4_MODEL BF16_MODEL GOLDEN OUTDIR REF_TEST_PROGRAM     (twostroke_tests_qwen3_ref). OUTDIR must not exist.
# The test compares each row with the golden top 20 of the BF16 model and FAILS there for a checkpoint that is not that model: what counts
# is that the rows were written. Nothing here uses a GPU.
set -u
MODEL=${1:?NVFP4 model}; BASE=${2:?BF16 model}; GOLDEN=${3:?golden}; OUT=${4:?outdir}; REF=${5:?twostroke_tests_qwen3_ref}
HERE=$(cd "$(dirname "$0")" && pwd)
[ -x "$REF" ] || { echo "no program $REF"; exit 2; }
mkdir "$OUT" && OUT=$(cd "$OUT" && pwd) || exit 2
nice -n 19 python3 "$HERE/nvfp4_reference.py" "$MODEL" "$BASE" "$OUT/weights" || { echo "the expansion failed"; exit 1; }
mkdir "$OUT/score"
TWOSTROKE_QWEN3_MODEL_DIR=$OUT/weights TWOSTROKE_QWEN3_GOLDEN_DIR=$GOLDEN TWOSTROKE_QWEN3_8B_GOLDEN_DIR=$GOLDEN TWOSTROKE_QWEN3_STREAM=1 \
  TWOSTROKE_QWEN3_SCORE_DIR=$OUT/score nice -n 19 "$REF" qwen3_golden_scoring_set > "$OUT/ref.log" 2>&1
echo "the reference test ended with $? (checks against the BF16 golden numbers may fail, see above)"
for f in MANIFEST.json p302.rows0-237.cpuref_logits.npy p1000.rows47-558.cpuref_logits.npy; do
  [ -s "$OUT/score/$f" ] || { echo "FAILED: no $f (see $OUT/ref.log)"; exit 1; }
done
echo "PASS: rows in $OUT/score"
