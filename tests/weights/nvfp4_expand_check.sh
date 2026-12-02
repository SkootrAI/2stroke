#!/usr/bin/env bash
# The reader's values of a real NVFP4 folder against the separate expansion, bit for bit, four rows of every matrix. CPU only, light.
# usage: nvfp4_expand_check.sh FOLDER TEST_PROGRAM OUT      (twostroke_tests_hf; OUT: a file for the hashes)
set -u
DIR=${1:?folder}; PROG=${2:?twostroke_tests_hf}; OUT=${3:?output file}
nice -n 19 python3 "$(dirname "$0")/nvfp4_expand.py" rows "$DIR" > "$OUT" || { echo "FAILED: the expansion"; exit 1; }
[ -s "$OUT" ] || { echo "FAILED: no NVFP4 matrix in $DIR"; exit 1; }
TWOSTROKE_NVFP4_DIR=$DIR TWOSTROKE_NVFP4_ROWS=$OUT nice -n 19 "$PROG" nvfp4_expansion_of_a_real_folder | tee "$OUT.log"
grep -q "^1 passed, 0 failed, 0 skipped" "$OUT.log" && echo PASS || { echo FAILED; exit 1; }
