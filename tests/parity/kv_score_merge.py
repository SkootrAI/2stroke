#!/usr/bin/env python3
"""The verdict of a KV comparison that was made in parts (2stroke-score --only --rows).

  kv_score_merge.py POSITIONS FILE...     POSITIONS: how many natural-text positions there must be

Top-1 (an equal best id, or a mismatch where the reference's two best are within the tie) and the median KL over every natural-text row,
against the bar of the format, which is compiled into 2stroke-score too. The parts must be of one format and text, with no row twice.
Exit: 0 pass, 1 fail, 2 the parts do not fit together.
"""
import math
import sys

BARS = {"fp16": (1.0, 1e-9), "fp16+int8": (0.98, 2e-3), "int8 pair": (0.98, 2e-3), "fp16+int4s": (0.96, 1e-2), "fp16+nvfp4s": (0.96, 1e-2)}


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    want, head, rows, errors = int(sys.argv[1]), None, {}, 0
    for path in sys.argv[2:]:
        with open(path) as f:
            lines = f.read().splitlines()
        h = lines[0].split("\t") if lines else []
        if len(h) != 4 or h[0] != "# kv rows 1" or not h[3].startswith("errors "):
            print("%s is not a rows file" % path)
            return 2
        if head is not None and h[1:3] != head:
            print("%s is of %s, not of %s" % (path, h[1:3], head))
            return 2
        head = h[1:3]
        errors += int(h[3][7:])
        for line in lines[1:]:
            name, pos, natural, agree, tie, bad, kl = line.split("\t")
            if (name, pos) in rows:
                print("%s %s twice" % (name, pos))
                return 2
            rows[name, pos] = (natural == "1", agree == "1", tie == "1", bad == "1", float(kl))
    if head[0] not in BARS:
        print("no bar for %s" % head[0])
        return 2
    n = [r for r in rows.values() if r[0]]
    if len(n) != want:
        print("%d natural-text positions, %d expected" % (len(n), want))
        return 2
    kl = sorted((r[4] for r in n), key=lambda x: math.inf if math.isnan(x) else x)
    median = kl[len(kl) // 2] if len(kl) % 2 else 0.5 * (kl[len(kl) // 2 - 1] + kl[len(kl) // 2])
    agree, ties, bad = sum(r[1] for r in n), sum(r[2] for r in n), sum(r[3] for r in rows.values())
    top1, (bar, bar_kl) = (agree + ties) / len(n), BARS[head[0]]
    ok = top1 >= bar and median <= bar_kl and bad == 0 and errors == 0
    print("%s, %s against fp16, %d parts pooled: %d positions, top-1 %.2f %% (%d ties), KL median %.3e; bar %.0f %%, %.0e; rows not finite %d, "
          "sequences with an error %d: %s" % (head[1], head[0], len(sys.argv) - 2, len(n), 100 * top1, ties, median, 100 * bar, bar_kl, bad, errors, "PASS" if ok else "FAIL"))
    return 0 if ok else 1


sys.exit(main())
