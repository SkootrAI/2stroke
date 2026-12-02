#!/usr/bin/env python3
"""Whether the FP16 attention kernels of two commits are the same program. Needs git and a clang, no device compiler.

usage: fp16_unchanged.py BASE HEAD

Preprocesses every FP16 source as the device compiler would see it (both architectures; the vendor's headers are empty stubs)
and as the host layer of the tests sees it, and compares the tokens. Equal tokens with equal flags are equal instructions,
whatever compiler reads them; different tokens may still be equal instructions, and need the comparison of the objects.
Exit 0: all equal and at least one file compared. 1: a difference. 2: cannot compare.
"""
import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile

SOURCES = ["attn_decode", "attn_decode_copy_32x8x128", "attn_decode_copy_16x8x128",
           "attn_prefill", "attn_prefill_copy_32x8x128", "attn_prefill_copy_16x8x128"]
STUBS = ["hip/hip_runtime.h", "hip/hip_fp16.h", "hip/hip_bf16.h"]


def export(commit, to):
    data = subprocess.run(["git", "archive", commit, "src", "tests/blocks"], check=True, capture_output=True).stdout
    tarfile.open(fileobj=io.BytesIO(data)).extractall(to)


def modes(tree, stubs):
    device = ["-D__HIP__=1", "-D__HIPCC__=1", "-D__HIP_DEVICE_COMPILE__=1", "-D__CUDA__=1", "-I" + stubs, "-I" + tree + "/src"]
    emu = [f"-I{tree}/tests/blocks/{d}" for d in ("emu_prefill", "emu_attn", "emu")] + ["-I" + tree + "/tests/blocks", "-I" + tree + "/src"]
    return {"gfx1201": device + ["-D__gfx1201__=1", "-D__AMDGCN__=1"], "gfx1151": device + ["-D__gfx1151__=1", "-D__AMDGCN__=1"],
            "host gfx12": emu + ["-DTS_TILE_GFX12=1"], "host gfx11": emu + ["-DTS_TILE_GFX11=1"]}


def tokens(tree, stubs, name, flags):
    cmd = [os.environ.get("CXX", "clang++"), "-std=c++17", "-E", "-P", "-x", "c++", *flags, f"{tree}/src/blocks/{name}.hip"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[:2000])
        sys.exit(2)
    text = r.stdout
    # Only our own text: the system's headers are the same on both sides, and the file paths are not.
    text = text.replace(tree, "TREE")
    if "decode_kernel" not in text and "attend_kernel" not in text:
        sys.stderr.write(f"{name}: no kernel in the preprocessed text\n")
        sys.exit(2)
    return re.sub(r"\s+", " ", text)


def main(argv):
    if len(argv) != 2:
        sys.stderr.write(__doc__)
        return 2
    bad = n = 0
    with tempfile.TemporaryDirectory() as d:
        trees = []
        for i, c in enumerate(argv):
            trees.append(os.path.join(d, str(i)))
            os.mkdir(trees[-1])
            export(c, trees[-1])
        stubs = os.path.join(d, "stubs")
        for s in STUBS:
            os.makedirs(os.path.dirname(os.path.join(stubs, s)), exist_ok=True)
            open(os.path.join(stubs, s), "w").close()
        for name in SOURCES:
            a, b = modes(trees[0], stubs), modes(trees[1], stubs)
            for m in a:
                n += 1
                x, y = tokens(trees[0], stubs, name, a[m]), tokens(trees[1], stubs, name, b[m])
                if x != y:
                    bad += 1
                    at = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))
                    print(f"{name} ({m}): differs at ...{x[max(0, at - 60):at + 60]}... / ...{y[max(0, at - 60):at + 60]}...")
    print(f"{n} comparisons, {bad} different")
    return 1 if bad or n == 0 else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
