#!/usr/bin/env python3
"""A BF16 folder with the values of an NVFP4 model (either layout), for the CPU reference. Standard library only; CPU only.

  nvfp4_reference.py MODEL BF16_MODEL OUT      writes OUT/model.safetensors (about 16 GB for an 8B) and copies the small files of BF16_MODEL

MODEL: the NVFP4 folder. Its own BF16 tensors are kept (a checkpoint can have changed its norms). BF16_MODEL: a folder of the same model in
BF16, for config and tokenizer. The expansion is nvfp4_dequantize.cpp; four rows of every matrix are compared with nvfp4_expand.py.
"""
import glob
import json
import os
import shutil
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "weights"))
import nvfp4_expand as nx  # noqa: E402


def index(folder):
    t = {}
    for path in sorted(glob.glob(folder + "/*.safetensors")):
        with open(path, "rb") as f:
            n, = struct.unpack("<Q", f.read(8))
            for k, v in json.loads(f.read(n)).items():
                if k != "__metadata__":
                    t[k] = (path, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["shape"], v["dtype"])
    return t


def read(e, at, n):
    with open(e[0], "rb") as f:
        f.seek(e[1] + at)
        return f.read(n)


def bf16(b):
    out = bytearray()
    for (u,) in struct.iter_unpack("<I", b):
        h, low = u >> 16, u & 0xFFFF
        if low > 0x8000 or (low == 0x8000 and h & 1):
            h += 1
        out += struct.pack("<H", h)
    return bytes(out)


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    model, base, out = sys.argv[1:]
    os.makedirs(out)
    t = index(model)
    head, ops, checks, off = {"__metadata__": {"format": "pt"}}, [], [], 0
    for k in sorted(t):
        path, at, n, shape, dtype = t[k]
        packed = k.endswith(".weight_packed")
        if packed or (k.endswith(".weight") and dtype == "U8"):
            b = k[:-len(".weight_packed")] if packed else k[:-len(".weight")]
            s, f = t[b + ".weight_scale"], t[b + (".weight_global_scale" if packed else ".weight_scale_2")]
            v, = struct.unpack("<f", read(f, 0, 4))
            factor = nx.f32(1.0 / v) if packed else v
            rows, cols = shape[0], shape[1] * 2
            ops.append("D %s %d %s %d %d %d %d" % (path, at, s[0], s[1], rows, cols, struct.unpack("<I", struct.pack("<f", factor))[0]))
            checks.append((b, t[k], s, factor, rows, cols, off))
            name, size, shape = b + ".weight", rows * cols * 2, [rows, cols]
        elif dtype == "BF16":
            ops.append("C %s %d %d" % (path, at, n))
            name, size = k, n
        elif dtype in ("F32", "F8_E4M3"):
            continue
        else:
            sys.exit("%s is %s" % (k, dtype))
        head[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + size]}
        off += size
    j = json.dumps(head, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 8)
    target = os.path.join(out, "model.safetensors")
    with open(target, "wb") as f:
        f.write(struct.pack("<Q", len(j)) + j)
    prog = os.path.join(out, "nvfp4_dequantize")
    subprocess.run([os.environ.get("CXX", "g++"), "-O2", "-std=c++17", "-ffp-contract=off", "-D_FILE_OFFSET_BITS=64", "-o", prog, os.path.join(HERE, "nvfp4_dequantize.cpp")], check=True)
    subprocess.run([prog, target], input="\n".join(ops) + "\n", text=True, check=True)
    if os.path.getsize(target) != 8 + len(j) + off:
        sys.exit("the output has %d bytes" % os.path.getsize(target))
    bad = 0
    with open(target, "rb") as f:
        for b, w, s, factor, rows, cols, at in checks:
            for i in range(4):
                r = i * (rows - 1) // 3
                want = bf16(nx.expand(read(w, r * cols // 2, cols // 2), read(s, r * cols // 16, cols // 16), factor))
                f.seek(8 + len(j) + at + r * cols * 2)
                if f.read(cols * 2) != want:
                    print("DIFFERENT", b, "row", r)
                    bad += 1
    for n in os.listdir(base):
        p = os.path.join(base, n)
        if os.path.isfile(p) and ".safetensors" not in n:
            shutil.copy(p, out)
    print("%d tensors, %d matrices expanded, %d bytes, %d rows differ" % (len(head) - 1, len(checks), off, bad))
    sys.exit(1 if bad or not checks else 0)


main()
