#!/usr/bin/env python3
"""NVFP4 matrices as FP32, from the stored bytes of either layout. Standard library only, and independent of the reader it checks.

  nvfp4_expand.py fixture OUT          the small safetensors file of tests/data/nvfp4
  nvfp4_expand.py rows FOLDER [N]      for every NVFP4 matrix: the SHA-256 of N rows (default 4, spread over the matrix) as FP32

    value = FP32( (code x scale) x F ),  F = the stored S (weight_scale_2), or FP32(1 / G) of weight_global_scale

code x scale is exact. The nibble of element 2j is the low one of byte j; a scale covers 16 elements of a row. 1 / G is one rounding
and the product another: e s / G in one rounding can differ in the last bit of FP32, which is not what is meant here.
"""
import glob
import hashlib
import json
import struct
import sys

MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def code(c):
    return -MAG[c & 7] if c & 8 else MAG[c & 7]


def scale(b):
    e, m = (b >> 3) & 15, b & 7
    if e == 15 and m == 7 or b & 128:
        raise ValueError("scale byte 0x%02x" % b)
    return m * 2.0 ** -9 if e == 0 else (8 + m) * 2.0 ** (e - 10)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def expand(codes, scales, factor):
    out = []
    for i in range(2 * len(codes)):
        out.append(f32(code((codes[i // 2] >> (4 * (i & 1))) & 15) * scale(scales[i // 16]) * factor))  # exact in FP64, then one rounding
    return struct.pack("<%df" % len(out), *out)


def fixture(path):
    tensors = {}

    def add(name, dtype, shape, data):
        tensors[name] = (dtype, shape, data)

    state = 12345

    def rnd():
        nonlocal state
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        return state >> 8

    n, k = 32, 128
    cases = [("modelopt", s) for s in (9.4696970e-05, 0.0010822511, 1.0, 3.1e-38 * 4)] + [("ct", g) for g in (10560.0, 1648.0, 924.0, 3.0, 0.7, 4.9e37)]
    for i, (layout, factor) in enumerate(cases):
        base = "m%d" % i
        codes = bytes(rnd() & 255 for _ in range(n * k // 2 - 256)) + bytes(range(256))  # every byte
        scales = bytes((j * 5 + i) % 127 for j in range(n * k // 16))                      # every scale byte but NaN
        v = f32(factor)
        mult = v if layout == "modelopt" else f32(1.0 / v)
        want = b"".join(expand(codes[r * k // 2:(r + 1) * k // 2], scales[r * k // 16:(r + 1) * k // 16], mult) for r in range(n))
        if layout == "modelopt":
            add(base + ".weight", "U8", [n, k // 2], codes)
            add(base + ".weight_scale_2", "F32", [], struct.pack("<f", v))
            add(base + ".input_scale", "F32", [], struct.pack("<f", 0.25))
        else:
            add(base + ".weight_packed", "U8", [n, k // 2], codes)
            add(base + ".weight_global_scale", "F32", [1], struct.pack("<f", v))
            add(base + ".input_global_scale", "F32", [1], struct.pack("<f", 64.0))
        add(base + ".weight_scale", "F8_E4M3", [n, k // 16], scales)
        add(base + ".expanded", "F32", [n, k], want)
    head, data = {}, b""
    for name in sorted(tensors):
        dtype, shape, b = tensors[name]
        head[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(b)]}
        data += b
    j = json.dumps(head, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(j)) + j + data)


def rows(folder, count):
    t = {}
    for path in sorted(glob.glob(folder + "/*.safetensors")):
        with open(path, "rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            for name, v in json.loads(f.read(size)).items():
                if name != "__metadata__":
                    t[name] = (path, 8 + size + v["data_offsets"][0], v["shape"])

    def read(name, at, n):
        with open(t[name][0], "rb") as f:
            f.seek(t[name][1] + at)
            return f.read(n)

    for name in sorted(t):
        packed = name.endswith(".weight_packed")
        base = name[:-len(".weight_packed")] if packed else name[:-len(".weight")] if name.endswith(".weight") else None
        if base is None or (not packed and base + ".weight_scale_2" not in t):
            continue
        out, half = t[name][2]
        v, = struct.unpack("<f", read(base + (".weight_global_scale" if packed else ".weight_scale_2"), 0, 4))
        mult = f32(1.0 / v) if packed else v
        h = hashlib.sha256()
        for i in range(count):
            r = i * (out - 1) // max(1, count - 1)
            h.update(expand(read(name, r * half, half), read(base + ".weight_scale", r * (half // 8), half // 8), mult))
        print(base, h.hexdigest(), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "fixture":
        fixture(sys.argv[2])
    elif len(sys.argv) in (3, 4) and sys.argv[1] == "rows":
        rows(sys.argv[2], int(sys.argv[3]) if len(sys.argv) == 4 else 4)
    else:
        sys.exit(__doc__)
