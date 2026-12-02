#!/usr/bin/env python3
"""Damages the KV format code of the attention kernels, one change at a time in a copy of the tree, and runs test_attn_kv.cpp in the
host device layer: every change must fail the checks (or stop the recording). The tree as it is must pass first.

usage: mutants.py OUTDIR [--form 12|11] [name...]
"""
import os
import shutil
import subprocess
import sys

KERNEL, DEVICE = "src/blocks/kv_kernel.h", "src/blocks/kv_codecs_device.h"
DECODE, PREFILL = "src/blocks/attn_decode.hip", "src/blocks/attn_prefill.hip"
# name, file, text, replacement, format it is run with
MUTANTS = [
    ("decode max without the last wave", DECODE, "if (i < D / 32) m = kv_umax(m", "if (i + 1 < D / 32) m = kv_umax(m", "fp16+int8"),
    ("prefill max without the last wave", PREFILL, "for (int i = 0; i < D / 32; ++i) m = kv_umax(m", "for (int i = 0; i + 1 < D / 32; ++i) m = kv_umax(m", "fp16+int8"),
    ("max of half a wave", KERNEL, "for (int q = 1; q < 32; q <<= 1) b = kv_umax", "for (int q = 1; q < 16; q <<= 1) b = kv_umax", "fp16+int8"),
    ("NaN below the numbers", KERNEL, "return a > b ? a : b; }", "return a > b && a <= 0x7f800000u ? a : b; }", "fp16+int8"),
    ("value scale of the next slot, decode", DECODE, "vs[i] = Codec::value_scale(base, G, D, g, s0 + ki);", "vs[i] = Codec::value_scale(base, G, D, g, (s0 + ki) ^ 1);", "fp16+int8"),
    ("value scale of the next slot, prefill", PREFILL, "Codec::value_scale(blk, S::G(p), D, g, idx)", "Codec::value_scale(blk, S::G(p), D, g, idx ^ 1)", "fp16+int8"),
    ("value scale 1, decode", DECODE, "vs[i] = Codec::value_scale(base, G, D, g, s0 + ki);", "vs[i] = 1.0f;", "fp16+int8"),
    ("own value scale 1", DECODE, "if constexpr (Codec::kValueScale) vs[i] = new_scale[1];", "", "fp16+int8"),
    ("own value scale of the key", DECODE, "vs[i] = new_scale[1];", "vs[i] = new_scale[0];", "fp16+int8"),
    ("values of another eight", DEVICE, "values(const Raw8& r, int eight) { return kv_i8x8_half(r, eight & 1); }", "values(const Raw8& r, int eight) { return kv_i8x8_half(r, 1); }", "fp16+int8"),
    ("block power of two left out", PREFILL, "if constexpr (Codec::kValueScale) add = add * vn;", "", "fp16+int8"),
    ("power of two of one half of the keys", PREFILL, "for (int q = 1; q < 16; q <<= 1) mv = fmaxf", "for (int q = 1; q < 8; q <<= 1) mv = fmaxf", "fp16+int8"),
    ("refused value written anyway", KERNEL, "if (blk && take) C::put_value(", "if (blk) C::put_value(", "fp16+int8"),
    ("refused value scale written anyway", KERNEL, "if (ci == 0 && blk && take) C::put_value_scale(", "if (ci == 0 && blk) C::put_value_scale(", "fp16+int8"),
    ("refused key written anyway", KERNEL, "if (blk && take) C::put_key(", "if (blk) C::put_key(", "fp16+int8"),
    ("refused value without the bit", KERNEL, "if (!take) bad = model::kErrNonFinite;\n    if constexpr (C::kValueScale)", "if constexpr (C::kValueScale)", "fp16+int8"),
    ("refused key without the bit", KERNEL, "if (!take) bad = model::kErrNonFinite;\n    if constexpr (C::kKeyScale)", "if constexpr (C::kKeyScale)", "fp16+int8"),
    ("value never refused", KERNEL, "take = max_bits < 0x7f800000u && C::value_fits(max);", "take = true;", "fp16+int8"),
    ("blocks of a copy of another size", KERNEL, "(C::Split::block_bytes(kv_heads, d) + 255) / 256 * 256", "(C::Split::block_bytes(kv_heads, d) + 511) / 256 * 256", "fp16+int8"),
    ("decode without the barrier of the max", DECODE, "  if constexpr (kStats) {\n    ts_barrier();\n    if (tid", "  if constexpr (kStats) {\n    if (tid", "fp16+int8"),
    ("prefill without the barrier of the max", PREFILL, "  if constexpr (kStats) {\n    ts_barrier();\n", "  if constexpr (kStats) {\n", "fp16+int8"),
    ("query not scaled, decode", DECODE, "if (vec >= 2) x = kv_f32_product(x, p.pair_scales[ci]);", "", "int8 pair"),
    ("query not scaled, prefill", PREFILL, "if (vec >= 2) x = kv_f32_product(x, p.pair_scales[ci]);", "", "int8 pair"),
    # What a device does that converts the product to FP16 in one instruction: the FP32 is rounded to odd, so FP16 rounds the exact product.
    ("scaled query rounded once", KERNEL, "float y = a * b;", "float y = a * b; { const double e = static_cast<double>(a) * b; if (static_cast<double>(y) != e) { uint32_t u = blk_f32_bits(y); if (__builtin_fabs(static_cast<double>(y)) > __builtin_fabs(e)) u -= 1; y = blk_bits_f32(u | 1u); } }", "int8 pair"),
    ("key not divided, decode", DECODE, "if (is_k) x = Codec::scaled_key(x, p.pair_scales[ci]);", "", "int8 pair"),
    ("key not divided, prefill", PREFILL, "if (is_k) x = Codec::scaled_key(x, p.pair_scales[ci]);", "", "int8 pair"),
    ("key scale of the next slot, decode", DECODE, "ks = Codec::key_scale(base, G, D, g, s0 + kk);", "ks = Codec::key_scale(base, G, D, g, (s0 + kk) ^ 1);", "int8 pair"),
    ("key scale of the next slot, prefill", PREFILL, "Codec::key_scale(blk, S::G(p), D, g, idx)", "Codec::key_scale(blk, S::G(p), D, g, idx ^ 1)", "int8 pair"),
    ("key scale 1, prefill", PREFILL, "if (key_live) scale2 = kv_scale_pair(", "if (false) scale2 = kv_scale_pair(", "int8 pair"),
    ("own key scale 1", DECODE, "if constexpr (Codec::kKeyScale) ks = new_scale[0];", "", "int8 pair"),
    ("own key scale of the value", DECODE, "ks = new_scale[0];", "ks = new_scale[1];", "int8 pair"),
    ("key and value scale swapped in the block", DEVICE, "kv_store_f32(block + key_scale_offset(kv_heads, d, g, slot), s);", "kv_store_f32(block + value_scale_offset(kv_heads, d, g, slot), s);", "int8 pair"),
    ("key of another eight", DEVICE, "return kv_i8x8_half(r.w[j >> 1], j & 1); }", "return kv_i8x8_half(r.w[j >> 1], 0); }", "int8 pair"),
    ("refused key scale written anyway", KERNEL, "if (ci == 0 && blk && take) C::put_key_scale(", "if (ci == 0 && blk) C::put_key_scale(", "int8 pair"),
    ("nibbles swapped in the block", KERNEL, "(c & 15u) | (other & 15u) << 4)", "(other & 15u) | (c & 15u) << 4)", "fp16+int4s"),
    ("nibbles swapped when read", KERNEL, "Run::value((r.codes >> (4 * i)) & 15u)", "Run::value((r.codes >> (4 * (i ^ 1))) & 15u)", "fp16+int4s"),
    ("byte of the neighbour run", KERNEL, "block[p.bytes + static_cast<size_t>(eight >> 1)])}", "block[p.bytes + static_cast<size_t>((eight >> 1) ^ 1)])}", "fp16+int4s"),
    ("own byte of the first run", KERNEL, "codes[eight * 8]) >> 8", "codes[0]) >> 8", "fp16+int4s"),
    ("own codes of the first eight", KERNEL, "codes[eight * 8 + i]) & 15u", "codes[i]) & 15u", "fp16+int4s"),
    ("max of half a run", KERNEL, "for (int q = 1; q < 16; q <<= 1) b = kv_umax", "for (int q = 1; q < 8; q <<= 1) b = kv_umax", "fp16+int4s"),
    ("error of half a run", KERNEL, "for (int q = 1; q < 16; q <<= 1) e = e +", "for (int q = 1; q < 8; q <<= 1) e = e +", "fp16+int4s"),
    ("the larger byte not tried", KERNEL, "for (int k = 1; k >= -8; --k)", "for (int k = 0; k >= -8; --k)", "fp16+int4s"),
    # The bytes far below never win: at max / 7 the 16 errors sum to at most 0.082 max^2, clamping to half the max alone costs 0.25.
    ("the smaller bytes not tried", KERNEL, "for (int k = 1; k >= -8; --k)", "for (int k = 1; k >= -1; --k)", "fp16+int4s"),
    ("a tie to the smaller byte", KERNEL, "e < best_error)) {", "e <= best_error)) {", "fp16+int4s"),
    ("position scale left out when a value is stored", KERNEL, "KvNvfp4::encode(x, byte_scale(b) * s)", "KvNvfp4::encode(x, byte_scale(b))", "fp16+nvfp4s"),
    ("position scale of the next slot", KERNEL, "kv_load_f32(block + place(kv_heads, d, g, slot).f32)", "kv_load_f32(block + place(kv_heads, d, g, slot ^ 1).f32)", "fp16+nvfp4s"),
    ("block scale of the last code not allowed", KERNEL, "kLast = static_cast<int>(kE4m3Max)", "kLast = static_cast<int>(kE4m3Max) - 1", "fp16+nvfp4s"),
    ("a zero group with another byte", KERNEL, "if (s == 0.0f) best = 0;", "if (s == 0.0f) best = 1;", "fp16+nvfp4s"),
    ("own position scale 1", DECODE, "if constexpr (Codec::kValueScale) vs[i] = new_scale[1];", "", "fp16+nvfp4s"),
    ("sign lost", KERNEL, "return kv_e2m1_decode(c); }", "return kv_e2m1_decode(c & 7u); }", "fp16+nvfp4s"),
]


def run(tree, out, form, fmt, only=""):
    env = dict(os.environ, FORMS=form, TWOSTROKE_KV_FORMAT=fmt, REBUILD=only)
    return subprocess.run([f"{tree}/tests/blocks/emu_kv/run.sh", out, "--orders", "1"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def main():
    out, args, form = os.path.abspath(sys.argv[1]), sys.argv[2:], "12"
    if args[:1] == ["--form"]:
        form, args = args[1], args[2:]
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    todo = [m for m in MUTANTS if not args or m[0] in args]
    if not todo:
        sys.exit("no mutant of that name")
    tree = out + "/tree"
    shutil.rmtree(tree, ignore_errors=True)
    os.makedirs(tree)
    for d in ("src", "tests"):
        shutil.copytree(f"{root}/{d}", f"{tree}/{d}")
    for fmt in sorted({m[4] for m in todo}):
        r = run(tree, out + "/build", form, fmt)
        if r.returncode != 0:
            sys.exit(f"{fmt}: the tree as it is does not pass\n{r.stdout[-3000:]}")
        print(f"{fmt}: as it is: passes", flush=True)
    survived = 0
    for name, path, old, new, fmt in todo:
        text = open(f"{tree}/{path}").read()
        if text.count(old) < 1:
            sys.exit(f"{name}: the text is not in {path}")
        open(f"{tree}/{path}", "w").write(text.replace(old, new))
        r = run(tree, out + "/build", form, fmt, "kv_" + fmt.replace("+", "_").replace(" ", "_"))
        open(f"{tree}/{path}", "w").write(text)
        tail = [x for x in r.stdout.splitlines() if "CHECK" in x or "error" in x or "FAIL" in x]
        compiled = "== gfx" in r.stdout
        seen = r.returncode != 0 and compiled
        survived += not seen
        print(f"{'seen' if seen else 'NOT SEEN' if compiled else 'DOES NOT COMPILE'}: {name} ({fmt}): {tail[0].strip()[:110] if tail else ''}", flush=True)
    print(f"{len(todo)} mutants, {survived} not seen")
    sys.exit(1 if survived else 0)


main()
