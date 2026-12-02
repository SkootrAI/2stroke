#!/usr/bin/env python3
"""Instruction counts of the attention kernels in a snapshot of compare_objects.py, so that two builds of a kernel can be put side by side.

usage: kv_instructions.py SNAPSHOT_DIR [--arch gfx1201] [--match attn_] [--llvm-bin DIR]

One line a kernel: object, kernel, instructions in all, then scalar, vector, LDS, memory (global, flat, scratch, buffer), branches and
waits; and from the metadata the SGPRs, VGPRs, spills and LDS bytes. Counts are of the text, not of what runs.
"""
import argparse
import os
import re
import subprocess
import sys


def out(tool, *args):
    return subprocess.run([tool, *args], check=True, stdout=subprocess.PIPE, universal_newlines=True).stdout


def kind(m):
    if m.startswith(("s_cbranch", "s_branch")):
        return "branch"
    if m.startswith(("s_wait", "s_nop", "s_delay")):
        return "wait"
    if m.startswith("s_"):
        return "scalar"
    if m.startswith("ds_"):
        return "lds"
    if m.startswith(("global_", "flat_", "scratch_", "buffer_")):
        return "memory"
    return "vector"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("snapshot")
    p.add_argument("--arch", default="gfx1201")
    p.add_argument("--match", default="attn_")
    p.add_argument("--llvm-bin", default="")
    a = p.parse_args()
    tool = lambda n: os.path.join(a.llvm_bin, n) if a.llvm_bin else n
    rows = 0
    print(f"{'object and kernel':90s} {'all':>6s} {'scalar':>6s} {'vector':>6s} {'lds':>5s} {'memory':>6s} {'branch':>6s} {'wait':>5s}  sgpr vgpr spills(s,v) lds bytes")
    for base, _, files in sorted(os.walk(a.snapshot)):
        for f in sorted(files):
            path = os.path.join(base, f)
            name = os.path.relpath(path, a.snapshot)
            with open(path, "rb") as h:
                if h.read(4) != b"\x7fELF":
                    continue
            if a.arch not in name or a.match not in name:
                continue
            notes = out(tool("llvm-readobj"), "--notes", path)
            meta = {}
            for part in re.split(r"\n\s+- \.args", notes)[1:]:
                get = lambda k: (re.search(r"\." + k + r":\s+(\S+)", part) or [None, "?"])[1]
                meta[get("name")] = (get("sgpr_count"), get("vgpr_count"), get("sgpr_spill_count"), get("vgpr_spill_count"), get("group_segment_fixed_size"))
            for sym, body in re.findall(r"^[0-9a-f]+ <([^>]+)>:\n(.*?)(?=^[0-9a-f]+ <|\Z)", out(tool("llvm-objdump"), "-d", path), re.S | re.M):
                counts = {}
                for m in re.findall(r"^\s+([a-z][a-z0-9_]+)(?:\s|$)", body, re.M):
                    counts[kind(m)] = counts.get(kind(m), 0) + 1
                if not counts:
                    continue
                short = re.sub(r"^.*?(decode_kernel|post_kernel|attend_kernel|combine_kernel)", r"\1", sym)
                sg = meta.get(sym, ("?",) * 5)
                c = lambda k: counts.get(k, 0)
                print(f"{(name + ' ' + short)[-90:]:90s} {sum(counts.values()):6d} {c('scalar'):6d} {c('vector'):6d} {c('lds'):5d} {c('memory'):6d} {c('branch'):6d} "
                      f"{c('wait'):5d}  {sg[0]} {sg[1]} {sg[2]},{sg[3]} {sg[4]}")
                rows += 1
    if rows == 0:
        sys.exit("no kernel counted: not run")


main()
