#!/usr/bin/env python3
"""Sum the per-process IK call histograms written by BMKGEN_IK_PROF (bmkgen/kin_fast.py).

  BMKGEN_IK_PROF=/tmp/ik.jsonl <run s5 / tools/plan_check_agree.py ...>
  python3 tools/ik_prof.py /tmp/ik.jsonl [--top 12]

Prints: calls, rows, kernel seconds; the row-count distribution (how far the calls are from
kin_fast.AUTO_GPU_ROWS); and the biggest call shapes (caller x rows) by rows and by time.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prof")
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    shapes = defaultdict(lambda: [0, 0.0])            # (caller, rows) -> [calls, sec]
    procs = 0
    for line in Path(a.prof).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        procs += 1
        for c in rec["calls"]:
            e = shapes[(c["caller"], c["rows"])]
            e[0] += c["n"]
            e[1] += c["sec"]
    calls = sum(n for n, _ in shapes.values())
    rows = sum(r * n for (_, r), (n, _) in shapes.items())
    sec = sum(t for _, t in shapes.values())
    if not calls:
        print("no IK calls recorded")
        return
    print(f"{procs} processes, {calls} fused IK calls, {rows} rows, {sec:.1f} s in the kernel")
    print(f"mean {rows / calls:.0f} rows/call")
    flat = sorted(((r, n) for (_, r), (n, _) in shapes.items()))
    cum, med = 0, None
    for r, n in flat:
        cum += n
        if med is None and cum >= calls / 2:
            med = r
    print(f"median {med} rows/call")
    for lo, hi in ((1, 16), (17, 64), (65, 256), (257, 1023), (1024, 4095), (4096, 1 << 30)):
        n = sum(n for (_, r), (n, _) in shapes.items() if lo <= r <= hi)
        rw = sum(r * n for (_, r), (n, _) in shapes.items() if lo <= r <= hi)
        if n:
            print(f"  rows {lo:>5}-{hi if hi < (1 << 30) else '':<5} : {n:>6} calls ({100 * n / calls:4.1f}%), "
                  f"{rw:>9} rows ({100 * rw / rows:4.1f}%)")
    print("\nbiggest shapes by rows:")
    for (c, r), (n, t) in sorted(shapes.items(), key=lambda kv: -kv[0][1] * kv[1][0])[:a.top]:
        print(f"  {r:>5} rows x {n:>5} calls = {r * n:>9} rows ({100 * r * n / rows:4.1f}%)  {t:7.2f} s  {c}")
    print("\nbiggest callers by kernel time:")
    by_caller = defaultdict(lambda: [0, 0, 0.0])
    for (c, r), (n, t) in shapes.items():
        e = by_caller[c]
        e[0] += n
        e[1] += r * n
        e[2] += t
    for c, (n, rw, t) in sorted(by_caller.items(), key=lambda kv: -kv[1][2])[:a.top]:
        print(f"  {t:7.2f} s  {n:>6} calls  {rw:>9} rows  {rw / max(n, 1):6.0f} rows/call  {c}")


if __name__ == "__main__":
    main()
