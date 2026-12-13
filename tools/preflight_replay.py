#!/usr/bin/env python3
"""Replay a preflight check over every BMK on disk and measure it against what actually happened.

A check that refuses a task before the simulator runs is only worth having if it never refuses a task that
would have worked. Intuition is not evidence for that: the first version of grasp_gate looked obviously
correct and would have killed five working tasks (s1b had tried exactly one grasp kind on the lotion, it
failed, and five tasks holding that lotion each passed five layouts). This harness is what caught it, and
every check added from here goes through it before it is wired into a stage.

For each check it reports, over the tasks that have s8 results:
    true positives   refused, and the task never produced a passing layout
    FALSE POSITIVES  refused, but some layout of that task passed   <- must be zero to ship
    missed           no passing layout, and the check kept it anyway

Usage
    python3 tools/preflight_replay.py [--root <bmkgen_out>] [--check <name>] [--verbose]
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _grasp_gate(art, info):
    from bmkgen import grasp_gate
    for aid in sorted(info["assets"]):
        v = grasp_gate.verdict(art, {"obj": aid})
        if v:
            return v
    return None


CHECKS = {"grasp_gate": _grasp_gate}


def survey(root: Path) -> dict:
    """{(artifacts dir, task_id): {"ok", "fail", "assets"}} for every task with s8 results"""
    tasks = collections.defaultdict(lambda: {"ok": 0, "fail": 0, "assets": set()})
    for f in sorted(root.glob("*/*/artifacts/s8_oracle/*/*_summary.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        task_id, layout, art = f.parent.name, f.name[: -len("_summary.json")], f.parents[2]
        t = tasks[(art, task_id)]
        t["ok" if d.get("ok") else "fail"] += 1
        try:
            plan = json.loads((art / "s6_build" / task_id / f"{layout}_plan.json").read_text())
        except Exception:
            continue
        for st in plan.get("steps") or []:
            if st.get("asset_id"):
                t["assets"].add(st["asset_id"])
    return tasks


def replay(tasks: dict, name: str, fn, verbose: bool) -> dict:
    tp, fp, missed = [], [], 0
    for (art, tid), info in tasks.items():
        try:
            v = fn(art, info)
        except Exception as e:
            v = None
            if verbose:
                print(f"  !! {tid}: {type(e).__name__}: {e}")
        if v:
            (fp if info["ok"] else tp).append((art, tid, info, v))
        elif not info["ok"]:
            missed += 1
    print(f"\n=== {name}: refuses {len(tp) + len(fp)} of {len(tasks)} tasks")
    print(f"    true positives  {len(tp):3d}   (never produced a passing layout)")
    print(f"    FALSE POSITIVES {len(fp):3d}   {'<- does not ship' if fp else 'none'}")
    print(f"    missed          {missed:3d}   (no passing layout, kept anyway)")
    for art, tid, info, v in sorted(tp, key=lambda x: -x[2]["fail"]):
        print("    TP %-30s %-24s %d failed  %s" % (str(art).split("/bmkgen_out/")[-1][:30], tid[:24],
                                                    info["fail"], str(v.get("why"))[:46]))
    for art, tid, info, v in fp:
        print("    FP %-30s %-24s %d ok      %s" % (str(art).split("/bmkgen_out/")[-1][:30], tid[:24],
                                                    info["ok"], str(v.get("why"))[:46]))
    return {"name": name, "tp": len(tp), "fp": len(fp), "missed": missed, "tasks": len(tasks)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("BMKROOT", "/geniesim_assets") + "/bmkgen_out")
    ap.add_argument("--check", default=None, help="one check by name (default: all)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    tasks = survey(Path(a.root))
    print(f"{len(tasks)} tasks with s8 results under {a.root}")
    names = [a.check] if a.check else sorted(CHECKS)
    out = [replay(tasks, n, CHECKS[n], a.verbose) for n in names]
    bad = [r for r in out if r["fp"]]
    print("\n%d check(s) replayed; %d with false positives" % (len(out), len(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
