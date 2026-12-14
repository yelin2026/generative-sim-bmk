#!/usr/bin/env python3
"""Which task families are not ready yet, read off every BMK we have ever built.

A task that never produces a passing layout is the expensive kind: it runs its layouts, fails them, and grinds
through up to repair.MAX_ROUNDS rounds of full oracle episodes before it is dropped. 34 of the 159 tasks on
disk ended that way on 12-13, and the question was which cheap signal separates them in advance. Three were
measured and reported with tools/preflight_replay.py; all three are here so nobody re-derives them:

  s1b grasp tests (bmkgen/grasp_gate.py)   1 caught, 0 false positives on 166 tasks; on all 534 (12-14)
                                           13 caught, 10 FALSE POSITIVES - a warning, not a gate
  s5 layout yield (accepted <= 1)          24 caught, 54 FALSE POSITIVES - nest_in and push_pose also yield
                                           one layout and never die. Low yield means fewer shots, not
                                           infeasibility.
  family ledger as a blocker               3 blocked, 1 of them wrongly - families repeat too slowly for a
                                           0-for-2 rule to fire in time

What does separate them is the family. place_in_upright died 4 times out of 4, art_put_close 6 out of 8,
bim_handover 2 out of 4; cart_to_surface, place_in, phy_stack, nav_avoid, nest_in, push_pose and tool_sweep
have not lost a single task. The risk is a property of the family's kit, not of the individual task, and the
failures inside those families are overwhelmingly grasp_missed, slip_lift and knocked_before_grasp - the
gripper not getting or not keeping the object.

So this is a report, not a gate: it says which family to fix next, and it is the number to watch after fixing
one. Families are counted across batches, because they are spread across them - the eight art_put_close tasks
live in six separate projects.

Usage
    python3 tools/family_health.py [--root <bmkgen_out>] [--min-tasks 3]
"""
import argparse
import collections
import json
import os
from pathlib import Path


def summaries(root: Path):
    """every s8 summary on disk: projects sit both directly under bmkgen_out and one batch dir down (until 12-14
    only the second were read, which left 76 of 217 projects out). yl_* dirs are experiment copies of other
    projects and would count their tasks twice."""
    out = []
    for pat in ("*/artifacts/s8_oracle/*/*_summary.json", "*/*/artifacts/s8_oracle/*/*_summary.json"):
        out += [f for f in root.glob(pat) if not any(x.startswith("yl_") for x in f.relative_to(root).parts[:2])]
    return sorted(out)


def survey(root: Path):
    tasks = collections.defaultdict(lambda: {"ok": 0, "fail": 0, "eps": 0})
    for f in summaries(root):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        t = tasks[(f.parents[2], f.parent.name)]
        t["ok" if d.get("ok") else "fail"] += 1
        t["eps"] += len(d.get("runs") or [])
    s5c = {}

    def template(art, tid):
        if art not in s5c:
            try:
                s5c[art] = json.loads((art / "s5_layout" / "summary.json").read_text()).get("tasks") or {}
            except Exception:
                s5c[art] = {}
        return (s5c[art].get(tid) or {}).get("template")

    fam = collections.defaultdict(lambda: {"ok": 0, "dead": 0, "eps": 0, "projects": set()})
    for (art, tid), v in tasks.items():
        t = template(art, tid)
        if t is None:
            continue
        h = fam[t]
        h["dead" if v["ok"] == 0 else "ok"] += 1
        h["eps"] += v["eps"]
        h["projects"].add(str(art).split("/bmkgen_out/")[-1].split("/")[0])
    return tasks, fam


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("BMKROOT", "/geniesim_assets") + "/bmkgen_out")
    ap.add_argument("--min-tasks", type=int, default=3)
    a = ap.parse_args(argv)
    tasks, fam = survey(Path(a.root))
    dead = sum(1 for v in tasks.values() if v["ok"] == 0)
    print(f"{len(tasks)} tasks, {dead} of them never produced a passing layout\n")
    print("  family                 tasks  dead  share  batches  episodes")
    for t, h in sorted(fam.items(), key=lambda x: (-x[1]["dead"] / max(1, x[1]["dead"] + x[1]["ok"]), -x[1]["dead"])):
        n = h["dead"] + h["ok"]
        if n < a.min_tasks:
            continue
        print("  %-22s %5d %5d  %4.0f%%  %7d  %8d" % (str(t)[:22], n, h["dead"], 100 * h["dead"] / n,
                                                      len(h["projects"]), h["eps"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
