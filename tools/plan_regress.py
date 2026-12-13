#!/usr/bin/env python3
"""Planner regression on accepted reference solutions: rebuild + expand the plan of every layout in the projects'
accept ledgers (artifacts/accept_passed.json) with the current code, inside the container, and compare with the
plan that passed (artifacts/s6_build/<task>/<layout>_plan.json). Catches a planner change (rules, repair knobs, open
finger sweep, ...) that makes an accepted layout unplannable or changes its grasp, without running the simulator.

    .venv/bin/python tools/plan_regress.py projects/sr33/*.yaml [--out /tmp/plan_regress.json]

Exit 0 when every accepted layout still plans with the same grasp kind per object; 1 otherwise. The sim episode is
not run: a changed grasp is listed for an s8 rerun (bmkgen.cli accept / tools/sim_batch.py --tasks).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def grasp_sig(plan: dict) -> list:
    return [(s.get("asset_id"), ((s.get("grasps") or [{}])[0]).get("kind"), ((s.get("grasps") or [{}])[0]).get("source"))
            for s in plan.get("steps") or [] if s.get("op") == "grasp"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("projects", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(argv)
    from bmkgen import genie_task, reach_check
    from bmkgen.pipeline import Ctx, Project
    from bmkgen.stages.s6_build import load_inputs
    rows, t0 = [], time.time()
    for pp in a.projects:
        try:
            ctx = Ctx(Project.load(pp), llm_enabled=False)
        except Exception as e:  # noqa: BLE001
            print(f"[regress] {pp}: {e}")
            continue
        led = ctx.art / "accept_passed.json"
        if not led.exists():
            continue
        passed = {t: [L for L, v in d.items() if isinstance(v, dict) and v.get("ok")] for t, d in json.loads(led.read_text()).items() if not t.startswith("_") and isinstance(d, dict)}
        tasks, layouts, assets, scene, card = load_inputs(ctx)
        rc = genie_task.robot_cfg(ctx.p, card)
        tmap = {t.task_id: t for t in tasks}
        plans, old = {}, {}
        for tid, lays in passed.items():
            if tid not in tmap:
                rows.append({"project": Path(pp).stem, "key": f"{tid}/*", "ok": False, "error": "task no longer in s4/s5"})
                continue
            for L in layouts.get(tid, []):
                if L.name not in lays:
                    continue
                key = f"{Path(pp).stem}:{tid}/{L.name}"
                plans.update(reach_check.build_plans(tmap[tid], {key: L}, scene, assets, rc))
                of = ctx.art / "s6_build" / tid / f"{L.name}_plan.json"
                old[key] = json.loads(of.read_text()) if of.exists() else {}
        if not plans:
            continue
        scene_usd = (ctx.p.raw.get("scene") or {}).get("usd")
        res = reach_check.verify(plans, ctx.out / "tmp_plan_regress", ctx.p.path_map, scene=scene_usd, procs=a.procs,
                                 log=lambda m: None)
        for key, pl in plans.items():
            g = res.get(key) or {"ok": False, "error": "no result"}
            s_new, s_old = grasp_sig(pl), grasp_sig(old.get(key) or {})
            rows.append({"project": Path(pp).stem, "key": key.split(":", 1)[1], "ok": bool(g.get("ok")),
                         "error": (g.get("error") or pl.get("error") or "")[:200], "sec": g.get("sec"),
                         "grasp_changed": [n for n, o in zip(s_new, s_old) if n[:2] != o[:2]],
                         "grasps": s_new})
        print(f"[regress] {Path(pp).stem}: {sum(r['ok'] for r in rows if r['project'] == Path(pp).stem)}/"
              f"{sum(r['project'] == Path(pp).stem for r in rows)} plan", flush=True)
    bad = [r for r in rows if not r["ok"]]
    chg = [r for r in rows if r.get("grasp_changed")]
    print(f"[regress] {len(rows)} accepted layouts: {len(rows) - len(bad)} plan, {len(bad)} fail, "
          f"{len(chg)} with a changed grasp ({time.time() - t0:.0f} s)")
    for r in bad:
        print(f"  FAIL {r['project']} {r['key']}: {r['error']}")
    for r in chg:
        print(f"  GRASP {r['project']} {r['key']}: {r['grasp_changed']}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str))
    return 0 if not bad and not chg else 1


if __name__ == "__main__":
    sys.exit(main())
