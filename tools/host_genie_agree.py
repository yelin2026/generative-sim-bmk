#!/usr/bin/env python3
"""Host plan check vs the genie expand (the planner s8 runs) on the same layouts: is the fast host verdict safe to
reject on?

    python3 tools/host_genie_agree.py projects/dfm_table/dt_cloth_in.yaml --draws 60 --out agree.json

Layouts: every accepted artifacts/s5_layout/<task>/L*.json plus --draws sampler draws per task (rng 2000 + task
index) that pass s5's static checks. Each gets s5's plan check (HostPlanner) and reach_check.verify (genie expand
in the container, local) - the ground truth. A host reject that genie plans is a false reject: a good layout lost.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--tasks", nargs="*", default=[])
    ap.add_argument("--draws", type=int, default=40)
    ap.add_argument("--work", default="")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--genie-from", default="", help="take the genie verdicts from an earlier --out (same layouts: the draws are seeded)")
    a = ap.parse_args()
    import numpy as np
    from bmkgen import reach_check
    from bmkgen.pipeline import Project
    from bmkgen.schema import Layout
    from bmkgen.stages import s5_layout as S5

    class _R:
        def add(self, *x, **k):
            pass
    p = Project.load(a.project)
    out = Path(p.out)
    ctx = SimpleNamespace(p=p, out=out, art=out / "artifacts", log=lambda m: print(m, flush=True), review=_R(),
                          local=lambda x: x, ctr=lambda x: x)
    w = S5.World(ctx)
    w.cfg["irm"] = False
    w.scene()
    tasks, _ = S5.load_tasks(ctx)
    ids = [t.task_id for t in tasks]
    rows, plans = [], {}
    for t in tasks:
        if a.tasks and t.task_id not in a.tasks:
            continue
        Ls = [(f"{t.task_id}/{f.stem}", Layout.load(str(f))) for f in sorted((ctx.art / "s5_layout" / t.task_id).glob("L*.json"))]
        rng = np.random.default_rng(2000 + ids.index(t.task_id))
        n_static = 0
        for i in range(a.draws * 20):
            if n_static >= a.draws:
                break
            try:
                L = S5.Sampler(w, t, np.random.default_rng(int(rng.integers(1 << 30)))).sample()
            except Exception:  # noqa: BLE001
                continue
            L.checks = S5.check_layout(w, t, L)
            if all(L.checks[c]["ok"] for c in S5.CHECK_ORDER):
                n_static += 1
                Ls.append((f"{t.task_id}/draw{i}", L))
        for key, L in Ls:
            t0 = time.time()
            pc = S5.plan_check(w, t, L)
            d = pc["detail"]
            rows.append({"key": key, "host_ok": bool(pc["ok"]), "host_kind": d.get("kind", ""),
                         "host_unsupported": bool(d.get("unsupported")), "host_error": (d.get("error") or "")[:240],
                         "host_s": round(time.time() - t0, 2)})
            plans.update(reach_check.build_plans(t, {key: L}, w.meta, w.metas(), w.rc))
    print(f"{len(rows)} layouts host-checked; genie expand of {len(plans)} plans ...", flush=True)
    scene = ((getattr(p, "raw", None) or {}).get("scene") or {}).get("usd") if w.cfg.get("drive_clearance") else None
    work = Path(a.work) if a.work else out / f"tmp_agree_{int(time.time())}"
    t0 = time.time()
    if a.genie_from:
        res = {r["key"]: {"ok": r["genie_ok"], "error": r["genie_error"], "sec": r["genie_s"]}
               for r in json.loads(Path(a.genie_from).read_text())["rows"]}
    else:
        res = reach_check.verify(plans, work, p.path_map, procs=a.procs, scene=scene, plan_timeout=w.cfg.get("plan_timeout_s"))
    g_s = time.time() - t0
    for r in rows:
        g = res.get(r["key"]) or {}
        r.update(genie_ok=bool(g.get("ok")), genie_error=(g.get("error") or "")[:240], genie_s=g.get("sec"))
    Path(a.out).write_text(json.dumps({"project": a.project, "genie_wall_s": round(g_s), "rows": rows}, indent=1))
    report(rows, g_s)


def report(rows, g_s=None):
    n = len(rows)
    tt = sum(r["host_ok"] and r["genie_ok"] for r in rows)
    ff = sum(not r["host_ok"] and not r["genie_ok"] for r in rows)
    false_rej = [r for r in rows if not r["host_ok"] and r["genie_ok"]]
    missed = [r for r in rows if r["host_ok"] and not r["genie_ok"]]
    print(f"{n} layouts: both ok {tt}, both reject {ff}, host FALSE REJECT {len(false_rej)}, host missed {len(missed)}; "
          f"host {sum(r['host_s'] for r in rows):.0f} s CPU" + (f", genie wall {g_s:.0f} s" if g_s else ""))
    for r in false_rej:
        print("  FALSE REJECT", r["key"], r["host_error"][:160])
    for r in missed[:12]:
        print("  missed", r["key"], "| genie:", r["genie_error"][:160])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--report":
        report(json.loads(Path(sys.argv[2]).read_text())["rows"])
    else:
        main()
