"""Regression check after a genie_sim / G2 control update (bmkgen.cli accept, step "regress"; bmkgen/sim_version.py).

When the sim version of an acceptance differs from the one the previous (not failed) acceptance recorded:
  1. probe: per kept task one layout (probe_layouts: the best-ranked layout whose previous s8 oracle succeeded, else the
     best-ranked one with a previous result, else the best-ranked) runs s7 + s8 on the sim host with the new version;
     its oracle verdict is compared with the previous one (snapshot_prev copies those summaries before the run).
     Success rate over the comparable layouts (a previous result exists, the new run is not an infrastructure failure)
     before / after; a drop above accept.regress.max_drop (default MAX_DROP) stops the acceptance before the full batch.
  2. replica agreement (report only): s5's host planner replica (reach_check.HostPlanner via s5 plan_check) against
     genie's own expand (reach_check.verify, the workstation's geniesim4 container) on a sample of accepted s5 layouts
     plus fresh draws: agreement %, and how many the replica accepts that genie cannot plan (the case s8 pays for).
    python -m bmkgen.cli replica-check P.yaml [--n 16] [--draw-tasks 2] [--draw-seeds 6] [--out f.json]
"""
from __future__ import annotations

import json
import random
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional

MAX_DROP = 0.2                    # success-rate drop (absolute) on the probe layouts that stops an acceptance
INFRA_END = {None, "", "no_result", "plan_timeout", "plan_error"}


def _jl(p) -> Optional[dict]:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def _rank(out: Path, t: str, lay: str):
    """as tools/sim_batch.layout_rank: s5 rank / score, else the layout index"""
    m = re.search(r"(\d+)$", lay)
    idx = int(m.group(1)) if m else 0
    d = _jl(out / "artifacts" / "s5_layout" / t / f"{lay}.json") or {}
    if isinstance(d.get("rank"), (int, float)):
        return (0, float(d["rank"]), idx)
    if isinstance(d.get("score"), (int, float)):
        return (0, -float(d["score"]), idx)
    return (1, 0.0, idx)


def probe_layouts(out: Path, manifest: Optional[List[dict]] = None) -> List[list]:
    """[[task_id, layout]] one per kept task of the manifest"""
    out = Path(out)
    man = manifest if manifest is not None else (_jl(out / "manifest_g2m.json") or [])
    kept = set((_jl(out / "artifacts" / "s5_layout" / "kept_tasks.json") or {}).get("kept") or [])
    from .repair import pending_rejections
    rej = pending_rejections(out / "artifacts")
    by_task: Dict[str, List[str]] = {}
    for e in man:
        t, lay = e["task_id"], e["layout"]
        if (kept and t not in kept) or lay in (rej.get(t) or {}):
            continue
        by_task.setdefault(t, []).append(lay)
    picks = []
    for t, lays in sorted(by_task.items()):
        def prev(lay):
            return _jl(out / "artifacts" / "s8_oracle" / t / f"{lay}_summary.json")
        ok = [x for x in lays if (prev(x) or {}).get("ok")]
        have = [x for x in lays if prev(x) is not None]
        pool = ok or have or lays
        picks.append([t, min(pool, key=lambda x: _rank(out, t, x))])
    return picks


def snapshot_prev(out: Path, picks: List[list], dst: Path) -> int:
    """copy the previous s8 / s7 results of the probe layouts (the probe run overwrites them)"""
    n = 0
    for t, lay in picks:
        for st, name in (("s8_oracle", f"{lay}_summary.json"), ("s7_physics", f"{lay}.json")):
            f = Path(out) / "artifacts" / st / t / name
            if f.exists():
                q = Path(dst) / st / t / name
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, q)
                n += st == "s8_oracle"
    return n


def _infra(s8: dict) -> bool:
    runs = s8.get("runs") or []
    return bool(runs) and all(r.get("end_reason") in INFRA_END for r in runs)


def compare(prev_dir: Path, out: Path, picks: List[list], sim_id: str, t_start: float = 0.0,
            max_drop: float = MAX_DROP) -> dict:
    """previous vs new oracle verdict per probe layout; new = a summary written after t_start by this sim version"""
    rows = []
    for t, lay in picks:
        p8 = _jl(Path(prev_dir) / "s8_oracle" / t / f"{lay}_summary.json")
        f8 = Path(out) / "artifacts" / "s8_oracle" / t / f"{lay}_summary.json"
        n8 = _jl(f8) if f8.exists() and f8.stat().st_mtime >= t_start - 1 else None
        if n8 is not None and ((n8.get("sim_version") or {}).get("id") not in (sim_id, None)):
            n8 = None                                   # written by another version (a concurrent run)
        f7 = Path(out) / "artifacts" / "s7_physics" / t / f"{lay}.json"
        n7 = _jl(f7) if f7.exists() and f7.stat().st_mtime >= t_start - 1 else None
        r = {"task": t, "layout": lay, "prev_ok": None if p8 is None else bool(p8.get("ok")),
             "prev_version": ((p8 or {}).get("sim_version") or {}).get("id")}
        if n8 is not None:
            r.update(new_ok=bool(n8.get("ok")), new="infra" if _infra(n8) else ("ok" if n8.get("ok") else "fail"),
                     end_reasons=[x.get("end_reason") for x in n8.get("runs") or []])
        elif n7 is not None and not n7.get("ok"):
            r.update(new_ok=False, new="s7_fail")
        else:
            r.update(new_ok=None, new="no_result")
        r["comparable"] = r["prev_ok"] is not None and r["new"] in ("ok", "fail", "s7_fail")
        rows.append(r)
    cmp_ = [r for r in rows if r["comparable"]]
    prev_rate = sum(r["prev_ok"] for r in cmp_) / len(cmp_) if cmp_ else None
    new_rate = sum(bool(r["new_ok"]) for r in cmp_) / len(cmp_) if cmp_ else None
    drop = round(prev_rate - new_rate, 4) if cmp_ else None
    return {"probes": len(rows), "comparable": len(cmp_), "prev_rate": prev_rate, "new_rate": new_rate, "drop": drop,
            "max_drop": max_drop, "stop": drop is not None and drop > max_drop,
            "newly_failed": [f"{r['task']}/{r['layout']}" for r in cmp_ if r["prev_ok"] and not r["new_ok"]],
            "newly_ok": [f"{r['task']}/{r['layout']}" for r in cmp_ if not r["prev_ok"] and r["new_ok"]],
            "not_comparable": [f"{r['task']}/{r['layout']} ({r['new']}, prev {r['prev_ok']})" for r in rows if not r["comparable"]],
            "rows": rows}


def text(c: dict) -> str:
    if not c.get("comparable"):
        return f"regression probe: {c.get('probes', 0)} probe layouts, none comparable"
    return (f"regression probe: oracle success on {c['comparable']} comparable probe layouts {c['prev_rate']:.0%} -> "
            f"{c['new_rate']:.0%} (drop {c['drop']:+.0%}, limit {c['max_drop']:.0%}){' -> STOP' if c['stop'] else ''}; "
            f"newly failed {len(c['newly_failed'])}, newly ok {len(c['newly_ok'])}")


# ----------------------------------------------------------------------------- host replica vs genie expand
def replica_agreement(project_path: str, n: int = 16, draw_tasks: int = 2, draw_seeds: int = 6, seed: int = 0,
                      log=print) -> dict:
    from types import SimpleNamespace

    import numpy as np

    from . import reach_check, sim_version
    from .pipeline import Project
    from .schema import Layout
    from .stages import s5_layout as S5

    class _R:
        def add(self, *a, **k):
            pass
    p = Project.load(project_path)
    out = Path(p.out)
    ctx = SimpleNamespace(p=p, out=out, art=out / "artifacts", log=log, review=_R(), local=lambda x: x, ctr=lambda x: x)
    t0 = time.time()
    w = S5.World(ctx)
    w.cfg["irm"] = False
    w.scene()
    tasks, _ = S5.load_tasks(ctx)
    tmap = {t.task_id: t for t in tasks}
    kept = set((_jl(out / "artifacts" / "s5_layout" / "kept_tasks.json") or {}).get("kept") or tmap)
    files = [f for f in sorted((ctx.art / "s5_layout").glob("*/L*.json")) if f.parent.name in tmap and f.parent.name in kept]
    rng = random.Random(seed)
    sample = rng.sample(files, min(n, len(files)))
    jobs = [(f.parent.name, f.stem, Layout.load(f)) for f in sample]
    ids = [t.task_id for t in tasks]
    for tid in sorted({f.parent.name for f in sample})[:draw_tasks]:       # fresh draws: mostly rejected candidates
        r = np.random.default_rng(1000 + ids.index(tid))
        for _ in range(draw_seeds):
            s = int(r.integers(1 << 30))
            try:
                L = S5.Sampler(w, tmap[tid], np.random.default_rng(s)).sample()
            except Exception:  # noqa: BLE001
                continue
            L.checks = S5.check_layout(w, tmap[tid], L)
            if all(L.checks[c]["ok"] for c in S5.CHECK_ORDER):
                jobs.append((tid, f"seed{s}", L))
    host, plans = {}, {}
    for tid, name, L in jobs:
        key = f"{tid}/{name}"
        pc = S5.plan_check(w, tmap[tid], L)          # s5's decision (re-plans legs in place, as s5 does)
        d = pc.get("detail") or {}
        if d.get("unsupported"):
            continue
        host[key] = {"ok": bool(pc["ok"]), "kind": d.get("kind", ""), "error": (d.get("error") or "")[:160]}
        plans.update(reach_check.build_plans(tmap[tid], {key: L}, w.meta, w.metas(), w.rc))
    scene = (p.raw.get("scene") or {}).get("usd") if w.cfg.get("drive_clearance") else None
    gen = reach_check.verify(plans, out / "tmp_reach", p.path_map, log=log, scene=scene,
                             procs=int(w.cfg.get("verify_procs") or reach_check.EXPAND_PROCS),
                             plan_timeout=w.cfg.get("plan_timeout_s"))
    rows = []
    for key, h in host.items():
        g = gen.get(key) or {"ok": False, "error": "no result"}
        rows.append({"key": key, "host_ok": h["ok"], "genie_ok": bool(g.get("ok")), "host_kind": h["kind"],
                     "genie_error": (g.get("error") or "")[:160], "genie_sec": g.get("sec")})
    agree = sum(r["host_ok"] == r["genie_ok"] for r in rows)
    res = {"layouts": len(rows), "accepted_s5": sum("/L" in r["key"] for r in rows), "draws": sum("/seed" in r["key"] for r in rows),
           "agree": agree, "agreement": round(agree / len(rows), 3) if rows else None,
           "host_ok_genie_fail": [r["key"] for r in rows if r["host_ok"] and not r["genie_ok"]],
           "host_fail_genie_ok": [r["key"] for r in rows if not r["host_ok"] and r["genie_ok"]],
           "genie_version": sim_version.short(sim_version.describe(p.raw, fresh=True)),
           "wall_s": round(time.time() - t0, 1), "rows": rows}
    log(f"[replica] host replica vs genie expand: {agree}/{len(rows)} agree "
        f"({len(res['host_ok_genie_fail'])} replica-ok genie-fail, {len(res['host_fail_genie_ok'])} replica-fail genie-ok), "
        f"genie version {res['genie_version'].get('id')}")
    return res


def main(argv) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="bmkgen replica-check")
    ap.add_argument("project")
    ap.add_argument("--n", type=int, default=16, help="accepted s5 layouts sampled")
    ap.add_argument("--draw-tasks", type=int, default=2)
    ap.add_argument("--draw-seeds", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    r = replica_agreement(a.project, a.n, a.draw_tasks, a.draw_seeds, a.seed)
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=1))
    return 0
