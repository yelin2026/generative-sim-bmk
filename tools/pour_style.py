"""Style variants of a solved pour layout (LIQ-3, 12-10): the BMK's other layouts keep the solved layout's positions and
swap the containers for other styles (object-relative transfer, MimicGen-style: placements by xy / yaw, z from the new
asset's bottom, targets from the new asset's size, pour lip / mouth recomputed from its cavity by primitives.pour_step).

    python tools/pour_style.py P.yaml [--anchor L0] [--no-verify]

P.yaml carries
    style_variants:                       # one entry per extra layout, in layout order (L1, L2, ...)
      - {obj: glass_s2, container: bowl_s2, fluid_template: ".../gypzlg_fluid_tpl.usda"}
The anchor is the first layout of the task whose reference solution passed (artifacts/accept_passed.json) unless
--anchor names one. Every other drawn layout of the task is removed; the variants are checked like s5 layouts
(check_layout: reach / clearance / plan replica / judge t0, then the genie IK verify) and written as L1, L2, ...;
the s5 stage's output hash in state.json is refreshed so s6 rebuilds and accept runs only the new layouts (the anchor
stays in the keep-passed ledger)."""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _widen_t_max(project: str, log=print):
    """Give the variants the budget the anchor ran with.

    s9 tightens the task card's t_max to the first passing layout's duration (12-11: 480 s -> 40 s after the LIQ-3
    anchor passed). Layouts built afterwards inherit that budget, and a style that pours a little slower times out
    (L2 reached `pouring` with progress 0.75 at the cap). Put the anchor's own run budget back before the variants are
    built; s9 re-derives t_max over the maximum of every passing layout once they are accepted.
    """
    import json
    from bmkgen.pipeline import Ctx, Project
    from bmkgen.stages import s9_judge as S9
    from bmkgen import genie_task
    ctx = Ctx(Project.load(project), llm_enabled=False)
    led = ctx.art / "accept_passed.json"
    if not led.exists():
        return
    ledger = json.loads(led.read_text())
    man = genie_task.load_manifest(ctx)
    for tid, lays in ledger.items():
        if tid.startswith("_") or not isinstance(lays, dict):
            continue
        want = 0.0
        for nm in lays:
            f = ctx.art / "s8_oracle" / tid / f"{nm}_summary.json"
            if not f.exists():
                continue
            for r in json.loads(f.read_text()).get("runs") or []:
                if r.get("t_max_steps"):
                    want = max(want, float(r["t_max_steps"]) / float(r.get("control_hz") or 30.0))
        es = [e for e in man if e["task_id"] == tid]
        if not want or not es:
            continue
        card = Path(S9._host_path(ctx, es[0]["spec"]))
        if not card.exists():
            continue
        cur = S9.card_t_max(card.read_text())
        if cur is not None and cur < want - 1e-6:
            card.write_text(S9.card_with_t_max(card.read_text(), want))
            log(f"[style] {tid}: t_max {cur} s -> {want:g} s (the anchor's own budget; s9 re-tightens after accept)")
    tm = ctx.art / "s9_judge" / "t_max.json"
    if tm.exists():
        cal = json.loads(tm.read_text())
        for c in cal.values():
            c["validated"] = None
        tm.write_text(json.dumps(cal, indent=1, ensure_ascii=False))


def _swap(w, task, A, k, sv, log=print, name=None):
    from bmkgen.stages import s5_layout as S5
    b = task.bindings
    old_src, old_dst = b["obj"], b["container"]
    new_src, new_dst = sv["obj"], sv["container"]
    V = copy.deepcopy(A)
    V.name, V.checks, V.usd = name or f"L{k}", {}, ""
    pmap = {}
    for p in V.placements:
        if p.asset_id in (old_src, old_dst):
            new = new_src if p.asset_id == old_src else new_dst
            a = w.asset(new)
            s = w.surface(p.support)
            z = w.plane_z(s, p.xyz[:2]) - a.lo[2] + 0.002
            prim = f"/World/Objects/{S5._name(new)}"
            pmap[p.prim] = (prim, new, a, z)
            p.prim, p.asset_id, p.xyz = prim, new, (p.xyz[0], p.xyz[1], round(float(z), 4))
    for site in V.params.get("sites") or []:
        for tg in site["targets"]:
            if tg.get("obj") in pmap:
                prim, new, a, z = pmap[tg["obj"]]
                tg["obj"] = prim
                if tg["kind"] == "drop":                     # the hand above the receiver: from its new height
                    tg["local"] = [0.0, 0.0, round(float(a.hi[2] + S5.POUR_ABOVE_M), 6)]
            elif tg["kind"] == "place" and tg.get("obj") is None:   # put the source back: its new bottom
                src_old = next(q for q in A.placements if q.asset_id == old_src)
                prim, new, a, z = pmap[src_old.prim]
                tg["xyz"] = [tg["xyz"][0], tg["xyz"][1], round(float(z) + 0.01, 6)]
    # the round footprints are listed by prim, and the swap renames them (12-11: without this the check falls back to
    # the bbox rectangle, which is sqrt 2 too big, and every variant failed place:)
    rf = V.params.get("round_footprint")
    if rf:
        V.params["round_footprint"] = [pmap[q][0] if q in pmap else q for q in rf]
    # object-relative re-spacing: the styles differ in width, so the pair is pushed apart along its own axis until the
    # jug / receiver gap holds again (the source keeps the solved grasp pose; the drop target rides on the receiver prim)
    try:
        ps = next(q for q in V.placements if q.asset_id == new_src)
        pc = next(q for q in V.placements if q.asset_id == new_dst)
    except StopIteration:
        ps = pc = None
    if ps is not None and pc is not None:
        import math
        rj = 0.5 * float(max(w.asset(new_src).size[0], w.asset(new_src).size[1]))
        rc = 0.5 * float(max(w.asset(new_dst).size[0], w.asset(new_dst).size[1]))
        dmin = max(S5.POUR_DIST_M[0], rj + rc + S5.rules.OBJECT_GAP_M)
        dx, dy = pc.xyz[0] - ps.xyz[0], pc.xyz[1] - ps.xyz[1]
        d = math.hypot(dx, dy)
        if d > 1e-6 and d < dmin:
            ux, uy = dx / d, dy / d
            nx, ny = ps.xyz[0] + ux * dmin, ps.xyz[1] + uy * dmin
            sfc = w.surface(pc.support)
            nz = w.plane_z(sfc, (nx, ny)) - w.asset(new_dst).lo[2] + 0.002
            pc.xyz = (round(nx, 4), round(ny, 4), round(float(nz), 4))
            log(f"[style] {V.name}: receiver pushed {dmin - d:.3f} m out to keep the gap (d {d:.3f} -> {dmin:.3f})")
    fl = dict(b.get("fluid") or {})
    if sv.get("fluid_template"):
        fl["template"] = sv["fluid_template"]
    V.params["bindings"] = {"obj": new_src, "container": new_dst, "fluid": fl}
    V.params["style"] = {"anchor": A.name, "index": k, "obj": new_src, "container": new_dst}
    tv = copy.copy(task)
    tv.bindings = {**task.bindings, **V.params["bindings"]}
    return V, tv


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--anchor")
    ap.add_argument("--task")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args(argv)
    from bmkgen.pipeline import Ctx, Project, _hash_inputs, _hash_outputs
    from bmkgen.schema import Layout
    from bmkgen.stages import s5_layout as S5
    t0 = time.time()
    # settle the upstream stages first: s5 is cached on the out_hash of every stage before it, and one of those
    # re-running later changes s5's input hash, so the next `run --until s6_build` redraws the layouts and wipes the
    # variants (12-11). With the upstream hashes final, the stamp below keeps s5 cached.
    import subprocess
    _widen_t_max(a.project)                     # before the settle run: it edits the s4 card
    subprocess.run([sys.executable, "-m", "bmkgen.cli", "run", a.project, "--until", "s4_tasks", "--yes"],
                   cwd=str(Path(__file__).resolve().parents[1]), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    ctx = Ctx(Project.load(a.project), llm_enabled=False)
    styles = (ctx.p.raw or {}).get("style_variants") or []
    if not styles:
        raise SystemExit("project has no style_variants")
    out = ctx.art / "s5_layout"
    kept = json.loads((out / "kept_tasks.json").read_text())["kept"]
    tid = a.task or kept[0]
    ledger = json.loads((ctx.art / "accept_passed.json").read_text()) if (ctx.art / "accept_passed.json").exists() else {}
    passed = sorted((n for n, r in (ledger.get(tid) or {}).items() if isinstance(r, dict) and r.get("ok")),
                    key=lambda n: int(n[1:]) if n[1:].isdigit() else 999)
    anchor = a.anchor or (passed[0] if passed else None)
    if not anchor:
        raise SystemExit(f"{tid}: no passing layout in the ledger yet (run accept first) and no --anchor")
    w = S5.World(ctx)
    tasks, _ = S5.load_tasks(ctx)
    task = next(t for t in tasks if t.task_id == tid)
    A = Layout.load(out / tid / f"{anchor}.json")
    if A.name != "L0":                                      # the anchor keeps its name (its ledger entry); the
        ctx.log(f"[style] anchor {A.name}")                 # variants take the free L names
    names = [f"L{k}" for k in range(1, 100) if f"L{k}" != A.name][:len(styles)]
    if w.cfg.get("plan_check") and w.plan_model == "g2":
        w.scene()
    res, made = [], []
    for k, (nm, sv) in enumerate(zip(names, styles), 1):
        V, tv = _swap(w, task, A, k, sv, name=nm)
        V.checks = S5.check_layout(w, tv, V)
        bad = {c: (v.get("detail") or {}).get("error") or str(v.get("detail"))[:200] for c, v in V.checks.items() if not v.get("ok")}
        ctx.log(f"[style] {tid} {V.name} {sv['obj']} -> {sv['container']}: host checks {'ok' if not bad else bad}")
        res.append({"layout": V.name, "style": sv, "host_ok": not bad, "failed": bad})
        made.append((V, tv))
    if not a.no_verify and w.cfg.get("plan_check") and w.cfg.get("verify_expand"):
        from bmkgen import reach_check
        plans, where = {}, {}
        for V, tv in made:
            if all(c.get("ok") for c in V.checks.values()):
                key = f"{tid}#{V.name}"
                plans.update(reach_check.build_plans(tv, {key: V}, w.meta, w.metas(), w.rc))
                where[key] = V
        vr = {}
        if plans:
            vh = w.cfg.get("verify_host") or w.cfg.get("host") or "local"
            if vh != "local":
                from bmkgen import s5_remote
                vr = s5_remote.verify(ctx, w, plans, None, log=ctx.log)
            else:
                vr = reach_check.verify(plans, ctx.out / "tmp_reach", ctx.p.path_map, log=ctx.log)
        for key, V in where.items():
            r = vr.get(key) or {"ok": False, "error": "no result"}
            V.checks["verify"] = {"ok": bool(r["ok"]), "detail": {"model": "genie_expand", "error": str(r.get("error", ""))[:300], "sec": r.get("sec")}}
            ctx.log(f"[style] verify {V.name}: {'ok' if r['ok'] else r.get('error')}")
            next(x for x in res if x["layout"] == V.name)["verify"] = V.checks["verify"]
    for f in (out / tid).glob("L*.json"):                  # only the anchor + its style variants stay
        if f.stem != A.name:
            f.unlink()
    for V, _ in made:
        V.save(out / tid / f"{V.name}.json")
    summ = json.loads((out / "summary.json").read_text())
    summ["tasks"][tid]["accepted"] = 1 + len(made)
    summ["style_variants"] = {"task": tid, "anchor": A.name, "layouts": res, "sec": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    # s5 is cached on its INPUT hash, so refreshing out_hash alone let the next `run --until s6_build` redraw the
    # layouts and wipe the variants (12-11: the accept of the variants ran the original glass/bowl layouts instead).
    # Mark s5 as done on its current inputs; the new out_hash still makes s6 rebuild the genie tasks.
    import importlib
    s5mod = importlib.import_module("bmkgen.stages.s5_layout")
    st = ctx.state.get("s5_layout") or {}
    st["in_hash"] = _hash_inputs(ctx, s5mod, "s5_layout")
    st["status"] = "ok"
    st["out_hash"] = _hash_outputs(ctx, "s5_layout")       # s6 rebuilds the genie tasks of the new layouts
    ctx.state["s5_layout"] = st
    ctx.save_state()
    ctx.log(f"[style] {tid}: anchor {A.name} + {len(made)} style layouts in {time.time() - t0:.1f} s")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0 if all(x["host_ok"] and (x.get("verify") or {"ok": True})["ok"] for x in res) else 1


if __name__ == "__main__":
    sys.exit(main())
