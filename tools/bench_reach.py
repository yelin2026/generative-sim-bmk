#!/usr/bin/env python3
"""Benchmark HostPlanner vs cuRobo (bmkgen.gpu_reach) vs IRM (bmkgen.irm) on s5 candidates of a project.

Replays s5's candidate stream (task i: rng 1000 + i, one seed per try, Sampler + check_layout, exactly as _fill draws
it) for the chosen tasks, then for every candidate that passes the static checks:
  host_full : s5.plan_check (HostPlanner with the arm-aware drive / carry clearance, leg re-planning)   = s5 verdict
  host_ik   : HostPlanner without the scene (arm-only plannability)
  irm       : IRM lookup of the grasp at stance 1 and the place at stance 2 (same base-frame hand class)
  curobo    : gpu_reach grasp_block (grasp branches -> pre-grasp, lift + carry marched) + place IK (phase 2, GPU)
and, on the same draw (same objects / goal spot), an IRM-proposed layout: stance 1 = best IRM stance for the grasp
(nav grid footprint, main region, scene clearance at the stance), stance 2 = best IRM stance for the place with the
grasp's hand class and the geodesic cost from stance 1, start re-drawn by Sampler.start_for -> check_layout +
plan_check (acceptance vs the random stances). Optional: genie expand (tools/run_in_isaac.sh, reach_check --expand)
on the three joint-6 plan_error plans of the 11-26 batch and on IRM re-stanced versions of them.

Run with the curobo venv (has numpy/scipy/shapely/usd-core + torch/cuRobo):
  /home/yelin/codes/venvs/curobo_bmk/bin/python tools/bench_reach.py projects/kosmo_teahouse.yaml --seeds 24 --procs 8
Writes <out>/bench_reach/results.json + summary.md (out = --out, default <project out>/bench_reach).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DEFAULT_TASKS = [   # kept pick_place tasks of the 11-27 s5 run + two that found no layout in 120 tries
    "pick_place__cola__bar_inner_low_counter__south_booth_table_east",
    "pick_place__grape_juice__south_booth_table_west__center_south_island_table",
    "pick_place__orange__south_booth_table_middle__south_booth_table_west",
    "pick_place__orange_juice__bar_inner_low_counter__center_north_island_table",
    "pick_place__orange__center_north_island_table__south_booth_table_east",
    "pick_place__grape_juice__center_south_island_table__bar_inner_low_counter",
    "pick_place__cola__south_booth_table_west__bar_back_counter",
    "pick_place__orange__bar_back_counter__bar_inner_low_counter",
]
J6_CASES = [   # 11-26 batch: genie plan_error, joint 6 at its limit during lift / carry (HostPlanner had said OK)
    ("pick_place__grape_juice__south_booth_table_west__center_south_island_table", "L2", "20261126-144013"),
    ("pick_place__grape_juice__south_booth_table_west__center_south_island_table", "L3", "20261126-144158"),
    ("pick_place__orange__south_booth_table_middle__south_booth_table_west", "L1", "20261126-150859"),
]

G = {}          # fork globals
START_REDRAWS = 3   # IRM layouts whose first drive leg fails: re-draw the start only this often


class _Review:
    def add(self, *a, **k):
        pass


def make_world(project_yaml):
    from bmkgen.pipeline import Project
    from bmkgen.stages import s5_layout as S5
    p = Project.load(project_yaml)
    out = Path(p.out)
    ctx = SimpleNamespace(p=p, out=out, art=out / "artifacts", log=lambda m: print(m, flush=True), review=_Review(),
                          local=lambda x: x, ctr=lambda x: x)
    w = S5.World(ctx)
    w.scene()
    return ctx, w


# ----------------------------------------------------------------------------- per candidate (CPU workers)
def _grasp_step(plan):
    return next(s for s in plan["steps"] if s["op"] == "grasp")


def _place_step(plan):
    return next((s for s in plan["steps"] if s["op"] in ("place", "place_in")), None)


def irm_verdict(m, plan):
    """IRM: grasp at the src stance (any candidate class grasp_ok) and the place at the dst stance with a class that
    was grasp_ok (hand orientation is held in the base frame)"""
    from bmkgen import irm as I, primitives as PR
    g = _grasp_step(plan)
    st = {s.get("site"): s["path"][-1] for s in plan["steps"] if s["op"] == "navigate"}
    s1 = st.get("src") or plan["start"]
    s2 = st.get("dst", s1)
    tg = I.Target.from_grasp_step(g)
    th1 = math.radians(s1[2])
    ok1, sc1, c1 = tg_ok_all(m, tg, s1)
    if not ok1.any():
        return {"ok": False, "why": "grasp", "j6": -1.0}
    pl = _place_step(plan)
    if pl is None:
        return {"ok": True, "why": "", "j6": float(best_j6(m, tg, s1, c1[ok1]))}
    gz = pl["target"][2] + pl["bottom_offset"] + pl["release_dz"] + tg.obj["off"][2]
    pt = I.Target(xyz=[pl["target"][0], pl["target"][1], gz], kind="place", classes_base=[int(c) for c in c1[ok1]])
    ok2, _, _ = pt_ok_all(m, pt, s2)
    return {"ok": bool(ok2.any()), "why": "" if ok2.any() else "place", "j6": float(best_j6(m, tg, s1, c1[ok1]))}


def _pb(m, xyz, st):
    th = math.radians(st[2])
    d = np.asarray(xyz[:2], float) - st[:2]
    return np.array([[math.cos(th) * d[0] + math.sin(th) * d[1], -math.sin(th) * d[0] + math.cos(th) * d[1],
                      float(xyz[2]) - m.base_z]])


def tg_ok_all(m, tg, st):
    C = tg.classes_at(np.radians([st[2]]))[0]
    pb = np.repeat(_pb(m, tg.xyz, st), len(C), 0)
    return m.lookup(pb, C, tg.kind), m.cell_score(pb, C), C


def pt_ok_all(m, tg, st):
    C = np.asarray(tg.classes_base, int)
    pb = np.repeat(_pb(m, tg.xyz, st), len(C), 0)
    return m.lookup(pb, C, "place"), None, C


def best_j6(m, tg, st, classes):
    ijk, _ = m.cell_index(_pb(m, tg.xyz, st))
    i, j, k = ijk[0]
    return max(float(m.d["j6"][i, j, k, c]) for c in classes)


def _rebuild(L, sites_stances, start):
    L2 = copy.deepcopy(L)
    for s, st in zip(L2.params["sites"], sites_stances):
        s["stance"] = [round(float(st[0]), 4), round(float(st[1]), 4), round(float(st[2]), 2)]
    L2.stance_xy = tuple(L2.params["sites"][0]["stance"][:2])
    L2.stance_yaw_deg = L2.params["sites"][0]["stance"][2]
    L2.robot_xy = (round(start[0], 4), round(start[1], 4))
    L2.robot_yaw_deg = round(math.degrees(start[2]), 2)
    L2.checks = {}
    return L2


def irm_layout(w, m, task, L, plan, seed, top=1):
    """IRM stances for the draw L (objects / goal kept) -> list of candidate layouts (best first)"""
    from bmkgen import irm as I, nav
    from bmkgen.stages import s5_layout as S5
    g = _grasp_step(plan)
    tg = I.Target.from_grasp_step(g)
    grid = S5._obstacle_grid(w, L)
    fp = w.fp
    t0 = time.time()
    pl = _place_step(plan)
    mobile = task.requires_mobile and len(L.params["sites"]) > 1
    targets = [tg]
    pt = None
    if pl is not None:
        gz = pl["target"][2] + pl["bottom_offset"] + pl["release_dz"] + tg.obj["off"][2]
        pt = I.Target(xyz=[pl["target"][0], pl["target"][1], gz], kind="place")
    if not mobile and pt is not None:
        pt.frames = tg.frames                              # one stance: same world hand frames
        targets = [tg, pt]
    c1 = m.stances(targets, grid=grid, fp=fp, k=top, scene=w.scene(), walkable=w.on_main)
    out = []
    for a in c1:
        st1 = a["stance"]
        if mobile and pt is not None:
            pt2 = I.Target(xyz=pt.xyz, kind="place", classes_base=[a["classes"][0]])
            D = w.dfield(st1[:2], grid)
            c2 = m.stances([pt2], grid=grid, fp=fp, k=1, scene=w.scene(), dfield=D, walkable=w.on_main)
            if not c2:
                continue
            sts = [st1, c2[0]["stance"]]
        else:
            sts = [st1] * len(L.params["sites"])
        smp = S5.Sampler(w, task, np.random.default_rng(seed))
        try:
            start = smp.start_for(st1[:2]) if task.requires_mobile else (st1[0], st1[1], math.radians(st1[2]))
        except S5.SampleError:
            continue
        out.append(_rebuild(L, sts, start))
    return out, time.time() - t0, len(c1)


def eval_candidate(args):
    ti, tid, k, seed = args
    w, m, tasks = G["w"], G["m"], G["tasks"]
    from bmkgen import reach_check
    from bmkgen.stages import s5_layout as S5
    task = tasks[ti]
    rec = {"task": tid, "try": k, "seed": seed}
    t0 = time.time()
    try:
        L = S5.Sampler(w, task, np.random.default_rng(seed)).sample()
    except S5.SampleError as e:
        rec.update(stage="sample", error=str(e)[:120])
        return rec
    except KeyError as e:
        rec.update(stage="binding", error=str(e)[:120])
        return rec
    L.seed = seed
    checks = S5.check_layout(w, task, L)
    L.checks = checks
    bad = [c for c in S5.CHECK_ORDER if not checks[c]["ok"]]
    rec["static_s"] = round(time.time() - t0, 3)
    if bad:
        rec.update(stage="static", failed=bad)
        return rec
    rec["stage"] = "plan"
    t1 = time.time()
    pc = S5.plan_check(w, task, L)
    rec["host_full_s"] = round(time.time() - t1, 3)
    rec["host_full"] = {"ok": pc["ok"], "kind": pc["detail"].get("kind"), "replans": len(pc["detail"].get("replans") or [])}
    plan = reach_check.build_plans(task, {"L": L}, w.meta, w.metas(), w.rc)["L"]
    rec["plan"] = plan
    if plan.get("error"):
        rec["host_ik"] = {"ok": False, "kind": "build"}
        return rec
    hp = reach_check.HostPlanner(w.card, w.rc["arm"], w.rc["init_state"]["body_state"], w.rc["init_state"]["init_arm"])
    t1 = time.time()
    r = reach_check.host_check(w.card, plan, hp)
    rec["host_ik_s"] = round(time.time() - t1, 3)
    rec["host_ik"] = {"ok": r["ok"], "kind": r.get("kind", ""), "error": r.get("error", "")[:160]}
    t1 = time.time()
    rec["irm"] = irm_verdict(m, plan)
    rec["irm_s"] = round(time.time() - t1, 5)
    # ---- IRM-proposed stances on the same draw
    try:
        cands, q_s, n1 = irm_layout(w, m, task, L, plan, seed, top=3)
    except Exception as e:  # noqa: BLE001
        rec["irm_prop"] = {"error": f"{type(e).__name__}: {e}"[:200]}
        return rec
    prop = {"query_s": round(q_s, 3), "n_stances": n1, "tried": []}
    for j, L2 in enumerate(cands):
        t1 = time.time()
        ch = S5.check_layout(w, task, L2)
        L2.checks = ch
        bad2 = [c for c in S5.CHECK_ORDER if not ch[c]["ok"]]
        item = {"rank": j, "stances": [s["stance"] for s in L2.params["sites"]], "static_fail": bad2}
        if not bad2:
            pc2 = S5.plan_check(w, task, L2)
            dr = pc2["detail"].get("drives") or []
            item.update(plan_ok=pc2["ok"], kind=pc2["detail"].get("kind"), error=pc2["detail"].get("error", "")[:160],
                        fail_site=(dr[-1].get("site") if dr and pc2["detail"].get("kind") == "drive" else None))
        item["s"] = round(time.time() - t1, 3)
        prop["tried"].append(item)
        if item.get("plan_ok"):
            break
        # the first leg (start -> stance 1) failing the arm-aware drive sweep is a start problem, not a stance one:
        # re-draw only the start (Sampler.start_for, other rng) up to START_REDRAWS times
        if j == 0 and item.get("kind") == "drive" and item.get("fail_site") in ("src", "shelf", "art"):
            redo = {"redraws": []}
            for rr in range(START_REDRAWS):
                t2 = time.time()
                smp = S5.Sampler(w, task, np.random.default_rng(seed + 7919 * (rr + 1)))
                try:
                    st1 = L2.params["sites"][0]["stance"]
                    start = smp.start_for(st1[:2])
                except S5.SampleError:
                    continue
                L3 = _rebuild(L2, [x["stance"] for x in L2.params["sites"]], start)
                ch3 = S5.check_layout(w, task, L3)
                L3.checks = ch3
                b3 = [c for c in S5.CHECK_ORDER if not ch3[c]["ok"]]
                ok3 = False
                if not b3:
                    ok3 = S5.plan_check(w, task, L3)["ok"]
                redo["redraws"].append({"ok": bool(ok3), "static_fail": b3, "s": round(time.time() - t2, 3)})
                if ok3:
                    break
            item["start_redraw"] = redo
            if any(x["ok"] for x in redo["redraws"]):
                item["plan_ok_after_redraw"] = True
                break
    rec["irm_prop"] = prop
    return rec


# ----------------------------------------------------------------------------- phase 2: cuRobo
def curobo_verdicts(recs, w, log=print):
    from bmkgen import gpu_reach
    gr = gpu_reach.GpuReach(w.card, w.rc, scene=w.scene(), log=log)
    log(f"[bench] gpu_reach backend: {gr.backend}")
    # raw throughput: FK poses of valid configurations
    rng = np.random.default_rng(7)
    T = gr.T
    Qv = T.full(rng.uniform(T.lo[T.arm_idx] + 0.15, T.hi[T.arm_idx] - 0.15, (16384, 7)))
    F = T.fk(Qv[T.ok(Qv)][:4096])
    P, R = F[:, :3, 3], F[:, :3, :3]
    gr.solve(P[:64], R[:64])                                   # warm-up (JIT / allocations)
    t0 = time.time()
    rr = gr.solve(P, R)
    thr = {"poses": len(P), "sec": round(time.time() - t0, 3), "ok": float(rr["ok"].mean())}
    t0 = time.time()
    hr = gpu_reach.GpuReach(w.card, w.rc, force_host=True, log=log)
    t1 = time.time()
    hres = hr.solve(P[:512], R[:512])
    thr["host_poses"], thr["host_sec"], thr["host_ok"] = 512, round(time.time() - t1, 3), float(hres["ok"].mean())
    for rec in recs:
        plan = rec.get("plan")
        if not plan or plan.get("error"):
            continue
        t1 = time.time()
        g = _grasp_step(plan)
        st = {s.get("site"): s["path"][-1] for s in plan["steps"] if s["op"] == "navigate"}
        s1 = st.get("src") or plan["start"]
        gb = gr.grasp_block(g, s1)
        place_ok = True
        pl = _place_step(plan)
        if gb["ok"] and pl is not None:
            from bmkgen import primitives as PR
            s2 = st.get("dst", s1)
            cands = PR._grasp_candidates(g, s1)
            o = np.array(PR._yaw_to_base(s1, g["xyz"]))
            t = np.array(PR._yaw_to_base(s2, pl["target"]))
            gds = [np.array([t[0], t[1], t[2] + pl["bottom_offset"] + pl["release_dz"]]) + (np.asarray(c[0]) - o) for c in cands]
            Rs = np.array([c[1].as_matrix() for c in cands])
            r1 = gr.solve(np.array(gds), Rs)
            r2 = gr.solve(np.array(gds) + [0, 0, pl["above"]], Rs)
            place_ok = bool((r1["ok"] & r2["ok"]).any())
        rec["curobo"] = {"ok": bool(gb["ok"] and place_ok), "grasp": gb["ok"], "place": place_ok, "j6": gb["j6"],
                         "why": gb["error"] or ("" if place_ok else "place")}
        rec["curobo_s"] = round(time.time() - t1, 3)
    return thr, gr


# ----------------------------------------------------------------------------- joint-6 cases
def j6_cases(w, m, gr, out_dir, genie: bool, log=print):
    from bmkgen import irm as I, reach_check
    s8 = w.ctx.art / "s8_oracle"
    rows, plans = [], {}
    for tid, lay, run in J6_CASES:
        f = s8 / tid / f"{lay}_plan.json"
        if not f.exists():
            rows.append({"case": f"{tid}/{lay}", "error": "plan file missing"})
            continue
        plan = json.loads(f.read_text())
        g = _grasp_step(plan)
        st = {s.get("site"): s["path"][-1] for s in plan["steps"] if s["op"] == "navigate"}
        s1 = st.get("src")
        row = {"case": f"{tid.split('__')[1]} {tid.split('__')[2]} {lay}", "run": run, "stance": s1}
        hp = reach_check.HostPlanner(w.card, w.rc["arm"], plan["init_state"]["body_state"], plan["init_state"]["init_arm"],
                                     scene=w.scene())
        r = reach_check.host_check(w.card, plan, hp)
        row["host_full"] = {"ok": r["ok"], "kind": r.get("kind", ""), "error": r.get("error", "")[:120]}
        hp0 = reach_check.HostPlanner(w.card, w.rc["arm"], plan["init_state"]["body_state"], plan["init_state"]["init_arm"])
        r0 = reach_check.host_check(w.card, plan, hp0)
        row["host_ik"] = {"ok": r0["ok"], "kind": r0.get("kind", ""), "error": r0.get("error", "")[:120]}
        row["irm"] = irm_verdict(m, plan)
        if gr is not None:
            gb = gr.grasp_block(g, s1)
            row["curobo"] = {"ok": gb["ok"], "j6": round(gb["j6"], 3), "n_branches": gb["n_branches"], "error": gb["error"]}
        plans[f"orig|{row['case']}"] = plan
        # IRM re-stance: best stance for this grasp near the old one (the drive leg is shortened to a straight end)
        tg = I.Target.from_grasp_step(g)
        c = m.stances([tg], grid=w.grid, fp=w.fp, k=3, scene=w.scene(), walkable=w.on_main)
        row["irm_stances"] = [(x["stance"], x["irm"], x.get("carry_clear")) for x in c]
        if c:
            p2 = copy.deepcopy(plan)
            for s in p2["steps"]:
                if s["op"] == "navigate" and s.get("site") == "src":
                    s["path"] = s["path"][:-1] + [list(c[0]["stance"])]
            r2 = reach_check.host_check(w.card, p2, hp0)
            row["irm_restance_host"] = {"ok": r2["ok"], "kind": r2.get("kind", ""), "error": r2.get("error", "")[:120]}
            plans[f"irm|{row['case']}"] = p2
        rows.append(row)
    if genie and plans:
        scene = (w.ctx.p.raw.get("scene") or {}).get("usd")
        for tag, sc_usd, keys in (("scene", scene, [k for k in plans if k.startswith("orig|")]),
                                  ("noscene", None, list(plans))):
            try:
                res = reach_check.verify({k: plans[k] for k in keys}, Path(w.ctx.out) / "tmp_reach", w.ctx.p.path_map,
                                         procs=4, log=log, scene=sc_usd)
            except Exception as e:  # noqa: BLE001
                log(f"[bench] genie expand ({tag}) failed: {type(e).__name__}: {e}")
                for row in rows:
                    row[f"genie_error_{tag}"] = str(e)[:200]
                continue
            for row in rows:
                for kk in ("orig", "irm"):
                    v = res.get(f"{kk}|{row.get('case')}")
                    if v is not None:
                        row[f"genie_{kk}_{tag}"] = {"ok": v["ok"], "error": v.get("error", "")[:200], "sec": v.get("sec")}
    return rows


def j6_variants(w, m, gr, n: int, genie: bool, log=print, zshift: float = 0.0):
    """the 11-26 joint-6 layouts survive as their s10 variants (same stances, object +-3 cm / yaw, other start):
    plan each with the current code and compare HostPlanner / IRM / cuRobo with genie expand (container)"""
    import glob
    from bmkgen import reach_check
    from bmkgen.schema import Layout
    from bmkgen.stages import s5_layout as S5
    tasks, _ = S5.load_tasks(w.ctx)
    tmap = {t.task_id: t for t in tasks}
    rows, plans = [], {}
    for tid, lay, run in J6_CASES:
        fs = sorted(glob.glob(str(w.ctx.art / "s10_variants" / tid / f"{lay}_s*.json")))[:n]
        for f in fs:
            L = Layout.load(f)
            key = f"{tid.split('__')[1]}/{lay}/{Path(f).stem}"
            plan = reach_check.build_plans(tmap[tid], {key: L}, w.meta, w.metas(), w.rc)[key]
            if plan.get("error"):
                rows.append({"key": key, "error": plan["error"][:160]})
                continue
            if zshift:      # before the 11-26 19:16 base_link height fix the planner used world z as base_link z
                for st_ in plan["steps"]:
                    if st_["op"] == "grasp":
                        st_["xyz"][2] += zshift
                        st_["center_z"] = st_.get("center_z", st_["xyz"][2]) + zshift
                    elif st_["op"] in ("place", "place_in"):
                        st_["target"][2] += zshift
            plans[key] = plan
            row = {"key": key, "case": run}
            hp0 = reach_check.HostPlanner(w.card, w.rc["arm"], w.rc["init_state"]["body_state"], w.rc["init_state"]["init_arm"])
            t0 = time.time()
            r0 = reach_check.host_check(w.card, plan, hp0)
            row["host_ik"] = {"ok": r0["ok"], "kind": r0.get("kind", ""), "error": r0.get("error", "")[:120], "s": round(time.time() - t0, 2)}
            hp = reach_check.HostPlanner(w.card, w.rc["arm"], w.rc["init_state"]["body_state"], w.rc["init_state"]["init_arm"],
                                         scene=w.scene())
            r1 = reach_check.host_check(w.card, plan, hp)
            row["host_full"] = {"ok": r1["ok"], "kind": r1.get("kind", ""), "error": r1.get("error", "")[:120]}
            row["irm"] = irm_verdict(m, plan)
            if gr is not None:
                g = _grasp_step(plan)
                st = {s.get("site"): s["path"][-1] for s in plan["steps"] if s["op"] == "navigate"}
                t0 = time.time()
                gb = gr.grasp_block(g, st.get("src") or plan["start"])
                row["curobo"] = {"ok": gb["ok"], "j6": round(gb["j6"], 3), "n_branches": gb["n_branches"],
                                 "error": gb["error"], "s": round(time.time() - t0, 2)}
            rows.append(row)
    if genie and plans:
        scene = (w.ctx.p.raw.get("scene") or {}).get("usd")
        for tag, sc_usd in (("scene", scene), ("noscene", None)):
            try:
                res = reach_check.verify(plans, Path(w.ctx.out) / "tmp_reach", w.ctx.p.path_map, procs=8, log=log,
                                         scene=sc_usd)
            except Exception as e:  # noqa: BLE001
                log(f"[bench] genie expand ({tag}) failed: {type(e).__name__}: {e}")
                continue
            for row in rows:
                v = res.get(row.get("key"))
                if v is not None:
                    row[f"genie_{tag}"] = {"ok": v["ok"], "error": v.get("error", "")[:200], "sec": v.get("sec")}
    return rows


def summarize_variants(rows):
    lines = ["## joint-6 layouts of the 11-26 batch, via their s10 variants (current planner code)", "",
             "| model | agrees with genie expand (no scene) | says ok, genie fails | says fail, genie ok |", "|---|---|---|---|"]
    rs = [r for r in rows if "genie_noscene" in r]
    for key in ("host_ik", "irm", "curobo"):
        x = [r for r in rs if key in r]
        if not x:
            continue
        a = sum(r[key]["ok"] == r["genie_noscene"]["ok"] for r in x)
        fa = sum(r[key]["ok"] and not r["genie_noscene"]["ok"] for r in x)
        fr = sum(not r[key]["ok"] and r["genie_noscene"]["ok"] for r in x)
        lines.append(f"| {key} | {a}/{len(x)} | {fa} | {fr} |")
    rs2 = [r for r in rows if "genie_scene" in r]
    x = [r for r in rs2 if "host_full" in r]
    if x:
        a = sum(r["host_full"]["ok"] == r["genie_scene"]["ok"] for r in x)
        fa = sum(r["host_full"]["ok"] and not r["genie_scene"]["ok"] for r in x)
        lines.append(f"| host_full vs genie (scene) | {a}/{len(x)} | {fa} | {sum(not r['host_full']['ok'] and r['genie_scene']['ok'] for r in x)} |")
    lines.append("")
    by = {}
    for r in rows:
        k = r["key"].rsplit("/", 1)[0]
        d = by.setdefault(k, {"n": 0, "genie_ok": 0, "genie_scene_ok": 0, "host_ik_ok": 0, "irm_ok": 0, "curobo_ok": 0, "j6": [], "irm_j6": []})
        d["n"] += 1
        d["genie_ok"] += bool((r.get("genie_noscene") or {}).get("ok"))
        d["genie_scene_ok"] += bool((r.get("genie_scene") or {}).get("ok"))
        d["host_ik_ok"] += bool((r.get("host_ik") or {}).get("ok"))
        d["irm_ok"] += bool((r.get("irm") or {}).get("ok"))
        d["curobo_ok"] += bool((r.get("curobo") or {}).get("ok"))
        if r.get("curobo"):
            d["j6"].append(r["curobo"]["j6"])
        if r.get("irm"):
            d["irm_j6"].append(r["irm"]["j6"])
    lines += ["| layout | variants | genie ok (scene / no scene) | host_ik ok | IRM ok | cuRobo ok | cuRobo j6 margin (median) | IRM j6 (median) |",
              "|---|---|---|---|---|---|---|---|"]
    for k, d in by.items():
        lines.append(f"| {k} | {d['n']} | {d['genie_scene_ok']} / {d['genie_ok']} | {d['host_ik_ok']} | {d['irm_ok']} | {d['curobo_ok']} | "
                     f"{np.median(d['j6']) if d['j6'] else '-'} | {np.median(d['irm_j6']) if d['irm_j6'] else '-'} |")
    errs = {}
    for r in rows:
        e = (r.get("genie_noscene") or {}).get("error", "")
        if e:
            k = "joint 6" if "[6]" in e else ("elbow" if "elbow_out -" in e else e[:40])
            errs[k] = errs.get(k, 0) + 1
    lines += ["", f"genie (no scene) failure messages: {errs}", ""]
    return "\n".join(lines) + "\n"


def _accepted_plans(r):
    """(key, plan, meta) of the HostPlanner-accepted layouts of one draw (random and / or IRM top-1)"""
    from bmkgen import reach_check
    from bmkgen.stages import s5_layout as S5
    w, m = G["w"], G["m"]
    t = {x.task_id: x for x in G["tasks"]}[r["task"]]
    out = []
    want_r = bool((r.get("host_full") or {}).get("ok"))
    tried = (r.get("irm_prop") or {}).get("tried") or []
    want_i = bool(tried and tried[0].get("plan_ok"))
    if not (want_r or want_i):
        return out
    L = S5.Sampler(w, t, np.random.default_rng(r["seed"])).sample()
    L.seed = r["seed"]
    L.checks = S5.check_layout(w, t, L)
    plan = reach_check.build_plans(t, {"L": L}, w.meta, w.metas(), w.rc)["L"]
    if want_r:
        S5.plan_check(w, t, L)                         # same leg re-planning as s5 (yaw modes / wide paths)
        k = f"rand|{r['task']}|{r['seed']}"
        out.append((k, reach_check.build_plans(t, {k: L}, w.meta, w.metas(), w.rc)[k], {"sampler": "random", "task": r["task"]}))
    if want_i:
        cands, _, _ = irm_layout(w, m, t, L, plan, r["seed"], top=1)
        if cands:
            L2 = cands[0]
            L2.checks = S5.check_layout(w, t, L2)
            if S5.plan_check(w, t, L2)["ok"]:
                k = f"irm|{r['task']}|{r['seed']}"
                p2 = reach_check.build_plans(t, {k: L2}, w.meta, w.metas(), w.rc)[k]
                out.append((k, p2, {"sampler": "irm", "task": r["task"], "j6": irm_verdict(m, p2).get("j6")}))
    return out


def genie_accepted(w, m, recs, procs: int = 8, log=print):
    """genie expand (with the scene, as s5 verify_expand / s8) on the layouts HostPlanner accepted: the random-stance
    ones and the IRM top-1 ones (rebuilt deterministically from the draw seed)"""
    from bmkgen import reach_check
    from bmkgen.stages import s5_layout as S5
    tasks, _ = S5.load_tasks(w.ctx)
    G.update(w=w, m=m, tasks=tasks)
    plans, meta = {}, {}
    import multiprocessing as mp
    with mp.get_context("fork").Pool(procs) as pool:
        for items in pool.imap_unordered(_accepted_plans, recs):
            for k, p, mt in items:
                plans[k], meta[k] = p, mt
    log(f"[bench] {len(plans)} accepted layouts rebuilt")
    scene = (w.ctx.p.raw.get("scene") or {}).get("usd")
    res = reach_check.verify(plans, Path(w.ctx.out) / "tmp_reach", w.ctx.p.path_map, procs=procs, log=log, scene=scene)
    rows = [dict(meta[k], key=k, ok=bool(v["ok"]), error=v.get("error", "")[:200]) for k, v in res.items()]
    lines = ["## genie expand (with scene) on HostPlanner-accepted layouts", "",
             "| sampler | genie plannable | failures (first error) |", "|---|---|---|"]
    for smp in ("random", "irm"):
        x = [r for r in rows if r["sampler"] == smp]
        errs = sorted({r["error"][:90] for r in x if not r["ok"]})
        lines.append(f"| {smp} | {sum(r['ok'] for r in x)}/{len(x)} | {'; '.join(errs[:3])} |")
    return rows, "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- summary
def summarize(recs, thr, j6rows, timing):
    def pct(a, b):
        return f"{100.0 * a / b:.0f}% ({a}/{b})" if b else "-"
    plan_recs = [r for r in recs if r.get("stage") == "plan" and "host_ik" in r]
    lines = ["# bench_reach", ""]
    n_draw = len(recs)
    acc_rand = sum(1 for r in recs if (r.get("host_full") or {}).get("ok"))
    lines += [f"draws {n_draw}; static-ok {len([r for r in recs if r.get('stage') == 'plan'])}; "
              f"phase-1 wall {timing.get('phase1_s')} s, phase-2 wall {timing.get('phase2_s')} s", ""]
    ref = [r["host_ik"]["ok"] for r in plan_recs]
    lines += ["## agreement with HostPlanner (arm only, no scene) on static-ok candidates", "",
              "| model | agree | false accept | false reject | mean time / layout |", "|---|---|---|---|---|"]
    for key, tkey in (("irm", "irm_s"), ("curobo", "curobo_s")):
        rs = [r for r in plan_recs if key in r]
        if not rs:
            continue
        a = sum(r[key]["ok"] == r["host_ik"]["ok"] for r in rs)
        fa = sum(r[key]["ok"] and not r["host_ik"]["ok"] for r in rs)
        fr = sum(not r[key]["ok"] and r["host_ik"]["ok"] for r in rs)
        lines.append(f"| {key} | {pct(a, len(rs))} | {fa} | {fr} | {np.mean([r[tkey] for r in rs]):.4f} s |")
    if plan_recs:
        lines.append(f"| host_ik (reference) | - | - | - | {np.mean([r['host_ik_s'] for r in plan_recs]):.2f} s |")
        lines.append(f"| host_full (s5 plan_check) | - | - | - | {np.mean([r['host_full_s'] for r in plan_recs]):.2f} s |")
    lines += ["", f"IK throughput: cuRobo {thr.get('poses')} poses in {thr.get('sec')} s "
              f"({thr.get('poses', 0) / max(thr.get('sec', 1e-9), 1e-9):.0f}/s, ok {thr.get('ok', 0):.2f}); host fallback "
              f"{thr.get('host_poses')} in {thr.get('host_sec')} s "
              f"({thr.get('host_poses', 0) / max(thr.get('host_sec', 1e-9) or 1e-9, 1e-9):.0f}/s, ok {thr.get('host_ok', 0):.2f})", ""]
    # acceptance
    prop = [r for r in recs if "irm_prop" in r and "tried" in r["irm_prop"]]
    top1 = sum(1 for r in prop if r["irm_prop"]["tried"] and r["irm_prop"]["tried"][0].get("plan_ok"))
    top3 = sum(1 for r in prop if any(t.get("plan_ok") for t in r["irm_prop"]["tried"]))
    nostance = sum(1 for r in prop if not r["irm_prop"]["tried"])
    top1r = sum(1 for r in prop if r["irm_prop"]["tried"] and (r["irm_prop"]["tried"][0].get("plan_ok")
                                                               or r["irm_prop"]["tried"][0].get("plan_ok_after_redraw")))
    lines += ["## layout acceptance (static checks + s5 plan_check)", "",
              f"- random stances (s5 as is), per draw: {pct(acc_rand, n_draw)}; per static-ok draw: "
              f"{pct(acc_rand, len([r for r in recs if r.get('stage') == 'plan']))}",
              f"- IRM stances on the same static-ok draws: top-1 {pct(top1, len(prop))}, best of top-3 {pct(top3, len(prop))}"
              f" (no IRM stance: {nostance}); top-1 + start re-draw (<= {START_REDRAWS}) {pct(top1r, len(prop))}", ""]
    # CPU seconds per accepted layout (one worker; the IRM map itself is built once offline)
    cpu_r = sum(r.get("static_s", 0) + r.get("host_full_s", 0) for r in recs)
    cpu_1 = sum(r.get("static_s", 0) + r["irm_prop"].get("query_s", 0) + (r["irm_prop"]["tried"][0]["s"] if r["irm_prop"]["tried"] else 0)
                for r in prop)
    cpu_1r = cpu_1 + sum(sum(x["s"] for x in r["irm_prop"]["tried"][0].get("start_redraw", {}).get("redraws", []))
                         for r in prop if r["irm_prop"]["tried"])
    lines += ["| sampler | accepted / draws | CPU s per draw | CPU s per accepted layout |", "|---|---|---|---|",
              f"| random (s5) | {acc_rand}/{n_draw} | {cpu_r / max(n_draw, 1):.1f} | {cpu_r / max(acc_rand, 1):.0f} |",
              f"| IRM top-1 | {top1}/{len(prop)} | {cpu_1 / max(len(prop), 1):.1f} | {cpu_1 / max(top1, 1):.0f} |",
              f"| IRM top-1 + start re-draw | {top1r}/{len(prop)} | {cpu_1r / max(len(prop), 1):.1f} | {cpu_1r / max(top1r, 1):.0f} |", ""]
    kinds = {}
    for r in recs:
        if r.get("host_full") and not r["host_full"]["ok"]:
            kinds[r["host_full"]["kind"] or "other"] = kinds.get(r["host_full"]["kind"] or "other", 0) + 1
    kinds_i = {}
    for r in prop:
        for t in r["irm_prop"]["tried"][:1]:
            if not t.get("plan_ok"):
                k = ("static:" + ",".join(t["static_fail"])) if t["static_fail"] else (t.get("kind") or "other")
                kinds_i[k] = kinds_i.get(k, 0) + 1
    lines += [f"- random rejections by kind: {kinds}", f"- IRM top-1 rejections by kind: {kinds_i}", ""]
    per = {}
    for r in recs:
        d = per.setdefault(r["task"].split("__", 1)[1][:60], {"draws": 0, "rand": 0, "static": 0, "irm1": 0, "irm3": 0})
        d["draws"] += 1
        d["rand"] += bool((r.get("host_full") or {}).get("ok"))
        d["static"] += r.get("stage") == "plan"
        if "irm_prop" in r and "tried" in r["irm_prop"]:
            d["irm1"] += bool(r["irm_prop"]["tried"] and r["irm_prop"]["tried"][0].get("plan_ok"))
            d["irm3"] += any(t.get("plan_ok") for t in r["irm_prop"]["tried"])
    lines += ["| task | draws | static-ok | random accepted | IRM top-1 | IRM top-3 |", "|---|---|---|---|---|---|"]
    for k, d in per.items():
        lines.append(f"| {k} | {d['draws']} | {d['static']} | {d['rand']} | {d['irm1']} | {d['irm3']} |")
    lines += ["", "## joint-6 cases (11-26 genie plan_error)", ""]
    for row in j6rows:
        lines.append(f"- {row.get('case')} ({row.get('run')}): host_full {row.get('host_full')}; irm {row.get('irm')}; "
                     f"host_ik {row.get('host_ik')}; curobo {row.get('curobo')}; genie orig (scene) "
                     f"{row.get('genie_orig_scene')}; genie orig (no scene) {row.get('genie_orig_noscene')}; IRM re-stance "
                     f"{row.get('irm_stances', [[None]])[:1]} host_ik {row.get('irm_restance_host')} genie (no scene) "
                     f"{row.get('genie_irm_noscene')}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--tasks", nargs="*", default=DEFAULT_TASKS)
    ap.add_argument("--seeds", type=int, default=24, help="draws per task (s5's first N tries)")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--irm-cache", default="", help="default <project out>/irm_cache")
    ap.add_argument("--out", default="")
    ap.add_argument("--genie", action="store_true", help="genie expand on the joint-6 cases (container)")
    ap.add_argument("--no-curobo", action="store_true")
    ap.add_argument("--phase1-only", action="store_true", help="CPU part only; results_phase1.json keeps the plans")
    ap.add_argument("--from", dest="from_", default="", help="results_phase1.json of an earlier --phase1-only run")
    ap.add_argument("--j6-variants", type=int, default=0, help="only: N s10 variants per 11-26 joint-6 layout vs genie")
    ap.add_argument("--j6-zshift", type=float, default=0.0, help="raise grasp / place targets (pre base_link-fix plans)")
    ap.add_argument("--genie-accepted", default="", help="results_phase1.json: genie expand on the accepted layouts")
    a = ap.parse_args()
    from bmkgen import irm as I
    from bmkgen.stages import s5_layout as S5
    T0 = time.time()
    ctx, w = make_world(a.project)
    w.ctx = ctx
    out_dir = Path(a.out or (Path(ctx.out) / "bench_reach"))
    out_dir.mkdir(parents=True, exist_ok=True)
    m = I.IRM.load_or_build(w.card, w.rc, a.irm_cache or (Path(ctx.out) / "irm_cache"))
    if a.genie_accepted:
        recs = json.loads(Path(a.genie_accepted).read_text())["records"]
        rows, md = genie_accepted(w, m, recs, procs=a.procs)
        (out_dir / "genie_accepted.json").write_text(json.dumps(rows, indent=1, default=str))
        (out_dir / "genie_accepted.md").write_text(md)
        print(md)
        return
    if a.j6_variants:
        gr = None
        if not a.no_curobo:
            from bmkgen import gpu_reach
            gr = gpu_reach.GpuReach(w.card, w.rc, scene=w.scene())
        rows = j6_variants(w, m, gr, a.j6_variants, a.genie, zshift=a.j6_zshift)
        tag = f"_z{a.j6_zshift:+.3f}" if a.j6_zshift else ""
        (out_dir / f"j6_variants{tag}.json").write_text(json.dumps(rows, indent=1, default=str))
        md = summarize_variants(rows)
        (out_dir / f"j6_variants{tag}.md").write_text(md)
        print(md)
        return
    tasks, _ = S5.load_tasks(ctx)
    ids = [t.task_id for t in tasks]
    jobs = []
    for tid in a.tasks:
        if tid not in ids:
            print(f"[bench] task {tid} not in tasks.json; skipped")
            continue
        ti = ids.index(tid)
        rng = np.random.default_rng(1000 + ti)
        for k in range(a.seeds):
            jobs.append((ti, tid, k, int(rng.integers(1 << 30))))
    G.update(w=w, m=m, tasks=tasks)
    print(f"[bench] {len(jobs)} draws over {len(a.tasks)} tasks, {a.procs} procs; setup {time.time() - T0:.0f} s", flush=True)
    t1 = time.time()
    recs = []
    if a.from_:
        d = json.loads(Path(a.from_).read_text())
        recs, timing0 = d["records"], d["timing"]
    elif a.procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.procs) as pool:
            for i, r in enumerate(pool.imap_unordered(eval_candidate, jobs)):
                recs.append(r)
                if i % 20 == 0:
                    print(f"[bench] {i + 1}/{len(jobs)} ({time.time() - t1:.0f} s)", flush=True)
    else:
        recs = [eval_candidate(j) for j in jobs]
    timing = timing0 if a.from_ else {"phase1_s": round(time.time() - t1, 1)}
    if a.phase1_only:
        (out_dir / "results_phase1.json").write_text(json.dumps({"timing": timing, "records": recs}, default=str))
        print(f"[bench] phase 1 written ({time.time() - T0:.0f} s)")
        return
    thr, gr = {}, None
    t2 = time.time()
    if not a.no_curobo:
        thr, gr = curobo_verdicts(recs, w)
    timing["phase2_s"] = round(time.time() - t2, 1)
    j6rows = j6_cases(w, m, gr, out_dir, a.genie)
    for r in recs:
        r.pop("plan", None)
    (out_dir / "results.json").write_text(json.dumps({"timing": timing, "throughput": thr, "records": recs,
                                                      "j6": j6rows}, indent=1, default=str))
    md = summarize(recs, thr, j6rows, timing)
    (out_dir / "summary.md").write_text(md)
    print(md)
    print(f"[bench] wrote {out_dir} ({time.time() - T0:.0f} s)")


if __name__ == "__main__":
    main()
