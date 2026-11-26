"""s10_variants: 随机变体与训练/评测划分
Input : kept tasks + base layouts (s5), the same World / check_layout as s5, genie task writer (s6)
Output: artifacts/s10_variants/<task_id>/<L>_s<seed>.json (Layout, parent = base layout, checks)
        artifacts/s10_variants/splits.json  {task_id: {"train": [...], "eval": [...], "accepted": n, "rejected": {...}}}
        genie tasks for the eval split (bmkgen_<project>_<task>_l4_s0007 ...) + manifest_variants.json
  perturbation per seed: every placed object moves within ROBUST_PERTURB_M / ROBUST_PERTURB_DEG on its support (the
  ranges s5's robustness check already proved reachable), the robot start of mobile tasks moves +-0.10 m / +-10 deg.
  Each variant reruns s5's static checks (reach, nav, clearance, judge_t0, robust); failures are rejected and counted.
  Split: rules.EVAL_LAYOUT (L4, an unseen layout) seeds 0..19 = eval; L0..L3 variants = train.
  Physics check / oracle of variants is optional (project.variants.physics / .oracle_eval) because every variant is a
  genie episode; by default the eval split gets genie tasks and the oracle ceiling is measured by s8 on request.
"""
from __future__ import annotations

import copy
import json
import math
import random
import shutil

from .. import rules
from ..schema import Layout, Placement

needs_isaac = False
PROJECT_KEYS = ["variants"]
CODE_DEPS = ["genie_task.py", "stages/s5_layout.py"]
EVAL_SEEDS = 20
START_JITTER_M = 0.10
START_JITTER_DEG = 10.0


def provided(ctx) -> bool:
    return False


def perturb(L: Layout, seed: int, mobile: bool) -> Layout:
    rng = random.Random(seed * 7919 + hash(L.task_id + L.name) % 100003)
    V = copy.deepcopy(L)
    V.name, V.seed, V.parent, V.checks, V.usd = f"{L.name}_s{seed:04d}", seed, L.name, {}, ""
    floor = V.params.get("floor_objects", {}) or {}
    new = []
    for p in V.placements:
        r = rules.ROBUST_PERTURB_M * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * math.pi)
        dx, dy = r * math.cos(a), r * math.sin(a)
        dyaw = rng.uniform(-rules.ROBUST_PERTURB_DEG, rules.ROBUST_PERTURB_DEG)
        x, y, z = p.xyz
        new.append(Placement(p.prim, p.asset_id, (x + dx, y + dy, z), (p.yaw_deg + dyaw) % 360.0, p.support))
        if p.prim in floor:                           # floor objects (cart) are also kept in params for the nav grid
            f = floor[p.prim]
            f["xy"] = [f["xy"][0] + dx, f["xy"][1] + dy]
            f["yaw_deg"] = (f["yaw_deg"] + dyaw) % 360.0
    V.placements = new
    if mobile:
        rx, ry = V.robot_xy
        V.robot_xy = (rx + rng.uniform(-START_JITTER_M, START_JITTER_M), ry + rng.uniform(-START_JITTER_M, START_JITTER_M))
        V.robot_yaw_deg = (V.robot_yaw_deg + rng.uniform(-START_JITTER_DEG, START_JITTER_DEG)) % 360.0
    V.params.pop("_nav", None)                        # recomputed by genie_task.normalize
    return V


def run(ctx) -> dict:
    from . import s5_layout
    from .. import genie_task
    cfg = ctx.p.raw.get("variants", {}) or {}
    n_per = int(cfg.get("per_layout", rules.VARIANTS_PER_LAYOUT))
    kept = json.loads((ctx.art / "s5_layout" / "kept_tasks.json").read_text())["kept"]
    tasks = {t.task_id: t for t in s5_layout.load_tasks(ctx)[0] if t.task_id in kept}
    w = s5_layout.World(ctx)
    out = ctx.art / "s10_variants"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    splits, eval_layouts = {}, []
    for tid, t in tasks.items():
        acc_train, acc_eval, rej = [], [], {}
        for lp in sorted((ctx.art / "s5_layout" / tid).glob("L*.json")):
            L = Layout.load(lp)
            is_eval = L.name == rules.EVAL_LAYOUT
            want = EVAL_SEEDS if is_eval else n_per
            seed, got = 0, 0
            while got < want and seed < want * 3:      # resample a rejected seed, up to 3x the target
                V = perturb(L, seed, t.requires_mobile)
                seed += 1
                try:
                    checks = s5_layout.check_layout(w, t, V)
                except Exception as e:                 # a crashing check counts as a rejection, with its reason
                    checks = {"error": {"ok": False, "detail": f"{type(e).__name__}: {e}"}}
                bad = [k for k, v in checks.items() if not v.get("ok")]
                if bad:
                    for b in bad:
                        rej[b] = rej.get(b, 0) + 1
                    continue
                V.checks = {k: {"ok": True} for k in checks}
                V.save(out / tid / f"{V.name}.json")
                got += 1
                (acc_eval if is_eval else acc_train).append(V.name)
                if is_eval:
                    eval_layouts.append((t, V))
        n_tried = sum(rej.values()) + len(acc_train) + len(acc_eval)
        splits[tid] = {"train": acc_train, "eval": acc_eval, "accepted": len(acc_train) + len(acc_eval),
                       "rejected": rej, "reject_rate": round(sum(rej.values()) / max(1, n_tried), 3)}
        ctx.log(f"[s10] {tid}: train {len(acc_train)} eval {len(acc_eval)} rejected {rej}")
    (out / "splits.json").write_text(json.dumps(splits, indent=1, ensure_ascii=False))

    # genie tasks for the eval split (variant names keep the base layout prefix: l4_s0007)
    man = []
    if cfg.get("build_eval", True) and eval_layouts:
        s6 = ctx.art / "s6_build"
        from .s6_build import load_inputs
        scene, assets, card = _inputs(ctx, load_inputs)
        for t, V in eval_layouts:
            try:
                man.append(genie_task.build_layout(ctx, t, V, scene, assets, card))
            except Exception as e:
                ctx.review.add(f"s10.build.{t.task_id}.{V.name}", "s10_variants", f"genie build failed: {type(e).__name__}: {e}",
                               source="code")
        base = json.loads((ctx.out / "manifest_g2m.json").read_text()) if (ctx.out / "manifest_g2m.json").exists() else []
        rc = genie_task.robot_cfg(ctx.p, card)
        gs = __import__("pathlib").Path(ctx.local(str(genie_task.gs_root(ctx.p))))
        genie_task.update_init_states(gs, ctx.p.name, [e["task"] for e in base] + [e["task"] for e in man], rc)
        (ctx.out / "manifest_variants.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    tot = sum(v["accepted"] for v in splits.values())
    return {"ok": bool(tasks) and tot > 0, "tasks": len(tasks), "variants": tot, "eval_genie_tasks": len(man),
            "reject_rate": round(sum(sum(v["rejected"].values()) for v in splits.values()) /
                                 max(1, tot + sum(sum(v["rejected"].values()) for v in splits.values())), 3)}


def _inputs(ctx, load_inputs):
    r = load_inputs(ctx)
    if isinstance(r, dict):
        return r.get("scene"), r.get("assets"), r.get("card")
    # s6.load_inputs returns a tuple; find the pieces by type
    from ..schema import RobotCard, SceneMeta
    scene = next(x for x in r if isinstance(x, SceneMeta))
    card = next((x for x in r if isinstance(x, RobotCard)), None)
    assets = next(x for x in r if isinstance(x, dict) and x and all(hasattr(v, "asset_id") for v in x.values()))
    return scene, assets, card
