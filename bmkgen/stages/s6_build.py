"""s6_build: genie_sim 任务生成（G2 移动版）
Input : layouts (s5), assets (s1), robot card (s3), scene_meta (s2), tasks + judge cards (s4)
Output (same artifacts the hand-written tools/kosmo/g2m/build_*.py produce; names bmkgen_<project>_<task_id>_l<i>):
  GS/config/<sub>.yaml                                  app.physics_step, benchmark{task_name, platform, sub_task_name}
  GS/benchmark/config/eval_tasks/<task>.json            robot{arm, free_base, robot_cfg, robot_init_pose}, scene,
                                                        objects, stages, generalization.init_base, recording_setting
  GS/benchmark/config/llm_task/<sub>/0/scene.usda       foreground objects /World/Objects/<Name> (payload + pose),
                                                        physics overrides copied in with Sdf.CopySpec
                                          scene_info.json, problems.json (ActionSetWaitAny + final StepOut = t_max*30),
                                          instructions.json (instructions + subtask_steps with genie checkers)
  GS/benchmark/config/robot_init_states.py              one marked block per project (idempotent replace)
  <out>/manifest_g2m.json                               per layout {task, spec, platform, bindings (card params incl.
                                                        $geo computed from TaskSpec.bindings.geo_keys), robot, route, plan}
  <out>/contract.yaml                                   bmk contract: ids -> /Workspace/Objects/<Name> prims
  <out>/genie_files.json                                every genie_sim file written (host paths, frozen by s11)
  artifacts/s6_build/<task_id>/<layout>_plan.json       oracle plan (primitives.build_plan: skills bound to poses)
(GS = genie_sim/source/geniesim_benchmark/src/geniesim_benchmark; writes only bmkgen_* files + the marked block)
Layout.params conventions: see bmkgen/genie_task.py.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from .. import genie_task, rules, sim_version  # noqa: F401
from .. import provided as _provided_mod
from ..schema import AssetMeta, Layout, RobotCard, SceneMeta, TaskSpec
from . import s1b_physics

needs_isaac = False
SIM_VERSION = True                  # the input hash includes the genie_sim / G2 control version (bmkgen/sim_version.py)
PROJECT_KEYS: list = ["robot", "scene", "external", "path_map"]
PROVIDED = (("asset", "hold"), ("scene", "hold"))   # bmkgen/provided.py -> manifest hold_provided
CODE_DEPS: list = ["genie_task.py", "primitives.py", "schema.py", "cap_tasks.py"]


def provided(ctx) -> bool:
    return False


def load_inputs(ctx):
    tasks = [TaskSpec.from_dict(d) for d in json.loads((ctx.art / "s4_tasks" / "tasks.json").read_text())]
    kept = ctx.art / "s5_layout" / "kept_tasks.json"          # s5 drops tasks without enough valid layouts
    if kept.exists():
        ids = set(json.loads(kept.read_text()).get("kept") or [])
        tasks = [t for t in tasks if t.task_id in ids]
    layouts = {}
    for t in tasks:
        d = ctx.art / "s5_layout" / t.task_id
        layouts[t.task_id] = [Layout.load(f) for f in sorted(d.glob("L*.json"))] if d.exists() else []
    assets = {}
    for f in sorted((ctx.art / "s1_annotate").glob("*.json")):
        try:
            a = AssetMeta.load(s1b_physics.meta_path(ctx.art, f))   # s1b physics copy when it exists
            assets[a.asset_id] = a
        except Exception as e:
            ctx.log(f"[s6] skip asset {f.name}: {e}")
    scene = SceneMeta.load(ctx.art / "s2_scene" / "scene_meta.json")
    rc = ctx.art / "s3_robot" / "robot_card.json"
    card = RobotCard.load(rc) if rc.exists() else None
    return tasks, layouts, assets, scene, card


def mark_hold_provided(ctx, man) -> int:
    """manifest entries whose scene and every placed object are declared stable at rest (bmkgen/provided.py section
    "hold") get hold_provided = true: s7 then skips their hold episode. Decided here (workstation side), because s7
    may run on a remote sim host that has the manifest but not the assets' sidecar files. Returns how many."""
    if not (_provided_mod.scene(ctx).get("hold") or {}).get("stable"):
        return 0
    stable = {a["id"] for a in ctx.p.assets if (_provided_mod.asset(ctx, a).get("hold") or {}).get("stable")}
    n = 0
    for e in man:
        ids = [o.get("asset_id") for o in e.get("objects") or []]
        if ids and all(i in stable for i in ids):
            e["hold_provided"] = True
            n += 1
    if n:
        ctx.log(f"[s6] {n}/{len(man)} layouts: scene and objects declared stable -> s7 hold episode skipped")
    return n


def run(ctx) -> dict:
    tasks, layouts, assets, scene, card = load_inputs(ctx)
    keep = {}
    errors = {}
    for t in tasks:          # a layout the genie writer cannot express is reported, the others still build
        ok = []
        for L in layouts.get(t.task_id, []):
            if L.checks.get("ok") is False:
                continue
            genie_task.settle_fixed_floor(ctx, L)
            try:
                genie_task.card_bindings(t, genie_task.normalize(t, L), scene, assets)
                ok.append(L)
            except Exception as e:
                errors[f"{t.task_id}/{L.name}"] = f"{type(e).__name__}: {e}"
        keep[t.task_id] = ok
    if (getattr(ctx.p, "robot", None) or {}).get("kind") == "g1":
        return _run_g1(ctx, tasks, keep, scene, assets, card, errors)
    if (getattr(ctx.p, "robot", None) or {}).get("kind") == "r1pro":
        return _run_r1pro(ctx, tasks, keep, scene, assets, card, errors)
    man = genie_task.build_all(ctx, tasks, keep, scene, assets, card)
    if mark_hold_provided(ctx, man):
        (ctx.out / "manifest_g2m.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    # which genie_sim / G2 control version these tasks are built for (and s7..s9 must run with: sim_batch exports it)
    sv = sim_version.short(sim_version.describe(ctx.p.raw, ctx.local, fresh=True))
    (ctx.out / "sim_version.json").write_text(json.dumps(sv, indent=1))
    # the Isaac stages run as isaac-sim in the container and write into <out>; the runner uses the bmk mirror
    subprocess.run(["chmod", "-R", "a+rwX", str(ctx.out)], check=False)
    repo = ctx.p.external.get("bmk_repo")
    if repo and Path(repo).exists():
        mirror = ctx.p.external.get("bmk_mirror") or ""
        env = dict(os.environ, MSS_MIRROR=mirror, MSS_CTR=ctx.ctr(mirror)) if mirror else None
        r = subprocess.run(["bash", "-c", f". {repo}/tools/_env.sh && mss_sync"], capture_output=True, text=True, env=env)
        ctx.log(f"[s6] mss_sync -> {r.returncode}")
    for k, v in errors.items():
        ctx.review.add(f"s6.{k}", "s6_build", f"layout not built: {v}", source="code")
    ctx.log(f"[s6] {len(man)} genie tasks for {sum(1 for t in tasks if keep[t.task_id])} specs; {len(errors)} layouts failed")
    return {"ok": bool(man), "genie_tasks": len(man), "failed": errors,
            "tasks": [m["task"] for m in man], "sim_version": sv}


def _run_g1(ctx, tasks, keep, scene, assets, card, errors) -> dict:
    """robot.preset g1: one task USD per layout for evaluate_sim_bmk's G1 runner + manifest_g1.json (robots/g1_task.py);
    the episodes (s7-s9 equivalent) run through tools/g1_accept.py on the sim hosts"""
    from ..robots import g1_task
    man = g1_task.build_all(ctx, tasks, keep, scene, assets, card)
    subprocess.run(["chmod", "-R", "a+rwX", str(ctx.out)], check=False)
    for k, v in errors.items():
        ctx.review.add(f"s6.{k}", "s6_build", f"layout not built: {v}", source="code")
    bad = [m["task"] for m in man if json.loads(Path(m["plan"]).read_text()).get("error")]
    ctx.log(f"[s6] {len(man)} G1 task USDs for {sum(1 for t in tasks if keep[t.task_id])} specs; {len(errors)} layouts failed; "
            f"{len(bad)} without a reference-solution plan")
    return {"ok": bool(man), "g1_tasks": len(man), "failed": errors, "no_plan": bad, "tasks": [m["task"] for m in man]}


def _run_r1pro(ctx, tasks, keep, scene, assets, card, errors) -> dict:
    """robot.preset r1pro: one task USD per layout for evaluate_sim_bmk's R1 Pro runner + manifest_r1pro.json + the
    reference-solution plans (robots/r1pro_task.py, docs/R1PRO.md); episodes run through tools/r1_accept.py"""
    from ..robots import r1pro_task
    man = r1pro_task.build_all(ctx, tasks, keep, scene, assets, card)
    subprocess.run(["chmod", "-R", "a+rwX", str(ctx.out)], check=False)
    for k, v in errors.items():
        ctx.review.add(f"s6.{k}", "s6_build", f"layout not built: {v}", source="code")
    bad = [m["task"] for m in man if json.loads(Path(m["plan"]).read_text()).get("error")]
    ctx.log(f"[s6] {len(man)} R1 Pro task USDs for {sum(1 for t in tasks if keep[t.task_id])} specs; {len(errors)} layouts failed; "
            f"{len(bad)} without a reference-solution plan")
    return {"ok": bool(man), "r1pro_tasks": len(man), "failed": errors, "no_plan": bad, "tasks": [m["task"] for m in man]}
