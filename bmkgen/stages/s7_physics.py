"""s7_physics: 物理检查（genie_sim 中静置回合）
Input : genie tasks of s6 (<out>/manifest_g2m.json)
Output: artifacts/s7_physics/<task_id>/<layout>.json {"ok", "objects": {id: {drift_mm, tilt_deg}}, "joints_deg",
        "robot_contacts_t0", "run_dir"}
  each layout runs through tools/bmk_bench.sh with the stand_still policy (arms hold, wheels zero), hook recording only
  (no card); BMK_STEPOUT_SCALE shrinks genie's first StepOut so the episode ends after ~1.5 x (PRESETTLE_S + SETTLE_S).
  From the hook's states.jsonl, between t = PRESETTLE_S and the last frame: every object drifts < DRIFT_MM and tilts
  < TILT_DEG, articulated joints move < 1 deg, and no robot link touches the scene in the first 0.5 s.
  A failing layout is reported (review item); s5 resampling with the offending pair excluded is s5's job.
  Rate / base mode (2026-11-28): the episode runs with the genie task's own app.physics_step and robot.free_base; the
  report records both (from the task files) and the physics rate measured from the hook (ticks / sim seconds), and a
  layout whose task files disagree with the project's rate / base mode (s1b_physics.sim_rate, the one the s1b tests
  used) is not ok. Articulated joints are measured after genie's warm-up (t >= PRESETTLE_S), like the s1b
  warm-up hold test.
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path

from .. import genie_task, rules, sim_version
from ..schema import *  # noqa: F401,F403
from .s8_oracle import layout_key, reusable, run_episode, selected

needs_isaac = True
SIM_VERSION = True                  # the input hash includes the genie_sim / G2 control version (bmkgen/sim_version.py)
PROJECT_KEYS: list = ["oracle"]
CODE_DEPS: list = ["genie_task.py", "oracle_server.py", "stages/s8_oracle.py", "sim_launch.py", "stages/s1b_physics.py"]
FIRST_STEPOUT = 900          # genie_task.genie_acts: first ActionSetWaitAny StepOut


def provided(ctx) -> bool:
    return False


def _tilt(q0, q1) -> float:
    """angle between the body z axes of two wxyz quaternions (deg)"""
    def zax(q):
        w, x, y, z = q
        return (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
    a, b = zax(q0), zax(q1)
    d = max(-1.0, min(1.0, sum(i * j for i, j in zip(a, b))))
    return math.degrees(math.acos(d))


def analyze(states_path: Path, task_objects=None, placed=None) -> dict:
    """task_objects: names of the objects bmkgen placed (manifest entry "objects"). When given, a scene-provided object
    that moves by itself far from them (> rules.S7_SCENE_NEAR_M at t0) is reported in "scene_unstable" and does not fail
    the layout: genie_sim scenes ship dozens of dynamic clutter props (laboratory_2: 70), some of which settle or tip
    on their own in every layout (2026-11-29). Scene objects near a placed object still fail it (pushed by it)."""
    frames = [json.loads(ln) for ln in open(states_path) if ln.strip()]
    if not frames:
        return {"ok": False, "error": "no frames"}
    f0 = next((f for f in frames if f["t"] >= rules.PRESETTLE_S), frames[0])
    f1 = frames[-1]
    objs = {}
    for k, o in f0["objects"].items():
        if k not in f1["objects"]:
            continue
        p0, p1 = o["pos"], f1["objects"][k]["pos"]
        objs[k] = {"drift_mm": round(1000 * math.dist(p0, p1), 2), "tilt_deg": round(_tilt(o["quat"], f1["objects"][k]["quat"]), 2)}
    joints = {k: round(math.degrees(abs(f1["joints"].get(k, v) - v)), 2) for k, v in (f0.get("joints") or {}).items()
              if isinstance(v, (int, float))}
    contacts = sorted({str(c) for f in frames if f["t"] <= 0.5 + frames[0]["t"] for c in f.get("robot_contacts") or []})
    bad = {k: v for k, v in objs.items() if v["drift_mm"] >= rules.DRIFT_MM or v["tilt_deg"] >= rules.TILT_DEG}
    scene_unstable = {}
    if task_objects:
        mine = [f0["objects"][k]["pos"] for k in task_objects if k in f0["objects"]]
        for k in [k for k in bad if k not in task_objects]:
            near = min((math.dist(f0["objects"][k]["pos"][:2], m[:2]) for m in mine), default=float("inf"))
            if near > rules.S7_SCENE_NEAR_M:
                scene_unstable[k] = dict(bad.pop(k), nearest_task_object_m=round(near, 2))
    # start drop: the first recorded frame vs the placement (a support without a collider in the simulator lets the
    # object fall before PRESETTLE_S; drift after that is 0, so the drift check alone passed it, 2026-11-29)
    t0f = frames[0]["objects"]
    for k, xyz in (placed or {}).items():
        if k in t0f and abs(t0f[k]["pos"][2] - xyz[2]) > rules.S7_START_DZ_M:
            bad[k] = dict(objs.get(k, {}), start_dz_m=round(t0f[k]["pos"][2] - xyz[2], 3))
    badj = {k: v for k, v in joints.items() if v >= 1.0}
    return {"ok": not bad and not badj and not contacts, "t_span": [f0["t"], f1["t"]], "objects": objs, "bad_objects": bad,
            "scene_unstable": scene_unstable, "joints_deg": joints, "bad_joints": badj, "robot_contacts_t0": contacts}


def genie_rate(ctx, e: dict) -> dict:
    """physics_step / free_base the genie files of manifest entry e carry"""
    out = {"physics_hz": None, "base_mode": None}
    for f in e.get("files") or []:
        lf = Path(ctx.local(f))
        try:
            if lf.name == f"{e['task']}.yaml" and lf.parent.name == "config":
                import yaml
                out["physics_hz"] = float((yaml.safe_load(lf.read_text()).get("app") or {}).get("physics_step"))
            elif lf.name == f"{e['task']}.json" and lf.parent.name == "eval_tasks":
                fb = (json.loads(lf.read_text()).get("robot") or {}).get("free_base")
                out["base_mode"] = "free_base" if fb else "fixed_base"
        except Exception:  # noqa: BLE001 - reported as None
            pass
    return out


def rate_check(want: tuple, got: dict) -> list:
    bad = []
    if got.get("physics_hz") is not None and abs(got["physics_hz"] - want[0]) > 1e-6:
        bad.append(f"genie physics_step {got['physics_hz']:g} Hz != project {want[0]:g} Hz")
    if got.get("base_mode") is not None and got["base_mode"] != want[1]:
        bad.append(f"genie {got['base_mode']} != project {want[1]}")
    return bad


def run(ctx) -> dict:
    from .s1b_physics import sim_rate
    rate_want = sim_rate(ctx)
    man = selected(ctx, genie_task.load_manifest(ctx))
    if not man:
        return {"ok": False, "error": "no manifest_g2m.json entries (run s6_build)"}
    want = (rules.PRESETTLE_S + rules.SETTLE_S) * rules.CONTROL_HZ * 1.5
    scale = round(want / FIRST_STEPOUT, 4)
    res = {}
    todo = []
    for e in man:                      # unchanged layouts (same s6 build, same code): keep their result
        key = layout_key(ctx, "s7_physics", e)
        e["_key"] = key
        r = reusable(ctx.art / "s7_physics" / e["task_id"] / f"{e['layout']}.json", key)
        if r is not None:
            res[f"{e['task_id']}/{e['layout']}"] = bool(r.get("ok"))
        else:
            todo.append(e)
    if len(todo) < len(man):
        ctx.log(f"[s7] reusing {len(man) - len(todo)}/{len(man)} unchanged layouts")
    for k, e in enumerate(todo):
        r = run_episode(ctx, e, "stand_still", tag="hold", judge=False, offset=10 * k,
                        extra_env={"BMK_STEPOUT_SCALE": str(scale), "BMK_SNAPSHOT": "0"}, timeout_s=1800)
        st = sorted(glob.glob(str(Path(r["run_dir"]) / "hook" / "*" / "states.jsonl")))
        names = {o["name"] for o in e.get("objects") or [] if o.get("name")}
        placed = {o["name"]: o["xyz"] for o in e.get("objects") or [] if o.get("name") and o.get("xyz")}
        rep = analyze(Path(st[-1]), names or None, placed) if st else {"ok": False, "error": "no states.jsonl", "end": r.get("end_reason")}
        if rep.get("scene_unstable"):
            ctx.review.add(f"s7.scene_unstable.{e['task']}", "s7_physics", "scene-provided objects move by themselves "
                           f"(not near the task objects): {json.dumps(rep['scene_unstable'], ensure_ascii=False)[:300]}",
                           source="code", evidence={"run": r["run_dir"]})
        rate = genie_rate(ctx, e)
        ticks, sim_s = r.get("physics_ticks"), r.get("sim_s")
        rate["physics_hz_measured"] = round(ticks / sim_s, 1) if ticks and sim_s else None
        rate["project"] = {"physics_hz": rate_want[0], "base_mode": rate_want[1]}
        rate["mismatch"] = rate_check(rate_want, rate)
        rep["rate"] = rate
        if rate["mismatch"]:
            rep["ok"] = False
        rep.update(run_dir=r["run_dir"], task=e["task"], layout=e["layout"], reuse_key=e["_key"],
                   sim_version=sim_version.short(sim_version.describe(ctx.p.raw, ctx.local)))
        ctx.path("s7_physics", e["task_id"], f"{e['layout']}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
        res[f"{e['task_id']}/{e['layout']}"] = rep["ok"]
        if not rep["ok"]:
            ctx.review.add(f"s7.{e['task']}", "s7_physics", f"hold run not static: {json.dumps({k: rep.get(k) for k in ('bad_objects', 'bad_joints', 'robot_contacts_t0', 'error')} | {'rate': rep.get('rate', {}).get('mismatch')}, ensure_ascii=False)[:400]}",
                           source="code", evidence={"run": r["run_dir"]})
    return {"ok": all(res.values()), "layouts": res, "physics_hz": rate_want[0], "base_mode": rate_want[1]}
