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
  One process with s8 (oracle.s7_s8_one_process, default true, bmkgen/episode_plan.py): the hold episode is episode 0
  of a genie process that then runs s8's oracle episodes of the layout; s7 judges episode 0 as soon as its hook result
  exists (same analysis) and stops the process when the layout fails; a passing layout leaves its oracle episodes to s8
  (artifacts/s8_oracle/<task_id>/<layout>_prerun.json). The report's "states" names the hold episode's states.jsonl
  (s9's offline null policies read it), "one_process" the mode.
"""
from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path

from .. import episode_plan, genie_task, rules, sim_version
from ..schema import *  # noqa: F401,F403
from .s8_oracle import layout_key, reusable, run_episode, selected
from . import s8_oracle as S8

needs_isaac = True
SIM_VERSION = True                  # the input hash includes the genie_sim / G2 control version (bmkgen/sim_version.py)
PROJECT_KEYS: list = ["oracle"]
CODE_DEPS: list = ["cloth.py", "genie_task.py", "oracle_server.py", "stages/s8_oracle.py", "sim_launch.py", "stages/s1b_physics.py"]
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


START_OPEN = {"m": 0.02, "deg": 2.0}   # an articulated part reading more than this at the first frame = not closed
# (BEHAVIOR drawers settle 1.2-1.3 cm ajar on a tilted floor and then hold on their 2 N joint friction; cards judge >= 5 cm)


def start_open(states_path: Path, units: dict) -> dict:
    """articulated parts (<obj>.<part> joints) open at the first recorded frame: {key: value}. A part judged by
    joint_ge must start closed, else checkpoints hold at t = 0 for any policy (12-01 fridge 120 deg via a fixed joint;
    12-04 BEHAVIOR drawer pushed out 0.13 m by its own overlapping colliders)"""
    with open(states_path) as fh:
        first = next((json.loads(ln) for ln in fh if ln.strip()), None)
    out = {}
    for k, v in ((first or {}).get("joints") or {}).items():
        if k.startswith("robot.") or ".joint" in k or not isinstance(v, (int, float)):
            continue
        if abs(v) >= START_OPEN["m" if units.get(k) == "m" else "deg"]:
            out[k] = round(float(v), 4)
    return out


def _part_units(ctx, e: dict) -> dict:
    """{'<obj>.<part>': unit} from the layout's asset contract (parts with joint_index)"""
    try:
        import yaml
        c = yaml.safe_load(open(ctx.local(e["contract"]))) if e.get("contract") else {}
    except Exception:  # noqa: BLE001 - degrees
        return {}
    out = {}
    for cat in (c or {}).get("categories", {}).values():
        for inst in cat.get("instances") or []:
            for part, attr in (inst.get("parts") or {}).items():
                out[f"{inst['id']}.{part}"] = (attr or {}).get("unit", "deg")
    return out


_POSE_DZ = {}


def _pose_dz(usd) -> float:
    """z of the prim the judge hook reads an object's pose from, relative to the asset root at rest: the hook uses the
    root when it is a rigid body (or has /entity), else the first rigid body under it (Kosmo assets: the root is a
    static Xform, the cabinet link sits 0.131 m below it - 12-04 microwave: s7 read that as a 13 cm start drop)"""
    if not usd:
        return 0.0
    if usd not in _POSE_DZ:
        dz = 0.0
        try:
            from pxr import Usd, UsdGeom, UsdPhysics
            st = Usd.Stage.Open(str(usd))
            root = st.GetDefaultPrim()
            if root and not root.HasAPI(UsdPhysics.RigidBodyAPI) and not st.GetPrimAtPath(root.GetPath().AppendChild("entity")).IsValid():
                body = next((q for q in Usd.PrimRange(root) if q.HasAPI(UsdPhysics.RigidBodyAPI)), None)
                if body is not None:
                    xc = UsdGeom.XformCache()
                    rel = xc.GetLocalToWorldTransform(body) * xc.GetLocalToWorldTransform(root).GetInverse()
                    dz = float(rel.ExtractTranslation()[2]) * UsdGeom.GetStageMetersPerUnit(st)
        except Exception:  # noqa: BLE001 - no pxr / unreadable: the root pose
            dz = 0.0
        _POSE_DZ[usd] = dz
    return _POSE_DZ[usd]


def report(ctx, e: dict, r: dict, states, rate_want: tuple) -> dict:
    """s7 verdict of layout e from its hold episode (run summary r, the episode's states.jsonl)"""
    names = {o["name"] for o in e.get("objects") or [] if o.get("name")}
    # expected settled position: floor objects spawn spawn_clear_m above the floor on purpose (s5, scanned floors);
    # fixed floor objects (fridge, person) are not checked for a start drop
    placed = {o["name"]: [o["xyz"][0], o["xyz"][1], o["xyz"][2] - float(o.get("spawn_clear_m") or 0.0)
                          + _pose_dz(ctx.local(o["usd"]) if o.get("usd") else None)]
              for o in e.get("objects") or [] if o.get("name") and o.get("xyz") and not o.get("fixed")}
    rep = analyze(Path(states), names or None, placed) if states and Path(states).exists() else \
        {"ok": False, "error": "no states.jsonl", "end": r.get("end_reason")}
    if states and Path(states).exists() and rep.get("t_span"):
        so = start_open(Path(states), _part_units(ctx, e))
        if so:
            rep["start_open"] = so
            rep["ok"] = False
    rate = genie_rate(ctx, e)
    if any(o.get("cloth_usd") for o in e.get("objects") or []):   # FEM cloth tasks weld the base (genie_task.py)
        rate_want = (rate_want[0], "fixed_base")
    ticks, sim_s = r.get("physics_ticks"), r.get("sim_s")
    rate["physics_hz_measured"] = round(ticks / sim_s, 1) if ticks and sim_s else None
    rate["project"] = {"physics_hz": rate_want[0], "base_mode": rate_want[1]}
    rate["mismatch"] = rate_check(rate_want, rate)
    rep["rate"] = rate
    if rate["mismatch"]:
        rep["ok"] = False
    rep.update(run_dir=r["run_dir"], task=e["task"], layout=e["layout"], states=str(states) if states else None)
    return rep


def run_one_process(ctx, e: dict, k: int, scale: float, rate_want: tuple, allm: list):
    """hold episode + s8's oracle episodes of layout e in one genie process (bmkgen/episode_plan.py); the s7 report,
    or None when the oracle plan failed before any episode ran (the caller then runs the hold episode alone)"""
    cfg = S8.ocfg(ctx)
    n_runs = int(cfg.get("runs", rules.ORACLE_RUNS))
    probes = S8.probe_layouts(allm) if cfg.get("physics_extremes", True) else set()
    tags, phys, sides, ext = S8.oracle_episodes(ctx, e, n_runs, probes)
    env = None
    if phys:
        pf = ctx.out / "runs" / e["task"] / f"phys_episodes_s7_{os.getpid()}_{k}.json"
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text(json.dumps(episode_plan.shift_phys(phys, 1), indent=1))
        env = {"BMKGEN_PHYS_EPISODES": str(pf)}
    seen = {}

    def first(W):
        """episode 0's hook dir once its result.json is complete"""
        res = sorted(glob.glob(str(Path(W) / "hook" / "*" / "result.json")))
        if not res:
            return None
        try:
            return dict(S8._summ(Path(res[0])), run_dir=str(W)), Path(res[0]).with_name("states.jsonl")
        except ValueError:                   # still being written
            return None

    def watch(W):
        if "rep" in seen:
            return None
        f = first(W)
        if f is None:
            return None
        seen["rep"] = report(ctx, e, f[0], f[1], rate_want)
        return None if seen["rep"]["ok"] else "s7 hold episode not static"

    allr = S8.run_episodes(ctx, e, "oracle", ["hold"] + tags, offset=10 * k, extra_env=env,
                           episode_policies=["stand_still", "oracle"], episode_env={"0": episode_plan.hold_episode_env(scale)},
                           watch=watch)
    if allr[0].get("end_reason") in ("plan_error", "plan_timeout"):
        ctx.log(f"[s7] {e['task_id']}/{e['layout']}: oracle plan failed ({allr[0]['end_reason']}), hold episode alone")
        return None
    f = first(allr[0]["run_dir"])
    rep = report(ctx, e, dict(allr[0], **(f[0] if f else {})), f[1] if f else None, rate_want)
    rep["one_process"] = {"episodes": len(allr), "stopped": allr[0].get("stopped"), "process_wall_s": allr[0].get("wall_s")}
    if rep["ok"]:
        runs, ext_runs = allr[1:1 + n_runs], allr[1 + n_runs:]
        episode_plan.write_prerun(ctx, e, cfg, {"runs": runs, "ext_runs": ext_runs, "sides": sides, "ext": ext},
                                  S8._write_shared)
    return rep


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
    one = episode_plan.enabled(S8.ocfg(ctx))
    allm = genie_task.load_manifest(ctx) if one else None
    for k, e in enumerate(todo):
        if e.get("hold_provided"):     # scene + objects declared stable (s6, bmkgen/provided.py): no hold episode
            rep = {"ok": True, "provided": True, "run_dir": None, "states": None, "task": e["task"], "layout": e["layout"],
                   "reuse_key": e["_key"]}
            ctx.path("s7_physics", e["task_id"], f"{e['layout']}.json").write_text(json.dumps(rep, indent=1))
            res[f"{e['task_id']}/{e['layout']}"] = True
            continue
        rep = run_one_process(ctx, e, k, scale, rate_want, allm) if one else None
        if rep is None:                 # separate hold run (switch off, or the oracle plan failed in the joint process)
            r = run_episode(ctx, e, "stand_still", tag="hold", judge=False, offset=10 * k,
                            extra_env={"BMK_STEPOUT_SCALE": str(scale), "BMK_SNAPSHOT": "0"}, timeout_s=1800)
            st = sorted(glob.glob(str(Path(r["run_dir"]) / "hook" / "*" / "states.jsonl")))
            rep = report(ctx, e, r, Path(st[-1]) if st else None, rate_want)
        r = {"run_dir": rep["run_dir"]}
        if rep.get("scene_unstable"):
            ctx.review.add(f"s7.scene_unstable.{e['task']}", "s7_physics", "scene-provided objects move by themselves "
                           f"(not near the task objects): {json.dumps(rep['scene_unstable'], ensure_ascii=False)[:300]}",
                           source="code", evidence={"run": r["run_dir"]})
        rep.update(reuse_key=e["_key"], sim_version=sim_version.short(sim_version.describe(ctx.p.raw, ctx.local)))
        ctx.path("s7_physics", e["task_id"], f"{e['layout']}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
        res[f"{e['task_id']}/{e['layout']}"] = rep["ok"]
        if not rep["ok"]:
            ctx.review.add(f"s7.{e['task']}", "s7_physics", f"hold run not static: {json.dumps({k: rep.get(k) for k in ('bad_objects', 'bad_joints', 'robot_contacts_t0', 'error')} | {'rate': rep.get('rate', {}).get('mismatch')}, ensure_ascii=False)[:400]}",
                           source="code", evidence={"run": r["run_dir"]})
    return {"ok": all(res.values()), "layouts": res, "physics_hz": rate_want[0], "base_mode": rate_want[1]}
