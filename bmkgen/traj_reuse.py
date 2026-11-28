"""Trajectory reuse for the oracle planner (MimicGen / SkillMimicGen style): a successful oracle episode of a task
leaves its plan choices as object-centric segments; other layouts of the same task (and s10 variants) start from them
instead of searching every grasp branch again.

What is stored (artifacts/s8_oracle/<task_id>/<layout>_traj.json, written by s8 after an episode that succeeded), per
grasp..release block of the plan (primitives.expand's blocks; cart blocks are not covered):
  grasp     the grasp candidate (index into primitives._grasp_candidates and the gripper frame in the object frame:
            object position + yaw), the pre-grasp and grasp joint configurations
            of the IK branch (arm joints, the seeds for the new layout)
  approach / lift   relative to the object: the candidate is the planner's own candidate for the new object pose, so
            approach, grasp and lift move with the object
  transit   relative to the stances: the base drives the new layout's own path; the carry option (offset from the
            lifted-from hand, or the base-frame carry zone) is stored and tried first
  place     relative to the target: the release keyframes are recomputed from the new target (primitives._try_block)
How a stored block is used on a new plan (expand below): the stored candidate is re-derived for the new object pose,
IK is solved at the grasp from the stored joints (pre-grasp joints as the second seed), the descend is marched to the
pre-grasp, and the rest of the block (approach clearance, lift / carry with the scene sweep, transit, place, release)
goes through primitives._try_block, i.e. the planner's own checks: IK reach, joint margins, elbow keep-out, scene
clearance. A carrying block is accepted only by the strict clearance pass (the fresh planner prefers strict branches
too). Anything that fails -> the next stored source (closest object pose in the stance frame first), then the normal
planner (primitives._plan_block) for that block. The planner is not edited: expand() wraps primitives._plan_block for
the duration of one primitives.expand call.

  oracle_server.py --reuse-lib <lib.json>       (s8 passes it when oracle.reuse_trajectories, default true)
  python -m bmkgen.traj_reuse --plan P.json --lib lib.json [--scene scene.usd] [--fresh]   planning time / validity
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import List, Optional

VERSION = 1
SUFFIX = "_traj.json"
MAX_SOURCES = 3                 # stored sources tried per block before the normal planner
ROT_MATCH_DEG = 25.0            # stored candidate frame vs the re-derived one (object frame)


# ----------------------------------------------------------------------------- frames (pure python)
def _blocks(plan: dict) -> list:
    """[(block index, first step index, last step index, stance at the block start)] as primitives.expand walks the plan"""
    steps, stance, out, i, b = plan["steps"], list(plan["start"]), [], 0, 0
    while i < len(steps):
        s = steps[i]
        if s["op"] == "navigate":
            stance = list(s["path"][-1])
            i += 1
            continue
        if s["op"] in ("grasp", "grasp_handle", "hold"):
            j = next((k for k in range(i + 1, len(steps)) if steps[k]["op"] == "release"), len(steps) - 1)
            out.append((b, i, j, list(stance)))
            for s2 in steps[i:j + 1]:
                if s2["op"] in ("navigate", "push_to") and s2.get("path"):
                    stance = list(s2["path"][-1])
            b += 1
            i = j + 1
            continue
        i += 1
    return out


def _cart(block: list) -> bool:
    return block[0]["op"] == "hold"           # primitives.expand: op hold = both arms on the cart (_plan_cart)


def _gstep(g0: dict) -> dict:
    """the grasp step the planner uses for a block (as primitives._plan_block)"""
    if g0["op"] in ("grasp_handle", "hold"):
        h = g0.get("handle") or {}
        return dict(g0, xyz=h.get("pos"), yaw=0.0, round=False,
                    grasps=[{"pos": [0, 0, 0], "approach": h.get("approach", [1, 0, 0]),
                             "closing": h.get("closing", [0, 0, 1]), "kind": "handle"}])
    return g0


def obj_frame(g0: dict, stance) -> tuple:
    """(origin (3,), yaw rad) of the block's object in the base frame of stance. Round objects too: the planner's
    grasp candidates (annotated side grasps, top-grasp yaws) are all rotated with the object's yaw"""
    from .primitives import _yaw_to_base
    o = _yaw_to_base(stance, g0["xyz"])
    yaw = math.radians(float(g0.get("yaw", 0.0)) - float(stance[2]))
    return o, yaw


def _to_obj(R, yaw):
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_euler("z", -yaw) * R


def _rot_deg(Ra, Rb) -> float:
    return math.degrees((Ra * Rb.inv()).magnitude())


# ----------------------------------------------------------------------------- record (after a successful episode)
def record(plan: dict, steps: List[dict], log_lines: List[str], layout: str, task_id: str, meta: Optional[dict] = None) -> dict:
    """library entry of one successful episode: plan (s6) + executor steps (oracle_server --steps-out) + planner log"""
    import numpy as np
    from scipy.spatial.transform import Rotation as Rot
    from . import primitives as PR
    desc = [s for s in steps if s.get("kind") == "jt" and s.get("name") == "descend" and s.get("fix")]
    carries = []
    for ln in log_lines:
        m = re.search(r"\[primitives\] carry \[([-\d.e, ]+)\]", ln)
        if m:
            carries.append(np.array([float(x) for x in m.group(1).split(",")]))
    blocks, k_desc, k_carry = [], 0, 0
    for b, i, j, stance in _blocks(plan):
        blk = plan["steps"][i:j + 1]
        if _cart(blk):
            blocks.append({"block": b, "op": "hold", "supported": False})
            continue
        if k_desc >= len(desc):
            break
        d = desc[k_desc]
        k_desc += 1
        g0, gst = blk[0], _gstep(blk[0])
        if gst.get("xyz") is None:
            blocks.append({"block": b, "op": g0["op"], "supported": False})
            continue
        fx = d["fix"]
        Rd = Rot.from_quat(fx["R"])
        cands = PR._grasp_candidates(gst, stance)
        o, yaw = obj_frame(g0, stance)
        best = min(range(len(cands)), key=lambda k: np.linalg.norm(np.subtract(cands[k][0], fx["g"])) * 100.0
                   + _rot_deg(cands[k][1], Rd))
        e = {"block": b, "op": g0["op"], "obj": g0.get("obj"), "supported": True, "cand": best, "n_cands": len(cands),
             "R_obj": _to_obj(Rd, yaw).as_quat().tolist(), "R_base": Rd.as_quat().tolist(),
             "obj_base": [float(x) for x in o], "yaw_base_deg": math.degrees(yaw),
             "q_pre": [float(x) for x in d["traj"][0]], "q_grasp": [float(x) for x in d["traj"][-1]],
             "cand_err": [round(float(np.linalg.norm(np.subtract(cands[best][0], fx["g"]))), 4), round(_rot_deg(cands[best][1], Rd), 2)]}
        lift = next((s for s in blk if s["op"] == "lift"), None)
        if lift is not None and any(s["op"] == "navigate" for s in blk) and k_carry < len(carries):
            c = carries[k_carry]
            k_carry += 1
            hand = np.asarray(fx["g"], float)
            for opt in PR.carry_options(lift):
                if np.linalg.norm(PR.carry_point(opt, hand) - c) < 2e-3:
                    e["carry"] = [opt[0], list(opt[1])]
                    break
        blocks.append(e)
    return {"version": VERSION, "task_id": task_id, "layout": layout, "template": plan.get("template"),
            "arm": plan.get("arm"), "blocks": blocks, "recorded": time.strftime("%Y-%m-%d %H:%M:%S"), **(meta or {})}


def record_run(plan_path: str, run_dir: str, layout: str, task_id: str, meta: Optional[dict] = None) -> Optional[dict]:
    """record() from an oracle run dir (steps.json + server_log.jsonl); None when the run left no steps"""
    W = Path(run_dir)
    if not (W / "steps.json").exists():
        return None
    plan = json.loads(Path(plan_path).read_text())
    lines = (W / "server_log.jsonl").read_text(errors="ignore").splitlines() if (W / "server_log.jsonl").exists() else []
    # the episode may itself have run on a reused plan: its steps are what ran, so they are recorded the same way
    return record(plan, json.loads((W / "steps.json").read_text()), lines, layout, task_id, meta)


def lib_entries(task_dir: Path, exclude: Optional[str] = None) -> List[dict]:
    out = []
    for f in sorted(Path(task_dir).glob(f"*{SUFFIX}")):
        try:
            e = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if e.get("version") == VERSION and e.get("layout") != exclude:
            out.append(e)
    return out


def reuse_info(run_dir: str) -> Optional[dict]:
    """the oracle server's reuse event of a run (None: the run planned without a library)"""
    f = Path(run_dir) / "server_log.jsonl"
    if not f.exists():
        return None
    info = None
    for ln in f.read_text(errors="ignore").splitlines():
        if '"event": "reuse"' in ln:
            try:
                info = json.loads(ln)
            except ValueError:
                pass
    if info is not None:
        info.pop("event", None)
    return info


# ----------------------------------------------------------------------------- expand with reuse (planner env)
def _ranked(lib: List[dict], b: int, g0: dict, stance) -> list:
    """stored blocks for plan block b, closest object pose in the stance frame first (same object, same op)"""
    o, yaw = obj_frame(g0, stance)
    out = []
    for e in lib:
        x = next((x for x in e.get("blocks") or [] if x.get("block") == b), None)
        if not x or not x.get("supported") or x.get("op") != g0["op"] or x.get("obj") != g0.get("obj"):
            continue
        dyaw = abs((math.degrees(yaw) - x["yaw_base_deg"] + 180.0) % 360.0 - 180.0)
        out.append((math.dist(o, x["obj_base"]) + dyaw / 90.0, e.get("layout"), x))
    out.sort(key=lambda v: v[0])
    return out[:MAX_SOURCES]


def _cand_order(cands, g0, yaw, x) -> list:
    """candidate indices to try for a stored block, closest gripper frame first (at most 2 within ROT_MATCH_DEG).
    Round objects are compared in the base frame: the object is symmetric, the planner's top-grasp yaws turn with the
    object's (arbitrary) yaw in 45 deg steps, so the stored wrist orientation is kept as closely as one of them allows;
    other objects in the object frame (the grasp is defined on the object)."""
    from scipy.spatial.transform import Rotation as Rot
    if g0.get("round") and x.get("R_base"):
        Rs = Rot.from_quat(x["R_base"])
        d = [_rot_deg(c[1], Rs) for c in cands]
    else:
        Rs = Rot.from_quat(x["R_obj"])
        d = [_rot_deg(_to_obj(c[1], yaw), Rs) for c in cands]
    order = sorted(range(len(cands)), key=lambda i: d[i])
    return [i for i in order if d[i] <= ROT_MATCH_DEG][:2]


def _reuse_block(PR, arm, block, stance0, q0, x: dict, log, relaxed: bool = True):
    """one stored block on the new plan's block: (out, stance, q) or PlanError"""
    import copy
    import numpy as np
    g0 = block[0]
    gst = _gstep(g0)
    if gst.get("xyz") is None:
        raise PR.PlanError("reuse: no grasp pose")
    cands = PR._grasp_candidates(gst, stance0)
    _, yaw = obj_frame(g0, stance0)
    order = _cand_order(cands, g0, yaw, x)
    if not order:
        raise PR.PlanError("reuse: no grasp candidate matches the stored gripper frame")
    blk = copy.deepcopy(block)
    if x.get("carry") and x["carry"][0] == "rel":
        for s in blk:
            if s["op"] == "lift":
                s["carry"] = list(x["carry"][1])         # carry_options tries s["carry"] first, then the fallbacks
    carrying = any(s["op"] == "navigate" for s in blk) and g0["op"] == "grasp"
    strict = PR.SCENE is not None and carrying
    err = ""
    for k in order:
        g, Rc, pre = cands[k]
        path = None
        for qs in (x["q_grasp"], x["q_pre"]):
            seed = np.array(q0, float)
            seed[arm.sl] = np.asarray(qs, float)[arm.sl]
            try:
                q = arm.solve(g, Rc, seed)
            except arm.IKErr as e:
                err = f"IK at the grasp: {e}"[:120]
                continue
            if not arm.ok(q) or np.abs(q[arm.sl] - np.asarray(x["q_grasp"])[arm.sl]).max() > 1.0:
                err = "grasp IK left the stored branch (joint limits / elbow / > 1 rad away)"
                continue
            try:
                path = ([q] + arm.chain(q, [g, pre], Rc))[::-1]
                break
            except PR.PlanError as e:
                err = str(e)
        if path is None:
            continue
        try:
            return PR._try_block(arm, blk, stance0, q0, g, Rc, pre, path, gst, strict=strict, log=log)
        except PR.PlanError as e:
            err = str(e)
            # every carry option misses the strict scene clearance with this branch: the fresh planner then takes
            # the relaxed pass as well (best clearance); the stored branch already carried this object successfully
            if strict and relaxed and "scene clearance" in err:
                try:
                    return PR._try_block(arm, blk, stance0, q0, g, Rc, pre, path, gst, strict=False, log=log)
                except PR.PlanError as e2:
                    err = str(e2)
    raise PR.PlanError("reuse: " + err)


def expand(plan: dict, lib, log=print, event=None) -> List[dict]:
    """primitives.expand with the stored blocks of lib (a list of entries or a json file) tried first per block.
    event(**kw) receives one summary record (event="reuse")."""
    from . import primitives as PR
    if isinstance(lib, (str, Path)):
        lib = json.loads(Path(lib).read_text()) if Path(lib).exists() else []
    lib = [e for e in lib if e.get("version") == VERSION and e.get("task_id") in (None, plan.get("task_id"))]
    t0 = time.time()
    blocks = {i: (b, stance) for b, i, j, stance in _blocks(plan)}
    info = {"sources": sorted({e.get("layout") for e in lib}), "blocks": []}
    orig = PR._plan_block
    pos = {"i": 0}

    def wrapped(arm, block, stance0, q0, home, log_):
        # the block's index in the plan: the steps list object is shared, find this block's first step by identity
        bi = next((b for i, (b, _) in blocks.items() if plan["steps"][i] is block[0]), pos["i"])
        pos["i"] = bi + 1
        rec = {"block": bi, "reused": False, "tried": []}
        t1 = time.time()
        for score, lay, x in (_ranked(lib, bi, block[0], stance0) if lib else []):
            try:
                out = _reuse_block(PR, arm, block, stance0, q0, x, log_)
                rec.update(reused=True, source=lay, sec=round(time.time() - t1, 2))
                info["blocks"].append(rec)
                log_(f"[traj_reuse] block {bi} ({block[0].get('obj')}): stored branch of {lay} ok ({rec['sec']} s)")
                return out
            except PR.PlanError as e:
                rec["tried"].append({"source": lay, "error": str(e)[:160]})
        r = orig(arm, block, stance0, q0, home, log_)
        rec["sec"] = round(time.time() - t1, 2)
        info["blocks"].append(rec)
        if lib:
            log_(f"[traj_reuse] block {bi}: planned fresh ({len(rec['tried'])} stored sources failed, {rec['sec']} s)")
        return r

    PR._plan_block = wrapped
    try:
        steps = PR.expand(plan, log=log)
    finally:
        PR._plan_block = orig
    info.update(sec=round(time.time() - t0, 2), reused=bool(info["blocks"]) and all(b["reused"] for b in info["blocks"]),
                n_reused=sum(b["reused"] for b in info["blocks"]), n_blocks=len(info["blocks"]))
    if event:
        event(event="reuse", **info)
    return steps


# ----------------------------------------------------------------------------- s8 side
def enabled(cfg: dict) -> bool:
    return bool(cfg.get("reuse_trajectories", True))


def write_lib(ctx, e: dict, dst: Path, cfg: dict) -> Optional[Path]:
    """the task's stored entries as one file for oracle_server --reuse-lib (None: reuse off or nothing stored);
    oracle.reuse_self false leaves out the layout's own entry (measurements)"""
    if not enabled(cfg):
        return None
    lib = lib_entries(ctx.art / "s8_oracle" / e["task_id"], exclude=None if cfg.get("reuse_self", True) else e["layout"])
    if not lib:
        return None
    lib.sort(key=lambda x: x.get("layout") != e["layout"])      # own layout first (same poses: exact)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(lib))
    return dst


def store(ctx, e: dict, run: dict, write) -> Optional[str]:
    """after a successful oracle episode: its entry as artifacts/s8_oracle/<task_id>/<layout>_traj.json"""
    try:
        ent = record_run(ctx.local(e["plan"]), run["run_dir"], e["layout"], e["task_id"],
                         meta={"steps_used": run.get("steps_used"), "run_dir": run["run_dir"]})
    except Exception as ex:  # noqa: BLE001 - the library is an accelerator; the episode result stands
        ctx.log(f"[s8] trajectory not stored ({type(ex).__name__}: {ex})")
        return None
    if not ent or not any(b.get("supported") for b in ent["blocks"]):
        return None
    f = ctx.art / "s8_oracle" / e["task_id"] / f"{e['layout']}{SUFFIX}"
    write(f, json.dumps(ent, indent=1))
    return str(f)


# ----------------------------------------------------------------------------- CLI: planning time / validity
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, nargs="+")
    ap.add_argument("--lib", default="", help="library json (list of entries) or a dir of *_traj.json")
    ap.add_argument("--scene", default="")
    ap.add_argument("--fresh", action="store_true", help="also plan without the library (timing comparison)")
    ap.add_argument("--exclude-self", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    from . import primitives as PR
    if a.scene:
        PR.SCENE = PR.SceneCloud.cached(a.scene, log=print)
    lib = lib_entries(Path(a.lib)) if a.lib and Path(a.lib).is_dir() else (json.loads(Path(a.lib).read_text()) if a.lib else [])
    res = []
    for pf in a.plan:
        plan = json.loads(Path(pf).read_text())
        r = {"plan": pf, "layout": plan.get("layout")}
        use = [e for e in lib if not (a.exclude_self and e.get("layout") == plan.get("layout"))]
        ev = {}
        t0 = time.time()
        try:
            st = expand(plan, use, log=lambda m: None, event=lambda **kw: ev.update(kw))
            r.update(reuse_ok=True, reuse_n=len(st))
        except PR.PlanError as e:
            r.update(reuse_ok=False, reuse_error=str(e)[:200])
        r.update(reuse_s=round(time.time() - t0, 2), reuse=ev)
        if a.fresh:
            t0 = time.time()
            try:
                st = PR.expand(plan, log=lambda m: None)
                r.update(fresh_ok=True, fresh_n=len(st))
            except PR.PlanError as e:
                r.update(fresh_ok=False, fresh_error=str(e)[:200])
            r["fresh_s"] = round(time.time() - t0, 2)
        print(json.dumps(r), flush=True)
        res.append(r)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
