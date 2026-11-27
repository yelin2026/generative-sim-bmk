"""s7_physics: 物理检查（genie_sim 中静置回合）
Input : genie tasks of s6 (<out>/manifest_g2m.json)
Output: artifacts/s7_physics/<task_id>/<layout>.json {"ok", "objects": {id: {drift_mm, tilt_deg}}, "joints_deg",
        "robot_contacts_t0", "run_dir"}
  each layout runs through tools/bmk_bench.sh with the stand_still policy (arms hold, wheels zero), hook recording only
  (no card); BMK_STEPOUT_SCALE shrinks genie's first StepOut so the episode ends after ~1.5 x (PRESETTLE_S + SETTLE_S).
  From the hook's states.jsonl, between t = PRESETTLE_S and the last frame: every object drifts < DRIFT_MM and tilts
  < TILT_DEG, articulated joints move < 1 deg, and no robot link touches the scene in the first 0.5 s.
  A failing layout is reported (review item); s5 resampling with the offending pair excluded is s5's job.
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path

from .. import genie_task, rules
from ..schema import *  # noqa: F401,F403
from .s8_oracle import layout_key, reusable, run_episode, selected

needs_isaac = True
PROJECT_KEYS: list = ["oracle"]
CODE_DEPS: list = ["genie_task.py", "oracle_server.py", "stages/s8_oracle.py", "sim_launch.py"]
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


def analyze(states_path: Path) -> dict:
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
    badj = {k: v for k, v in joints.items() if v >= 1.0}
    return {"ok": not bad and not badj and not contacts, "t_span": [f0["t"], f1["t"]], "objects": objs, "bad_objects": bad,
            "joints_deg": joints, "bad_joints": badj, "robot_contacts_t0": contacts}


def run(ctx) -> dict:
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
        rep = analyze(Path(st[-1])) if st else {"ok": False, "error": "no states.jsonl", "end": r.get("end_reason")}
        rep.update(run_dir=r["run_dir"], task=e["task"], layout=e["layout"], reuse_key=e["_key"])
        ctx.path("s7_physics", e["task_id"], f"{e['layout']}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
        res[f"{e['task_id']}/{e['layout']}"] = rep["ok"]
        if not rep["ok"]:
            ctx.review.add(f"s7.{e['task']}", "s7_physics", f"hold run not static: {json.dumps({k: rep.get(k) for k in ('bad_objects', 'bad_joints', 'robot_contacts_t0', 'error')}, ensure_ascii=False)[:400]}",
                           source="code", evidence={"run": r["run_dir"]})
    return {"ok": all(res.values()), "layouts": res}
