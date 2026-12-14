"""exec doctor: repairs a reference solution whose simulator episode failed - rules first, then an LLM agent.

Why: after s8 an episode fails for a reason the plan could avoid (12-10 sr33: the milk carton taken with the top grasp
s1b had seen slip; a shake knocked out of the basket by an open finger; a marker turning out of the jaw). A person read
the run (server log, hook result, object poses), guessed the cause, changed a parameter and reran s8: 30 min - hours
per round. The doctor runs that loop, after the industry pattern (2026-12-10 survey, reports/仿真参考解混合代理调研.md):

  1. evidence (code, REFLECT-style hierarchical summary): the plan the episode ran (grasp kind / point per object),
     the executed steps (hand end point, tracking error, stalls), the judge result (end reason, checkpoint times,
     violations), how far every object moved (layout -> end), the s1b grasp tests per kind and the physics
     plausibility of the grasped assets, the neighbours of the grasp target.
  2. classify (code, deterministic monitors as in Code-as-Monitor): failure type + phase, with the facts behind it.
  3. rule repairs (code, level 0 - Genie Sim style "next candidate"): a known cause with a known fix gets it without
     the LLM (a grasp kind that failed s1b while another held -> that one; fingers stalled next to a neighbour ->
     wider finger clearance; nothing fixable in the plan -> resample the layout).
  4. agent (LLM, as RoboTwin 2.0's execution-feedback loop, but it edits a whitelist of plan knobs, never code, the
     card or the judge): diagnosis + up to `per_round` candidate patches from repair.KNOBS; code validates / clamps.
  5. verify (code): each patch is written as the layout's oracle override (artifacts/repair/oracle_overrides, read
     by the plan builder: s6 rebuilds, s8 reruns this task / layout only, `runs` episodes); accepted when the
     success rate reaches `target`. Results feed the next round; at most `rounds` rounds.

Output <out>/artifacts/exec_doctor/<task>/<layout>/{evidence.json, history.json, report.md}; the accepted patch stays
as the layout's override (reproducible: every later s6 / s8 / export reads it), a rejected one is removed again.

    python -m bmkgen.exec_doctor projects/X.yaml --task T [--layout L0] [--rounds 3] [--runs 2] [--target 1.0]
        [--no-llm] [--dry-run]           # dry-run: evidence + classification + proposals, no sim
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from bmkgen import failure_stage

REPO = Path(__file__).resolve().parents[1]
OUT_SUB = "exec_doctor"
STALL_JERR = 0.03            # rad: a jt step that ends with this tracking error did not reach its last point
MOVED_M = 0.03               # an object that moved this far before it was grasped was disturbed
NEIGHBOR_M = 0.12            # neighbours closer than this to the grasp target are "clutter"
STUCK_M = 0.01               # a segment whose hand moved less than this never left its start
IK_RESID_M = 0.05            # a straight-segment residual this large is not ordinary tracking error
IK_RESID_RE = re.compile(r"IK error ([0-9.]+) m(?:[^\n]*? over ([0-9.]+) m)?")


# ----------------------------------------------------------------------------------------------------- helpers
def _jl(p) -> Optional[dict]:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def _jsonl(p) -> List[dict]:
    out = []
    try:
        for line in Path(p).read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    return out


def _local(path: str, pmap: list) -> Path:
    """container path -> workstation path (project path_map: [[local, container], ...])"""
    for lo, ctr in pmap or []:
        if path.startswith(ctr):
            return Path(lo + path[len(ctr):])
    return Path(path)


def _r(v, n=3):
    return [round(float(x), n) for x in v] if isinstance(v, (list, tuple)) else round(float(v), n)


# ----------------------------------------------------------------------------------------------------- 1. evidence
def evidence(out: Path, pmap: list, task_id: str, layout: str) -> dict:
    art = out / "artifacts"
    summ = _jl(art / "s8_oracle" / task_id / f"{layout}_summary.json") or {}
    runs = summ.get("runs") or []
    run = next((r for r in runs if r.get("policy") == "oracle" and not r.get("success")), runs[-1] if runs else {})
    ev: dict = {"task_id": task_id, "layout": layout, "ok": summ.get("ok"),
                "runs": [{k: r.get(k) for k in ("tag", "success", "end_reason", "progress")} for r in runs]}
    ev["result"] = {k: run.get(k) for k in ("end_reason", "progress", "failure_tags", "checkpoints", "violations",
                                             "steps_used", "t_max_steps")}
    rd = _local(run.get("run_dir") or "", pmap) if run.get("run_dir") else None
    ev["run_dir"] = str(rd) if rd else None
    # the plan: what was grasped how
    plan = _jl(art / "s6_build" / task_id / f"{layout}_plan.json") or {}
    ev["plan_error"] = plan.get("error")
    ev["repair_in_plan"] = plan.get("repair")
    grasps = []
    for s in plan.get("steps") or []:
        if s.get("op") == "grasp":
            g0 = (s.get("grasps") or [{}])[0]
            grasps.append({"obj": s.get("obj"), "asset_id": s.get("asset_id"), "kind": g0.get("kind"),
                           "pos": g0.get("pos"), "approach": g0.get("approach"), "width_m": g0.get("width_m"),
                           "lie": s.get("lie"), "grip_up": s.get("grip_up"), "size": s.get("size"),
                           "in_container": bool(s.get("container")),
                           "neighbors": [{"obj": n["obj"], "dist_m": round(math.hypot(n["xy"][0] - s["xyz"][0],
                                                                                       n["xy"][1] - s["xyz"][1]), 3),
                                          "r": n["r"]} for n in s.get("neighbors") or []],
                           "kinds_available": sorted({g.get("kind") for g in s.get("grasps") or []})})
    ev["grasps"] = grasps
    # executed steps (server log): per waypoint segment the end and whether the arm got there
    segs: List[dict] = []
    planner_msgs = []
    if rd:
        for e in _jsonl(rd / "server_log.jsonl"):
            ev_ = e.get("event")
            if ev_ == "planner":
                planner_msgs.append(e.get("msg", "")[:220])
            elif ev_ == "plan":
                ev["plan_kinds"] = e.get("kinds")
            elif ev_ == "plan_error":
                ev["plan_error"] = e.get("error")
            elif ev_ in ("step", "waypoint_done"):
                key = (e.get("i"), e.get("kind"), e.get("name"))
                if not segs or segs[-1]["key"] != key:
                    segs.append({"key": key, "i": e.get("i"), "kind": e.get("kind"), "name": e.get("name"),
                                 "calls": 0, "max_jerr": 0.0, "done": False})
                sg = segs[-1]
                sg["calls"] += 1
                if e.get("jerr") is not None:
                    sg["max_jerr"] = max(sg["max_jerr"], float(e["jerr"]))
                    sg["last_jerr"] = float(e["jerr"])
                if e.get("hand_b") is not None:
                    sg.setdefault("hand_start", _r(e["hand_b"]))
                    sg["hand_end"] = _r(e["hand_b"])
                if e.get("grip") is not None:
                    sg["grip"] = e.get("grip")
                if ev_ == "waypoint_done":
                    sg["done"] = True
    for sg in segs:
        sg.pop("key", None)
        sg["stalled"] = (sg["kind"] == "jt" and not sg["done"] and sg.get("last_jerr", 0.0) > STALL_JERR)
    ev["segments"] = segs
    ev["last_segment"] = segs[-1] if segs else None
    ev["planner"] = planner_msgs[-8:]
    # objects: layout pose -> end pose (targets.json: final poses in the world frame when the hook wrote them)
    # targets.json holds the end poses in the base frame of the robot where it stood (its last drive goal): the
    # layout poses go to that frame and the horizontal distance is compared (z: the frames' heights differ)
    L = _jl(art / "s5_layout" / task_id / f"{layout}.json") or {}
    start = {Path(p["prim"]).name: p["xyz"] for p in L.get("placements") or []}
    stance, first = None, None
    for s in plan.get("steps") or []:
        if s.get("op") == "navigate" and s.get("path"):
            stance = s["path"][-1]
            first = first or stance
    stance = stance or plan.get("start")
    first = first or stance
    end = {}
    if rd:
        tj = _jl(rd / "targets.json") or {}
        end = (tj.get("objects") if isinstance(tj, dict) else None) or {}
    moved = {}
    if stance is not None:
        from .primitives import _yaw_to_base
        z_of = {}
        for name, p0 in start.items():
            p1 = end.get(name)
            if p1 is None or len(p1) < 3:
                continue
            b0 = _yaw_to_base(stance, p0)
            z_of[name] = float(p1[2]) - float(b0[2])
            # start_base / end_base: base frame at the LAST stance (where targets.json was written); start_grasp_base:
            # the layout pose in the base frame of the FIRST stance, the frame the grasp targets are planned in (12-10
            # FRC-3: the LLM compared the last-stance start with the grasp targets, 30 cm apart, and blamed a frame bug)
            moved[name] = {"start_base": _r(b0), "end_base": _r(p1[:3]),
                           "start_grasp_base": _r(_yaw_to_base(first, p0)),
                           "frames": "start_base/end_base: base at the last stance; start_grasp_base: base at the first stance (grasp)",
                           "moved_xy_m": round(math.hypot(p1[0] - b0[0], p1[1] - b0[1]), 3)}
        if z_of:                                  # frame height offset: the median z change (most objects stay)
            off = sorted(z_of.values())[len(z_of) // 2]
            for name, dz in z_of.items():
                moved[name]["dz_m"] = round(dz - off, 3)
                moved[name]["on_floor"] = bool(moved[name]["end_base"][2] < -0.2)
                moved[name]["moved_m"] = round(math.hypot(moved[name]["moved_xy_m"], dz - off), 3)
    ev["objects"] = moved
    # physics of the grasped assets
    phys = {}
    for g in grasps:
        aid = g.get("asset_id")
        d = _jl(art / "s1b_physics" / f"{aid}.json") if aid else None
        if not d:
            continue
        gh = (d.get("tests") or {}).get("grasp_hold") or {}
        tested = d.get("grasps") or []
        res = gh.get("grasps") or []
        tested = [{"kind": r.get("kind") or (tested[i] if i < len(tested) else {}).get("kind")} for i, r in enumerate(res)]
        phys[aid] = {"mass_kg": ((d.get("params") or {}).get("mass_kg") or {}).get("value"),
                     "mass_source": ((d.get("params") or {}).get("mass_kg") or {}).get("source"),
                     "density_kg_m3": d.get("density_kg_m3"), "plausibility": d.get("plausibility"),
                     "grasp_tests": [{"kind": (tested[i] if i < len(tested) else {}).get("kind"),
                                      **{k: r.get(k) for k in ("pass", "dropped", "slip_mm", "rot_deg", "close_push_mm")}}
                                     for i, r in enumerate(res)]}
    ev["physics"] = phys
    ev["overrides_now"] = (_jl(art / "repair" / "oracle_overrides" / task_id / f"{layout}.json") or {}).get("overrides")
    # the task's template, so the field notes handed to the agent are the ones this task is about
    tj = _jl(art / "s4_tasks" / "tasks.json") or []
    for d in (tj.get("tasks") or [] if isinstance(tj, dict) else tj):   # s4 writes a plain list
        if isinstance(d, dict) and d.get("task_id") == task_id:
            ev["template"] = d.get("template")
            break
    return ev


# ----------------------------------------------------------------------------------------------------- 2. classify
def fetch_recording(hook: Path, stem: str) -> Optional[Path]:
    """<stem>.bin of a hook dir, fetched from the sim host when it is not here.

    A unit's sync back leaves the recordings on the sim host (they are large and only wanted when something asks
    for them) and writes the run dir's SIM_LOCATION note. Returns None when there is no note or the copy fails."""
    f = hook / f"{stem}.bin"
    if f.exists():
        return f
    note = hook.parent.parent / "SIM_LOCATION"
    if not note.exists():
        return None
    where = note.read_text().rsplit(": ", 1)[-1].strip()
    if not where:
        return None
    try:
        subprocess.run(["rsync", "-t", "--timeout=120", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=20",
                        f"{where}/hook/{hook.name}/{stem}.bin", str(f)], check=True, capture_output=True, timeout=600)
    except (subprocess.SubprocessError, OSError):
        return None
    return f if f.exists() else None


def fluid_follow(run_dir: Optional[str]) -> Optional[dict]:
    """water vs container from the judge hook's particle record (hook/*/fluid_particles.{json,bin}, 5 Hz): how far
    the median particle moved and the share of particles that ended > 6 cm from it. None without a record."""
    if not run_dir:
        return None
    js = sorted(Path(run_dir).glob("hook/*/fluid_particles.json"))
    if not js:
        return None
    try:
        import numpy as np
        meta = json.loads(js[-1].read_text())
        n, o = int(meta["n"]), np.asarray(meta["origin"], float)
        bin_f = fetch_recording(js[-1].parent, "fluid_particles")
        if bin_f is None:
            return None
        raw = bin_f.read_bytes()
        rec = 4 + n * 6
        k = len(raw) // rec
        if k < 2:
            return None

        def frame(i):
            b = raw[i * rec:(i + 1) * rec]
            return np.frombuffer(b[4:], np.float16).reshape(n, 3).astype(float) + o
        P0, P1 = frame(0), frame(k - 1)
        m0, m1 = np.median(P0, 0), np.median(P1, 0)
        out = float((np.linalg.norm(P1[:, :2] - m1[:2], axis=1) > 0.06).mean())
        return {"water_moved_m": round(float(np.linalg.norm(m1 - m0)), 3), "scattered_end": round(out, 3),
                "frames": k}
    except Exception as e:  # noqa: BLE001 - evidence is best effort
        return {"error": f"{type(e).__name__}: {e}"[:200]}


def ik_branch_evidence(ev: dict) -> Optional[dict]:
    """keyframes on different IK branches: a clean plan whose arm never moved (bmkgen/traj_check.py)

    Signature, deterministic: the planner reported no error (every keyframe solved, the cost looked perfect), yet a
    straight segment ends about its own length short - the executor seeds each row from the row before and cannot
    cross a branch. Either the reference solution says so itself (traj_check.residual_report in the server log) or
    the hand simply did not move while the joints kept missing their target, with nothing in the way."""
    from . import traj_check as TC
    if ev.get("plan_error"):
        return None
    hits = []
    for msg in ev.get("planner") or []:
        m = IK_RESID_RE.search(msg or "")
        if not m:
            continue
        err = float(m.group(1))
        span = float(m.group(2)) if m.group(2) else None
        if err >= IK_RESID_M and (span is None or TC.branch_break(err, span)):
            hits.append({"msg": (msg or "")[:160], "err_m": err, "span_m": span})
    stuck = []
    for sg in ev.get("segments") or []:
        a, b = sg.get("hand_start"), sg.get("hand_end")
        if sg.get("done") or not a or not b or len(a) < 3 or len(b) < 3:
            continue
        moved = math.dist(list(a)[:3], list(b)[:3])
        if moved < STUCK_M and float(sg.get("last_jerr") or 0.0) > STALL_JERR:
            stuck.append({"name": sg.get("name"), "moved_m": round(moved, 4), "jerr": sg.get("last_jerr")})
    if not hits and not stuck:
        return None
    if not hits:
        # the hand can also stand still because something blocks it: only call it a branch break when nothing did
        g0 = (ev.get("grasps") or [{}])[0]
        if any(n.get("dist_m", 1.0) < NEIGHBOR_M for n in g0.get("neighbors") or []):
            return None
        if any((v.get("moved_m") or 0.0) > MOVED_M for v in (ev.get("objects") or {}).values()):
            return None
    return {"planner_hits": hits, "stuck_segments": stuck}


def classify(ev: dict) -> dict:
    """failure type + phase from the evidence (deterministic).

    Every return also carries the stage fields of bmkgen/failure_stage.py (decided_at / catchable_at /
    stage_gap): WHAT broke is only half of it, and the stage that could have refused it is where a gate
    belongs."""
    return failure_stage.annotate(_classify(ev))


def _classify(ev: dict) -> dict:
    facts: List[str] = []
    res = ev.get("result") or {}
    tags = set(res.get("failure_tags") or [])
    cps = res.get("checkpoints") or {}
    last = ev.get("last_segment") or {}
    phase = last.get("name") or last.get("kind")
    if ev.get("plan_error"):
        pe = str(ev["plan_error"])
        typ = "plan_joint_limit" if "joints at limit" in pe or "joint limit" in pe else "plan_error"
        return {"type": typ, "phase": "plan", "facts": [pe[:200]]}
    brk = ik_branch_evidence(ev)
    if brk:
        facts.append("the plan solved every keyframe but an arm never left a segment: "
                     + (f"planner {brk['planner_hits'][0]['msg']}" if brk["planner_hits"] else
                        f"segment {brk['stuck_segments'][0]['name']} moved the hand "
                        f"{brk['stuck_segments'][0]['moved_m']} m with tracking error "
                        f"{brk['stuck_segments'][0]['jerr']} rad, nothing in the way"))
        facts.append("keyframe reachable != trajectory reachable: the keyframes sit on different IK branches (a wrist "
                     "at its limit) and the executor, seeding every row from the row before, cannot cross one. Fix in "
                     "the reach model: walk the chain with bmkgen.traj_check.track_chain and drop the candidate, and "
                     "offer the hand turned 180 deg about its approach axis (traj_check.equivalent_grasps) - the same "
                     "parallel-jaw grasp on the other side of the wrist range")
        return {"type": "ik_branch_discontinuity", "phase": (last.get("name") or "plan"), "facts": facts,
                "branch": brk, "unmet": sorted(t.split(":", 1)[1] for t in tags if t.startswith("goal_unmet:")),
                "end_reason": res.get("end_reason")}
    unmet = sorted(t.split(":", 1)[1] for t in tags if t.startswith("goal_unmet:"))
    # the articulated part never moved: nothing in the grasp knobs opens a door (12-11 BMK-1, nine wasted rounds)
    if "never_opened" in tags or res.get("first_failed_step") == "opened":
        return {"type": "joint_never_moved", "phase": phase or "open",
                "facts": [f"the door never reached the judged angle (tags {sorted(tags)[:4]})"],
                "target": None, "target_moved_m": None, "failed_kinds": [], "held_kinds": [],
                "end_reason": res.get("end_reason")}
    first_fail = next((t.split(":", 1)[1] for t in tags if t.startswith("first_fail:")), None)
    all_cps = bool(cps) and all(v is not None for v in cps.values())
    if "spilled" in tags or any(u.startswith("fluid") for u in unmet):
        ff = fluid_follow(ev.get("run_dir"))
        objs = ev.get("objects") or {}
        cmove = max((v.get("moved_m") or 0.0 for v in objs.values()), default=0.0)
        facts.append(f"judge: water spilled (unmet {unmet}); container moved {cmove:.2f} m; particles {ff}")
        leak = bool(ff and ff.get("water_moved_m") is not None and cmove > 0.2 and ff["water_moved_m"] < 0.05)
        if leak:
            facts.append("the water stayed where the container started: the container's fluid colliders do not hold "
                         "it (asset: tools/fluid_prep.py walls / floor), not a motion problem")
        return {"type": "fluid_container_leak" if leak else "fluid_spill", "phase": "carry" if all_cps else
                (ev.get("last_segment") or {}).get("name"), "facts": facts, "fluid": ff, "unmet": unmet,
                "end_reason": res.get("end_reason")}
    if first_fail == "both_hands" or ("never_lifted" in tags and any("bim" in (s.get("name") or "")
                                                                     for s in ev.get("segments") or [])):
        grips = [s.get("grip") for s in ev.get("segments") or [] if s.get("kind") == "grip" and s.get("grip") is not None]
        facts.append(f"bimanual: both-hands contact never registered (first_fail {first_fail}); grip commands {grips[:6]}"
                     + ("; the grippers closed fully (-0.909): they closed on air, the hands are off the box faces"
                        if grips and min(grips) <= -0.9 else ""))
        return {"type": "bimanual_no_hold", "phase": first_fail or "bim", "facts": facts, "unmet": unmet,
                "end_reason": res.get("end_reason")}
    grasped = any(k.startswith("grasp") and v is not None for k, v in cps.items()) and "never_grasped" not in tags
    lost = any(t.startswith("lost:") for t in tags) or "dropped" in tags
    g0 = (ev.get("grasps") or [{}])[0]
    target = Path(g0.get("obj") or "").name
    tmove = (ev.get("objects") or {}).get(target, {}).get("moved_m")
    others = {k: v["moved_m"] for k, v in (ev.get("objects") or {}).items() if k != target and v.get("moved_m", 0) > MOVED_M}
    tinfo = (ev.get("objects") or {}).get(target, {})
    if tinfo.get("on_floor"):
        facts.append(f"{target} ended on the floor ({tinfo.get('end_base')})")
    stalled = [s for s in ev.get("segments") or [] if s.get("stalled")]
    for s in stalled:
        facts.append(f"segment {s['name']} stalled (tracking error {s.get('last_jerr'):.3f} rad, hand {s.get('hand_end')})")
    if others:
        facts.append(f"other objects moved: {others}")
    near = [n for n in g0.get("neighbors") or [] if n["dist_m"] < NEIGHBOR_M]
    if near:
        facts.append(f"neighbours within {NEIGHBOR_M} m of the target: {[(n['obj'], n['dist_m']) for n in near]}")
    ph = (ev.get("physics") or {}).get(g0.get("asset_id") or "", {})
    failed_kinds = sorted({t["kind"] for t in ph.get("grasp_tests") or [] if t.get("kind") and t.get("pass") is False})
    held_kinds = sorted({t["kind"] for t in ph.get("grasp_tests") or [] if t.get("kind") and t.get("pass")})
    if g0.get("kind") in failed_kinds:
        facts.append(f"the plan grasps {target} with kind {g0.get('kind')}, which failed the s1b grasp test "
                     f"(held: {held_kinds or '-'})")
    if ph.get("plausibility"):
        facts.append(f"physics plausibility flags of {g0.get('asset_id')}: {ph['plausibility']}")
    if not grasped:
        if stalled and any(s["name"] in ("descend", "approach") for s in stalled):
            typ = "descend_blocked"
        elif tmove is not None and tmove > MOVED_M:
            typ = "knocked_before_grasp"
        else:
            typ = "grasp_missed"
    elif lost:
        ph_ = (phase or "").lower()
        typ = ("slip_reorient" if "upright" in ph_ or "turn" in ph_ else
               "slip_lift" if "lift" in ph_ else
               "slip_carry" if ph_ in ("drive", "carry") or "carry" in ph_ else
               "slip_place" if ph_ in ("over_container", "down", "place") else "slip")
    elif all_cps and unmet:
        typ = "goal_unmet"
        facts.append(f"every checkpoint reached, the final predicates failed: {unmet}")
    elif res.get("end_reason") == "timeout":
        typ = "stalled_" + (phase or "unknown")
    else:
        typ = "unknown"
    return {"type": typ, "phase": phase, "target": target, "target_moved_m": tmove, "facts": facts,
            "failed_kinds": failed_kinds, "held_kinds": held_kinds, "end_reason": res.get("end_reason")}


# ----------------------------------------------------------------------------------------------------- 3. rules
# failure types the plan knobs cannot fix: the doctor reports where the fix belongs instead of trying patches
NO_KNOB_TYPES = {
    "fluid_container_leak": "asset: the container's fluid colliders leak (regenerate with tools/fluid_prep.py)",
    "joint_never_moved": "the door never opened, which no grasp knob changes. Check the asset first "
                         "(`bmkgen door-check <usd>`: grip_d 0 means there is no pull bar to hold, and "
                         "`bmkgen probe colliders <usd> --link door --named pull` shows what is there), then the "
                         "layout design at s5 (bmkgen.s5_doctor design knobs: open_deg, push_open, arm)",
}


def rule_patch(ev: dict, cls: dict, tried: List[dict]) -> Optional[dict]:
    """a deterministic fix for a known cause, or None"""
    g0 = (ev.get("grasps") or [{}])[0]
    aid = g0.get("asset_id")
    cands = []
    if g0.get("kind") in cls.get("failed_kinds", []) and cls.get("held_kinds"):
        cands.append(({"objects": {aid: {"grasp_kind": cls["held_kinds"][0]}}},
                      f"grasp kind {g0.get('kind')} failed s1b, {cls['held_kinds'][0]} held"))
    if cls["type"] in ("ik_branch_discontinuity", "bimanual_no_hold") and aid:
        cands.append(({"objects": {aid: {"grasp_flip": True}}},
                      "wrist stuck at its limit / hands never closed on the faces: the same parallel-jaw grasp with "
                      "the hand turned 180 deg about its approach axis (bmkgen/traj_check.py equivalent_grasps)"))
    if cls["type"] in ("descend_blocked", "knocked_before_grasp") and any(
            n["dist_m"] < NEIGHBOR_M for n in g0.get("neighbors") or []):
        cands.append(({"objects": {aid: {"neighbor_clear_m": 0.015}}},
                      "fingers stalled / target knocked next to a neighbour: wider open-finger clearance"))
    if cls["type"] in ("slip_reorient",) and g0.get("lie") is not None and g0.get("grip_up"):
        cands.append(({"objects": {aid: {"grip_up_m": round(float(g0["grip_up"]) * 0.5, 4)}}, "slow": True},
                      "slipped while turning upright: grasp nearer the centre (half the grip_up lever), slow pace"))
    if cls["type"] == "fluid_spill":
        cands.append(({"slow": True}, "water spilled while the container moved: slow pace on every arm segment"))
    if cls["type"].startswith("slip_") and not any("gripper_force" in json.dumps(t["patch"]) for t in tried):
        cands.append(({"gripper_force": 12.0}, "slipped in hand: stronger grip"))
    seen = [json.dumps(t["patch"], sort_keys=True) for t in tried]
    for p, why in cands:
        if json.dumps(p, sort_keys=True) not in seen:
            return {"patch": p, "why": why, "source": "rule"}
    return None


# ----------------------------------------------------------------------------------------------------- 4. agent
AGENT_SYSTEM = (
    "You repair scripted reference solutions of a mobile manipulation benchmark (AgiBot G2, 90-degree parallel "
    "gripper, Isaac Sim). You read the evidence of a failed episode, diagnose the physical cause and propose small "
    "changes of the plan knobs listed in the catalogue. You never change the task, the success rules or the code. "
    "If the knobs cannot fix it, say so (give_up) and name what code would need to change.")
AGENT_SCHEMA = {"type": "object", "properties": {
    "diagnosis": {"type": "string"},
    "code_suspect": {"type": "string"},
    "patches": {"type": "array", "items": {"type": "object", "properties": {
        "patch_json": {"type": "string"}, "why": {"type": "string"}}, "required": ["patch_json", "why"]}},
    "give_up": {"type": "boolean"}},
    "required": ["diagnosis", "code_suspect", "patches", "give_up"]}


def agent_prompt(ev: dict, cls: dict, tried: List[dict], per_round: int) -> str:
    from . import repair as RP
    slim = {k: ev.get(k) for k in ("task_id", "layout", "result", "plan_error", "grasps", "objects", "physics",
                                  "planner", "overrides_now")}
    slim["segments"] = [{k: s.get(k) for k in ("name", "kind", "calls", "max_jerr", "last_jerr", "hand_start",
                                              "hand_end", "done", "stalled", "grip")} for s in ev.get("segments") or []]
    from . import field_notes
    notes = field_notes.for_task(ev.get("template") or "")
    return ((f"Field notes, measured on earlier runs of this generator:\n{notes}\n\n" if notes else "")
            + f"Knob catalogue (patch JSON keys; objects.<asset_id>.<knob> for per-object knobs):\n"
            f"{json.dumps(RP.KNOBS, ensure_ascii=False)}\n\n"
            f"Failure classification (code): {json.dumps(cls, ensure_ascii=False)}\n\n"
            f"Evidence: {json.dumps(slim, ensure_ascii=False)[:14000]}\n\n"
            f"Already tried (patch, success rate, new failure type): "
            f"{json.dumps([{k: t.get(k) for k in ('patch', 'success_rate', 'new_type', 'source')} for t in tried], ensure_ascii=False)}\n\n"
            f"Propose at most {per_round} patches, most likely first, none already tried. patch_json is a JSON object "
            f"string of knobs, e.g. {{\"objects\": {{\"milk\": {{\"grasp_kind\": \"pinch\"}}}}, \"slow\": true}}.")


def agent_patches(ask, ev, cls, tried, per_round) -> dict:
    from . import playbook
    pb = playbook.text(playbook.family_of(ev.get("template")))     # evidence() stores it at the top level
    ans = ask(AGENT_SYSTEM, "PLAYBOOK (measured on earlier BMKs; say which measurement you override if you go "
              "against one):\n" + pb + "\n\n" + agent_prompt(ev, cls, tried, per_round), AGENT_SCHEMA) or {}
    out = []
    for p in (ans.get("patches") or [])[:per_round]:
        try:
            pj = json.loads(p.get("patch_json") or "{}")
        except ValueError:
            continue
        out.append({"patch": pj, "why": p.get("why", ""), "source": "llm"})
    return {"diagnosis": ans.get("diagnosis", ""), "code_suspect": ans.get("code_suspect", ""),
            "give_up": bool(ans.get("give_up")), "patches": out}


# ----------------------------------------------------------------------------------------------------- 5. verify
def doctor_yaml(project: Path, out: Path, task_id: str, layout: str, runs: int) -> Path:
    """<out>/doctor_<task>.yaml: the acceptance project (sim host isaac, no repair loop) on this task / layout"""
    from . import accept as AC
    src = AC.accept_yaml(out)
    p = yaml.safe_load(src.read_text()) if src.exists() else yaml.safe_load(Path(project).read_text())
    o = p.setdefault("oracle", {})
    o["pick"] = [[task_id, layout]]       # accept select's format (12-10: [layout] matched no manifest entry, nothing ran)
    o["layouts"] = [layout]
    o["runs"] = int(runs)
    o.pop("enough", None)
    p["repair"] = {"enabled": False}
    p["confirm_runs"] = False
    dst = out / f"doctor_{task_id}.yaml"
    dst.write_text("# written by bmkgen.exec_doctor\n" + yaml.safe_dump(p, sort_keys=False, allow_unicode=True))
    return dst


# failure types a knob cannot fix but another layout can (the planner cannot expand this one): rollback to the next
# candidate (Genie Sim's pattern), i.e. reject the layout and let s5 draw a replacement, then verify it in the sim
REDRAW_TYPES = ("plan_error", "plan_joint_limit")


def redraw(project: Path, out: Path, task_id: str, layout: str, log) -> dict:
    """reject task_id/layout (artifacts/repair/rejected_layouts.json), s5 draws one replacement for that task (the
    other tasks keep theirs: incremental s5), then the entry is removed again (the replacement reuses the name)"""
    rj = out / "artifacts" / "repair" / "rejected_layouts.json"
    rj.parent.mkdir(parents=True, exist_ok=True)
    prev = _jl(rj) or {}
    cur = json.loads(json.dumps(prev))
    cur.setdefault(task_id, {})[layout] = {"round": int(time.time()), "stage": "s8_oracle", "kind": "exec_doctor"}
    rj.write_text(json.dumps(cur, indent=1))
    py = str(REPO / ".venv/bin/python") if (REPO / ".venv/bin/python").exists() else sys.executable
    try:
        r = subprocess.run([py, "-m", "bmkgen.cli", "run", str(project), "--until", "s5_layout", "--force", "s5_layout",
                            "--yes"], cwd=str(REPO), capture_output=True, text=True, timeout=3600)
        rc, txt = r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        rc, txt = 124, "s5 timeout"
    finally:
        (prev.get(task_id) or {}).pop(layout, None)
        if task_id in prev and not prev[task_id]:
            prev.pop(task_id)
        rj.write_text(json.dumps(prev, indent=1))
    line = next((x for x in txt.splitlines()[::-1] if f"[s5] {task_id}:" in x), txt[-200:])
    log(f"[doctor] redraw {task_id}/{layout}: s5 -> {rc}; {line.strip()[:200]}")
    return {"rc": rc, "s5": line.strip()[:300]}


def write_override(out: Path, task_id: str, layout: str, patch: Optional[dict], meta: dict) -> None:
    f = out / "artifacts" / "repair" / "oracle_overrides" / task_id / f"{layout}.json"
    if patch is None:
        f.unlink(missing_ok=True)
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"overrides": patch, **meta}, indent=1, ensure_ascii=False))


def verify(project: Path, out: Path, task_id: str, layout: str, patch: dict, runs: int, host: str,
           slots: int, log, timeout_s: int = 5400) -> dict:
    """the patch as the layout's override -> s6 (plan) -> s8 on the sim host for this layout; success rate"""
    write_override(out, task_id, layout, patch, {"source": "exec_doctor (verifying)", "time": time.strftime("%F %T")})
    dy = doctor_yaml(project, out, task_id, layout, runs)
    env = dict(os.environ, BMKGEN_ORACLE=json.dumps({"runs": int(runs)}))
    py = str(REPO / ".venv/bin/python") if (REPO / ".venv/bin/python").exists() else sys.executable
    r6 = subprocess.run([py, "-m", "bmkgen.cli", "run", str(dy), "--until", "s6_build", "--llm", "off", "--yes"],
                        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=1800)
    log(f"[doctor] s6 -> {r6.returncode}")
    if r6.returncode != 0:
        txt = (r6.stdout or "") + (r6.stderr or "")
        up = [l for l in txt.splitlines() if "skipped:" in l or "] failed" in l]
        return {"ok": False, "success_rate": 0.0, "new_type": "upstream_failed",
                "error": "pipeline before s8: " + (" | ".join(up[-3:]) if up else txt[-400:])}
    plan = _jl(out / "artifacts" / "s6_build" / task_id / f"{layout}_plan.json") or {}
    if plan.get("error"):
        return {"ok": False, "error": "plan: " + str(plan["error"])[:400], "success_rate": 0.0, "new_type": "plan_error"}
    sf = out / "artifacts" / "s8_oracle" / task_id / f"{layout}_summary.json"
    t_start = time.time()
    r8 = subprocess.run([py, "tools/sim_batch.py", "run", str(dy), "--stages", "s8", "--tasks", task_id,
                         "--host", host, "--slots", str(slots), "--no-probe-first"],
                        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=timeout_s)
    log(f"[doctor] s8 batch -> {r8.returncode}")
    if not sf.exists() or sf.stat().st_mtime < t_start:
        txt = (r8.stdout or "") + (r8.stderr or "")
        why = next((x for x in txt.splitlines()[::-1] if "nothing to run" in x or "rror" in x), txt[-300:])
        return {"ok": False, "success_rate": 0.0, "new_type": "no_episode",
                "error": f"no new s8 result for {task_id}/{layout}: {why.strip()[:300]}"}
    summ = _jl(sf) or {}
    rs = [r for r in summ.get("runs") or [] if r.get("policy") == "oracle"]
    n_ok = sum(1 for r in rs if r.get("success"))
    return {"ok": bool(rs), "runs": len(rs), "successes": n_ok, "success_rate": (n_ok / len(rs)) if rs else 0.0,
            "end_reasons": [r.get("end_reason") for r in rs]}


# ----------------------------------------------------------------------------------------------------- loop
def run_doctor(project: Path, out: Path, pmap: list, task_id: str, layout: str, ask, rounds: int, per_round: int,
               runs: int, target: float, host: str, slots: int, dry_run: bool, log=print) -> dict:
    from . import repair as RP
    d = out / "artifacts" / OUT_SUB / task_id / layout
    d.mkdir(parents=True, exist_ok=True)
    ev = evidence(out, pmap, task_id, layout)
    cls = classify(ev)
    (d / "evidence.json").write_text(json.dumps({"evidence": ev, "classification": cls}, indent=1, ensure_ascii=False))
    log(f"[doctor] {task_id}/{layout}: {cls['type']} in {cls['phase']}; " + "; ".join(cls["facts"]))
    hist = {"task_id": task_id, "layout": layout, "classification": cls, "tried": [], "agent": [], "solved": None}
    base_ov = ev.get("overrides_now") or {}
    for rnd in range(rounds):
        if cls["type"] in REDRAW_TYPES and not hist.get("redrawn") and not dry_run:
            rd = redraw(project, out, task_id, layout, log)
            hist["redrawn"] = rd
            c = {"source": "rule", "why": f"{cls['type']}: the planner cannot expand this layout; s5 drew a replacement",
                 "patch": {"_redraw": True}, "round": rnd}
            if rd["rc"] != 0:
                c.update(ok=False, success_rate=0.0, error="s5 redraw failed: " + rd["s5"])
                hist["tried"].append(c)
                break
            vr = verify(project, out, task_id, layout, base_ov or None, runs, host, slots, log)
            c.update(vr)
            hist["tried"].append(c)
            (d / "history.json").write_text(json.dumps(hist, indent=1, ensure_ascii=False))
            log(f"[doctor] -> {vr.get('successes')}/{vr.get('runs')} ({vr.get('error') or vr.get('end_reasons')})")
            if vr.get("success_rate", 0.0) >= target:
                hist["solved"] = c
                break
            if vr.get("ok"):
                ev = evidence(out, pmap, task_id, layout)
                cls = classify(ev)
                c["new_type"] = cls["type"]
                log(f"[doctor] new layout: {cls['type']} in {cls['phase']}; " + "; ".join(cls["facts"])[:300])
            continue
        if cls["type"] in NO_KNOB_TYPES:
            log(f"[doctor] {cls['type']}: {NO_KNOB_TYPES[cls['type']]}")
            hist["give_up"] = NO_KNOB_TYPES[cls["type"]]
            break
        cands = []
        rp = rule_patch(ev, cls, hist["tried"])
        if rp:
            cands.append(rp)
        if ask is not None and len(cands) < per_round:
            ag = agent_patches(ask, ev, cls, hist["tried"], per_round - len(cands))
            hist["agent"].append({"round": rnd, **{k: ag[k] for k in ("diagnosis", "code_suspect", "give_up")}})
            log(f"[doctor] agent: {ag['diagnosis'][:300]}" + (f" | code: {ag['code_suspect'][:200]}" if ag["code_suspect"] else ""))
            cands += ag["patches"]
        if not cands:
            log("[doctor] no further candidates")
            break
        for c in cands:
            merged = RP.merge_knobs(base_ov, c["patch"])
            val, dropped = RP.validate_knobs(merged)
            c.update(patch=val, dropped=dropped, round=rnd)
            if dropped:
                log(f"[doctor] dropped knobs {dropped}")
            if not val or any(json.dumps(val, sort_keys=True) == json.dumps(t["patch"], sort_keys=True) for t in hist["tried"]):
                continue
            log(f"[doctor] try ({c['source']}) {json.dumps(val, ensure_ascii=False)}: {c['why'][:200]}")
            if dry_run:
                c.update(success_rate=None)
                hist["tried"].append(c)
                continue
            vr = verify(project, out, task_id, layout, val, runs, host, slots, log)
            c.update(vr)
            if vr.get("success_rate", 0.0) < target and vr.get("ok"):
                ev2 = evidence(out, pmap, task_id, layout)
                c["new_type"] = classify(ev2)["type"]
                ev, cls = ev2, classify(ev2)
            hist["tried"].append(c)
            (d / "history.json").write_text(json.dumps(hist, indent=1, ensure_ascii=False))
            log(f"[doctor] -> {vr.get('successes')}/{vr.get('runs')} ({vr.get('error') or vr.get('end_reasons')})")
            if vr.get("success_rate", 0.0) >= target:
                write_override(out, task_id, layout, val, {"source": f"exec_doctor ({c['source']})", "why": c["why"],
                                                          "success": f"{vr['successes']}/{vr['runs']}",
                                                          "time": time.strftime("%F %T")})
                hist["solved"] = c
                break
        if hist["solved"] or dry_run:
            break
    if not hist["solved"] and not dry_run:
        write_override(out, task_id, layout, base_ov or None, {"source": "restored by exec_doctor"})
    (d / "history.json").write_text(json.dumps(hist, indent=1, ensure_ascii=False))
    (d / "report.md").write_text(report_md(hist), encoding="utf-8")
    return hist


def report_md(h: dict) -> str:
    c = h["classification"]
    L = [f"# exec doctor {h['task_id']} / {h['layout']}", "",
         f"失败类型 **{c['type']}**（阶段 {c['phase']}，结束原因 {c.get('end_reason')}）", ""]
    L += [f"- {f}" for f in c["facts"]] + [""]
    for a in h["agent"]:
        L += [f"代理诊断（第 {a['round'] + 1} 轮）：{a['diagnosis']}", ""] + \
             ([f"需改代码：{a['code_suspect']}", ""] if a.get("code_suspect") else [])
    L += ["| 轮 | 来源 | 修改 | 理由 | 结果 |", "|---|---|---|---|---|"]
    for t in h["tried"]:
        res = "未验证" if t.get("success_rate") is None else f"{t.get('successes')}/{t.get('runs')}" + \
              (f"，之后 {t['new_type']}" if t.get("new_type") else "") + (f"，{t['error'][:80]}" if t.get("error") else "")
        L.append(f"| {t['round'] + 1} | {t['source']} | `{json.dumps(t['patch'], ensure_ascii=False)}` | {t['why'][:120]} | {res} |")
    L += ["", "结论：" + (f"已修复，修改写入 oracle_overrides（{h['solved']['source']}）" if h["solved"] else "未修复")]
    return "\n".join(L) + "\n"


DOCTOR_DEFAULTS = {"enabled": True, "rounds": 2, "per_round": 2, "runs": 2, "target": 1.0, "max_tasks": 6, "llm": True}


def make_ask(proj: dict, out: Path, log=print):
    """the project's LLM as ask(system, prompt, schema) -> dict, or None (rules only) when it cannot be set up"""
    try:
        from .llm import LLM, settings
        ls = settings(proj.get("llm") or {})
        llm = LLM(out / "artifacts" / OUT_SUB / "llm_cache", enabled=True, model=ls["model"], effort=ls.get("effort", "high"),
                  backend=ls["backend"], oauth_token_file=ls.get("oauth_token_file", ""),
                  fallback_models=ls["fallback_models"], gcp=(proj.get("llm") or {}).get("gcp"), openai=ls.get("openai"),
                  **{k: ls[k] for k in ("max_concurrent", "call_timeout_s", "attempts", "hedge_s", "thinking") if k in ls})
    except Exception as e:  # noqa: BLE001 - the rule layer still runs
        log(f"[doctor] no LLM ({type(e).__name__}: {e}): rule repairs only")
        return None
    return lambda s, p, sch: llm.ask(s, p, schema=sch, tag="exec_doctor", max_tokens=16000)


def failed_tasks(out: Path, since: Optional[float] = None, flaky: Optional[dict] = None) -> Dict[str, str]:
    """{task: first failed layout} for tasks whose oracle ran (s8 summaries, written after `since`) and never passed.

    A task whose every failed layout is flaky (s8 reliability: some episodes of the layout passed, some did not) is
    left out and collected in `flaky` instead. The doctor searches for a patch that makes the reference solution
    work; when the same plan on the same scene already works some of the time, there is nothing for a patch to
    change, and the search is the most expensive thing the pipeline does."""
    res = {}
    root = out / "artifacts" / "s8_oracle"
    for d in sorted(p for p in root.glob("*") if p.is_dir()) if root.exists() else []:
        sums = sorted(d.glob("L*_summary.json"))
        rows = []
        for f in sums:
            s = _jl(f) or {}
            if since is not None and f.stat().st_mtime < since:
                continue
            rows.append((f.name.split("_summary")[0], bool(s.get("ok")), s))
        if rows and not any(ok for _, ok, _ in rows) and any(s.get("runs") for _, _, s in rows):
            ran = [(lay, s) for lay, ok, s in rows if s.get("runs")]
            if ran and all((s.get("reliability") or {}).get("flaky") for _, s in ran):
                if flaky is not None:
                    flaky[d.name] = {lay: s["reliability"] for lay, s in ran}
                continue
            res[d.name] = rows[0][0]
    return res


def doctor_failed(project: Path, host: str, slots: int, cfg: Optional[dict] = None, since: Optional[float] = None,
                  log=print) -> dict:
    """the accept step: the doctor on every task of this acceptance whose reference solution failed every layout
    (rules first, then the project's LLM; a patch is kept only when the simulator verifies it)"""
    from . import sitecfg
    from .pipeline import to_local
    c = dict(DOCTOR_DEFAULTS, **(cfg or {}))
    proj = yaml.safe_load(Path(project).read_text())
    exp = sitecfg.expand_project(copy.deepcopy(proj))
    pmap = exp.get("path_map") or []
    out = Path(to_local(exp["out"], pmap))
    flaky: dict = {}
    todo = failed_tasks(out, since, flaky)
    for t, lays in flaky.items():
        log(f"[doctor] {t}: not doctored, the reference solution is flaky "
            + ", ".join(f"{lay} {r['ok']}/{r['ran']}" for lay, r in lays.items())
            + " - the same plan on the same scene, so there is no patch to find")
    if not todo:
        log("[doctor] no task failed every layout" + (f" ({len(flaky)} flaky)" if flaky else ""))
        return {t: {"flaky": lays} for t, lays in flaky.items()}
    if len(todo) > int(c["max_tasks"]):
        log(f"[doctor] {len(todo)} failed tasks, doctoring the first {c['max_tasks']} (accept.doctor.max_tasks)")
    ask = make_ask(proj, out, log) if c.get("llm") else None
    res = {}
    for t, lay in list(todo.items())[:int(c["max_tasks"])]:
        try:
            h = run_doctor(Path(project), out, pmap, t, lay, ask, int(c["rounds"]), int(c["per_round"]), int(c["runs"]),
                           float(c["target"]), host, slots, False, log=log)
            res[t] = {"layout": lay, "type": h["classification"]["type"], "solved": h["solved"]}
        except Exception as e:  # noqa: BLE001 - one task's doctor must not stop the others
            log(f"[doctor] {t}/{lay}: {type(e).__name__}: {e}")
            res[t] = {"layout": lay, "error": f"{type(e).__name__}: {e}"[:300]}
    log("[doctor] " + "; ".join(f"{t} {v.get('type', 'error')} -> {'fixed' if v.get('solved') else 'not fixed'}"
                                for t, v in res.items()))
    for t, lays in flaky.items():
        res.setdefault(t, {"flaky": lays})
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bmkgen.exec_doctor", description=__doc__.split("\n")[0])
    ap.add_argument("project")
    ap.add_argument("--task", required=True)
    ap.add_argument("--layout", default="L0")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--per-round", type=int, default=2)
    ap.add_argument("--runs", type=int, default=2, help="oracle episodes per verification")
    ap.add_argument("--target", type=float, default=1.0, help="success rate that accepts a patch")
    ap.add_argument("--host", default="gpu8b")
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--no-llm", action="store_true", help="rule repairs only")
    ap.add_argument("--dry-run", action="store_true", help="evidence, classification and proposals; no simulation")
    a = ap.parse_args(argv)
    from . import sitecfg
    from .pipeline import to_local
    pp = Path(a.project).resolve()
    proj = yaml.safe_load(pp.read_text())
    exp = sitecfg.expand_project(copy.deepcopy(proj))
    pmap = exp.get("path_map") or []
    out = Path(to_local(exp["out"], pmap))
    pmap_l = pmap                     # expanded path_map: [[local, container], ...]
    ask = None if a.no_llm else make_ask(proj, out)
    h = run_doctor(pp, out, pmap_l, a.task, a.layout, ask, a.rounds, a.per_round, a.runs, a.target, a.host, a.slots,
                   a.dry_run)
    print(report_md(h))
    return 0 if h["solved"] else 1


if __name__ == "__main__":
    sys.exit(main())
