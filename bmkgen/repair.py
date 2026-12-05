"""Failure-repair loop (ASPIRE-style: execute -> feedback -> refine, with code as the judge).

After a verifying stage (s7 physics, s8 oracle, s9 judge) the pipeline calls `collect(ctx, stage)`; every failed
(task, layout) becomes a FailureRecord with its evidence. `plan_repairs` turns them into actions:

  resample_layout   s7 not static / robot-scene contact / s8 IK failure -> the layout is rejected and s5 draws a
                    replacement (artifacts/repair/rejected_layouts.json, read by s5 and by every later stage)
  oracle_params     s8 episode failed but the plan existed -> the LLM proposes bounded parameter overrides
                    (grasp offset, carry pose, approach height, gripper force, per-step durations) from the evidence;
                    code clamps them to PARAM_BOUNDS and s8 reruns that layout with the overrides
                    (artifacts/repair/oracle_overrides/<task>/<layout>.json, read by primitives.build_plan)
  judge_review      s9 disagreement (oracle success but card says fail, or a null policy succeeds) -> a blocking
                    review item with both run ids; never auto-"fixed" (the card or the oracle could be wrong)
  drop_task         a task that loses all layouts after MAX_ROUNDS -> dropped with the reason list

`run_loop` reruns the earliest affected stage up to MAX_ROUNDS times. Everything is logged in
artifacts/repair/history.json so a person can see what was changed and why.
"""
from __future__ import annotations

import dataclasses as dc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

MAX_ROUNDS = 3
PARAM_BOUNDS = {                     # allowed oracle overrides and their ranges (code clamps any LLM proposal)
    "grasp_offset_m": [(-0.03, 0.03)] * 3,        # added to the grasp point in the object frame
    "approach_height_m": (0.02, 0.15),
    "pre_grasp_back_m": (0.05, 0.20),
    "carry_up_m": (0.10, 0.35),
    "carry_back_m": (0.05, 0.30),
    "lift_m": (0.05, 0.20),
    "gripper_force": (2.0, 15.0),
    "step_scale": (0.5, 2.0),                     # duration multiplier of every arm segment
    "door_open_deg": (60.0, 95.0),
    "stance_shift_m": [(-0.10, 0.10)] * 2,        # base stance offset in the stance frame (x forward, y left)
}
RESAMPLE_REASONS = ("not_static", "robot_contact_t0", "ik_failed", "plan_error", "no_result_physics")


@dc.dataclass
class FailureRecord:
    stage: str
    task_id: str
    layout: str
    kind: str                      # not_static | robot_contact_t0 | ik_failed | plan_error | episode_failed | judge_mismatch
    evidence: dict
    run_dir: str = ""


def _jl(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def collect(ctx, stage: str) -> List[FailureRecord]:
    out: List[FailureRecord] = []
    art = ctx.art
    if stage == "s7_physics":
        for f in sorted((art / "s7_physics").glob("*/*.json")):
            r = _jl(f) or {}
            if r.get("ok") is False:
                kind = "robot_contact_t0" if r.get("robot_contacts_t0") else ("not_static" if r.get("bad_objects") or r.get("bad_joints") else "no_result_physics")
                out.append(FailureRecord(stage, f.parent.name, f.stem, kind, {k: r.get(k) for k in ("bad_objects", "bad_joints", "robot_contacts_t0", "error")}))
    elif stage == "s8_oracle":
        ik = _jl(art / "s8_oracle" / "ik_check.json") or {}
        for key, r in (ik.items() if isinstance(ik, dict) else []):
            if isinstance(r, dict) and r.get("ok") is False and "/" in key:
                tid, lay = key.rsplit("/", 1)
                out.append(FailureRecord(stage, tid, lay, "ik_failed", {"error": r.get("error"), "step": r.get("step")}))
        for f in sorted((art / "s8_oracle").glob("*/*_summary.json")):
            r = _jl(f) or {}
            if r.get("ok") is False:
                lay = f.name[: -len("_summary.json")]
                runs = r.get("runs") or []
                last = runs[-1] if runs else {}
                out.append(FailureRecord(stage, f.parent.name, lay, "plan_error" if r.get("plan_error") else "episode_failed",
                                         {"end_reason": last.get("end_reason"), "failure_tags": last.get("failure_tags"),
                                          "checkpoints": last.get("checkpoints"), "steps": last.get("steps_used"),
                                          "plan_error": r.get("plan_error")}, last.get("run_dir", "")))
    elif stage == "s9_judge":
        rep = _jl(art / "s9_judge" / "report.json") or {}
        for tid, r in rep.items():
            if isinstance(r, dict) and r.get("ok") is False:
                out.append(FailureRecord(stage, tid, r.get("layout", "*"), "judge_mismatch", {k: r.get(k) for k in ("oracle", "null_policies", "error")}))
    return out


# ----------------------------------------------------------------------------- actions
def _clamp(v, b):
    if isinstance(b, list):
        return [min(max(float(x), lo), hi) for x, (lo, hi) in zip(v, b)]
    lo, hi = b
    return min(max(float(v), lo), hi)


PARAM_SCHEMA = {"type": "object", "properties": {
    "diagnosis": {"type": "string"},
    "overrides": {"type": "object", "properties": {k: ({"type": "array", "items": {"type": "number"}} if isinstance(b, list) else {"type": "number"})
                                                   for k, b in PARAM_BOUNDS.items()}, "additionalProperties": False},
    "give_up": {"type": "boolean"}}, "required": ["diagnosis", "overrides", "give_up"], "additionalProperties": False}


def propose_oracle_params(ctx, fr: FailureRecord, previous: dict) -> Optional[dict]:
    """LLM proposes bounded overrides from the run evidence; code clamps; None = no proposal"""
    plan = _jl(ctx.art / "s6_build" / fr.task_id / f"{fr.layout}_plan.json") or {}
    steps = [{k: s.get(k) for k in ("prim", "kind", "target", "note") if k in s} for s in (plan.get("steps") or [])][:40]
    prompt = (
        "A scripted reference solution for a mobile manipulation robot (Agibot G2, 90d parallel gripper) failed in "
        "simulation. Diagnose the likely cause from the evidence and propose parameter overrides for the next attempt. "
        f"Only these parameters exist, with these bounds: {json.dumps(PARAM_BOUNDS)}. Previous overrides: "
        f"{json.dumps(previous)}. If the failure cannot be fixed by these parameters (e.g. the object is out of reach "
        "or the layout is wrong), set give_up=true.\n\n"
        f"Task {fr.task_id}, layout {fr.layout}.\nEvidence: {json.dumps(fr.evidence, ensure_ascii=False)[:3000]}\n"
        f"Plan steps: {json.dumps(steps, ensure_ascii=False)[:4000]}")
    ans = ctx.llm.ask("You debug robot reference solutions. Answer with JSON only.", prompt, schema=PARAM_SCHEMA,
                      tag=f"repair_{fr.task_id[:40]}_{fr.layout}")
    if not ans or ans.get("give_up"):
        return None
    ov = {}
    for k, v in (ans.get("overrides") or {}).items():
        if k in PARAM_BOUNDS:
            try:
                ov[k] = _clamp(v, PARAM_BOUNDS[k])
            except (TypeError, ValueError):
                continue
    return {"overrides": ov, "diagnosis": ans.get("diagnosis", "")} if ov else None


def plan_repairs(ctx, failures: List[FailureRecord], round_no: int) -> Dict[str, list]:
    acts = {"resample_layout": [], "oracle_params": [], "judge_review": [], "drop_task": []}
    rej_p = ctx.art / "repair" / "rejected_layouts.json"
    rejected = _jl(rej_p) or {}
    for fr in failures:
        if fr.kind in RESAMPLE_REASONS:
            rejected.setdefault(fr.task_id, {})[fr.layout] = {"stage": fr.stage, "kind": fr.kind, "round": round_no,
                                                              "evidence": fr.evidence}
            acts["resample_layout"].append(fr)
        elif fr.kind == "episode_failed":
            op = ctx.art / "repair" / "oracle_overrides" / fr.task_id / f"{fr.layout}.json"
            prev = (_jl(op) or {}).get("overrides", {})
            prop = propose_oracle_params(ctx, fr, prev)
            if prop is None or round_no >= MAX_ROUNDS:
                rejected.setdefault(fr.task_id, {})[fr.layout] = {"stage": fr.stage, "kind": "oracle_unfixable",
                                                                  "round": round_no, "evidence": fr.evidence}
                acts["resample_layout"].append(fr)
            else:
                op.parent.mkdir(parents=True, exist_ok=True)
                op.write_text(json.dumps({**prop, "round": round_no, "source": "llm (clamped by code)"}, indent=1, ensure_ascii=False))
                acts["oracle_params"].append(fr)
        elif fr.kind == "judge_mismatch":
            ctx.review.add(f"repair.judge.{fr.task_id}", "s9_judge", "judge self-check disagrees with the runs: check the card "
                           "and the oracle by hand", proposed=fr.evidence, source="code", blocking=True)
            acts["judge_review"].append(fr)
    rej_p.parent.mkdir(parents=True, exist_ok=True)
    rej_p.write_text(json.dumps(rejected, indent=1, ensure_ascii=False))
    hist_p = ctx.art / "repair" / "history.json"
    hist = _jl(hist_p) or []
    hist.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "round": round_no,
                 "actions": {k: [f"{f.task_id}/{f.layout}:{f.kind}" for f in v] for k, v in acts.items()}})
    hist_p.write_text(json.dumps(hist, indent=1, ensure_ascii=False))
    return acts


def pending_rejections(art) -> Dict[str, Dict[str, dict]]:
    """rejected_layouts.json minus the rejections s5 already replaced (artifacts/s5_layout/summary.json
    applied_rejections): s5 gives the new draw the rejected layout's name, so filtering every rejected name (as
    sim_batch did) never ran the replacement (12-05 GRS-3: L2/L4/L6/L7 redrawn, skipped by two batches)"""
    from pathlib import Path as _P
    art = _P(art)
    rej = _jl(art / "repair" / "rejected_layouts.json") or {}
    applied = set((_jl(art / "s5_layout" / "summary.json") or {}).get("applied_rejections") or [])
    out: Dict[str, Dict[str, dict]] = {}
    for tid, lays in rej.items():
        for lname, info in (lays or {}).items():
            i = info if isinstance(info, dict) else {"kind": str(info)}
            if f"{tid}/{lname}/{i.get('round')}/{i.get('stage')}/{i.get('kind')}" not in applied:
                out.setdefault(tid, {})[lname] = info
    return out


def rejected_layouts(ctx) -> Dict[str, Dict[str, dict]]:
    """for s5 (skip + resample) and every later stage (filter)"""
    return _jl(ctx.art / "repair" / "rejected_layouts.json") or {}


def oracle_overrides(ctx, task_id: str, layout: str) -> dict:
    """for primitives.build_plan / s8: the clamped overrides of the last repair round, {} if none"""
    return (_jl(ctx.art / "repair" / "oracle_overrides" / task_id / f"{layout}.json") or {}).get("overrides", {})


def rerun_from(acts: Dict[str, list]) -> Optional[str]:
    """earliest stage to rerun after the repair actions"""
    if acts["resample_layout"]:
        return "s5_layout"
    if acts["oracle_params"]:
        return "s8_oracle"
    return None
