"""Offline judge: feed recorded hook states (states.jsonl) through the evaluate_sim_bmk judge (bmk), without Isaac.

Used for
  - early stop (sim_launch.py): once the episode's outcome can no longer change (the policy holds still and the scene
    is static), the judge is fast-forwarded on copies of the last frame up to its own end (t_max / t_hold) instead of
    simulating the idle rest of the episode: static_extend()
  - s9 null policies stand_still / declare_done judged from recorded frames (s7 hold run): null_from_states()
  - verification: replay a recorded run and compare with its result.json (verdict()).

The judge only reads WorldState frames, so replay = the online verdict as long as the frames are the same
(bmk/judge.py docstring). The bmk package comes from the bmk mirror (container: /workspace/output/evaluate_sim_bmk).
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path
from typing import Iterable, List, Optional

BMK_ROOT_DEFAULT = "/workspace/output/evaluate_sim_bmk"
STATIC_POS_M = 0.002          # static scene: no object / base moved more than this ...
STATIC_ROT_DEG = 0.5          # ... or turned more than this ...
STATIC_WINDOW_S = 1.0         # ... over the last second of frames


def bmk_path(root: Optional[str] = None) -> str:
    r = root or os.environ.get("BMKGEN_BMK_ROOT") or BMK_ROOT_DEFAULT
    if r not in sys.path:
        sys.path.insert(0, r)
    return r


def load_states(path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def make_judge(spec_path: str, bindings: dict, contract_path: str, control_hz: Optional[float], bmk_root=None):
    """the judge exactly as BmkJudgeHook.start_callback builds it (difficulty defaults = first value)"""
    bmk_path(bmk_root)
    from . import bmk_ext
    bmk_ext.register()                 # bmkgen predicates (fluid_ge ...), as the hook has them
    from bmk.composite import load_any_spec, make_judge as mk
    from bmk.contract import AssetContract
    spec = load_any_spec(spec_path)
    contract = AssetContract.load(contract_path)
    if control_hz:
        contract.control_hz = float(control_hz)
    diff = {k: v[0] for k, v in (spec.get("difficulty") or {}).items()}
    bind = {**bindings, "difficulty": {**diff, **(bindings.get("difficulty") or {})}}
    j = mk(spec, bind, contract)
    if control_hz and hasattr(j, "control_hz"):
        j.control_hz = float(control_hz)
    return j


def feed(judge, frames: Iterable[dict]) -> int:
    """step the judge on recorded frames until it is done; returns the number of frames used"""
    from bmk.state import state_from_dict
    n = 0
    for d in frames:
        n += 1
        if judge.step(state_from_dict(d)):
            break
    return n


def _rot_deg(q0, q1) -> float:
    d = min(1.0, abs(sum(a * b for a, b in zip(q0, q1))))
    return math.degrees(2 * math.acos(d))


def is_static(frames: List[dict], window_s: float = STATIC_WINDOW_S, pos_m: float = STATIC_POS_M,
              rot_deg: float = STATIC_ROT_DEG) -> bool:
    """objects, robot base and gripper centres did not move over the last window_s of frames (and the window is full)"""
    if not frames:
        return False
    t1 = frames[-1]["t"]
    win = [f for f in frames if f["t"] >= t1 - window_s - 1e-9]
    if len(win) < 2 or t1 - win[0]["t"] < window_s - 0.06:
        return False
    a, b = win[0], win[-1]
    for k, o in b["objects"].items():
        p = a["objects"].get(k)
        if p is None:
            return False
        if math.dist(p["pos"], o["pos"]) > pos_m or _rot_deg(p["quat"], o["quat"]) > rot_deg:
            return False
    ba, bb = (a.get("robot") or {}).get("base"), (b.get("robot") or {}).get("base")
    if ba and bb and (math.dist(ba[:2], bb[:2]) > pos_m or abs(((bb[2] - ba[2]) + 180) % 360 - 180) > rot_deg):
        return False
    for k, g in (b.get("grippers") or {}).items():
        g0 = (a.get("grippers") or {}).get(k) or {}
        if g.get("pos") and g0.get("pos") and math.dist(g["pos"], g0["pos"]) > pos_m:
            return False
        if bool(g.get("closed")) != bool(g0.get("closed")):
            return False
    return True


def steps_per_s(frames: List[dict], window_s: float = 5.0, default: float = 30.0) -> float:
    """control steps per sim second over the recent frames (the judge's t_max clock is control steps)"""
    if len(frames) < 2:
        return default
    t1 = frames[-1]["t"]
    win = [f for f in frames if f["t"] >= t1 - window_s and f.get("step") is not None]
    if len(win) < 2 or win[-1]["t"] - win[0]["t"] < 0.5:
        return default
    r = (win[-1]["step"] - win[0]["step"]) / (win[-1]["t"] - win[0]["t"])
    return r if r > 0 else default


def static_extend(judge, last: dict, rate: float, judge_hz: float = 20.0, max_s: float = 3600.0, step=None) -> int:
    """feed copies of the frame `last` (a static scene) with sim time advancing at judge_hz and control steps at
    `rate` per sim second until the judge ends (t_max / t_hold / its own end); returns the number of frames fed.
    step: the judge's own step function when judge.step is wrapped (sim_launch early stop)"""
    from bmk.state import state_from_dict
    step = step or judge.step
    dt = 1.0 / judge_hz
    t0, s0 = float(last["t"]), float(last.get("step") or 0)
    n = 0
    while not judge.done and n * dt < max_s:
        n += 1
        d = copy.copy(last)
        d["t"] = t0 + n * dt
        d["step"] = int(round(s0 + n * dt * rate))
        step(state_from_dict(d))
    return n


def verdict(res: Optional[dict]) -> dict:
    """the parts of a judge result that must not change with early stop / offline judging"""
    res = res or {}
    return {"success": bool(res.get("success")), "end_reason": res.get("end_reason"),
            "failure_tags": sorted(res.get("failure_tags") or []),
            "step_failure_tags": sorted(res.get("step_failure_tags") or [])}


def run_meta(hook_dir: Path) -> dict:
    return json.loads((Path(hook_dir) / "meta.json").read_text())


def replay_run(hook_dir, contract_path: str, spec_path: Optional[str] = None, bindings: Optional[dict] = None,
               until_t: Optional[float] = None, extend: bool = False, bmk_root=None) -> dict:
    """re-judge a recorded hook dir (states.jsonl + meta.json). until_t: use frames up to this sim time only;
    extend: then continue with the last frame held static (what early stop does online)"""
    hook_dir = Path(hook_dir)
    meta = run_meta(hook_dir)
    frames = load_states(hook_dir / "states.jsonl")
    if until_t is not None:
        frames = [f for f in frames if f["t"] <= until_t + 1e-9]
    j = make_judge(spec_path or meta["spec"], bindings if bindings is not None else meta.get("bindings") or {},
                   contract_path, meta.get("control_hz"), bmk_root)
    used = feed(j, frames)
    ext = 0
    if extend and not j.done and frames:
        ext = static_extend(j, frames[-1], steps_per_s(frames), float(j.spec.get("judge_hz", 20)))
    r = j.result()
    r["_replay"] = {"frames": used, "extended": ext, "until_t": until_t}
    return r


def null_from_states(frames: List[dict], policy: str, spec_path: str, bindings: dict, contract_path: str,
                     control_hz: float, bmk_root=None, t_end: Optional[float] = None) -> dict:
    """judge a null policy offline from recorded frames of a policy that holds still (s7 hold run: stand_still).
    stand_still: the recorded frames, then the last frame held static to the judge's end (the scene stays static:
    s7 checks drift < DRIFT_MM). declare_done: the same frames with the task_done claim from the first frame on
    (oracle_server's declare_done claims at its first inference, i.e. control step 0) - only when the card's answer
    schema accepts that key, as the hook's answer channel does. Frames up to t_end only."""
    if t_end is not None:
        frames = [f for f in frames if f["t"] <= t_end + 1e-9]
    if policy not in ("stand_still", "declare_done"):
        raise ValueError(f"policy {policy} needs the simulator")
    j = make_judge(spec_path, bindings, contract_path, control_hz, bmk_root)
    claim = None
    if policy == "declare_done":
        # the hook's answer channel only accepts the card's answer keys (bmk.answers.answer_schema): a claim key the
        # card does not list is dropped online (the episode then runs like stand_still), so offline too
        from bmk.answers import answer_schema
        key = "task_done"                                  # what oracle_server's declare_done writes
        if key in (answer_schema(j.spec).get("keys") or {}):
            t_claim = frames[0]["t"] if frames else 0.0
            frames = [{**f, "answers": {**(f.get("answers") or {}), key: {"value": True, "t": t_claim}}} for f in frames]
            claim = key
    used = feed(j, frames)
    ext = 0
    if not j.done and frames:
        ext = static_extend(j, frames[-1], control_hz, float(j.spec.get("judge_hz", 20)))
    r = j.result()
    r["_offline"] = {"policy": policy, "frames": used, "extended": ext, "claim": claim}
    return r
