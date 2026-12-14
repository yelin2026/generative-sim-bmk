"""s5 doctor: an agent that diagnoses a task s5 cannot lay out and tests config fixes on small s5 probes.

Why: a task that comes up short in s5 (12-07 PLC-1: 0 of 1500 draws, 1112 posture + 319 carry rejections) cost a
person 30 min - several hours per round: read the rejection counts / BMKGEN_S5_DIAG lines, guess the cause, change
the project yaml, rerun s5. The doctor runs that loop:

  1. evidence (code): the task's s5 summary, the plan-check failures of the DIAG log clustered by message (numbers
     masked, "best x m < y" clearances summarised), failing vs passing stances, the task spec, the scene surfaces,
     the SHORT_HINTS table, and the knob catalogue below with the current values.
  2. propose (LLM, the project's llm settings): a diagnosis, code suspects (what config cannot fix) and up to
     `per_round` experiments, each a small patch of catalogue knobs.
  3. validate (code): unknown knobs are dropped, values clamped to the catalogue ranges, surfaces must exist.
  4. probe (code): each experiment (and one unpatched baseline) runs s5 only, for this task only
     (BMKGEN_S5_TASKS), on a copy of the project's s0-s4 artifacts, n_try = probe_n, verify off, in parallel.
  5. the probe results go back to step 2; stop when a patch reaches `target` layouts or after `rounds` rounds.

Nothing is written to the project: the result is <out>/artifacts/s5_doctor/<task>/ with report.md, best_patch.json
(the yaml change to make by hand) and history.json. Quality knobs (robot.posture thresholds) are only tested when
--allow-quality is given, and the report marks them: they make the reference motion less human-like.

    python -m bmkgen.s5_doctor projects/nine_cart_plc1.yaml --task plc1_cart_to_shelf [--src <out dir>]
        [--rounds 3] [--per-round 3] [--probe-n 150] [--target 2] [--allow-quality]

--sweep is the same probe machinery without the LLM: a grid over the named layout knobs (or `auto`), thinned to
--sweep-max, probed in parallel, reported as a table of the feasible set. Use it when the knobs are numeric and the
question is WHERE in the range the task works -- that is most short s5 runs, and it is what hand-tuning actually does.

    python -m bmkgen.s5_doctor projects/dfm_table/dt_pants.yaml --task bmk2_fold_pants --sweep auto --verify --probe-n 60
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional

import yaml

REPO = Path(__file__).resolve().parents[1]

# knob catalogue: where, type, range, s5 default, what it does. Only these can be patched.
LAYOUT_KNOBS = {
    "place_reach_max_m": {"type": "float", "lo": 0.60, "hi": 1.00, "default": 0.74,
                          "about": "place onto a shelf layer: max goal distance from the base centre"},
    "shelf_grasp_reach_max_m": {"type": "float", "lo": 0.60, "hi": 1.00, "default": None,
                                "about": "shelf front grasp: max grasp distance from the base centre"},
    "shelf_close_stance": {"type": "bool", "default": False,
                           "about": "shelf place: stand close to the shelf (level hand reaches deeper)"},
    "irm_bearing_max_deg": {"type": "float", "lo": 20.0, "hi": 90.0, "default": 55.0,
                            "about": "grasp / place target bearing from the base heading (IRM stances)"},
    "irm_midline_w": {"type": "float", "lo": 0.0, "hi": 2.0, "default": 0.0,
                      "about": "IRM penalty for targets near the robot midline (0 = off)"},
    "door_handle_x": {"type": "range", "lo": 0.5, "hi": 1.0, "default": [0.82, 0.94],
                      "about": "fridge door handle window ahead of the base (m)"},
    "door_handle_y": {"type": "range", "lo": -0.5, "hi": 0.0, "default": [-0.32, -0.24],
                      "about": "fridge door handle window to the right of the base (m)"},
    # deformable tabletop tasks (bmkgen/cap_tasks.py _s_cloth_put / _s_cloth_flat). The cloth and its container share
    # one shallow strip on a table the base cannot get close to, so these four trade the cloth's reach against the
    # container's room; hand-tuning them took the afternoon of 12-11 and is exactly this doctor's loop.
    "cloth_fwd_max": {"type": "float", "lo": 0.55, "hi": 0.75, "default": 0.62,
                      "about": "cloth centre: furthest ahead of the base (its grasp is a top-down pinch)"},
    "cloth_fold_fwd": {"type": "range", "lo": 0.44, "hi": 0.76, "default": [0.48, 0.70],
                       "about": "fold: band for the cloth centre ahead of the stance. Pushing it out buys the room "
                                "cloth_fold_over_m needs at the near edge, and costs reach at the far pinch."},
    "cloth_fold_hold_n": {"type": "int", "lo": 3, "hi": 16, "default": 3,
                          "about": "fold: steps standing still at the release pose with the jaws shut, before they "
                                   "open. The pin servo lags the hand by ~2.5 cm (12-13 cloth_fold_check), and the "
                                   "fold is decided by where the corner is when released, so this buys placement "
                                   "accuracy. It costs episode seconds, nothing else."},
    "cloth_fold_over_m": {"type": "float", "lo": 0.01, "hi": 0.06, "default": 0.01,
                          "about": "fold: how far past the near corner the far one is laid, against the springback "
                                   "of the released layer. It costs table in front: the placer keeps the cloth this "
                                   "much further from the near edge, so raising it can empty the zone."},
    "cloth_lat": {"type": "range", "lo": -0.30, "hi": 0.30, "default": [-0.06, 0.06],
                  "about": "cloth centre: band to the left of the stance (right arm; far left stops converging)"},
    "cont_fwd_max": {"type": "float", "lo": 0.50, "hi": 0.80, "default": 0.70,
                     "about": "container centre: furthest ahead of the base (capped by the reach at its rim)"},
    "cont_lat": {"type": "range", "lo": -0.70, "hi": -0.10, "default": [-0.50, -0.25],
                 "about": "container centre: band to the right of the stance, clear of the cloth"},
    "plan_attempts_max": {"type": "int", "lo": 1, "hi": 11, "default": 8,
                          "about": "plan-check re-plan attempts per draw (yaw profiles / wider paths)"},
    "plan_carry_replans_max": {"type": "int", "lo": 0, "hi": 10, "default": 3,
                               "about": "re-plans after a carry clearance failure"},
}
# design knobs: the layout decisions a person makes by hand, judged in seconds by the s5 plan check. Deltas are
# applied to the task bind (pose / goal); the rest replace a bind value, except "arm", which is the robot's.
DESIGN_KNOBS = {
    "arm": {"type": "enum", "choices": ["left", "right"],
            "about": "planning arm. Work the door with the arm on the hinge side: the far arm has to reach across "
                     "the body (0.22 m past the midline on 12-11, over the posture limit)"},
    "open_deg": {"type": "float", "lo": 20.0, "hi": 110.0,
                 "about": "how far the door is opened. A rigid handle arc past ~60 deg has no feasible stance on "
                          "the G2; a narrower opening needs the item to go in nearer the free edge"},
    "pull_deg": {"type": "float", "lo": 10.0, "hi": 60.0,
                 "about": "with push_open: how far the handle pull opens the door before the fingertips push it "
                          "the rest of the way. Too small and the hand does not fit in the gap"},
    "push_open": {"type": "bool", "about": "true: short handle pull then a fingertip push (lets the robot stand "
                                           "closer); false: swing the door by the handle all the way"},
    "side_grasp": {"type": "bool", "about": "true: level side grasp (needed when the cavity is too low for a hand "
                                            "above the item, but it shoves a free-standing item over); "
                                            "false: top grasp"},
    "judge_open_deg": {"type": "float", "lo": 20.0, "hi": 90.0, "about": "angle the card counts as opened"},
    "art_dx": {"type": "float", "lo": -0.3, "hi": 0.3, "about": "move the container along world x (m)"},
    "art_dy": {"type": "float", "lo": -0.3, "hi": 0.3, "about": "move the container along world y (m)"},
    "art_dyaw": {"type": "float", "lo": -45.0, "hi": 45.0, "about": "turn the container (deg)"},
    "obj_dx": {"type": "float", "lo": -0.5, "hi": 0.5, "about": "move the item along world x (m): keep it off the "
                                                                "door sweep and within reach of the load stance"},
    "obj_dy": {"type": "float", "lo": -0.4, "hi": 0.4, "about": "move the item along world y (m)"},
    "goal_dx": {"type": "float", "lo": -0.15, "hi": 0.15, "about": "move the goal inside the cavity, across (m)"},
    "goal_dy": {"type": "float", "lo": -0.15, "hi": 0.15,
                "about": "move the goal deeper (-) or nearer the mouth (+) (m): the cavity centre is often out of "
                         "reach, so the goal belongs near the mouth"},
}
TASK_KEYS = ("src", "dst")                 # capability task surfaces (must be scene surfaces)
POSTURE_NUM = ("elbow_up_m", "head_above_shoulder_m", "over_head_slack_m", "behind_x_m", "cross_m",
               "elbow_flip_m", "elbow_flip_deg", "jump_rad")   # robot.posture overrides (quality knobs), x0.5-2
OUT_SUB = "s5_doctor"
RSYNC_EXCLUDE = ("runs", "accept", "batches", "eval_package*", "videos", "bmk_report", "sim_logs", "superseded*",
                 "artifacts/s5_layout", "artifacts/s6_*", "artifacts/s7_*", "artifacts/s8_*", "artifacts/s9_*",
                 "artifacts/s1[01]_*", "artifacts/s5_doctor", "llm_cache")

SYSTEM = """You are the layout doctor of a robot benchmark generator. Stage s5 samples layouts (object poses, robot
start / stance) for a task and checks each with a host replica of the oracle planner (IK, human-like posture,
scene clearance along every drive / carry, reach). A task came up short. From the evidence:
 - say what fails and why (cite the counts / clearances / stances),
 - list what config cannot fix (code_suspects: a planner rule, a template limitation, an asset problem),
 - propose experiments: each a small patch (1-2 knobs) testing ONE hypothesis, only knobs from the catalogue,
   values inside their ranges; a task patch may change src / dst to a scene surface by its exact name.
Do not repeat a patch that was already probed. Reach for the design knobs first - which arm, how far the door
opens, pulled or pushed, where the container / item / goal sit - because they are what usually decides a layout;
layout knobs only widen a limit, and posture knobs make the motion less human-like and are only allowed when the
catalogue lists them. Answer with JSON only."""


SCHEMA = {"type": "object", "required": ["diagnosis", "code_suspects", "experiments"],
          "properties": {
              "diagnosis": {"type": "string"},
              "code_suspects": {"type": "array", "items": {"type": "string"}},
              "experiments": {"type": "array", "items": {
                  "type": "object", "required": ["name", "why", "patch"],
                  "properties": {"name": {"type": "string"}, "why": {"type": "string"},
                                 "patch": {"type": "string",
                                           "description": 'JSON object {"design": {knob: value}, "layout": {...}, '
                                                          '"task": {...}, "posture": {...}} with catalogue knobs '
                                                          'only'}}}}}}


def _patch_obj(p) -> dict:
    """the experiment patch: a JSON string (the schema keeps it a string: free-form objects in a response schema are
    refused by Gemini) or already a dict"""
    if isinstance(p, dict):
        return p
    try:
        v = json.loads(p or "{}")
    except (TypeError, ValueError):
        return {}
    return v if isinstance(v, dict) else {}


# ------------------------------------------------------------------ evidence
_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")
_BEST = re.compile(r"best (-?[\d.]+|-?inf) m < (-?[\d.]+)")


def _mask(s: str) -> str:
    return _NUM.sub("#", s or "")


def diag_evidence(lines: List[dict], top: int = 8) -> dict:
    """plan-check failures clustered by masked message; best-clearance stats; failing vs passing stances"""
    clusters: Dict[tuple, dict] = {}
    rep = Counter()
    ok = 0
    st_ok, st_bad = [], []
    for d in lines:
        if d.get("ok"):
            ok += 1
            if d.get("stance"):
                st_ok.append(d["stance"])
        elif d.get("stance"):
            st_bad.append(d["stance"])
        if d.get("ok"):
            continue
        k = (d.get("kind") or "other", _mask(d.get("error", ""))[:160])
        c = clusters.setdefault(k, {"kind": k[0], "message": k[1], "n": 0, "example": d.get("error", "")[:200],
                                    "best_m": []})
        c["n"] += 1
        m = _BEST.search(d.get("error", ""))
        if m and m.group(1) not in ("inf", "-inf"):
            c["best_m"].append(float(m.group(1)))
            c["need_m"] = float(m.group(2))
        for kind, err in d.get("replans") or []:
            rep[(kind, _mask(err)[:120])] += 1
    out = []
    for c in sorted(clusters.values(), key=lambda c: -c["n"])[:top]:
        b = sorted(c.pop("best_m"))
        if b:
            c["best_clearance_m"] = {"n": len(b), "min": b[0], "median": b[len(b) // 2], "max": b[-1]}
        out.append(c)
    return {"checked": len(lines), "passed": ok, "failures": out,
            "replans": [{"kind": k, "message": m, "n": n} for (k, m), n in rep.most_common(5)],
            "stances_passed": st_ok[:10], "stances_failed_sample": st_bad[:: max(1, len(st_bad) // 15)][:15]}


def scene_surfaces(src_out: Path) -> List[dict]:
    p = src_out / "artifacts" / "s2_scene" / "scene_meta.json"
    if not p.exists():
        return []
    out = []
    for s in json.loads(p.read_text()).get("surfaces") or []:
        poly = s.get("polygon") or []
        if not poly:
            continue
        xs, ys = [q[0] for q in poly], [q[1] for q in poly]
        out.append({"name": s["name"], "kind": s.get("kind"), "top_z": round(float(s.get("top_z", 0)), 2),
                    "center": [round((min(xs) + max(xs)) / 2, 2), round((min(ys) + max(ys)) / 2, 2)],
                    "size": [round(max(xs) - min(xs), 2), round(max(ys) - min(ys), 2)]})
    return out


def task_spec(src_out: Path, task: str) -> dict:
    p = src_out / "artifacts" / "s4_tasks" / "tasks.json"
    if p.exists():
        for d in json.loads(p.read_text()):
            if d.get("task_id") == task:
                return {k: d[k] for k in ("task_id", "template", "bindings", "skills", "requires_mobile") if k in d}
    return {}


def knob_catalogue(proj: dict, task: str, allow_quality: bool, keep_task: bool = False) -> dict:
    lay = proj.get("layout") or {}
    cat = {"layout": {k: {**v, "current": lay.get(k, v["default"])} for k, v in LAYOUT_KNOBS.items()}}
    cap = _cap_task(proj, task)
    if cap is not None and not keep_task:   # task knobs change the BMK itself (instruction / card): marked in the report
        cat["task"] = {k: {"type": "surface", "current": cap.get(k)} for k in TASK_KEYS}
        for k, v in (cap.get("bind") or {}).items():       # boolean template options (bind.lie, ...)
            if isinstance(v, bool):
                cat["task"][f"bind.{k}"] = {"type": "bool", "current": v}
    if cap is not None and not keep_task:
        b = cap.get("bind") or {}
        cur = {"arm": (proj.get("robot") or {}).get("arm"), "open_deg": b.get("open_deg"),
               "pull_deg": b.get("pull_deg"), "push_open": b.get("push_open"), "side_grasp": b.get("side_grasp"),
               "judge_open_deg": b.get("judge_open_deg")}
        cat["design"] = {k: {**v, **({"current": cur[k]} if k in cur else {"current": 0.0})}
                         for k, v in DESIGN_KNOBS.items()
                         if k not in ("open_deg", "pull_deg", "push_open", "side_grasp", "judge_open_deg")
                         or b.get("pose") is not None}
    if allow_quality:
        from . import posture
        cur = posture.rules_for(str((proj.get("robot") or {}).get("id") or "g2"),
                                (proj.get("robot") or {}).get("posture") if isinstance((proj.get("robot") or {}).get("posture"), dict) else None)
        cat["posture"] = {k: {"type": "float", "current": cur.get(k), "lo": round(cur[k] * 0.5, 3) if cur[k] >= 0 else round(cur[k] * 2, 3),
                              "hi": round(cur[k] * 2, 3) if cur[k] >= 0 else round(cur[k] * 0.5, 3), "quality": True}
                          for k in POSTURE_NUM if isinstance(cur.get(k), (int, float))}
    return cat


def _cap_task(proj: dict, task: str) -> Optional[dict]:
    for c in ((proj.get("tasks") or {}).get("capability") or []):
        if c.get("id") == task:
            return c
    return None


# ------------------------------------------------------------------ validate / apply
def validate(patch: dict, cat: dict, surfaces: List[str]) -> tuple:
    """(clean patch, [dropped reasons]) - only catalogue knobs, values clamped"""
    clean, dropped = {}, []
    for sec, kv in (patch or {}).items():
        if not isinstance(kv, dict):
            dropped.append(f"{sec}: not a mapping")
            continue
        if sec not in cat:
            dropped.append(f"{sec}: section not allowed")
            continue
        for k, v in kv.items():
            spec = cat[sec].get(k)
            if spec is None:
                dropped.append(f"{sec}.{k}: not in the catalogue")
                continue
            t = spec["type"]
            try:
                if t == "bool":
                    v = bool(v)
                elif t in ("float", "int"):
                    v = float(v)
                    v = min(max(v, spec["lo"]), spec["hi"])
                    v = int(round(v)) if t == "int" else round(v, 4)
                elif t == "range":
                    a, b = sorted(float(x) for x in v)
                    a, b = (min(max(x, spec["lo"]), spec["hi"]) for x in (a, b))
                    if b - a < 0.02:
                        raise ValueError("range narrower than 2 cm")
                    v = [round(a, 3), round(b, 3)]
                elif t == "surface":
                    if v not in surfaces:
                        raise ValueError(f"no surface {v!r}")
                elif t == "enum":
                    if v not in spec["choices"]:
                        raise ValueError(f"{v!r} not in {spec['choices']}")
            except (TypeError, ValueError) as e:
                dropped.append(f"{sec}.{k}={v!r}: {e}")
                continue
            clean.setdefault(sec, {})[k] = v
    return clean, dropped


def apply_patch(proj: dict, task: str, patch: dict) -> dict:
    p = copy.deepcopy(proj)
    if patch.get("layout"):
        p["layout"] = {**(p.get("layout") or {}), **patch["layout"]}
    if patch.get("task"):
        cap = _cap_task(p, task)
        if cap is None:
            raise ValueError(f"{task}: not a capability task (task patches need one)")
        for k, v in patch["task"].items():
            if k.startswith("bind."):
                cap.setdefault("bind", {})[k[5:]] = v
            else:
                cap[k] = v
    if patch.get("design"):
        d = dict(patch["design"])
        if "arm" in d:
            p.setdefault("robot", {})["arm"] = d.pop("arm")
        cap = _cap_task(p, task)
        if cap is None and d:
            raise ValueError(f"{task}: design patches need a capability task")
        if cap is not None:
            b = cap.setdefault("bind", {})
            for k in ("open_deg", "pull_deg", "push_open", "side_grasp", "judge_open_deg"):
                if k in d:
                    b[k] = d.pop(k)
            pose = b.setdefault("pose", {}) if ("art_dx" in d or "art_dy" in d or "art_dyaw" in d
                                                or "obj_dx" in d or "obj_dy" in d) else b.get("pose") or {}
            for key, (dx, dy, dyaw) in (("art", ("art_dx", "art_dy", "art_dyaw")), ("obj", ("obj_dx", "obj_dy", None))):
                if not any(x in d for x in (dx, dy) + ((dyaw,) if dyaw else ())):
                    continue
                v = list(pose.get(key) or [0.0, 0.0, 0.0])
                v = (v + [0.0, 0.0, 0.0])[:3]
                v[0] = round(float(v[0]) + float(d.pop(dx, 0.0)), 4)
                v[1] = round(float(v[1]) + float(d.pop(dy, 0.0)), 4)
                if dyaw:
                    v[2] = round(float(v[2]) + float(d.pop(dyaw, 0.0)), 2)
                pose[key] = v
            if "goal_dx" in d or "goal_dy" in d:
                inner = b.setdefault("inner", {})
                g = list(inner.get("goal") or [0.0, 0.0])
                inner["goal"] = [round(float(g[0]) + float(d.pop("goal_dx", 0.0)), 4),
                                 round(float(g[1]) + float(d.pop("goal_dy", 0.0)), 4)]
    if patch.get("posture"):
        rob = p.setdefault("robot", {})
        rob["posture"] = {**(rob.get("posture") if isinstance(rob.get("posture"), dict) else {}), **patch["posture"]}
    return p


def patch_key(patch: dict) -> str:
    return json.dumps(patch, sort_keys=True)


# ------------------------------------------------------------------ probe
def probe(proj: dict, proj_path: Path, src_out: Path, task: str, patch: dict, run_dir: Path, probe_n: int,
          target: int, timeout_s: int = 2400, python: str = sys.executable, workers: int = 0,
          verify: bool = False) -> dict:
    """s5 only, this task only, on a copy of src_out's s0-s4 artifacts with the patch applied

    verify: keep the genie plan check on, and with it the project's hosts. A probe without it only measures whether
    the SAMPLER can place the objects, which is the wrong question for a task whose draws all place fine and then
    fail the arm (12-11 dt_cloth_in: the probes' baseline took 4 layouts from 3 draws while the real s5 run, verify
    on, took 0 from 25). Slower -- every draw costs a genie plan -- so probe_n belongs in the tens, not hundreds."""
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    cmd = ["rsync", "-a"] + [f"--exclude={e}" for e in RSYNC_EXCLUDE] + [f"{src_out}/", f"{run_dir}/"]
    subprocess.run(cmd, check=True)
    p = apply_patch(proj, task, patch)
    p["out"] = str(run_dir)
    lay = dict(p.get("layout") or {})
    lay.update(n_try=probe_n, n_try_irm=probe_n, give_up_any=0, per_task=target, min_layouts=1)
    if not verify:
        lay.update(host="local", verify_host="local", verify_expand=False)
    if workers:                              # probes run side by side: share the CPUs
        lay["workers"] = workers
    p["layout"] = lay
    y = run_dir / "probe.yaml"
    y.write_text(yaml.safe_dump(p, allow_unicode=True, sort_keys=False))
    # design knobs other than arm edit the capability bind, which s5 only sees through s4's tasks.json
    redo_s4 = patch.get("task") or (set((patch.get("design") or {}).keys()) - {"arm"})
    stages = ["s4_tasks", "s5_layout"] if redo_s4 else ["s5_layout"]
    env = {**os.environ, "BMKGEN_S5_TASKS": task, "BMKGEN_S5_DIAG": str(run_dir / "diag.jsonl")}
    t0 = time.time()
    try:
        r = subprocess.run([python, "-m", "bmkgen.cli", "run", str(y), "--only", *stages, "--force", *stages,
                            "--llm", "off", "--yes"], cwd=str(REPO), env=env, timeout=timeout_s,
                           stdout=open(run_dir / "probe.log", "w"), stderr=subprocess.STDOUT)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    wall = round(time.time() - t0, 1)
    sp = run_dir / "artifacts" / "s5_layout" / "summary.json"
    res = {"patch": patch, "wall_s": wall, "rc": rc}
    if sp.exists():
        t = json.loads(sp.read_text())["tasks"].get(task) or {}
        rej = {k: v for k, v in (t.get("rejected") or {}).items() if not k.startswith("any:")}
        res.update(accepted=t.get("accepted", 0), tries=t.get("tries", 0),
                   rejected=dict(sorted(rej.items(), key=lambda kv: -kv[1])[:8]))
    else:
        res.update(accepted=0, tries=0, error=_tail(run_dir / "probe.log"))
    dp = run_dir / "diag.jsonl"
    if dp.exists():
        res["diag"] = diag_evidence([json.loads(l) for l in dp.read_text().splitlines() if l.strip()], top=4)
    return res


def _tail(p: Path, n: int = 15) -> str:
    try:
        return "\n".join(p.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def score(r: dict) -> tuple:
    return (r.get("accepted", 0), -(r.get("tries") or 10 ** 6))


# ------------------------------------------------------------------ knob sweep (no LLM)
def grid_values(spec: dict, n: int) -> list:
    """n values of one catalogue knob across its range, the current value always among them.

    A `range` knob slides its window at the current width instead of widening it: the window's width is the task's
    tolerance and the sweep is about WHERE it sits (12-13 dt_pants: cloth_fold_fwd [0.48,0.70] -> [0.52,0.72] was the
    whole fix)."""
    t, cur = spec.get("type"), spec.get("current", spec.get("default"))
    if t == "bool":
        return [False, True]
    if t == "float":
        lo, hi = float(spec["lo"]), float(spec["hi"])
        vals = [round(lo + (hi - lo) * i / (n - 1), 4) for i in range(n)] if n > 1 else []
    elif t == "range":
        lo, hi = float(spec["lo"]), float(spec["hi"])
        cw = list(cur if isinstance(cur, (list, tuple)) else (spec.get("default") or [lo, hi]))
        w = float(cw[1]) - float(cw[0])
        vals = ([[round(x, 4), round(x + w, 4)] for x in
                 (lo + (hi - w - lo) * i / (n - 1) for i in range(n))] if n > 1 and hi - w > lo else [])
    else:
        return [cur]
    if cur is not None and cur not in vals:
        vals.append(list(cur) if isinstance(cur, (list, tuple)) else cur)
    return vals


def auto_knobs(proj: dict, task: str, cat: dict) -> List[str]:
    """the layout knobs worth sweeping for this task: those whose name shares a word with the task's template, plus
    whatever the project already sets (someone was tuning them)"""
    cap = _cap_task(proj, task) or {}
    toks = [t for t in re.split(r"[^a-z0-9]+", str(cap.get("template") or "").lower()) if len(t) >= 4]
    lay_cat = cat.get("layout") or {}
    names = [k for k, v in lay_cat.items() if v.get("type") in ("float", "range", "bool") and any(t in k for t in toks)]
    for k in (proj.get("layout") or {}):
        if k in lay_cat and k not in names and lay_cat[k].get("type") in ("float", "range", "bool"):
            names.append(k)
    return names


def sweep_combos(cat: dict, knobs: List[str], points: int, limit: int) -> List[dict]:
    """the grid as patches: the current point first, then the full grid, or a seeded sample of it when it is bigger
    than `limit`.

    Not an even stride: the product's fast axes have periods that divide any round stride, so striding 144 combos
    down to 12 froze two of the four knobs at one value (caught 12-13 on dt_pants). A seeded sample is deterministic
    and varies every axis."""
    import itertools
    import random
    axes = [(k, grid_values((cat.get("layout") or {})[k], points)) for k in knobs]
    axes = [(k, v) for k, v in axes if v]
    names = [k for k, _ in axes]
    cur = {k: (cat.get("layout") or {})[k].get("current", (cat.get("layout") or {})[k].get("default")) for k in names}
    rows = [dict(zip(names, c)) for c in itertools.product(*[v for _, v in axes])]
    if limit and len(rows) > limit:
        idx = sorted(random.Random(0).sample(range(len(rows)), limit))
        rows = [rows[i] for i in idx]
    out, seen = [], set()
    for r in [cur] + rows:
        k = json.dumps(r, sort_keys=True, default=str)
        if k not in seen:
            seen.add(k)
            out.append({"layout": r})
    return out[:max(limit, 1) + 1] if limit else out


def sweep_md(res: dict) -> str:
    out = [f"# s5 knob sweep: {res['task']}", "",
           f"knobs: {', '.join(res['knobs'])}  |  {len(res['probes'])} probes  |  target {res['target']} layouts", ""]
    out.append("| accepted | tries | wall s | " + " | ".join(res["knobs"]) + " | top rejection |")
    out.append("|---:|---:|---:|" + "---|" * len(res["knobs"]) + "---|")
    for r in sorted(res["probes"], key=score, reverse=True):
        lay = (r.get("patch") or {}).get("layout") or {}
        rej = next(iter((r.get("rejected") or {}).items()), ("", 0))
        out.append(f"| {r.get('accepted', 0)} | {r.get('tries', 0)} | {r.get('wall_s')} | "
                   + " | ".join(str(lay.get(k, "-")) for k in res["knobs"])
                   + f" | {rej[0]} {rej[1] or ''} |")
    out += ["", f"feasible (>= {res['target']}): {len(res['feasible'])} of {len(res['probes'])}"]
    if res.get("best"):
        out += ["", "best patch:", "```json", json.dumps(res["best"]["patch"], indent=1, ensure_ascii=False), "```"]
    return "\n".join(out)


def run_sweep(proj: dict, task: str, cat: dict, knobs: List[str], probe_fn: Callable, out_dir: Path,
              points: int = 3, limit: int = 12, target: int = 2, workers: int = 0, log=print) -> dict:
    """probe a grid of knob values in parallel and report the feasible set. No LLM: when s5 comes up short on a task
    whose knobs are numeric, the answer is usually a place in the range, and finding it by hand costs an afternoon
    (12-11 dt_cloth_in) or seven s5 runs plus a hand-written sweep (12-13 dt_pants, 34 s each)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    combos = sweep_combos(cat, knobs, points, limit)
    log(f"[sweep] {task}: {len(combos)} probes over {', '.join(knobs)}")
    probes = []
    with ThreadPoolExecutor(max_workers=workers or min(8, len(combos) or 1)) as ex:
        futs = [(i, c, ex.submit(probe_fn, c, out_dir / f"probe_{i:02d}")) for i, c in enumerate(combos)]
        for i, c, f in futs:
            try:
                r = {**f.result(), "name": f"p{i:02d}"}
            except Exception as ex2:  # noqa: BLE001 - one bad probe must not lose the rest
                r = {"patch": c, "name": f"p{i:02d}", "accepted": 0, "tries": 0, "error": f"{type(ex2).__name__}: {ex2}"}
            probes.append(r)
            log(f"[sweep]   {r['name']}: {r.get('accepted', 0)}/{r.get('tries', 0)} in {r.get('wall_s')} s "
                f"{(r.get('patch') or {}).get('layout')}")
    feasible = [r for r in probes if r.get("accepted", 0) >= target]
    best = max(probes, key=score, default=None)
    res = {"task": task, "knobs": knobs, "target": target, "probes": probes, "feasible": feasible,
           "best": best if best and best.get("accepted", 0) > 0 else None,
           "solved": bool(feasible)}
    (out_dir / "sweep.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    (out_dir / "sweep.md").write_text(sweep_md(res))
    if res["best"]:
        (out_dir / "best_patch.json").write_text(json.dumps(res["best"]["patch"], indent=1, ensure_ascii=False))
    return res


# ------------------------------------------------------------------ the loop
def run_doctor(proj: dict, proj_path: Path, src_out: Path, task: str, ask: Callable, probe_fn: Callable,
               out_dir: Path, rounds: int = 3, per_round: int = 3, target: int = 2, allow_quality: bool = False,
               baseline: Optional[dict] = None, log=print, keep_task: bool = False) -> dict:
    """ask(system, prompt, schema) -> dict | None; probe_fn(patch, run_dir) -> result dict"""
    out_dir.mkdir(parents=True, exist_ok=True)
    surfaces = scene_surfaces(src_out)
    cat = knob_catalogue(proj, task, allow_quality, keep_task)
    from .stages import s5_layout as S5
    ev = {"task": task, "task_spec": task_spec(src_out, task), "surfaces": surfaces,
          "short_hints": [{"reason": a, "hint": b} for a, b in S5.SHORT_HINTS], "knobs": cat}
    sp = src_out / "artifacts" / "s5_layout" / "summary.json"
    if sp.exists():
        ev["s5_summary"] = (json.loads(sp.read_text())["tasks"].get(task) or {})
    hist: List[dict] = []
    tried = set()
    diagnoses = []
    with ThreadPoolExecutor(max_workers=per_round + 1) as ex:
        base_f = None
        if baseline is None:
            base_f = ex.submit(probe_fn, {}, out_dir / "probe_baseline")
            tried.add(patch_key({}))
        else:
            hist.append({"round": 0, "name": "baseline", **baseline})
        diag_lines = _diag_lines(src_out, task)
        if diag_lines:
            ev["plan_failures"] = diag_evidence(diag_lines)
        for rnd in range(1, rounds + 1):
            from . import field_notes, playbook   # both priors: the playbook's rules and the measured notes
            notes = field_notes.for_task((ev.get("task_spec") or {}).get("template") or "")
            pb = playbook.text(playbook.family_of((ev.get("task_spec") or {}).get("template")))
            prompt = ("PLAYBOOK (measured on earlier BMKs; say which measurement you override if you go against "
                      "one):\n" + pb + "\n\n"
                      + (f"Field notes, measured on earlier runs of this generator:\n{notes}\n\n" if notes else "")
                      + json.dumps({"evidence": ev, "probed": hist, "per_round": per_round,
                                    "task_changes_allowed": "task" in cat,
                                    "goal": f"at least {target} accepted layouts in a probe"}, ensure_ascii=False,
                                   default=str))
            ans = ask(SYSTEM, prompt, SCHEMA) or {}
            diagnoses.append({"round": rnd, "diagnosis": ans.get("diagnosis"),
                              "code_suspects": ans.get("code_suspects") or []})
            log(f"[doctor] round {rnd}: {str(ans.get('diagnosis'))[:300]}")
            futs, skipped = [], []
            for i, e in enumerate((ans.get("experiments") or [])[:per_round]):
                patch, dropped = validate(_patch_obj(e.get("patch")), cat, [s["name"] for s in surfaces])
                name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(e.get("name") or f"exp{i}"))[:40]
                if not patch or patch_key(patch) in tried:
                    skipped.append({"round": rnd, "name": name, "why": e.get("why"), "patch": patch,
                                    "skipped": "empty or already probed", "dropped": dropped})
                    continue
                tried.add(patch_key(patch))
                futs.append((name, e.get("why"), dropped, ex.submit(probe_fn, patch, out_dir / f"probe_r{rnd}_{name}")))
            if base_f is not None:
                hist.append({"round": 0, "name": "baseline", **base_f.result()})
                base_f = None
            hist += skipped
            for name, why, dropped, f in futs:
                r = f.result()
                hist.append({"round": rnd, "name": name, "why": why, "dropped": dropped, **r})
                log(f"[doctor]   {name}: {r.get('accepted')}/{r.get('tries')} in {r.get('wall_s')} s {r.get('patch')}")
            (out_dir / "history.json").write_text(json.dumps({"diagnoses": diagnoses, "probes": hist}, indent=1,
                                                             ensure_ascii=False, default=str))
            if not futs:
                break
            if any(h.get("accepted", 0) >= target and h.get("patch") for h in hist):
                break
    probes = [h for h in hist if "accepted" in h]
    base = next((h for h in probes if h["name"] == "baseline"), None)
    best = max((h for h in probes if h.get("patch") and h.get("accepted", 0) > 0), key=score, default=None)
    res = {"task": task, "baseline": base, "best": best, "diagnoses": diagnoses, "probes": probes,
           "solved": bool(best and best.get("accepted", 0) >= target and score(best) > score(base or {})),
           "quality_patch": bool(best and best.get("patch", {}).get("posture")),
           "task_patch": bool(best and best.get("patch", {}).get("task"))}
    if res["solved"]:
        (out_dir / "best_patch.json").write_text(json.dumps(best["patch"], indent=1, ensure_ascii=False))
    (out_dir / "report.md").write_text(report_md(res))
    return res


def _diag_lines(src_out: Path, task: str) -> List[dict]:
    """earlier DIAG lines of this task (BMKGEN_S5_DIAG files next to / inside the out dir)"""
    out = []
    for p in list(src_out.glob("*.jsonl")) + list(src_out.parent.glob(f"*{src_out.name.split('__')[0]}*.jsonl")):
        for l in p.read_text(errors="replace").splitlines():
            try:
                d = json.loads(l)
            except ValueError:
                continue
            if d.get("task") == task:
                out.append(d)
    return out


def report_md(res: dict) -> str:
    L = [f"# s5 doctor: {res['task']}", ""]
    b, best = res.get("baseline") or {}, res.get("best") or {}
    L.append(f"- baseline: {b.get('accepted', '?')}/{b.get('tries', '?')} accepted ({b.get('wall_s', '?')} s)")
    if best:
        L.append(f"- best: {best.get('name')} {best.get('accepted')}/{best.get('tries')} ({best.get('wall_s')} s), "
                 f"patch `{json.dumps(best.get('patch'), ensure_ascii=False)}`")
    L.append(f"- solved: {res['solved']}" + (" (posture thresholds relaxed: less human-like motion)"
                                             if res.get("quality_patch") else "")
             + (" (task definition changed: update the instruction / card, it is another BMK)"
                if res.get("task_patch") else ""))
    L += ["", "## diagnoses"]
    for d in res["diagnoses"]:
        L.append(f"- round {d['round']}: {d.get('diagnosis')}")
        for c in d.get("code_suspects") or []:
            L.append(f"  - code: {c}")
    L += ["", "## probes", "", "| round | name | accepted / tries | wall s | patch | top rejections |",
          "|---|---|---|---|---|---|"]
    for h in res["probes"]:
        top = ", ".join(f"{k} {v}" for k, v in list((h.get("rejected") or {}).items())[:3])
        L.append(f"| {h['round']} | {h['name']} | {h.get('accepted')}/{h.get('tries')} | {h.get('wall_s')} | "
                 f"`{json.dumps(h.get('patch') or {}, ensure_ascii=False)}` | {top} |")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ cli
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bmkgen.s5_doctor", description=__doc__.split("\n")[0])
    ap.add_argument("project")
    ap.add_argument("--task", required=True)
    ap.add_argument("--src", help="out dir with the s0-s4 artifacts (default: the project out)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--per-round", type=int, default=3)
    ap.add_argument("--probe-n", type=int, default=150)
    ap.add_argument("--target", type=int, default=2)
    ap.add_argument("--allow-quality", action="store_true", help="also test robot.posture threshold patches")
    ap.add_argument("--keep-task", action="store_true", help="no task patches (src / dst / bind): the BMK stays the same")
    ap.add_argument("--timeout", type=int, default=2400, help="per probe (s)")
    ap.add_argument("--workers", type=int, default=0, help="s5 sampling processes per probe (0 = s5 default)")
    ap.add_argument("--verify", action="store_true", help="probe with the genie plan check on (use a small --probe-n): "
                                                        "for a task whose draws place fine and fail the arm")
    ap.add_argument("--sweep", help="grid-sweep these layout knobs instead of asking the LLM (comma list, or 'auto' "
                                    "for the ones this task's template exposes plus the ones the project already sets)")
    ap.add_argument("--sweep-points", type=int, default=3, help="values per knob")
    ap.add_argument("--sweep-max", type=int, default=12, help="most probes in one sweep (the grid is thinned evenly)")
    a = ap.parse_args(argv)
    from .llm import LLM, settings
    from .pipeline import to_local
    pp = Path(a.project).resolve()
    proj = yaml.safe_load(pp.read_text())
    from . import sitecfg
    src = Path(a.src) if a.src else Path(to_local(sitecfg.expand_project(copy.deepcopy(proj))["out"],
                                                 proj.get("path_map") or []))
    out_dir = src / "artifacts" / OUT_SUB / a.task
    if a.sweep:
        cat = knob_catalogue(proj, a.task, a.allow_quality, keep_task=True)
        knobs = (auto_knobs(proj, a.task, cat) if a.sweep == "auto"
                 else [k.strip() for k in a.sweep.split(",") if k.strip()])
        bad = [k for k in knobs if k not in (cat.get("layout") or {})]
        if bad or not knobs:
            print(f"[sweep] unknown or empty knobs: {bad or 'none given'}; catalogue: "
                  f"{', '.join(sorted(cat.get('layout') or {}))}")
            return 2
        pf = lambda patch, d: probe(proj, pp, src, a.task, patch, d, a.probe_n, a.target, a.timeout,
                                    workers=a.workers, verify=a.verify)
        r = run_sweep(proj, a.task, cat, knobs, pf, out_dir, a.sweep_points, a.sweep_max, a.target, log=print)
        print(sweep_md(r))
        print(f"[sweep] {out_dir}")
        return 0 if r["solved"] else 1
    ls = settings(proj.get("llm") or {})
    llm = LLM(out_dir / "llm_cache", enabled=True, model=ls["model"], effort=ls.get("effort", "high"),
              backend=ls["backend"], oauth_token_file=ls.get("oauth_token_file", ""),
              fallback_models=ls["fallback_models"], gcp=(proj.get("llm") or {}).get("gcp"), openai=ls.get("openai"),
              **{k: ls[k] for k in ("max_concurrent", "call_timeout_s", "attempts", "hedge_s", "thinking") if k in ls})
    ask = lambda s, p, sch: llm.ask(s, p, schema=sch, tag="s5_doctor", max_tokens=16000)
    probe_fn = lambda patch, d: probe(proj, pp, src, a.task, patch, d, a.probe_n, a.target, a.timeout,
                                       workers=a.workers, verify=a.verify)
    res = run_doctor(proj, pp, src, a.task, ask, probe_fn, out_dir, a.rounds, a.per_round, a.target,
                     a.allow_quality, keep_task=a.keep_task)
    print(report_md(res))
    print(f"[doctor] {out_dir}")
    return 0 if res["solved"] else 1


if __name__ == "__main__":
    sys.exit(main())
