"""s1b_physics: 物理参数估计与仿真验证
Input : s1 AssetMeta (category, size, collider, grasps, joints, container), robot card (gripper), rules
Output: artifacts/s1b_physics/<id>.json  {params: {mass_kg, static/dynamic friction, restitution, angular damping,
                                           hinge friction, ...} each with source + bounds, tests: {...}, calibrated: bool}
        artifacts/s1b_physics/<id>/physics.usda  thin override layer the later stages use instead of s1's values
        artifacts/s1b_physics/<id>.meta.json     copy of the s1 AssetMeta with the final numbers, usd -> physics.usda
                                                 (s4 / s5 / s6 load this one when it exists)
Per parameter: provided (asset physics) -> code estimate -> LLM estimate -> combine -> verify in simulation -> calibrate
  estimate (code)  : mass = solid volume x density(category) (s1), friction / restitution from the material table
                     (rules.FRICTION_BY_MATERIAL), wheeled containers: rolling approximation (rules.CART_*), hinge
                     friction >= rules.MIN_HINGE_STATIC_FRICTION_NM
  estimate (LLM)   : typical real-world mass, material, friction pair, restitution (door: opening force at the handle)
                     for this object type and size (JSON schema + short rationale, renders of s1 attached); code checks
                     plausibility (rules.PHYS_DENSITY_RANGE on the solid volume, PHYS_MU_RANGE, PHYS_RESTITUTION_RANGE)
  combine          : provided / human > code and LLM agree within rules.PHYS_AGREE_FACTOR (mean) > code + review item
  verify (Isaac)   : bmkgen/physics_tests.py, one isolated scene per test, tests chosen by what the object is used for:
     settle      - drop 1 cm on a table: comes to rest, no jitter, no penetration (every object)
     incline     - tilt the support until it slides: slide angle consistent with the set static friction
     grasp_hold  - robot gripper (G2 90d, rules.GRIPPER_FORCE_DEFAULT) closes on the best top and side grasp, lifts
                   10 cm, holds 3 s, shakes: slip < 5 mm, rotation < 5 deg (graspable objects)
     carry       - base-like acceleration 1 m/s^2 while held: no drop
     place_roll  - release 3 cm above a flat and a 1 deg tilted table: displacement < 2 cm within 2 s (round / small)
     door_force  - articulated: handle force that opens 60 deg in 3 s within 5-40 N; the closed door does not drift
                   > 1 deg in 2 s with the support tilted 1 deg
     push        - wheeled container: breakaway force at the handle < 60 N, reaches 0.5 m/s, no tipping
  calibrate        : a failing test adjusts the responsible parameter inside its bounds (friction up for slip,
                     hinge friction up for drift, floor friction / mass down for a cart that does not move) and
                     reruns the test; max rules.PHYS_CALIB_ROUNDS rounds; unresolved -> review item (blocking for
                     objects a task uses)
Ranges + solver (2026-11-28, bmkgen/phys_ranges.py):
  values  : the code estimate is s1's material-vote estimate (AssetMeta.phys: the LLM only classified material /
            structure / fill, code computed mass and friction); the old direct numeric LLM question is off by default
            (physics.llm_numeric: true brings it back as a second opinion)
  ranges  : every parameter gets params[k]["range"] = [lo, hi] around its final value (phys_ranges.range_for: the
            s1 estimate's spread; provided values: the material's relative spread; cart: rolling-approximation bounds).
            In Isaac, the tests in rules.PHYS_RANGE_TESTS are rerun at the lower and the upper corner; a failing corner
            is pulled halfway to the nominal value (rules.PHYS_RANGE_NARROW_ROUNDS), then fixed to the nominal value
            with a review item. s8 (physics extremes) and s10 (variant sampling) read these ranges.
  solver  : solver class (small_rigid / large_rigid / wheeled_container / articulated, phys_ranges.solver_class) ->
            rules.SOLVER_BY_CLASS iterations, CCD, max depenetration velocity, contact / rest offset; written into the
            card ("solver"), the physics.usda layer (hence every genie task scene that payloads it) and the test scenes
  rate    : the Isaac tests run at the project's genie physics rate (genie_task.robot_cfg physics_step, 60 Hz for the
            G2m tasks; was a fixed 120 Hz) and record the base mode (free_base for a mobile robot); articulated assets
            get the warm-up hold test (joints must not move > rules.PHYS_WARMUP_JOINT_DEG while settling free on a
            table: the microwave 32.7 deg incident)
Notes: needs_isaac is False on purpose: estimation (LLM, Gemini on the host) runs here, then the stage hops into the
Isaac container by itself for the tests (isaac.cmd -m bmkgen.physics_tests job.json, one Kit start for all assets;
the calibration loop runs inside). Project section `physics`: {sim: true, gpu_free_mb, gpu_wait_s, gripper_force}.
Reuses the ideas of evaluate_sim_bmk kosmo/physics (BMK1: grasp_test, place_test, g2_gripper_test, cart_test,
microwave_test).
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, Optional

from .. import geom, rules
from .. import provided as _provided_mod
from .. import phys_ranges as PR
from .. import physics_tests as PT
from ..schema import AssetMeta, RobotCard

needs_isaac = False
USES_LLM = True
PROJECT_KEYS: list = ["physics", "robot", "assets"]
PROVIDED = (("asset", "physics"),)   # bmkgen/provided.py
CODE_DEPS: list = ["physics_tests.py", "geom.py", "phys_ranges.py"]

TRUSTED = ("provided", "human")      # sources that are not re-estimated (bounds fixed: a failure goes to review)
MAX_GRASP_TRIALS = 6                 # across kinds; see GRASP_TRIALS_PER_KIND
GRASP_TRIALS_PER_KIND = 3            # 12-12: one trial per kind declared a bowl ungraspable on the luck of which rim
                                     # sector scored highest. A rim's sectors all score 0.8 and differ only in wall
                                     # thickness, and thickness decides everything: the pot's 8.6 mm sector shoved it
                                     # 16 mm while closing (limit 10), thinner ones hold. Each extra trial costs ~6 s;
                                     # each wrong "ungraspable" cost a four-minute pipeline round.
LLM_SYSTEM = ("You estimate physical parameters of everyday objects for a robot physics simulator (PhysX). Give typical "
              "real-world values for the object shown (orthographic grey renders, same scale) with the given size. "
              "Friction is against a typical wooden / laminate table top. Answer only with the JSON object.")
LLM_SCHEMA = {"type": "object", "properties": {
    "mass_kg": {"type": "number", "description": "typical real mass of the whole object incl. contents"},
    "material": {"type": "string", "description": "material of the outer surface a gripper / table touches"},
    "static_friction": {"type": "number"},
    "dynamic_friction": {"type": "number"},
    "restitution": {"type": "number", "description": "coefficient of restitution on a table, 0..1"},
    "door_open_force_n": {"type": "number", "description": "articulated only: force at the handle that starts opening "
                                                           "the door / lid (0 if not articulated)"},
    "rationale": {"type": "string", "description": "one or two sentences"}},
    "required": ["mass_kg", "material", "static_friction", "dynamic_friction", "restitution", "rationale"]}


def provided(ctx) -> bool:
    return False


def meta_path(art: Path, f) -> Path:
    """loader hook for later stages: the s1b copy of an AssetMeta when it exists, else the s1 file itself.
    `f` is artifacts/s1_annotate/<id>.json (or an asset id)."""
    aid = Path(f).stem if str(f).endswith(".json") else str(f)
    p = Path(art) / "s1b_physics" / f"{aid}.meta.json"
    return p if p.exists() else (Path(f) if str(f).endswith(".json") else Path(art) / "s1_annotate" / f"{aid}.json")


# ----------------------------------------------------------------------------- run
def run(ctx) -> dict:
    cfg = ctx.p.raw.get("physics") or {}
    card = _card(ctx)
    rig = _rig(ctx, card, cfg)
    rig["solver"] = PR.solver_settings("robot")
    used = _task_assets(ctx)
    res = {"ok": True, "assets": {}, "failed": [], "review": []}
    entries, metas, given = {}, {}, {}
    for a in ctx.p.assets:
        aid = a["id"]
        f = ctx.art / "s1_annotate" / f"{aid}.json"
        if not f.exists():
            res["failed"].append(aid)
            ctx.review.add(f"s1b.{aid}.no_s1", "s1b_physics", f"{aid}: no s1 annotation", source="code", blocking=True)
            continue
        m = AssetMeta.load(f)
        metas[aid] = m
        entries[aid] = estimate(ctx, m, rig)
        pv = _provided_mod.asset(ctx, a).get("physics") or {}
        if pv:
            given[aid] = apply_provided(m, entries[aid], pv)
        ctx.log(f"[s1b] {aid}: estimate {_vals(entries[aid])} tests {entries[aid]['tests']}"
                + (f" provided {given[aid]}" if aid in given else ""))
    results = {}
    sim = {aid: e for aid, e in entries.items() if not (given.get(aid) or {}).get("skip_tests")}
    if sim and cfg.get("sim", True):
        results = _run_isaac(ctx, sim, rig, cfg)
    for aid, e in entries.items():
        r = results.get(aid)
        g = given.get(aid) or {}
        res["assets"][aid] = finalize(ctx, metas[aid], e, r, used is None or aid in used,
                                      provided_usd=g.get("usd"), provided_ok=bool(g.get("skip_tests")))
    res["sim_sec"] = results.get("_sec") if isinstance(results, dict) else None
    res["physics_hz"], res["base_mode"] = sim_rate(ctx, card)
    res["review"] = sorted(k for k in ctx.review.items if k.startswith("s1b.") and not ctx.review.decided(k))
    res["ok"] = not res["failed"]
    return res


def sim_rate(ctx, card=None):
    """(physics Hz, base mode) the genie tasks of this project run with: genie_task.robot_cfg physics_step (the
    app.physics_step written into every task yaml) and free_base for a mobile robot; physics.hz overrides"""
    return PR.sim_rate(ctx.p, card)


def _vals(e):
    return {k: round(v["value"], 4) for k, v in e["params"].items()}


def _card(ctx) -> Optional[RobotCard]:
    p = ctx.art / "s3_robot" / "robot_card.json"
    return RobotCard.load(p) if p.exists() else None


def _rig(ctx, card, cfg) -> dict:
    """gripper rig for the grasp tests, from the robot card (G2 link naming: gripper_<s>_{center,base,support}_link)"""
    usd = (card.usd if card else "") or ctx.p.robot.get("usd", "")
    from .. import robot_api
    plug = robot_api.stage_plugin(ctx.p.robot)
    if plug is not None:                 # robot plugin (robots/<repo>): its rig, None = the code below
        rg = plug.s1b_rig(ctx, card, cfg)
        if rg is not None:
            return rg
    from .. import dexhand
    h = dexhand.name_of(ctx.p.robot)
    if h != "gripper":                   # dexterous hand: its links / drive (bmkgen/dexhand.py)
        return dexhand.rig(h, ctx.ctr(usd), "right", float(cfg.get("gripper_force", dexhand.preset(h)["grip_force"])))
    arm = next((x for x in (card.arms if card else []) if x.name.startswith("r")), None) or (card.arms[0] if card and card.arms else None)
    grip = (card.grippers.get(arm.name) if card and arm else None)
    ee = arm.ee_link if arm else "gripper_r_center_link"
    return {"usd": ctx.ctr(usd), "arm": arm.name if arm else "right",
            "drive_joint": grip.joints[0] if grip else "idx72_gripper_r_outer_joint1",
            "center_link": ee, "base_link": ee.replace("center_link", "base_link"),
            "pad_links": [ee.replace("center_link", "support_link1"), ee.replace("center_link", "support_link2")],
            "robot_base_link": arm.base_link if arm else "base_link",
            "max_width_m": float(grip.max_width_m) if grip else 0.10,
            "drive_max_force": float(cfg.get("gripper_force", rules.GRIPPER_FORCE_DEFAULT)),
            # how far closing may shove the object (physics.grasp_push_mm). The default guards against a pinch so deep
            # it knocks the object away; a tapered rim slides under the outer finger whatever the depth, and 12-12's
            # pot moved 17 mm on all three sectors while the hold itself was perfect (sag 2 mm, 1.5 deg).
            "push_mm": cfg.get("grasp_push_mm")}


def _task_assets(ctx):
    """assets bound in the task list of an earlier run (s4); None = unknown -> every asset counts as used"""
    p = ctx.art / "s4_tasks" / "tasks.json"
    if not p.exists():
        return None
    try:
        out = set()
        for t in json.loads(p.read_text()):
            for v in (t.get("bindings") or {}).values():
                if isinstance(v, str):
                    out.add(v)
        return out
    except Exception:
        return None


# ----------------------------------------------------------------------------- estimate
def plausible(name: str, value, volume: Optional[float] = None, hollow: bool = False) -> Optional[str]:
    """None when plausible, else the reason"""
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "missing"
    if name == "mass_kg":
        if value <= 0:
            return "mass <= 0"
        if volume:
            lo, hi = rules.PHYS_DENSITY_RANGE_HOLLOW if hollow else rules.PHYS_DENSITY_RANGE
            rho = value / volume
            if not lo <= rho <= hi:
                return f"density {rho:.0f} kg/m3 outside {lo}-{hi}"
    elif name in ("static_friction", "dynamic_friction"):
        lo, hi = rules.PHYS_MU_RANGE
        if not lo <= value <= hi:
            return f"mu {value} outside {lo}-{hi}"
    elif name == "restitution":
        lo, hi = rules.PHYS_RESTITUTION_RANGE
        if not lo <= value <= hi:
            return f"restitution {value} outside {lo}-{hi}"
    elif name.startswith("hinge."):
        if not 0 < value <= rules.PHYS_HINGE_FRICTION_NM_MAX:
            return f"hinge friction {value} N m outside 0-{rules.PHYS_HINGE_FRICTION_NM_MAX}"
    return None


def agree(name: str, a: float, b: float) -> bool:
    if name == "restitution":
        return abs(a - b) <= 0.15
    f = 2.0 if name.startswith("hinge.") else rules.PHYS_AGREE_FACTOR
    lo, hi = min(a, b), max(a, b)
    return lo > 0 and hi / lo <= f


def mean(name: str, a: float, b: float) -> float:
    if name == "mass_kg":
        return math.sqrt(a * b)
    v = (a + b) / 2
    return max(v, rules.MIN_HINGE_STATIC_FRICTION_NM) if name.startswith("hinge.") else v


def combine(name, provided_v, code_v, llm_v):
    """-> (value, source, review reason or None)"""
    if provided_v is not None:
        return provided_v, "provided", None
    if code_v is not None and llm_v is not None:
        if agree(name, code_v, llm_v):
            return mean(name, code_v, llm_v), "code+llm", None
        return code_v, "code", f"code {code_v:.4g} and LLM {llm_v:.4g} disagree"
    if code_v is not None:
        return code_v, "code", None
    if llm_v is not None:
        return llm_v, "llm", "LLM estimate only (no code value)"
    return None, "none", "no estimate"


def bounds_for(name: str, value: float, source: str, volume=None, hollow=False, wheeled=False) -> list:
    if source in TRUSTED:
        return [value, value]
    if name == "mass_kg":
        if wheeled:
            return list(rules.PHYS_CART_MASS_BOUNDS)
        lo, hi = value / 2, value * 2
        if volume:
            dlo, dhi = rules.PHYS_DENSITY_RANGE_HOLLOW if hollow else rules.PHYS_DENSITY_RANGE
            lo, hi = max(lo, dlo * volume), min(hi, dhi * volume)
        return [round(min(lo, value), 5), round(max(hi, value), 5)]
    if name in ("static_friction", "dynamic_friction"):
        if wheeled:
            return list(rules.PHYS_CART_FLOOR_MU_BOUNDS)
        lo, hi = rules.PHYS_MU_RANGE
        return [round(max(lo, min(value, value / 2)), 4), round(min(hi, max(value, value * 2)), 4)]
    if name == "restitution":
        return [0.0, max(value, 0.0)]
    if name == "angular_damping":
        return [0.05, 2.0]
    if name.startswith("hinge."):
        return [rules.MIN_HINGE_STATIC_FRICTION_NM, rules.PHYS_HINGE_FRICTION_NM_MAX]
    return [value, value]


def _material(m: AssetMeta) -> str:
    for n in m.notes:
        if n.startswith("material: "):
            return n[len("material: "):]
    return "default"


def _wheeled(m: AssetMeta) -> bool:
    from .s1_annotate import _wheeled as w
    return w(m)


def _pivots(m: AssetMeta) -> Dict[str, list]:
    out = {}
    for n in m.notes:
        r = re.match(r"joint (\S+): pivot \[([^\]]+)\]", n)
        if r:
            out[r.group(1)] = [float(x) for x in r.group(2).split(",")]
    return out


def _lever(m: AssetMeta, j) -> Optional[float]:
    piv = _pivots(m).get(j.name)
    h = next((g for g in m.grasps if g.kind == "handle"), None)
    if piv is None or h is None:
        return None
    import numpy as np
    ax = np.asarray(j.axis, float)
    return float(np.linalg.norm(np.cross(ax / max(np.linalg.norm(ax), 1e-9), np.asarray(h.pos) - np.asarray(piv))))


def _volume(m: AssetMeta):
    try:
        st = geom.open_stage(m.usd)
        vis = geom.prim_mesh(st, st.GetDefaultPrim().GetPath())
        return geom.solid_volume(vis)
    except Exception as e:  # noqa: BLE001
        return None, f"no mesh ({type(e).__name__})"


def select_tests(m: AssetMeta, gmax: float) -> tuple:
    """tests for this asset and the grasps the gripper tests use"""
    tests = ["settle"]
    door = [j for j in m.joints if j.handle_prim and j.kind == "revolute"]
    wheeled = _wheeled(m)
    if not m.articulated:
        tests.append("incline")
    lim = gmax - rules.GRASP_MARGIN_M
    fits = [g for g in m.grasps if g.width_m <= lim and g.kind != "handle"]
    grasps = []
    # containers too (12-01: tool_carry lifts the 1.06 kg bowl by its wall; it was never tested and its USD mass
    # stayed unchecked); s4 gates only the tasks that grasp the asset, so a placed-into container is not affected
    if not m.articulated and m.mass_kg <= 3.0 and fits:
        def pick(gs):
            """best few of a kind, spread over the widths: the widest bite and the narrowest behave differently"""
            gs = sorted(gs, key=lambda g: (-g.score, g.width_m))
            out, seen = [], []
            for g in gs:
                if len(out) >= per_kind:
                    break
                if any(abs(g.width_m - w) < 0.0015 for w in seen):   # same bite, no new information
                    continue
                out.append(g)
                seen.append(g.width_m)
            return out
        per_kind = GRASP_TRIALS_PER_KIND
        top = pick([g for g in fits if g.kind == "top"])
        side = pick([g for g in fits if g.kind != "top"])
        grasps = (top + side)[:MAX_GRASP_TRIALS]
        tests += ["grasp_hold", "carry"]
    s = sorted(m.size_m)
    round_ = s[0] / max(s[2], 1e-6) > 0.75
    if not m.articulated and not m.container_inner and (m.category == "fruit" or round_ or s[2] < 0.10):
        tests.append("place_roll")
    if m.articulated:
        tests.append("warmup_hold")
    if door:
        tests.append("door_force")
    if wheeled:
        tests.append("push")
    return tests, grasps


def estimate(ctx, m: AssetMeta, rig: dict) -> dict:
    """code + LLM estimates, plausibility, combination and bounds for every parameter of one asset"""
    aid = m.asset_id
    wheeled = _wheeled(m)
    hollow = bool(m.container_inner) or m.articulated
    V, vhow = _volume(m) if not m.articulated else (None, "articulated")
    tests, grasps = select_tests(m, rig["max_width_m"])
    src = m.source
    code: Dict[str, float] = {}
    prov: Dict[str, float] = {}
    notes = []
    if not m.articulated:
        (prov if src.get("mass_kg") in TRUSTED else code)["mass_kg"] = float(m.mass_kg)
    if wheeled:   # rolling approximation of a container without wheel joints: model parameters, not a real material
        code["static_friction"], code["dynamic_friction"] = (float(x) for x in rules.CART_FLOOR_FRICTION)
        code["restitution"] = rules.RESTITUTION_DEFAULT
        notes.append("wheeled: floor friction is the rolling approximation (rules.CART_FLOOR_FRICTION, combine min)")
    else:
        if src.get("static_friction") in TRUSTED:
            prov["static_friction"], prov["dynamic_friction"] = float(m.static_friction), float(m.dynamic_friction)
        elif m.phys.get("static_friction"):     # s1 material votes -> material table (phys_ranges.estimate)
            code["static_friction"] = float(m.phys["static_friction"]["nominal"])
            code["dynamic_friction"] = float(m.phys["dynamic_friction"]["nominal"])
        else:
            sf, df = rules.FRICTION_BY_MATERIAL.get(_material(m), rules.FRICTION_BY_MATERIAL["default"])
            code["static_friction"], code["dynamic_friction"] = float(sf), float(df)
        if src.get("restitution") in TRUSTED:
            prov["restitution"] = float(m.restitution)
        else:
            code["restitution"] = float(rules.RESTITUTION_DEFAULT)
    levers = {}
    for j in m.joints:
        if not (j.handle_prim and j.kind == "revolute"):
            continue
        k = f"hinge.{j.name}.static_friction"
        js = src.get(f"joints.{j.name}.friction", j.source)
        if js in TRUSTED and j.friction is not None:
            prov[k] = float(j.friction)
        else:
            code[k] = float(max(j.friction or 0.0, rules.MIN_HINGE_STATIC_FRICTION_NM))
        levers[j.name] = _lever(m, j)
    missing = [k for k in code if k not in prov]
    llm_raw, llm = None, {}
    if missing and (ctx.p.raw.get("physics") or {}).get("llm_numeric", False):
        llm_raw = _ask_llm(ctx, m, V, levers)
        if isinstance(llm_raw, dict):
            for k in ("mass_kg", "static_friction", "dynamic_friction", "restitution"):
                if k in code:
                    llm[k] = llm_raw.get(k)
            for jn, lev in levers.items():
                F = llm_raw.get("door_open_force_n")
                if lev and isinstance(F, (int, float)) and F > 0:
                    llm[f"hinge.{jn}.static_friction"] = float(F) * lev
            if wheeled:   # the LLM gives a real material friction, the cart needs the rolling approximation
                for k in ("static_friction", "dynamic_friction", "restitution"):
                    llm.pop(k, None)
    params, plaus = {}, {}
    for k in list(prov) + [k for k in code if k not in prov]:
        lv = llm.get(k)
        why = plausible(k, lv, V, hollow) if lv is not None else None
        if why:
            plaus[f"llm.{k}"] = why
            lv = None
        cv = code.get(k)
        cw = plausible(k, cv, V, hollow) if cv is not None else None
        if cw:
            plaus[f"code.{k}"] = cw
        pw = plausible(k, prov.get(k), V, hollow) if k in prov else None
        if pw:
            plaus[f"provided.{k}"] = pw
            ctx.review.add(f"s1b.{aid}.{k}.implausible", "s1b_physics", f"{aid}: provided {k} {prov[k]} looks implausible "
                           f"({pw})", proposed=cv if cv is not None else lv, source="code", evidence={"volume_m3": V})
        v, s, why2 = combine(k, prov.get(k), cv, float(lv) if lv is not None else None)
        if v is None:
            continue
        if k == "dynamic_friction" and "static_friction" in params:
            v = min(v, params["static_friction"]["value"])
        rid = f"s1b.{aid}.{k}.estimate"
        if why2 and s != "provided":
            ctx.review.add(rid, "s1b_physics", f"{aid}: {k} = {v:.4g} ({s}); {why2}", proposed=round(v, 5), source=s,
                           evidence={"code": cv, "llm": lv, "rationale": (llm_raw or {}).get("rationale"), "volume_m3": V})
            hv = ctx.review.decided(rid) and ctx.review.resolve(rid, v)
            if isinstance(hv, (int, float)):
                v, s = float(hv), "human"
        elif rid in ctx.review.items and not ctx.review.decided(rid):
            ctx.review.items.pop(rid)
        v = round(float(v), 5)
        params[k] = {"value": v, "source": s, "code": cv, "llm": lv, "provided": prov.get(k),
                     "bounds": bounds_for(k, v, s, V, hollow, wheeled),
                     "range": PR.range_for(k, v, s, m.phys, wheeled)}
    if "place_roll" in tests:
        params["angular_damping"] = {"value": 0.05, "source": "default", "code": 0.05, "llm": None, "provided": None,
                                     "bounds": bounds_for("angular_damping", 0.05, "default"), "range": [0.05, 0.05]}
    mass = params.get("mass_kg", {}).get("value", m.mass_kg or 0.0)
    scls = PR.solver_class(m.articulated, wheeled, float(mass or 0.0))
    solver = {"class": scls, **PR.solver_settings(scls)}
    # a container's grasp test only reports: its failure must not move the mass / friction of a basket the tasks
    # put things into (12-01: the plate's rim pinch failed and calibration doubled its friction to 0.9)
    report_only = ["grasp_hold", "carry"] if m.container_inner and "grasp_hold" in tests else []
    range_tests = [t for t in tests if t in rules.PHYS_RANGE_TESTS and t not in report_only]
    density = (params["mass_kg"]["value"] / V) if V and "mass_kg" in params else None
    bbox_v = m.size_m[0] * m.size_m[1] * m.size_m[2]
    material = not wheeled and any(params.get(k, {}).get("source") not in (None,) + TRUSTED
                                   for k in ("static_friction", "dynamic_friction", "restitution"))
    return {"asset_id": aid, "params": params, "tests": tests, "grasps": [g.to_dict() for g in grasps],
            "report_only": report_only, "wheeled": wheeled, "volume_m3": V, "volume_how": vhow, "density_kg_m3": density,
            "mass_per_bbox_kg_m3": (params["mass_kg"]["value"] / bbox_v) if "mass_kg" in params and bbox_v else None,
            "plausibility": plaus, "llm": llm_raw, "levers_m": levers, "notes": notes, "solver": solver,
            "range_tests": range_tests, "estimate_s1": m.phys,
            "author": {"articulated": m.articulated, "material": material or wheeled,
                       "combine": "min" if wheeled else None}}


def _ask_llm(ctx, m: AssetMeta, V, levers):
    renders = [p for p in sorted((ctx.art / "s1_annotate" / "renders").glob(f"{m.asset_id}_*.png"))][:3]
    size = [round(x, 3) for x in m.size_m]
    prompt = (f"Object: {m.name_zh} ({', '.join(m.aliases[:4])}), category {m.category}, surface material (guess) "
              f"{_material(m)}\nBounding box (x, y, z; z up) in metres: {size}\n"
              f"Solid (convex hull) volume: {f'{V * 1e3:.2f} L' if V else 'unknown'}\n"
              f"Articulated: {m.articulated}"
              + (f" (doors: {', '.join(f'{k}, handle {v:.2f} m from the hinge' for k, v in levers.items() if v)})" if levers else "")
              + "\nEstimate the typical real-world mass, surface material, static / dynamic friction against a table, "
                "restitution" + (" and the force at the handle that starts opening the door" if levers else "") + ".")
    try:
        return ctx.llm.ask(LLM_SYSTEM, prompt, schema=LLM_SCHEMA, images=renders, tag=f"s1b_physics_{m.asset_id}")
    except Exception as e:  # noqa: BLE001
        ctx.log(f"[s1b] {m.asset_id}: LLM failed ({type(e).__name__}: {e})")
        return None


# ----------------------------------------------------------------------------- isaac hop
def _run_isaac(ctx, entries: dict, rig: dict, cfg: dict) -> dict:
    from .. import pipeline
    d = ctx.path("s1b_physics", "_job.json").parent
    res_p = d / "_results.json"
    if res_p.exists():
        res_p.unlink()
    metas = {aid: AssetMeta.load(ctx.art / "s1_annotate" / f"{aid}.json") for aid in entries}
    hz, base_mode = sim_rate(ctx, _card(ctx))
    job = {"rig": rig, "max_rounds": int(cfg.get("max_rounds", rules.PHYS_CALIB_ROUNDS)), "result": ctx.ctr(str(res_p)),
           "physics_hz": hz, "base_mode": base_mode, "ranges": bool(cfg.get("ranges", True)),
           "assets": [{"asset_id": aid, "usd": ctx.ctr(metas[aid].usd), "size_m": list(metas[aid].size_m),
                       "bottom_offset_m": metas[aid].bottom_offset_m, "joints": [j.to_dict() for j in metas[aid].joints],
                       "wheeled": e["wheeled"], "tests": e["tests"], "grasps": e["grasps"], "author": e["author"],
                       "solver": e["solver"], "range_tests": e["range_tests"], "report_only": e.get("report_only", []),
                       "params": {k: {"value": v["value"], "bounds": v["bounds"], "range": v.get("range")}
                                  for k, v in e["params"].items()}}
                      for aid, e in entries.items()]}
    t0 = time.time()
    # several Kit processes in parallel (CPU PhysX test scenes; each start costs ~25 s): assets split by test cost
    chunks = split_jobs(job["assets"], int(cfg.get("workers", rules.PHYS_TEST_WORKERS)))
    host = cfg.get("host") or "local"
    if host != "local" and not pipeline._in_isaac():     # physics.host (bmkgen/s1b_remote.py), else / on failure here
        from .. import s1b_remote
        jobs = [{**job, "assets": a, "result": ctx.ctr(str(d / f"_results_{k}.json"))} for k, a in enumerate(chunks)]
        try:
            rr = s1b_remote.run(ctx, jobs, {"host": host, "gpu_free_mb": int(cfg.get("gpu_free_mb", rules.PHYS_GPU_FREE_MB))},
                                ctx.log)
        except Exception as e:  # noqa: BLE001
            # physics.local_fallback (default off since 12-01): Isaac here when the remote host fails. Off because a
            # workstation where sims are not allowed silently ran Kit (batch5: asset not yet mirrored to the devbox)
            if not cfg.get("local_fallback", False):
                raise RuntimeError(f"s1b remote tests on {host} failed ({type(e).__name__}: {str(e)[:300]}); not running "
                                   "Isaac here (physics.local_fallback: true allows it)") from e
            ctx.log(f"[s1b] remote tests on {host} failed ({type(e).__name__}: {str(e)[:300]}); running locally")
            rr = None
        if rr and all(r is not None for r in rr):
            o, rig_out = {}, None
            for r in rr:
                o.update(r.get("assets") or {})
                rig_out = rig_out or r.get("rig")
            res_p.write_text(json.dumps({"assets": o, "rig": rig_out, "sec": round(time.time() - t0, 1), "host": host,
                                         "physics_hz": job["physics_hz"], "workers": len(chunks)}, indent=1, default=float))
            ctx.log(f"[s1b] isaac tests done on {host} in {time.time() - t0:.0f} s ({len(chunks)} processes)")
            o["_sec"] = round(time.time() - t0, 1)
            o["_rig"] = rig_out
            return o
        if rr:
            ctx.log(f"[s1b] remote tests on {host}: {sum(r is None for r in rr)} of {len(rr)} chunks gave no result; "
                    "running all locally")
        if cfg.get("local_fallback", True) is False:
            # physics.local_fallback: false = this machine must not run Isaac (a workstation whose GPU belongs to
            # others by day): fail the stage instead (12-01: a tunnel timeout sent s1b to the workstation GPU)
            raise RuntimeError(f"s1b_physics: remote tests on {host} failed and physics.local_fallback is false")
    isaac = None
    if not pipeline._in_isaac():
        isaac = os.environ.get("BMKGEN_ISAAC_CMD") or ctx.p.isaac.get("cmd")
        if not isaac:
            raise RuntimeError("s1b_physics needs Isaac Sim for the tests: set isaac.cmd (or physics.sim: false)")
        from ..gpu import gpu_wait
        free = gpu_wait(ctx, int(cfg.get("gpu_free_mb", rules.PHYS_GPU_FREE_MB)), float(cfg.get("gpu_wait_s", 3 * 3600)))
        ctx.log(f"[s1b] GPU free {free} MB")
    procs = []
    for k, assets in enumerate(chunks):
        rk = d / f"_results_{k}.json"
        if rk.exists():
            rk.unlink()
        jk = d / f"_job_{k}.json"
        jk.write_text(json.dumps({**job, "assets": assets, "result": ctx.ctr(str(rk))}, indent=1))
        cmd = (f"python3 -m bmkgen.physics_tests {jk}" if isaac is None else
               f"{isaac} -m bmkgen.physics_tests {ctx.ctr(str(jk))}")
        ctx.log(f"[s1b] -> isaac [{k}] {[a['asset_id'] for a in assets]}: {cmd}")
        procs.append((rk, subprocess.Popen(cmd, shell=True, cwd=str(Path(__file__).resolve().parents[2]),
                                           stdout=open(d / f"_isaac_{k}.log", "w"), stderr=subprocess.STDOUT)))
    o, rig_out, codes = {}, None, []
    for rk, pr in procs:
        codes.append(pr.wait())
        if rk.exists():
            out = json.loads(rk.read_text())
            o.update(out.get("assets") or {})
            rig_out = rig_out or out.get("rig")
    if not o:
        raise RuntimeError(f"physics tests wrote no result (exit {codes}; logs {d}/_isaac_*.log)")
    res_p.write_text(json.dumps({"assets": o, "rig": rig_out, "sec": round(time.time() - t0, 1),
                                 "physics_hz": job["physics_hz"], "workers": len(chunks)}, indent=1, default=float))
    ctx.log(f"[s1b] isaac tests done in {time.time() - t0:.0f} s ({len(chunks)} processes, exit {codes})")
    o["_sec"] = round(time.time() - t0, 1)
    o["_rig"] = rig_out
    return o


def test_cost(a: dict) -> float:
    """rough seconds of one asset's tests (grasp trials dominate), for splitting the job"""
    c = 3.0 + sum(1.0 for t in a["tests"] if t not in ("grasp_hold", "carry"))
    if "grasp_hold" in a["tests"]:
        c += 6.0 * len(a.get("grasps") or [])
    return c * (2.0 if a.get("range_tests") else 1.0)


def split_jobs(assets: list, workers: int) -> list:
    """greedy longest-first split into at most `workers` balanced chunks (job order kept inside a chunk)"""
    n = max(1, min(int(workers), len(assets)))
    bins = [[] for _ in range(n)]
    load = [0.0] * n
    for a in sorted(assets, key=test_cost, reverse=True):
        i = load.index(min(load))
        bins[i].append(a)
        load[i] += test_cost(a)
    order = {a["asset_id"]: k for k, a in enumerate(assets)}
    return [sorted(b, key=lambda a: order[a["asset_id"]]) for b in bins if b]


# ----------------------------------------------------------------------------- finalize
def grasp_kinds_note(tested: list, results: list) -> str:
    """which tested grasp kinds held in grasp_hold (the test passes when one does; the planner picks its own grasp,
    e.g. a lowered top grasp for round objects, so a failed kind is recorded, not removed)"""
    if not tested or len(tested) != len(results):
        return ""
    held = [g["kind"] for g, r in zip(tested, results) if r.get("pass")]
    failed = [g["kind"] for g, r in zip(tested, results) if not r.get("pass")]
    return f"s1b grasp_hold: held {held or '-'}, failed {failed or '-'}" if failed else ""


def held_grasps_first(mm: AssetMeta, tested: list, results: list) -> None:
    """physics.held_grasps_first (off by default): grasps of a kind that failed grasp_hold go after the kinds that
    held (the planner takes grasps[0]; 12-10 sr33 GRS-1 milk: top dropped in s1b, pinch held, the plan used top and
    the carton slid out in the lift)"""
    if not tested or len(tested) != len(results):
        return
    held = {g["kind"] for g, r in zip(tested, results) if r.get("pass")}
    bad = {g["kind"] for g, r in zip(tested, results) if not r.get("pass")} - held
    if held and bad:
        mm.grasps = [g for g in mm.grasps if g.kind not in bad] + [g for g in mm.grasps if g.kind in bad]
        mm.notes.append(f"s1b held_grasps_first: {sorted(bad)} after {sorted(held)}")


def apply_provided(m: AssetMeta, e: dict, pv: dict) -> dict:
    """the asset's provided physics (bmkgen/provided.py section "physics") over the estimate e (in place):
    params {name: value | {value, range}}; verified / usd -> no Isaac tests for this asset. Returns what was used."""
    used = []
    for k, v in (pv.get("params") or {}).items():
        val = v.get("value") if isinstance(v, dict) else v
        if val is None:
            continue
        if k == "mass_kg" and rules.LIB_MASS_REPLACED_NOTE in m.notes:   # s1 found the library mass implausible
            continue
        new = k not in e["params"]
        p = e["params"].setdefault(k, {})
        p["value"], p["source"] = float(val), "provided"
        rg = v.get("range") if isinstance(v, dict) else None
        p["range"] = [float(rg[0]), float(rg[1])] if rg else PR.range_for(k, float(val), "provided", m.phys, e["wheeled"])
        if new:    # a parameter the estimate has no entry for (articulated asset: no restitution; SimReady 12-08 KeyError)
            p.update(bounds=bounds_for(k, float(val), "provided", wheeled=e["wheeled"]), code=None, llm=None,
                     provided=float(val))
        used.append(k)
    skip = bool(pv.get("verified") or pv.get("usd"))
    return {"params": used, "skip_tests": skip, "usd": pv.get("usd") or None}


def finalize(ctx, m: AssetMeta, e: dict, r: Optional[dict], used: bool, provided_usd: Optional[str] = None,
             provided_ok: bool = False) -> dict:
    aid = m.asset_id
    params = e["params"]
    final = {k: v["value"] for k, v in params.items()}
    tests, rounds, passed = {}, [], None
    if r and "error" not in r:
        final.update({k: round(float(v), 5) for k, v in r["values"].items() if k in params})
        tests, rounds, passed = r["tests"], r["rounds"], bool(r["passed"])
    elif r:
        ctx.review.add(f"s1b.{aid}.sim_error", "s1b_physics", f"{aid}: physics tests crashed: {r['error']}",
                       evidence={"trace": r.get("trace")}, source="code", blocking=used)
    changed = [k for k in params if abs(final[k] - params[k]["value"]) > 1e-9]
    for k, v in params.items():
        v["initial"] = v["value"]
        v["value"] = final[k]
        if k in changed:
            v["source"] = "calibrated"
            v["range"] = PR.range_for(k, final[k], "calibrated", m.phys, e["wheeled"])
    rr = (r or {}).get("ranges") or {}
    for k, rg in (rr.get("final") or {}).items():          # corners narrowed in Isaac
        if k in params:
            params[k]["range"] = [round(float(rg[0]), 5), round(float(rg[1]), 5)]
    for side, sr in (rr.get("sides") or {}).items():
        rid = f"s1b.{aid}.range_{side}"
        if not sr.get("pass"):
            ctx.review.add(rid, "s1b_physics", f"{aid}: tests {sr.get('failed')} fail at the {side} corner of the parameter "
                           f"ranges even after narrowing {sr.get('narrowed')} times; that side is fixed to the nominal value",
                           proposed=None, source="code", evidence={"corner": sr.get("values"), "tests": sr.get("tests_short")})
        elif rid in ctx.review.items and not ctx.review.decided(rid):
            ctx.review.items.pop(rid)
    for t, tr in tests.items():
        rid = f"s1b.{aid}.{t}"
        if tr and not tr.get("pass") and t in (e.get("report_only") or []):
            ctx.review.add(rid, "s1b_physics", f"{aid}: container grasp test {t} fails (report only, not calibrated; "
                           f"s4 drops the tasks that grasp it)", proposed=None, source="code",
                           evidence={"result": _short(tr), "values": final})
        elif tr and not tr.get("pass"):
            ctx.review.add(rid, "s1b_physics", f"{aid}: physics test {t} still fails after {len(rounds) - 1} calibration "
                           f"round(s) (parameters at their bounds or none responsible)", proposed=None, source="code",
                           evidence={"result": _short(tr), "values": final}, blocking=used)
        elif rid in ctx.review.items and not ctx.review.decided(rid):
            ctx.review.items.pop(rid)
    if r is None and not provided_ok and ctx.p.raw.get("physics", {}).get("sim", True) is False:
        ctx.review.add(f"s1b.{aid}.not_verified", "s1b_physics", f"{aid}: physics parameters not verified in simulation "
                       "(physics.sim: false)", source="default")
    e["author"]["material"] = e["author"]["material"] or any(k in changed for k in ("static_friction", "dynamic_friction", "restitution"))
    layer = Path(ctx.local(provided_usd)) if provided_usd else write_layer(ctx, m, final, e)
    mm = AssetMeta.from_dict(m.to_dict())
    if "mass_kg" in final:
        mm.mass_kg = final["mass_kg"]
    for k in ("static_friction", "dynamic_friction", "restitution"):
        if k in final:
            setattr(mm, k, final[k])
    for j in mm.joints:
        k = f"hinge.{j.name}.static_friction"
        if k in final:
            j.friction = final[k]
            mm.source[f"joints.{j.name}.friction"] = params[k]["source"]
    for k in ("mass_kg", "static_friction", "dynamic_friction", "restitution"):
        if k in params:
            mm.source[k] = params[k]["source"]
    if "angular_damping" in final:
        mm.notes.append(f"s1b angular damping {final['angular_damping']}")
    gn = grasp_kinds_note(e.get("grasps") or [], (tests.get("grasp_hold") or {}).get("grasps") or [])
    if gn:
        mm.notes.append(gn)
    if (ctx.p.raw.get("physics") or {}).get("held_grasps_first"):
        held_grasps_first(mm, e.get("grasps") or [], (tests.get("grasp_hold") or {}).get("grasps") or [])
    mm.notes.append(f"s1b_physics: {'provided (no tests)' if provided_ok else 'verified' if passed else 'NOT verified' if passed is False else 'not simulated'}"
                    + (f", calibrated {changed}" if changed else ""))
    mm.usd = str(layer)
    mm.save(ctx.path("s1b_physics", f"{aid}.meta.json"))
    hz, base_mode = sim_rate(ctx, _card(ctx))
    out = {"asset_id": aid, "params": params, "tests": tests, "rounds": rounds, "calibrated": bool(passed),
           "provided": {"tests_skipped": provided_ok, "usd": bool(provided_usd)},
           "solver": e["solver"], "range_tests": rr, "physics_hz": (r or {}).get("physics_hz", hz),
           "base_mode": (r or {}).get("base_mode", base_mode), "estimate_s1": e.get("estimate_s1"),
           "adjusted": changed, "usd": str(layer), "used_by_tasks": used,
           **{k: e[k] for k in ("volume_m3", "volume_how", "density_kg_m3", "mass_per_bbox_kg_m3", "plausibility",
                                "llm", "levers_m", "notes", "wheeled")}}
    ctx.path("s1b_physics", f"{aid}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    summ = {"values": {k: round(v, 4) for k, v in final.items()},
            "ranges": {k: v.get("range") for k, v in params.items() if v.get("range") and v["range"][0] != v["range"][1]},
            "solver": e["solver"]["class"],
            "range_pass": {sd: sr.get("pass") for sd, sr in (rr.get("sides") or {}).items()},
            "tests": {t: bool(tr and tr.get("pass")) for t, tr in tests.items()},
            "rounds": len(rounds), "adjusted": changed, "verified": passed}
    ctx.log(f"[s1b] {aid}: {summ}")
    return summ


def _short(tr: dict) -> dict:
    return {k: v for k, v in tr.items() if k not in ("trace",)}


def _slide_friction(st, root_path: str, m: AssetMeta):
    """prismatic joints (drawers) get at least rules.MIN_SLIDE_STATIC_FRICTION_N of joint friction: BEHAVIOR-1K drawers
    ship none (and no drive damping), so a floor tilt of 0.3-0.7 deg under the nightstand slid the 1 kg drawer fully
    open before the first frame (12-04 kanola L1/L3/L4/L7: 0.13-0.295 m at t = 0, half the checkpoints true for nulls)"""
    for j in m.joints:
        if j.kind != "prismatic" or (j.friction or 0.0) >= rules.MIN_SLIDE_STATIC_FRICTION_N:
            continue
        jp = PT.find_joint(st, root_path, j.name)
        if jp is None:
            continue
        jp = st.OverridePrim(jp.GetPath())
        PT._api(jp, "PhysxJointAxisAPI:linear")
        from pxr import Sdf
        jp.CreateAttribute("physxJointAxis:linear:staticFrictionEffort", Sdf.ValueTypeNames.Float).Set(
            float(rules.MIN_SLIDE_STATIC_FRICTION_N))
        jp.CreateAttribute("physxJointAxis:linear:dynamicFrictionEffort", Sdf.ValueTypeNames.Float).Set(
            float(rules.MIN_SLIDE_STATIC_FRICTION_N) / 2)


def write_layer(ctx, m: AssetMeta, values: dict, e: dict) -> Path:
    """thin USD layer over the s1 asset with the final values (AssetMeta.usd of the s1b meta copy)"""
    from pxr import Usd, UsdGeom
    out = ctx.path("s1b_physics", m.asset_id, "physics.usda")
    if out.exists():
        out.unlink()
    st = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = st.DefinePrim(f"/{geom.safe_name(m.asset_id)}")
    rel = os.path.relpath(str(ctx.local(m.usd)), str(out.parent))
    root.GetReferences().AddReference(rel if rel.startswith(".") else "./" + rel)
    st.SetDefaultPrim(root)
    PT.author_params(st, str(root.GetPath()), values, e["author"])
    _slide_friction(st, str(root.GetPath()), m)
    if e.get("solver"):
        PR.author_solver(st, str(root.GetPath()), e["solver"])
    st.GetRootLayer().Save()
    return out
