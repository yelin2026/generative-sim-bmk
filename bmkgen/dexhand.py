"""End effector of the default robot (Agibot G2, 90d jaw gripper) in the planner: the jaw, or a dexterous hand that a
robot plugin offers (bmkgen/robot_api.py; robots/agibot_g2: sharpa, wuji).

Project yaml:
    robot:
      hand: sharpa          # gripper (default, = no key) | a hand of an installed robot plugin
The plugin's finalize_project fills the robot fields the hand needs (robot_cfg, usd, urdf, provided card, grip forces)
unless the project sets them. This module switches the planner's end-effector geometry (finger depth below the centre,
palm, open width, jaw command, pinch centre) for every plan built or executed for that project (plan["hand"] ->
activate()), from the plugin's hand model:
    hand_model(name) = {"wmax_m", "w_open_m", "grip_q_closed",
                        "sides": {"right" | "left": {"e2c": 4x4 flange -> pinch centre,
                                                     "tips": [{"w", "tip_below_center_m", "x_min_m", "open_half_m",
                                                               "palm_above_center_m"}, ...]}}}
    hand preset keys used here: side_top_max_m (level side grasps: object top at most this far above the centre)
A hand is driven as a virtual parallel jaw on the G2 gripper interface (drive joint names, 0 open .. q_closed), so the
G2 planner / oracle / bmk hook stay the same.
"""
from __future__ import annotations

import os
from typing import Optional


def _api():
    import importlib                     # by name: keeps robot_api out of the stage closures (it is dispatch)
    return importlib.import_module(__package__ + "." + "robot_api")


def name_of(robot: Optional[dict]) -> str:
    h = str((robot or {}).get("hand") or "gripper").lower()
    if h == "gripper":
        return h
    plug, _ = _api().find_hand(h)
    if plug is None:
        raise ValueError(f"robot.hand {h!r}: no installed robot plugin offers it "
                         f"(robots/agibot_g2 offers sharpa / wuji: git submodule update --init robots/agibot_g2)")
    return h


def _plugin(name: str):
    plug, _ = _api().find_hand(name)
    if plug is None:
        raise ValueError(f"robot.hand {name!r}: no installed robot plugin offers it")
    return plug


def preset(name: str) -> Optional[dict]:
    if name in (None, "gripper"):
        return None
    return _api().find_hand(name)[1]


def assets_root() -> str:
    try:
        import importlib
        return str(importlib.import_module(__package__ + "." + "sitecfg").get("paths.assets_root"))
    except Exception:
        return os.path.expanduser("~/codes/genie_sim_assets")


def robot_defaults(name: str, assets: Optional[str] = None) -> dict:
    """project robot fields of a hand preset (host paths); {} for the gripper"""
    if name in (None, "gripper"):
        return {}
    return _plugin(name).hand_robot_defaults(name, assets or assets_root())


def apply_to_robot(robot: dict, assets: Optional[str] = None) -> dict:
    """project robot section with the hand preset's fields filled in (explicit project values win)"""
    name = name_of(robot)
    out = dict(robot or {})
    for k, v in robot_defaults(name, assets).items():
        if k == "provided":
            pv = dict(out.get("provided") or {})
            pv.setdefault("card", v["card"])
            out["provided"] = pv
        else:
            out.setdefault(k, v)
    return out


def model(name: str, assets: Optional[str] = None) -> dict:
    return _plugin(name).hand_model(name)


def rig(name: str, usd: str, side: str = "right", force: Optional[float] = None) -> dict:
    """s1b gripper rig (bmkgen.physics_tests) of the hand"""
    return _plugin(name).hand_rig(name, usd, side, force)


# ------------------------------------------------------------------------- planner geometry
_ORIG = {}
ACTIVE = "gripper"
_PRESET: Optional[dict] = None


def _tips(name: str, side: str = "right"):
    return model(name)["sides"][side]["tips"]


def activate(name: Optional[str]):
    """switch bmkgen.primitives / bmkgen.rules end-effector geometry to `name` (None / "gripper" = the G2 90d jaw)"""
    global ACTIVE, _PRESET
    import importlib                     # by name: dexhand must not join the stage hash import closures (s1b / s8)
    PR = importlib.import_module(__package__ + "." + "primitives")
    rules = importlib.import_module(__package__ + "." + "rules")
    name = name or "gripper"
    if name == ACTIVE:
        return
    keys_r = ("FINGER_TIP_BELOW_CENTER_M", "G2_TIP_DEPTH_BY_GAP", "G2_PALM_ABOVE_CENTER_M", "GRIPPER_OPEN_HALF_M")
    if not _ORIG:
        _ORIG.update({("rules", k): getattr(rules, k) for k in keys_r})
        _ORIG[("PR", "FINGER_TIP_M")] = PR.FINGER_TIP_M
        _ORIG[("PR", "finger_tip_depth")] = PR.finger_tip_depth
        _ORIG[("PR", "jaw_q")] = PR.jaw_q
    if name == "gripper":
        for (mod, k), v in _ORIG.items():
            setattr(rules if mod == "rules" else PR, k, v)
        ACTIVE, _PRESET = name, None
        return
    t = sorted(_tips(name), key=lambda r: r["w"])
    tip_by_w = [(r["w"], r["tip_below_center_m"]) for r in t]
    widest = t[-1]
    tip_max = max(d for _, d in tip_by_w)
    rules.FINGER_TIP_BELOW_CENTER_M = tip_max
    rules.G2_TIP_DEPTH_BY_GAP = tuple((w, d) for w, d in tip_by_w)
    rules.G2_PALM_ABOVE_CENTER_M = float(widest.get("palm_above_center_m") or 0.03)
    rules.GRIPPER_OPEN_HALF_M = float(widest["open_half_m"])
    PR.FINGER_TIP_M = tip_max

    def finger_tip_depth(width: float, _t=tip_by_w) -> float:
        import numpy as np
        a = np.asarray(_t, float)
        return float(np.interp(max(0.0, float(width)), a[:, 0], a[:, 1]))
    PR.finger_tip_depth = finger_tip_depth
    m = model(name)

    def jaw_q(width: float, _wo=float(m["w_open_m"]), _qc=float(m["grip_q_closed"])) -> float:
        return round(_qc * (1.0 - min(max(float(width), 0.0), _wo) / _wo), 4)
    PR.jaw_q = jaw_q
    ACTIVE, _PRESET = name, preset(name)


def side_top_max() -> Optional[float]:
    """active hand's limit for level side grasps (None: the jaw gripper, no limit)"""
    return None if _PRESET is None else _PRESET.get("side_top_max_m")


def side_rules() -> Optional[dict]:
    """level side grasps with the active hand (None: the jaw gripper): the hand body is on the centre +x side, so x
    points up; the object top at most top_max above the centre (if set); the centre at least min_above over the
    support (the hand reaches |x_min| below the centre: hand_model tips)"""
    if ACTIVE == "gripper" or _PRESET is None:
        return None
    t = _tips(ACTIVE)
    x_min = min(r["x_min_m"] for r in t)
    return {"up": True, "top_max": _PRESET.get("side_top_max_m"), "min_above": round(-x_min + 0.005, 4)}


def top_min_height() -> Optional[float]:
    """objects lower than this cannot be top-grasped by the active hand: the fingertips reach tip_below_center below
    the pinch (Wuji 4.4 cm; 12-08 wuji_grs1 L0-L2: the fingers hit the table, the 4 cm block was missed)"""
    if ACTIVE == "gripper" or _PRESET is None:
        return None
    return round(max(r["tip_below_center_m"] for r in _tips(ACTIVE)) + 0.01, 4)


def activate_for_plan(plan: dict):
    activate((plan or {}).get("hand"))
