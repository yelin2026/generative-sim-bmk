"""End effectors of the Agibot G2: the 90d jaw gripper (default) or a dexterous hand.

Project yaml:
    robot:
      hand: sharpa          # gripper (default, = no key) | sharpa
A hand preset fills the robot fields it needs (robot_cfg, usd, urdf, provided card) unless the project sets them, and
switches the planner's end-effector geometry (finger depth below the centre, palm, open width) for every plan built or
executed for that project (plan["hand"] -> activate()).

sharpa = Sharpa Wave (22 DoF, github sharpa-robotics/sharpa-urdf-usd-xml wave_01, Apache-2.0) on the G2 crsB 90d body,
built by tools/dexhand/build_g2_sharpa.py into <assets>/robot/G2_crsB_sharpa/. It is driven as a virtual parallel jaw:
thumb tip against the index + middle tips, PhysX mimic joints on the 90d gripper drive joint, so the G2 gripper
interface (drive joint names, 0 open .. -0.909 closed, primitives.jaw_q(width), gripper_*_center_link, the bmk hook's
open / closed and held tests) stays the same. Ring / pinky stay curled. A policy that wants all 22 joints per hand
needs a genie robot config of its own (not part of this preset).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

HANDS = {
    "gripper": None,
    "sharpa": {
        "robot_dir": "robot/G2_crsB_sharpa",
        "robot_cfg": "G2_crsB_90d_sharpa_wbc.json",     # genie robot_type_mapping -> G2_crsB_90d (same joints)
        "usd": "robot/G2_crsB_sharpa/robot_full_body_collision.usda",
        "urdf": "robot/G2_crsB_sharpa/G2_crsB_sharpa.urdf",
        "card": "robot/G2_crsB_sharpa/robot_card.json",
        "model": "robot/G2_crsB_sharpa/hand_model.json",
        "links": {"right": {"base": "hand_r/right_hand_C_MC",
                            "pads": ["hand_r/right_thumb_DP", "hand_r/right_index_DP"]},
                  "left": {"base": "hand_l/left_hand_C_MC",
                           "pads": ["hand_l/left_thumb_DP", "hand_l/left_index_DP"]}},
        "kind": "dex_pinch",
        "grip_force": 15.0,          # drive maxForce (90d gripper default 4: the mimic chain divides it over 13 joints)
        "side_top_max_m": 0.02,      # level side grasp: object top at most this far above the centre (hand body above)
    },
    # genie's official G2 + Wuji hands (robot/G2_crsB_wuji), same pinch-jaw interface (tools/dexhand/build_g2_wuji.py)
    "wuji": {
        "robot_dir": "robot/G2_crsB_wuji_pinch",
        "robot_cfg": "G2_crsB_90d_wuji_wbc.json",
        "usd": "robot/G2_crsB_wuji_pinch/robot.usda",
        "urdf": "robot/G2_crsB_wuji_pinch/G2_crsB_wuji_pinch.urdf",
        "card": "robot/G2_crsB_wuji_pinch/robot_card.json",
        "model": "robot/G2_crsB_wuji_pinch/hand_model.json",
        "links": {"right": {"base": "hand_r_base_link", "pads": ["hand_r_thumb_link4", "hand_r_index_link4"]},
                  "left": {"base": "hand_l_base_link", "pads": ["hand_l_thumb_link4", "hand_l_index_link4"]}},
        "camera_list": ["/genie/head_link3/Head_Front_Camera", "/genie/hand_l_base_link/Left_Camera",
                        "/genie/hand_r_base_link/Right_Camera"],
        "kind": "dex_pinch",
        "grasp_push_mm": 25.0,       # C-grasp: thumb and fingers touch at different times (s1b toy box side grasp 19.2 mm, held, 0.02 mm slip)
        "grip_force": 1.0,           # Wuji: the compliant mimic only stalls the drive on the object with a weak drive (T3a 12-07)
        "side_top_max_m": None,
    },
}


def name_of(robot: Optional[dict]) -> str:
    h = str((robot or {}).get("hand") or "gripper").lower()
    if h not in HANDS:
        raise ValueError(f"robot.hand {h!r}: one of {sorted(HANDS)}")
    return h


def preset(name: str) -> Optional[dict]:
    return HANDS[name]


def assets_root() -> str:
    try:
        import importlib
        return str(importlib.import_module(__package__ + "." + "sitecfg").get("paths.assets_root"))
    except Exception:
        return os.path.expanduser("~/codes/genie_sim_assets")


def robot_defaults(name: str, assets: Optional[str] = None) -> dict:
    """project robot fields of a hand preset (host paths); {} for the gripper"""
    h = HANDS[name]
    if h is None:
        return {}
    a = (assets or assets_root()).rstrip("/")
    out = {"robot_cfg": h["robot_cfg"], "usd": f"{a}/{h['usd']}", "urdf": f"{a}/{h['urdf']}",
           "provided": {"card": f"{a}/{h['card']}"}}
    if h.get("camera_list"):
        out["camera_list"] = list(h["camera_list"])
    return out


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


_MODEL = {}


def model(name: str, assets: Optional[str] = None) -> dict:
    h = HANDS[name]
    p = Path(assets or assets_root()) / h["model"]
    k = str(p)
    if k not in _MODEL:
        if not p.exists():          # inside the container / on a sim host the assets root is mapped
            for alt in ("/geniesim_assets", os.environ.get("BMKGEN_ASSETS_ROOT", "")):
                if alt and (Path(alt) / h["model"]).exists():
                    p = Path(alt) / h["model"]
                    break
        _MODEL[k] = json.loads(p.read_text())
    return _MODEL[k]


def rig(name: str, usd: str, side: str = "right", force: Optional[float] = None) -> dict:
    """s1b gripper rig (bmkgen.physics_tests) of the hand"""
    h = HANDS[name]
    s = "r" if side.startswith("r") else "l"
    L = h["links"]["right" if s == "r" else "left"]
    return {"usd": usd, "arm": "right" if s == "r" else "left",
            "drive_joint": f"idx{72 if s == 'r' else 32}_gripper_{s}_outer_joint1",
            "center_link": f"gripper_{s}_center_link", "base_link": L["base"], "pad_links": list(L["pads"]),
            "robot_base_link": "base_link", "max_width_m": float(model(name)["wmax_m"]),
            "drive_max_force": float(force if force is not None else h["grip_force"]),
            "side_top_max_m": h.get("side_top_max_m"),
            # thumb and fingers do not reach the object at the same instant (pinch, not a parallel linkage): the
            # closing push of a hand grasp is allowed up to 15 mm (jaw: rules.PHYS_GRASP_PUSH_MM 10; 12-07 s1b cola
            # top grasp 11.2 mm, then held with 0.7 mm slip)
            "push_mm": float(h.get("grasp_push_mm", 15.0))}


# ------------------------------------------------------------------------- planner geometry
_ORIG = {}
ACTIVE = "gripper"


def _tips(name: str, side: str = "right"):
    return model(name)["sides"][side]["tips"]


def activate(name: Optional[str]):
    """switch bmkgen.primitives / bmkgen.rules end-effector geometry to `name` (None / "gripper" = the G2 90d jaw)"""
    global ACTIVE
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
    if HANDS[name] is None:
        for (mod, k), v in _ORIG.items():
            setattr(rules if mod == "rules" else PR, k, v)
        ACTIVE = name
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
    ACTIVE = name


def side_top_max() -> Optional[float]:
    """active hand's limit for level side grasps (None: the jaw gripper, no limit)"""
    h = HANDS.get(ACTIVE)
    return None if h is None else h.get("side_top_max_m")


def side_rules() -> Optional[dict]:
    """level side grasps with the active hand (None: the jaw gripper): the hand body is on the centre +x side, so x
    points up; the object top at most top_max above the centre (if set); the centre at least min_above over the
    support (the hand reaches |x_min| below the centre: hand_model tips)"""
    h = HANDS.get(ACTIVE)
    if h is None:
        return None
    t = _tips(ACTIVE)
    x_min = min(r["x_min_m"] for r in t)
    return {"up": True, "top_max": h.get("side_top_max_m"), "min_above": round(-x_min + 0.005, 4)}


def top_min_height() -> Optional[float]:
    """objects lower than this cannot be top-grasped by the active hand: the fingertips reach tip_below_center below
    the pinch (Wuji 4.4 cm; 12-08 wuji_grs1 L0-L2: the fingers hit the table, the 4 cm block was missed)"""
    h = HANDS.get(ACTIVE)
    if h is None:
        return None
    return round(max(r["tip_below_center_m"] for r in _tips(ACTIVE)) + 0.01, 4)


def activate_for_plan(plan: dict):
    activate((plan or {}).get("hand"))
