"""Wuji Hand 2.2 (right) on the Galaxea R1 Pro (robot.preset r1pro): grasp types, hand joint targets, TCP per type,
width limits, hook threshold. Interface contract: docs/R1PRO.md; the robot USD is tools/r1pro/build_r1pro_wuji.py,
the values are checked by tools/r1pro/hand_subtests.py (results: side-session notes galax_hand.md).

Frames: everything is in right_arm_link7 (the hand is fixed to it at (-0.0295, 0, -0.03), r_mount axes = link7 axes):
fingers point along -z, they curl towards +y (palm normal = +y), the thumb sits on the +x side (closing thumb -> fingers
= -x). Measured in Isaac (hand_load_test.py T4, all hand joints 0): palm collider x -0.070..0.007, y -0.019..0.018,
z -0.140..-0.053; fingertips z -0.21..-0.24.

Starting points (wuji-sim scene.py, Apache-2.0, (c) 2025 Wuji Technology): open = 0, fist, half_grip = (open+fist)/2,
pinch; never go fist -> pinch directly (thumb hits the index), go through open.
"""
from __future__ import annotations

import json
from typing import Dict

# drive gains baked into the USD by build_r1pro_wuji.py (wuji-sim pen-spin policy kp 3.0 N m/rad, kd 0.075; torque
# limits model_overrides.toml x HAND_EFFORT_SCALE)
HAND_KP = 3.0
HAND_KD = 0.075
HAND_EFFORT_SCALE = 1.0

FINGERS = ("index_finger", "middle_finger", "ring_finger", "pinky")
JOINTS = ["r_thumb_cmc_flex", "r_thumb_cmc_abd", "r_thumb_mcp", "r_thumb_ip"] + [
    f"r_{f}_{j}" for f in FINGERS for j in ("mcp_flex", "mcp_abd", "pip", "dip")]
LOWER = {j: -1.047 for j in JOINTS}
LOWER.update({"r_thumb_cmc_flex": -1.187, "r_thumb_cmc_abd": -1.484,
              **{f"r_{f}_mcp_abd": -0.698 for f in FINGERS}})
GRIP_JOINT = "r_index_finger_mcp_flex"


def _pose(thumb, fingers, abd=None):
    """thumb (cmc_flex, cmc_abd, mcp, ip); fingers {name: (mcp_flex, pip, dip)}; abd {name: mcp_abd}"""
    q = dict(zip(JOINTS[:4], thumb))
    for f in FINGERS:
        mf, pip, dip = fingers[f]
        q.update({f"r_{f}_mcp_flex": mf, f"r_{f}_pip": pip, f"r_{f}_dip": dip, f"r_{f}_mcp_abd": (abd or {}).get(f, 0.0)})
    return {j: float(q[j]) for j in JOINTS}


FIST_ABD = {"index_finger": -0.15, "middle_finger": 0.0, "ring_finger": 0.075, "pinky": 0.15}
OPEN = _pose((0, 0, 0, 0), {f: (0, 0, 0) for f in FINGERS})
FIST = _pose((0.625, -1.0, 1.085, 1.085), {f: (1.3, 1.9, 1.1) for f in FINGERS}, FIST_ABD)
HALF = {j: 0.5 * (OPEN[j] + FIST[j]) for j in JOINTS}
PINCH = _pose((0.96, -0.45, 0.34, 0.31), {"index_finger": (0.7, 0.87, 0.64), "middle_finger": (0, 0, 0),
                                          "ring_finger": (0, 0, 0), "pinky": (0, 0, 0)})

TYPES: Dict[str, dict] = {
    # wrap: object against the palm, four fingers round it, thumb opposed (cmc_abd -1.0 = across the palm)
    "power": {
        "open": _pose((0.0, -1.0, 0.0, 0.0), {f: (0, 0, 0) for f in FINGERS}),
        "pre": _pose((0.2, -1.0, 0.2, 0.2), {f: (0.3, 0.3, 0.2) for f in FINGERS}),
        "closed": FIST,
        "tcp_xyz": [-0.03, 0.056, -0.13],
        "approach": [0.0, 1.0, 0.0],
        "closing": [-1.0, 0.0, 0.0],
        "max_width_m": 0.085,
        "min_width_m": 0.04,
        "pre_back_m": 0.20,
    },
    # thumb-index tip pinch (wuji-sim pinch preset); the other fingers stay straight (out of the way above the object)
    "pinch": {
        "open": OPEN,
        "pre": {j: 0.4 * PINCH[j] for j in JOINTS},
        "closed": PINCH,
        "tcp_xyz": [-0.0047, 0.0788, -0.155],     # thumb / index tips meet here (pinch closed, no object)
        "approach": [0.0, 1.0, 0.0],
        "closing": [-1.0, 0.0, 0.0],
        "max_width_m": 0.05,
        "min_width_m": 0.0,
        "pre_back_m": 0.20,
    },
}
GRIP_DELTA = 0.6          # placeholder, set from hand_subtests
PALM_Y = 0.018            # palm front (collider) in right_arm_link7 y
STANDOFF_M = 0.005        # palm stops this far before the object


def tcp_for_width(typ: str, depth_m: float):
    """TCP for an object whose extent along the approach is depth_m: power = object centre with the palm STANDOFF_M
    in front of it (tcp_xyz is the 6.6 cm can); pinch = fixed thumb-index pinch point"""
    t = list(TYPES[typ]["tcp_xyz"])
    if typ == "power":
        t[1] = PALM_Y + depth_m / 2 + STANDOFF_M
    return t


def choose(width_m: float, height_m: float = 0.0) -> str:
    """grasp type for an object of this graspable width (and height)"""
    return "power" if width_m >= TYPES["power"]["min_width_m"] else "pinch"


def write_runner_cfg(path: str) -> dict:
    cfg = {"grip_joint": GRIP_JOINT, "grip_delta": GRIP_DELTA, "grip_lower": LOWER[GRIP_JOINT], "default_type": "power",
           "types": {n: {"open": t["open"], "closed": t["closed"]} for n, t in TYPES.items()}}
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
    return cfg
