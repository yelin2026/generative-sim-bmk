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
# x2: with the wuji-sim torque limits (0.17-0.67 N m) the apple held 1/5, the lying toy box 4/5, the upright toy
# box 1/5 (hand_subtests 12-07); x2 + finger friction 1.0: apple 8/10, cans 5/5. x3 no better on the box.
HAND_EFFORT_SCALE = 2.0
# finger friction: GalaxeaManipSim finger material 1.0 (robots/bimanual.py); wuji-sim's 0.7 is a scene default
HAND_MU = 1.0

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
        # thumb already across (cmc_abd -1.0) while the hand comes in: tip beside the palm on the wrist side
        # (x 0.07, y 0.087, z -0.074), clear of the object; the fist swings it onto the object.
        # Tried 12-07 and dropped: thumb parked flat (cmc_abd 0): swept the cans out (0/5); thumb pulled back
        # (cmc_flex -0.3) + object centre at the finger roots (z = -0.14 + w/2): apple 7/10 (this: 8/10)
        "open": _pose((0.0, -1.0, 0.0, 0.0), {f: (0, 0, 0) for f in FINGERS}),
        "pre": _pose((0.2, -1.0, 0.2, 0.2), {f: (0.3, 0.3, 0.2) for f in FINGERS}),
        "closed": FIST,
        # nominal object centre (6.5 cm can; y from tcp_for_width); closing pulls the object ~3 cm towards the wrist
        # (cans settle at x -0.021, y 0.058, z -0.10 in the closed hand)
        "tcp_xyz": [-0.03, 0.056, -0.13],
        "approach": [0.0, 1.0, 0.0],
        "closing": [0.0, 0.0, -1.0],          # thumb / thenar pocket (wrist side) -> fingertips; object long axis along x
        "max_width_m": 0.085,
        "min_width_m": 0.04,
        "pre_back_m": 0.20,
    },
    # thumb-index tip pinch (wuji-sim pinch preset) for thin small items; the other fingers stay straight
    "pinch": {
        "open": OPEN,
        "pre": {j: (0.4 * PINCH[j] if j.startswith("r_index") else 0.0) for j in JOINTS},   # thumb stays open (out of the way)
        "closed": PINCH,
        "tcp_xyz": [-0.0047, 0.0788, -0.155],     # thumb and index tips meet here (pinch closed, no object)
        "approach": [0.0, 1.0, 0.0],
        "closing": [-1.0, 0.0, 0.0],
        "max_width_m": 0.03,                      # NOT verified on an object (none of the nine tasks needs it)
        "min_width_m": 0.0,
        "pre_back_m": 0.20,
    },
}
# hook: closed = r_index_finger_mcp_flex more than GRIP_DELTA above its lower limit (-1.047), i.e. > 0.453 rad.
# open 0 (1.047 above), power pre 0.3 (1.347), pinch pre 0.28 (1.327); closed on the test objects 0.59-1.2 rad
# (1.64-2.25 above; hand_subtests 12-07), closed empty 1.3 (power) / 0.7 (pinch)
GRIP_DELTA = 1.5
PALM_Y = 0.018            # palm front (collider) in right_arm_link7 y
STANDOFF_M = 0.005        # palm stops this far before the object


def tcp_for_width(typ: str, depth_m: float, width_m: float = 0.0):
    """TCP (object grasp point) in right_arm_link7 for an object with extent depth_m along the approach and width_m
    along the closing axis (z, finger direction).
    power: object centre, palm STANDOFF_M in front of it (tcp_xyz is the 6.5 cm can); width_m only for the caller's
    width check.
    pinch: the point where the thumb and index tips meet (fixed). The wuji-sim pinch is tip to tip: the thumb comes
    in along -x, the index tip curls in the y-z plane (x 0.017 -> -0.005), so it only holds thin items; a lateral
    pinch of the 4.9 cm toy box (object beside the index) failed 0/5 (index missed or landed on the top, 12-07)."""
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


# ---- grasp rule per object (hand_subtests 12-07, 10 seeds, +-1 cm / +-10 deg) ----
# round (near-square footprint): apple top 9/10 (nominal tcp z -0.13), cans side 10/10 each.
# box (upright toy box 4.9 x 7.3 x 9.7): close across the NARROWEST horizontal side with the far face at the finger
# roots (tcp z = MCP_Z + width/2) so the fingers wrap the far side face: top 9/10, side 9/10; across 7.3 cm: top 5/10,
# side 5/10; nominal tcp z (fingers land on the top edge): side 1-6/10. Lying box (4.9 cm tall, across 7.3): 3-6/10.
MCP_Z = -0.14             # finger roots (lower palm edge) in right_arm_link7 z
ROUND_TOL = 0.10          # footprint |x - y| / max(x, y) below this = round (cans, fruit)
TALL_RATIO = 1.3          # round object taller than this x its width -> side grasp (cans); else from the top


def grasp_rule(size_m, shape: str = "") -> dict:
    """grasp for an upright object of object-frame size (x, y, z) m (z up).
    returns mode ("top": palm down, approach -z_world; "side": palm towards the object, approach horizontal),
    width_axis (object axis the hand closes across = along the fingers, link7 z; 0 = x, 1 = y), depth_axis (object
    axis along the approach), zf (grasp centre height / object height), type, width_m, depth_m, and tcp_xyz (link7)
    for this object. shape "round" / "box" overrides the footprint test."""
    sx, sy, sz = (float(v) for v in size_m)
    rnd = shape == "round" or (shape != "box" and abs(sx - sy) / max(sx, sy, 1e-6) < ROUND_TOL)
    w_ax = 0 if sx <= sy else 1                       # narrowest horizontal side
    width = (sx, sy)[w_ax]
    mode = "side" if (rnd and sz > TALL_RATIO * width) else "top"
    depth_ax = 2 if mode == "top" else 1 - w_ax
    depth = (sx, sy, sz)[depth_ax]
    typ = "power" if width >= TYPES["power"]["min_width_m"] else "pinch"
    tcp = tcp_for_width(typ, depth, width)
    if typ == "power" and not rnd:
        tcp[2] = MCP_Z + width / 2
    return {"mode": mode, "type": typ, "width_axis": w_ax, "depth_axis": depth_ax, "zf": 0.5 if mode == "top" else 0.45,
            "width_m": round(width, 4), "depth_m": round(depth, 4), "round": rnd,
            "fits": width <= TYPES[typ]["max_width_m"], "tcp_xyz": [round(v, 4) for v in tcp]}
