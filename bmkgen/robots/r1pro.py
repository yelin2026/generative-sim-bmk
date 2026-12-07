"""Galaxea R1 Pro + Wuji Hand 2.2 on the right arm (robot.preset r1pro): s3 profile / card values, footprint, init pose,
controller facts. Interface contract: docs/R1PRO.md.

Sources (copied, not guessed; s5 runs on the devboxes with only the bmkgen package shipped, so the numbers live here):
  kinematics    {assets_root}/robot/galaxea_r1pro/r1pro/urdf/r1pro_original_mirror.urdf (base_link on the floor: wheel
                centres 0.07 m above it, wheel radius 0.07 m) + the Wuji hand mounted on right_arm_link7
  robot config  tools/xrobot/robots/r1pro.json (end effector wuji_hand): joint names, torso_search, q_rest, other_arm,
                collision spheres, mount offset, TCP, tool axes, hand open / closed (12-07 xrobot hang-cup L1)
  footprint     URDF base meshes (12-07): base_link visual x -0.392..0.235, y +-0.337; rear wheel to x -0.397, front
                wheels to x 0.239 -> front 0.25 / back 0.40 / half width 0.34 around base_link (the base origin is not
                the chassis centre: the torso column sits at x -0.079)
  base          holonomic, moved on the virtual joints base_footprint_{x,y,rz}_joint (z / rx / ry locked): no squat;
                the reach height changes with the torso joints 1-3 (pitch chain: knee / hip / waist), joint 4 (yaw) held
  hand          Wuji Hand 2.2 right, 20 dofs r_*; grasp widths from bmkgen/robots/r1pro_hand.py when present (other
                session), else WUJI_MAX_W_FALLBACK
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

URDF_REL = "robot/galaxea_r1pro/r1pro/urdf/r1pro_original_mirror.urdf"     # under the assets root
USD_REL = "robot/galaxea_r1pro/r1pro_wuji.usda"                            # combined R1 Pro + Wuji (tools/r1pro/build_r1pro_wuji.py)
BASE_LINK = "base_link"
BASE_JOINTS = {"x": "base_footprint_x_joint", "y": "base_footprint_y_joint", "yaw": "base_footprint_rz_joint"}
LOCKED_JOINTS = ["base_footprint_z_joint", "base_footprint_rx_joint", "base_footprint_ry_joint"]
ARM = [f"right_arm_joint{i}" for i in range(1, 8)]
LEFT_ARM = [f"left_arm_joint{i}" for i in range(1, 8)]
TORSO = [f"torso_joint{i}" for i in range(1, 5)]
# torso joints the IK moves with the arm: j1 knee, j2 hip, j3 waist pitch; j4 (yaw) stays 0. xrobot torso_search
# (-0.6..1.2, -2.0..0.5, -1.0..1.2) widened to hold the official poses below (URDF limits j1 -1.13..1.83,
# j2 -2.79..2.53, j3 -1.83..1.57)
TORSO_SEARCH = {"torso_joint1": (-0.6, 1.7), "torso_joint2": (-2.6, 0.5), "torso_joint3": (-1.2, 1.2)}
# torso postures of the open-source R1 Pro stacks (side-session notes galax_refs_extract.md: OmniGibson R1Pro low /
# middle / high, GalaxeaManipSim table-top): IK seeds and torso_hint candidates
TORSO_POSES = {"low": [1.6, -2.5, -0.94, 0.0], "middle": [1.025, -1.45, -0.47, 0.0], "high": [0.45, -0.4, 0.0, 0.0],
               "table": [0.7, -1.4, -0.9, 0.0], "upright": [0.0, 0.0, 0.0, 0.0]}
TORSO_UPRIGHT = {j: 0.0 for j in TORSO}
# right arm rest = xrobot q_rest (NB: with the torso upright this holds the TCP 0.33 m right of the shoulder, ~0.42 m
# ahead of the base origin at z 1.56 m: above counters, not inside the chassis outline)
Q_REST = {"right_arm_joint1": -1.0, "right_arm_joint2": -0.8, "right_arm_joint3": 0.0, "right_arm_joint4": -1.2,
          "right_arm_joint5": 0.0, "right_arm_joint6": 0.0, "right_arm_joint7": 0.0}
OTHER_ARM = {"left_arm_joint1": 0.0, "left_arm_joint2": 1.5, "left_arm_joint4": -1.5}      # left arm parked
SHOULDER_LINK = "right_arm_link1"
COLLISION_SPHERES = [            # [link, xyz in the link frame, radius] (xrobot r1pro.json)
    ["base_link", [0, 0, 0.2], 0.33],
    ["torso_link1", [0, 0, 0.15], 0.14], ["torso_link2", [0, 0, 0.1], 0.13], ["torso_link3", [0, 0, 0.05], 0.12],
    ["torso_link4", [0, 0, 0.2], 0.13],
    ["right_arm_link2", [0, 0, 0], 0.06], ["right_arm_link3", [0, 0, 0], 0.06], ["right_arm_link4", [0, 0, 0], 0.06],
    ["right_arm_link5", [0, 0, 0], 0.05], ["right_arm_link6", [0, 0, 0], 0.05]]

# Wuji Hand 2.2 (xrobot r1pro.json end_effectors.wuji_hand)
WUJI = {
    "mount_link": "right_arm_link7", "mount_xyz": [-0.0295, 0.0, -0.03], "mount_rpy": [0.0, 0.0, 0.0],
    "ee_link": "right_arm_link7",
    "tcp_xyz": [-0.0101, 0.0792, -0.127],          # thumb-index pinch point in right_arm_link7
    "approach": [0.0, 1.0, 0.0],                   # palm normal (+y of r_mount)
    "closing": [-1.0, 0.0, 0.0],                   # thumb -> index
    "hand_open": {"r_index_finger_mcp_flex": 0.35, "r_index_finger_mcp_abd": 0.0, "r_index_finger_pip": 0.35,
                  "r_index_finger_dip": 0.21, "r_thumb_cmc_flex": 0.2193, "r_thumb_cmc_abd": -0.3237, "r_thumb_mcp": 0.532,
                  "r_thumb_ip": -0.206, "r_middle_finger_mcp_flex": 1.3, "r_middle_finger_pip": 1.4,
                  "r_middle_finger_dip": 0.9, "r_ring_finger_mcp_flex": 1.3, "r_ring_finger_pip": 1.4,
                  "r_ring_finger_dip": 0.9, "r_pinky_mcp_flex": 1.3, "r_pinky_pip": 1.4, "r_pinky_dip": 0.9},
    "hand_closed": {"r_index_finger_mcp_flex": 1.0, "r_index_finger_mcp_abd": 0.0, "r_index_finger_pip": 1.0,
                    "r_index_finger_dip": 0.6, "r_thumb_cmc_flex": 0.6267, "r_thumb_cmc_abd": -0.925, "r_thumb_mcp": 1.52,
                    "r_thumb_ip": -0.5884, "r_middle_finger_mcp_flex": 1.3, "r_middle_finger_pip": 1.4,
                    "r_middle_finger_dip": 0.9, "r_ring_finger_mcp_flex": 1.3, "r_ring_finger_pip": 1.4,
                    "r_ring_finger_dip": 0.9, "r_pinky_mcp_flex": 1.3, "r_pinky_pip": 1.4, "r_pinky_dip": 0.9},
}
HAND_GRIP_JOINT = "r_index_finger_mcp_flex"        # judge hook gripper state (docs/R1PRO.md)
# TODO(r1pro_hand): grasp width limits of the Wuji hand per grasp type; bmkgen/robots/r1pro_hand.py (other session)
# owns them, these are the fallback until it exists
WUJI_MAX_W_FALLBACK = {"power": 0.085, "pinch": 0.06}

BASE_HEIGHT_M = 0.0                                # base_link on the floor
FOOTPRINT_FB = (0.25, 0.40, 0.34)                  # front, back, half width around base_link (see the header)
FOOTPRINT_M = [FOOTPRINT_FB[0], FOOTPRINT_FB[1], 2 * FOOTPRINT_FB[2]]   # card spec_sheet.footprint_m [front, back, wide]
FOOTPRINT_RADIUS_M = 0.40                          # contract robot_radius_m: rear extent of the chassis
CONTROL_HZ = 30.0
PHYSICS_HZ = 120.0


def hand_limits() -> Dict[str, float]:
    """max grasp width per grasp type: r1pro_hand's when that module exists, else the fallback"""
    try:
        from . import r1pro_hand as H                       # noqa: WPS433 - optional (written by another session)
        for name in ("MAX_WIDTH_M", "MAX_GRASP_WIDTH_M", "WIDTH_MAX_M"):
            v = getattr(H, name, None)
            if isinstance(v, dict) and v:
                return {str(k): float(x) for k, x in v.items()}
        f = getattr(H, "max_width", None)
        if callable(f):
            return {k: float(f(k)) for k in WUJI_MAX_W_FALLBACK}
    except Exception:  # noqa: BLE001
        pass
    return dict(WUJI_MAX_W_FALLBACK)


def max_width() -> float:
    return max(hand_limits().values())


def tool_offset() -> np.ndarray:
    """4x4 TCP in the ee link (right_arm_link7): z = approach (palm normal), y = closing (thumb -> index), x = y x z,
    origin at the pinch point (as tools/xrobot/plan_xrobot.py)"""
    az, cy = np.asarray(WUJI["approach"], float), np.asarray(WUJI["closing"], float)
    off = np.eye(4)
    off[:3, :3] = np.column_stack([np.cross(cy, az), cy, az])
    off[:3, 3] = WUJI["tcp_xyz"]
    return off


def init_joints() -> Dict[str, float]:
    """start posture (rad): torso upright, right arm at q_rest, left arm parked, hand open"""
    return {**TORSO_UPRIGHT, **Q_REST, **OTHER_ARM, **WUJI["hand_open"]}


def control() -> dict:
    return {"physics_hz": PHYSICS_HZ, "control_hz": CONTROL_HZ, "physics_step": PHYSICS_HZ,
            "runner": "evaluate_sim_bmk tools/r1pro/run_episode.py", "interface": "r1pro-bmk/0.1",
            "actions": [{"name": "q", "joints": TORSO + ARM + list(WUJI["hand_open"]),
                         "note": "absolute targets (torso / right arm / hand), rows per control step"},
                        {"name": "base", "dims": ["x", "y", "yaw_deg"], "frame": "world",
                         "note": "runner rate-limits to 0.6 m/s, 90 deg/s (virtual joints)"},
                        {"name": "hand", "range": [0.0, 1.0], "note": "closure 0 open .. 1 closed, optional grasp_type pinch | power"},
                        {"name": "done"}],
            "stance_tolerance": [0.01, 2.0],         # virtual base joints: TCP tracking 0.3 cm (xrobot)
            "body_joints": TORSO, "base_joints": BASE_JOINTS, "other_arm": OTHER_ARM,
            "hand": {"grip_joint": HAND_GRIP_JOINT, "open": WUJI["hand_open"], "closed": WUJI["hand_closed"],
                     "max_width_m": hand_limits()}}


def profile(urdf) -> dict:
    """s3 profile (same keys as s3_robot._g2_profile / g1.profile): one arm chain base_link -> right_arm_link7 over the
    torso + 7 arm joints, TCP at the Wuji pinch point, torso joints 1-3 searched by the IK, joint 4 held"""
    tuck = {**TORSO_UPRIGHT, **Q_REST}
    lean = dict(tuck, torso_joint1=0.6, torso_joint2=-1.2, torso_joint3=0.6)          # lowered torso
    fwd = dict(tuck, right_arm_joint1=-1.4, right_arm_joint2=-0.2, right_arm_joint4=-1.0)
    search = {k: list(v) for k, v in TORSO_SEARCH.items()}
    search["torso_joint4"] = [0.0, 0.0]
    arm = {"name": "right", "base_link": BASE_LINK, "joints": TORSO + ARM, "ee_link": WUJI["ee_link"],
           "ee_offset": tool_offset().ravel().tolist(), "tuck": tuck,
           "ik": {"search": search, "arm_joints": ARM, "constraints": [], "seeds": [tuck, lean, fwd], "rest": tuck,
                  "shoulder_link": SHOULDER_LINK, "params": {"joint_margin": 0.05}}}
    hand_j = list(WUJI["hand_open"])
    grippers = {"right": {"kind": "dexterous", "base_link": WUJI["mount_link"], "joints": hand_j, "pads": [],
                          "open_q": 0.0, "closed_q": 1.0,
                          "command": {"field": "hand", "open": 0.0, "closed": 1.0}}}
    init = {"arms": {"right": dict(Q_REST), "left": dict(OTHER_ARM)}, "waist": dict(TORSO_UPRIGHT),
            "hand": dict(WUJI["hand_open"]), "source": "tools/xrobot/robots/r1pro.json q_rest / other_arm / hand_open"}
    wheels = [l for l in ("wheel_motor_link1", "wheel_motor_link2", "wheel_motor_link3") if l in getattr(urdf, "links", {})]
    return {"kind": "r1pro", "arms": [arm], "grippers": grippers, "init": init, "base_links": [BASE_LINK],
            "wheel_links": wheels, "head_links": [], "source": "code"}


def chain(urdf_path: str):
    """bmkgen.kin chain base_link -> TCP (Wuji pinch point) of the R1 Pro URDF"""
    from .. import kin
    U = kin.URDF(urdf_path)
    return U.chain(BASE_LINK, WUJI["ee_link"], ee_offset=tool_offset(), q_default={**TORSO_UPRIGHT, **Q_REST})


def deg(q: Dict[str, float]) -> Dict[str, float]:
    return {k: round(math.degrees(v), 3) for k, v in q.items()}
