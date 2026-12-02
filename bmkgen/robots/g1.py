"""Unitree G1 29 DoF + Dex1 two-finger hands (robot.preset g1): s3 profile, card values, controller facts.

Sources (measured, not guessed):
  URDF          bmkgen/robots/g1_dex1.urdf (Agent2FootAct make_g1_urdf.py from the base-fix USD's PhysX joints)
  pelvis height 0.793 m standing (kosmo/build_tasks.py PELVIS_Z: feet at z = 0)
  footprint     0.25 m around the pelvis (contracts/kosmo_g1.yaml robot_radius_m: shoulders ~0.45 m wide)
  Dex1          inner pads 0.12 m apart open (run_episode.py --probe-gripper 2026-11-24), 60 N limit
                (unitree_g1_loco README), pads 28.4 mm wide, TCP = pad centre 0.12 m along ee +z (g1_dex1_embodiment.json)
  control       floating (walking, GEAR-SONIC): physics 200 Hz / control 25 Hz; fixed base: 120 / 30
                (tools/g1/run_episode.py); actions q / gripper / base_goal / nav_goal / ee (configs/g1_interface.yaml)
  walking       base_goal arrival tolerance 6 cm / 6 deg, single goal +-10 cm / 10 deg, after correction steps 1-6 cm
                (unitree_g1_loco README, tools/g1/README_sonic.md)
  init pose     TUCKED (forearms folded at the chest; kosmo/build_tasks.py: READY put both hands on the counter edge)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

URDF = Path(__file__).with_name("g1_dex1.urdf")
URDF_REF = "bmkgen:robots/g1_dex1.urdf"             # what the robot card stores (kin.resolve: any host)
# BMK1 Dex1 physics (copy of evaluate_sim_bmk / unitree_g1_loco kosmo/physics/physics_overrides.usda, md5 72d08e2f):
# finger 2 mimics finger 1 (only finger 1 driven, 3000 N/m, 60 N cap, armature 0.03), finger bodies without collisions,
# rubber pads (mu 1.2 / 1.0, torsional patch). The G1 runner does not load it: task USDs sublayer it (kosmo/build_tasks.py)
PHYSICS_LAYER = Path(__file__).with_name("g1_dex1_physics.usda")
PHYSICS_LAYER_REF = "bmkgen:robots/g1_dex1_physics.usda"
PELVIS_Z = 0.793
FOOTPRINT_RADIUS_M = 0.25
# stance footprint (deep, wide) for s5: torso / toes reach ~0.16 m in front of the pelvis, shoulders 0.5 m wide; the
# 0.25 m radius as the front distance kept the pelvis 0.30 m from a table edge, the 0.44 m arm then reached only
# ~0.14 m into the table and s4 found no stance at all (11-30 feas1 home scene: 30/30 candidates dropped)
FOOTPRINT_M = (0.32, 0.50)
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM_J = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
ARM = {s: [f"{s}_{j}_joint" for j in ARM_J] for s in ("left", "right")}
EE = {s: f"{s}_ee_link" for s in ("left", "right")}
TCP_M = 0.12                       # pad centre along ee +z
FINGERS = {s: [f"{s}_hand_Joint1_1", f"{s}_hand_Joint2_1"] for s in ("left", "right")}
# closed position of finger 1: the pads meet at q = 0.025 (dex1_subtests T1, 2026-11-30: gap 90.1 mm at -0.02, 2 mm per mm
# of q, 0.1 mm at 0.025); the walking USD's limit is 0.05, past 0.025 the fingers pass through each other (no self
# collision) -> the BMK1 layer's closed target +0.0245
DEX1_Q_CLOSED = 0.0245
DEX1 = {"kind": "parallel", "max_width_m": 0.12, "min_width_m": 0.0, "max_force_n": 60.0, "finger_length_m": 0.0495,
        "pad_width_m": 0.0284, "command": {"field": "gripper", "open": 0.0, "closed": 1.0}}
# IK limits that keep the walking controller happy: SONIC walks / turns only with the torso upright (README_sonic:
# waist yaw 1.3-2.25 rad -> an in-place turn drifted 1.3 m), so the waist yaw is kept small, roll locked; pitch
# (bend forward) up to 0.30 rad (bending is supported to 0.52 rad, but the arms then work above the counter edge)
WAIST_YAW_MAX = 0.35
WAIST_PITCH = (0.0, 0.30)
ELBOW_Y_M = 0.10                   # |elbow y| in the torso frame (elbow at 0.147 m with the arm hanging): off the torso
TUCKED_DEG = {"shoulder_pitch": 8.6, "shoulder_roll": 6.9, "shoulder_yaw": 0.0, "elbow": 83.1,
              "wrist_roll": 0.0, "wrist_pitch": 0.0, "wrist_yaw": 0.0}


def tucked(side: str) -> dict:
    sg = 1.0 if side == "left" else -1.0
    return {f"{side}_{j}_joint": math.radians(v * (sg if j == "shoulder_roll" else 1.0)) for j, v in TUCKED_DEG.items()}


def control(base: str) -> dict:
    floating = base != "fixed"
    return {"physics_hz": 200.0 if floating else 120.0, "control_hz": 25.0 if floating else 30.0,
            "physics_step": 200.0 if floating else 120.0,      # what phys_ranges.sim_rate reads (s1b test rate)
            "runner": "evaluate_sim_bmk tools/g1/run_episode.py", "interface": "g1-bmk/0.1",
            "actions": [{"name": "q", "joints": WAIST + ARM["left"] + ARM["right"], "note": "absolute targets, one row per control step"},
                        {"name": "gripper", "dims": ["left", "right"], "range": [0.0, 1.0]},
                        {"name": "ee", "note": "palm poses in the pelvis frame, runner IK (tools/g1/arm_ik.py)"}]
            + ([{"name": "base_goal", "dims": ["dx", "dy", "dyaw"], "frame": "pelvis", "tolerance": [0.06, 6.0]},
                {"name": "nav_goal", "note": "world pose, map + A* + path tracking (unitree_g1_loco nav.py)"}] if floating else []),
            "stance_tolerance": [0.10, 10.0] if floating else [0.0, 0.0],
            "pad_width_m": DEX1["pad_width_m"],
            # fingertip beyond the end of the pads' contact zone (g1_dex1_embodiment.json: tip 27.3 mm, contact 24.8 mm
            # past the TCP): a top grasp on a table touches the object with the pads only above tip clearance + this
            "pad_tip_m": 0.0025,
            "body_joints": WAIST, "fingers": FINGERS}


def profile(urdf) -> dict:
    """s3 profile (same keys as s3_robot._g2_profile): arm chains waist + 7 arm joints, IK limits, Dex1 grippers"""
    search = {"waist_yaw_joint": [-WAIST_YAW_MAX, WAIST_YAW_MAX], "waist_pitch_joint": list(WAIST_PITCH)}
    ee_off = np.eye(4)
    ee_off[2, 3] = TCP_M
    arms = []
    for side in ("left", "right"):
        tuck = dict({j: 0.0 for j in WAIST}, **tucked(side))
        reach_fwd = dict(tuck, **{f"{side}_shoulder_pitch_joint": -1.2, f"{side}_elbow_joint": 0.6})
        reach_low = dict(tuck, **{f"{side}_shoulder_pitch_joint": -0.6, f"{side}_elbow_joint": 0.3, "waist_pitch_joint": 0.2})
        elbow = {"kind": "point", "link": f"{side}_elbow_link", "frame": "torso_link", "axis": 1, "name": "elbow_out",
                 "lo": ELBOW_Y_M if side == "left" else None, "hi": -ELBOW_Y_M if side == "right" else None, "coef": {}}
        arms.append({"name": side, "base_link": "base_link", "joints": WAIST + ARM[side], "ee_link": EE[side],
                     "ee_offset": ee_off.ravel().tolist(), "tuck": tuck,
                     "ik": {"search": search, "arm_joints": ARM[side], "constraints": [elbow],
                            "seeds": [tuck, reach_fwd, reach_low], "rest": tuck,
                            "shoulder_link": f"{side}_shoulder_pitch_link", "params": {"joint_margin": 0.05}}})
    grippers = {side: {"kind": "parallel", "base_link": f"{side}_hand_base_link", "joints": FINGERS[side], "pads": [],
                       "open_q": 0.0, "closed_q": 1.0, "command": DEX1["command"]} for side in ("left", "right")}
    init = {"arms": {s: tucked(s) for s in ("left", "right")}, "waist": {j: 0.0 for j in WAIST},
            "source": "kosmo/build_tasks.py TUCKED_DEG"}
    return {"kind": "g1", "arms": arms, "grippers": grippers, "init": init, "base_links": ["base_link"],
            "wheel_links": [], "head_links": [], "source": "code"}


def tcp_in_hand(side: str = "right") -> np.ndarray:
    """4x4 TCP (pad centre; +z along the fingers, +y jaw axis) in the {side}_hand_base_link frame: the URDF ee_link
    rotation, then TCP_M along its +z"""
    from .. import kin
    T = kin.URDF(str(URDF)).link_transform(f"{side}_hand_base_link", EE[side], {})
    off = np.eye(4)
    off[2, 3] = TCP_M
    return T @ off


def rig(side: str, usd: str, max_force: float) -> dict:
    """physics_tests gripper rig for the Dex1 (s1b grasp_hold / carry): the BMK1 physics layer on the robot (finger 2
    mimics finger 1, pads only), finger 1 driven from the lower (open) to the upper limit (run_episode.py FINGER_OPEN /
    FINGER_SHUT); robot pinned at the pelvis"""
    return {"usd": usd, "arm": side, "drive_joint": FINGERS[side][0], "mimic_joints": FINGERS[side][1:],
            "physics_layer": PHYSICS_LAYER_REF,
            "base_link": f"{side}_hand_base_link", "center_offset": tcp_in_hand(side).ravel().tolist(),
            "pad_links": [f"{side}_hand_Link1_3", f"{side}_hand_Link2_3"], "robot_base_link": "pelvis",
            "max_width_m": DEX1["max_width_m"], "drive_max_force": float(max_force), "closed_tol": 0.002,
            # the G1 runner's rule (agreed 2026-11-30 with its session): target = the joint's other limit (0.05 on the
            # walking USD: full 60 N on thin parts, 3000 N/m x error), pulled back to 0.0245 while finger 1 is past it
            "empty_close_q": DEX1_Q_CLOSED, "empty_close_hyst": 0.001,
            "finger_v": 0.1,               # run_episode.py FINGER_V default (m/s)
            # the runner's articulation settings (unitree_g1_loco sonic.configure_usd: SOLVER_ITERS 8 / 4, self collision off)
            "articulation": {"root": "pelvis", "iters": [8, 4], "self_collision": False}}
