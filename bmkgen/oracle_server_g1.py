"""Reference-solution policy server for the Unitree G1 (evaluate_sim_bmk tools/g1/run_episode.py --base floating --truth):
executes the G1 plan of one layout (bmkgen/robots/g1_task.py plan) from ground truth (obs["truth"]). Not a policy: it
only proves that a layout + assets + judge chain is solvable by the walking G1. Generalises the K03 drink pick of
tools/g1/cart_push_policy.py (same IK, world-fixed palm servo, stand-point correction rule).

  python3 bmkgen/oracle_server_g1.py --plan <plan_g1.json> --port 19471 --code <evaluate_sim_bmk checkout> [--policy oracle]

Policies: oracle | stand_still (hold the start posture) | declare_done (claims done at once) | flail (arm sweeps).
pick_place phases:
  walk_g   nav_goal to the grasp stance (relative to the pelvis), then base_goal corrections until the stand point is
           within STAND_TOL (K03 run g1f: 6 cm sideways put the drink at the reach limit), at most BASE_TRIES
  plan_g   base stopped (explicit zero base_vel: a goal still being walked moved the robot during a grasp, K03 G1b);
           palm targets for every grasp x palm flip {0, 180 deg} x waist yaw {0, +-15 deg}, best runner-IK cost
           (tools/g1/arm_ik.ArmKin); a top grasp is raised until the fingertips clear the support by TIP_CLEAR
  waist -> raise (via point near the body) -> pre (PRE_BACK back along the approach) -> grasp -> close -> lift
  carry    palm to a carry pose near the body (pelvis frame), waist back to 0
  walk_p   nav_goal + base_goal corrections to the place stance
  place    the held object's origin onto the plan's place target (palm moved by target - object, orientation kept),
           PLACE_ABOVE higher, then release -> up -> back -> home -> hold
  staged place (place_slot by default, ORACLE_PLACE_STAGE=slot|all|off; 12-08 PLC-2):
           walk_p to the stage STAGE_BACK behind the place stance (all turning away from the counter) -> tuck (palm low
           and close) -> approach (straight to the place stance) -> hoist (item straight up to the place_pre height,
           palm square to the slot, item upright) -> place_pre (over the slot, Cartesian) -> place_hold -> place_fix
           (measured item error) -> place (down to TOUCH_ABOVE) -> place_touch x2 (item bottom RELEASE_GAP over the
           surface, within the judge's 4 cm) -> release -> retreat (palm back along its x) -> up -> back -> home
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

GRIP_CENTRE = np.array([0.095, 0.0, 0.014])   # pad centre in the runner's palm frame (cart_push_policy GRIP_CENTRE)
TIP_BEYOND = 0.0273                           # fingertip beyond the pad centre along the fingers (Dex1 embodiment)
TIP_CLEAR = 0.006                             # fingertips above the support at the grasp
PRE_BACK, PRE_UP, LIFT, PLACE_ABOVE = 0.10, 0.04, 0.12, 0.012
# K03 rules of the G1 session (cart_push_policy drink_step / grasp_stand, 11-30): SONIC places the stand to ~5 cm / 6 deg,
# finer corrections do not converge -> accept that and plan the arm from where the pelvis is
STAND_TOL = (0.05, math.radians(6))
RAISE_X, RAISE_UP = 0.06, 0.06                # via point: palm at most this far in front of the pelvis, this much higher
DRIFT_MAX, GRASP_TOL, GRASP_TRIES = 0.08, 0.035, 2   # abort a grasp on base drift / grip centre off the object; retries
SIDE_YAWS = range(-60, 41, 10)                # side grasps: level palm (z up), yaw in the pelvis frame (K03 drinks)
BASE_TRIES = 4
MAX_IK_COST = 0.015                           # K03: grasp plan residual above this missed / fell
SERVO_GAIN = 0.0                              # per control step: measured palm error integrated into the command
SERVO_CLIP = 0.08                             # (sub-test O3: the arm sags 6-7 cm below its IK pose when reaching out)
RAISE_MIN_X = 0.22                            # via point: palm at least this far in front of the pelvis
RAISE_BACK = 0.10                             # ... and this much closer than the pre-grasp (12-07: the K03 x <= 0.06 put
                                              # the palm into the torso, the arm pushed the pelvis 12-17 cm away)
SERVO_REACH_OK = 0.02                         # integrate the palm error only while the runner IK reaches the target
DRIFT_TOL = 0.03                              # base drift from the stance after the waist turn that triggers a re-stand
WAISTS = [0.0, math.radians(15), math.radians(-15)]
# waist yaw as a free IK variable (12-08 g1-waist-ik): when the arm alone misses a grasp / place target by more than
# WAIST_FREE_ABOVE, the whole-upper-body IK (tools/g1/arm_ik.ik_whole, waist roll / pitch held at 0) proposes a waist
# yaw within +-WAIST_YAW_LIM (the runner's EE_WAIST_BOUNDS), candidates around it are scored with the arm IK at that
# waist (pre / grasp / lift share one waist). Offline (runner, 228 palm targets): arm only 20 reachable, + waist 103.
WAIST_FREE = os.environ.get("ORACLE_WAIST_FREE", "1") == "1"
WAIST_YAW_LIM = float(os.environ.get("ORACLE_WAIST_YAW_LIM", "0.5"))
WAIST_FREE_ABOVE = 0.005
WAIST_COST_PER_RAD = 0.002                    # prefer the smaller waist turn among equally good candidates
WAIST_TOP_OPTS = 6                            # grasp options re-solved with the free waist
QUICK_TOP = 10                                # grasp options kept after the quick ranking (one IK on the grasp pose)
SEEDS = [dict(shoulder_pitch_joint=0.2, shoulder_roll_joint=-0.2, elbow_joint=0.6),
         dict(shoulder_pitch_joint=-0.6, shoulder_roll_joint=-0.3, shoulder_yaw_joint=0.3, elbow_joint=0.0)]
CARRY_POSE = [0.20, -0.20, 0.18]              # palm position (pelvis frame) while walking with the object: close and
                                              # high (0.28 ahead / 0.08 up hit the counter edge before the stance, 12-07)
HOME_Q = [0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0]
ARM_R = [f"right_{j}" for j in ("shoulder_pitch_joint", "shoulder_roll_joint", "shoulder_yaw_joint", "elbow_joint",
                                "wrist_roll_joint", "wrist_pitch_joint", "wrist_yaw_joint")]
# pre / grasp / lift as joint rows of the oracle IK in the planning pelvis frame (sub-test D, 12-07): the world-fixed
# ee servo fed back the pelvis drift (the pelvis steps back, the target stays, the arm reaches further, the pelvis steps
# back more): 15-22 cm drift squatting, while the pelvis-fixed joint move is checked at the grasp and re-planned
JOINT_GRASP = os.environ.get("ORACLE_JOINT_GRASP", "1") == "1"
REGRASP_MAX = 2
# ORACLE_ARM_STOP=1 (default off, g1-squat-oracle 12-08): switch on the runner ARM_CONTACT_STOP (evaluate_sim_bmk
# g1-squat-loco ccbeb62); a hand / arm pushing on furniture freezes the arm (obs arm_blocked) instead of pushing the
# pelvis away (table edge, squatting: 16 -> 0.5 cm; the "34-40 cm squat drift" of sub_c1D-c3D was the hand pushing +
# the walk-back counted as drift). Blocked while reaching (clear / raise / pre / grasp / align / backoff): release,
# palm straight back, re-plan without that grasp option (BLOCK_REPLANS), then the usual abort / re-stand; in any other
# phase: release and go on.
ARM_STOP = os.environ.get("ORACLE_ARM_STOP", "0") == "1"
BLOCK_REPLANS = 2
UNBLOCK_BACK, UNBLOCK_UP, UNBLOCK_S = 0.10, 0.0, 1.0   # straight back (up hit the table underside, 12-08 c1)
# "clear" before the raise, squatting only: the hand hangs below the support top and the joint move to the via point
# swept it into the table edge (pelvis pitched ~15 deg). Palm close to the body and straight up to the support top +
# CLEAR_UP first, then a straight world line to the via point (q_path). Standing: phase skipped, raise unchanged.
CLEAR_X, CLEAR_UP = 0.18, 0.08
GRIP_DBG = os.environ.get("ORACLE_GRIP_DBG", "1") == "1"
# round objects (apple, ball: size x ~ y), side grasp, closed loop (12-08 GRS-1, sub-tests G1): open loop the palm
# reached the pre-grasp 2.6-2.9 cm off sideways (arm tracking + pelvis drift), the open Dex1 (inner half gap ~6 cm)
# then pushed the 8.2 cm apple 2-11 cm away; the old re-plan at the grasp changed the waist / option and swept the
# apple further. Now: measure the object in the palm frame at the pre-grasp, correct (ALIGN_TRIES), approach straight
# along the fingers, stop and back off when the object moves (PUSH_TOL), check per palm axis before the close
ROUND_CL = os.environ.get("ORACLE_ROUND_CL", "1") == "1"
GRIP_ROUND = np.array([0.105, 0.0, 0.004])   # object centre in the palm frame at the close: the finger roots are at
                                             # x 0.059, an apple radius 0.041 -> 0.095 pressed it into the palm; held
                                             # apples sat at [0.116, 0, -0.005] (pads centre it in y / z)
ROUND_OK = {"x": (0.096, 0.128), "y": 0.012, "z": 0.02}     # close when the centre is inside this (palm frame)
ALIGN_OK, ALIGN_TRIES, ALIGN_S, SETTLE_S = 0.007, 3, 1.0, 0.3
PUSH_TOL = 0.012                              # object moved this much during the approach: stop, back off, re-align
BACKOFF = 0.07
DEEPEN_TRIES = 2
ROUND_DRIFT = 0.06       # pelvis this far from where the grasp was planned (12-08 f1 L4: 13 cm while aligning, the
ROUND_REPLANS = 2        # corrections chased the swaying pelvis): re-plan from where it stands (plan_g: re-stands
ALIGN_ACCEPT = 0.0175    # relative to the item if out of reach); after ALIGN_TRIES an error above ALIGN_ACCEPT re-plans
TOP_RAISE = os.environ.get("ORACLE_TOP_RAISE", "direct")   # via | direct | ee (top grasps, sub-tests T1 / T2)
TOP_RAISE_S = 3.0
ITEM_AT = (0.37, -0.12)                       # item in the pelvis frame after a re-stand (K03 DRINK_AHEAD / RIGHT_SHIFT)
ITEM_RESTANDS = 2
BACK_M = 0.15
# 12-08 step 1 (precise stance + settle-and-re-solve), both env-switched for A/B sub-tests:
# ORACLE_PRECISE=1 (with the runner's REACH_POLICY=1: the point-reaching policy closes base_goals to 2 cm / 2 deg):
#   stance tolerance PRECISE_TOL, full (not one-axis) base_goal corrections
# ORACLE_SETTLE=1: after the arm reaches the pre-grasp / place-pre pose, hold until the pelvis is still, then re-solve
#   the grasp (place) in the measured pelvis frame once and move again -- a one-shot correction, not the world-fixed
#   ee servo that fed the drift back (sub-test D, 12-07)
PRECISE = os.environ.get("ORACLE_PRECISE", "0") == "1"
PRECISE_TOL = (float(os.environ.get("ORACLE_PRECISE_TOL_M", 0.02)), math.radians(3))
PRECISE_TRIES = 6
SETTLE = os.environ.get("ORACLE_SETTLE", "0") == "1"
# ORACLE_UPRIGHT=1 (opt-in, PLC-3 project g1_episode_env): at the place-pre, turn the palm so the held object stands upright again
UPRIGHT = os.environ.get("ORACLE_UPRIGHT", "0") == "1"
UPRIGHT_MIN_DEG, UPRIGHT_MAX_DEG = 3.0, 45.0


def rot_between(u, v, frac=1.0, max_ang=math.pi):
    """rotation turning unit vector u toward v by frac of the angle (capped at max_ang)"""
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    ax = np.cross(u, v)
    sn, cs = np.linalg.norm(ax), float(np.clip(u @ v, -1, 1))
    if sn < 1e-9 or frac <= 0:
        return np.eye(3)
    ang = min(math.atan2(sn, cs) * frac, max_ang)
    k = ax / sn
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
KEEP_OPT = os.environ.get("ORACLE_KEEP_OPT", "1") == "1"
MEAS_WAIST = os.environ.get("ORACLE_MEAS_WAIST", "0") == "1"   # s1c6: with the v2 reach policy 4/4 fell -> opt-in
# ORACLE_PRECISE: no explicit zero base_vel while the oracle wants the base still -- in the runner an explicit base_vel
# switches the reach policy off and SONIC takes the legs back (stepped the pelvis 4-5 cm, s1c2 12-08); the reach policy
# keeps holding the stance of the last base_goal (REACH_KEEP=1)
SETTLE_MIN_S, SETTLE_MAX_S, SETTLE_V = 0.8, 4.0, 0.03     # s, s, m/s pelvis speed counted as still
PLACE_PRE_UP = 0.15
# place staging (12-08 PLC-2 analysis of 40 failed episodes: the neighbours were knocked by the CARRIED item while the
# robot walked / turned into the place stance -- carry height puts the item bottom ~0.90 m, below the can tops ~1.0 m,
# 0.30 m ahead and 0.20 m right of the pelvis, in line with the right neighbour): stop STAGE_BACK behind the place
# stance, hoist the item to the place_pre height (bottom PLACE_ABOVE + PLACE_PRE_UP over the target) with the palm
# turned square to the neighbour line (approach along the stance heading, fingers not between the neighbours), then
# step straight forward to the stance; place_pre / place / up are straight Cartesian paths, place_fix corrects the
# measured item position over the slot before the descent, home is a slow joint move
PLACE_STAGE = os.environ.get("ORACLE_PLACE_STAGE", "slot")    # slot (place_slot only) | all | off
STAGE_BACK = 0.30
HOIST_OBJ_X = 0.34                            # item centre ahead of the pelvis while hoisted (0.28: palm at the
                                              # chest, yaw 0 out of reach -> +-30 deg picked, 12-08 s1 L0)
PLACE_YAWS = [0, -10, 10, -20, 20, -30, 30]   # palm yaw rel. to the place stance heading, first with a good IK
FIX_CLIP = 0.06
PLACE_VER = "stage12"                          # place-flow revision (in the oracle log)
TOUCH_ABOVE = 0.03                            # place stops this high over the release point, place_touch finishes
TUCK_PALM = [0.14, -0.26]                     # palm x, y (pelvis frame) for the walk from the stage to the place stance
TUCK_ITEM_UP, TUCK_Z_MAX = 0.14, 0.33         # item centre over the place target / palm height cap (pelvis frame)
REAPPROACH_COST, REAPPROACH_MAX = 0.02, 2     # place_pre out of reach after the approach: stand corrections again
RETREAT_M = 0.08                              # palm back along its x after the release, before going up
TOUCH1_GAP = 0.02                             # item bottom over the surface after the first touch correction
RELEASE_GAP = 0.006                           # item bottom over the surface when the fingers open
CART_N = 8                                    # waypoints of a Cartesian arm path
SLOW = float(os.environ.get("ORACLE_SLOW", "1.0"))          # arm phase durations x this (sub-test B / C, 12-07)
RAISE_UP = float(os.environ.get("ORACLE_RAISE_UP", str(RAISE_UP)))   # via point height over the pre-grasp
DUR = {"abort": 1.2, "abort_home": 1.6, "waist": 1.4, "raise": 1.5, "pre": 2.0, "grasp": 1.5, "close": 1.2, "lift": 1.6, "carry": 1.8,
       "place_pre": 2.5, "place": 2.5, "release": 1.0, "up": 1.5, "back": 1.5, "home": 2.5,
       "hoist": 2.5, "place_fix": 1.2, "place_hold": 1.2, "place_touch": 1.5, "touch_hold": 1.0, "retreat": 1.5, "tuck": 2.0, "touch_hold2": 0.8, "place_touch2": 1.2,
       "clear": 1.4}
DUR = {k: (v * SLOW if k in ("waist", "raise", "pre", "grasp", "lift", "carry", "place_pre", "place", "up", "home", "hoist") else v)
       for k, v in DUR.items()}


STAND_Z, SQUAT_BELOW, STAND_OK, POSTURE_S = 0.80, 0.75, 0.74, 6.0   # runner squat: base_height < 0.70 squats
NAV_TOL = (0.05, math.radians(4))              # navigation goal (judge: 0.15 m, 10 deg)
NAV_TRIES = 5


def one_axis(e):
    """stand-point correction along one axis only, the largest (tools/g1/cart_push_policy.one_axis: a small mixed
    forward + sideways + turn goal left SONIC stepping in place for 45 s; pure forward / sideways / turn goals close)"""
    lin = [abs(e[0]), abs(e[1]), abs(e[2]) * 0.6]
    k = int(np.argmax(lin))
    d = [0.0, 0.0, 0.0]
    d[k] = float(e[k])
    return d


def qmat(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def pose_T(p7):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = qmat(*p7[3:7]), p7[:3]
    return T


def upright_R(Tm, To, yaw):
    """palm rotation (world) that stands the held item upright (its z axis vertical, the item rigid in the hand as now:
    s4 L0 held the Cola 17.8 deg tilted from the grasp and it fell over when released) with the palm x axis at `yaw`"""
    v = Tm[:3, :3].T @ To[:3, 2]                 # item axis in the palm frame
    v = v / np.linalg.norm(v)
    ez = np.array([0.0, 0.0, 1.0])
    ax = np.cross(v, ez)
    sn, cs = np.linalg.norm(ax), float(v @ ez)
    if sn < 1e-6:
        R1 = np.eye(3) if cs > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = ax / sn
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R1 = np.eye(3) + sn * K + (1 - cs) * K @ K      # palm orientation with R1 @ v = ez
    y1 = math.atan2(R1[1, 0], R1[0, 0])
    c, s = math.cos(yaw - y1), math.sin(yaw - y1)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ R1


class Oracle:
    def __init__(self, plan, robot_usd, log, policy="oracle", idle_file="", mode="full"):
        """mode: full | grasp (fixed base at the grasp stance: plan + reach + grasp + lift, then hold; sub-tests O1/O2)
        | reach (floating, at the grasp stance: reach to the pre-grasp and grasp poses without closing; sub-test O3)"""
        self.p, self.robot_usd, self.logf, self.policy, self.idle_file = plan, robot_usd, log, policy, idle_file
        self.mode = mode
        self.base0 = None
        self.phase, self.t_phase, self.kin, self.servo = "start", None, None, None
        self.base_tries, self.k, self.plan_k = 0, 0, {}
        self.stop_base = False

    # ------------------------------------------------------------------ helpers
    def log(self, msg, **kv):
        print(f"[ORACLE] {msg}", flush=True)
        if self.logf:
            self.logf.write(json.dumps({"t": time.time(), "st": getattr(self, "t_now", None), "phase": self.phase, "msg": msg,
                                        **kv}, default=float) + "\n")
            self.logf.flush()

    @staticmethod
    def base_T(obs):
        return pose_T(obs["base_pose"])

    @staticmethod
    def yaw(obs):
        bp = obs["base_pose"]
        return math.atan2(2 * (bp[3] * bp[6] + bp[4] * bp[5]), 1 - 2 * (bp[5] ** 2 + bp[6] ** 2))

    def rel_goal(self, obs, stance):
        bp = obs["base_pose"]
        yaw = self.yaw(obs)
        dx, dy = stance[0] - bp[0], stance[1] - bp[1]
        return [math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy,
                wrap(math.radians(stance[2]) - yaw)]

    def armkin(self):
        if self.kin is None:
            from pxr import Usd
            from tools.g1.arm_ik import ArmKin
            st = Usd.Stage.Open(self.robot_usd)
            self.kin = ArmKin(st, str(st.GetDefaultPrim().GetPath()))
        return self.kin

    def waist_rp(self, obs):
        """measured waist roll / pitch (ORACLE_MEAS_WAIST), else {} (IK at roll = pitch = 0)"""
        if not MEAS_WAIST or obs is None:
            return {}
        jn = list(obs["joint_names"])
        return {n: float(obs["q"][jn.index(n)]) for n in ("waist_roll_joint", "waist_pitch_joint") if n in jn}

    def ik_cost(self, Ts, waist, obs=None):
        kin, cost = self.armkin(), 0.0
        for T in Ts:
            res = None
            for sd in SEEDS:
                q = {j: 0.0 for j in kin.jp}
                q["waist_yaw_joint"] = waist
                q.update(self.waist_rp(obs))
                q.update({f"right_{k}": v for k, v in sd.items()})
                for _ in range(4):
                    q, pe, re = kin.ik("right", T, q, iters=60, max_step=0.6)
                if res is None or pe + re / 300 < res:
                    res = pe + re / 300
            cost = max(cost, res)
        return cost

    def servo_to(self, obs, T1_world, dur):
        """world-fixed palm target, interpolated from the measured palm, re-expressed in the moving pelvis frame every
        control step (cart_push_policy.servo_to: the pelvis steps back when the arm reaches out)"""
        from tools.g1.arm_ik import pose7_to_T
        Tb = self.base_T(obs)
        self.servo = {"T0": Tb @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float)), "T1": T1_world,
                      "dur": max(dur, 0.04), "t0": float(obs["t"])}
        return self.servo_cmd(obs)

    def servo_cmd(self, obs):
        """interpolated world target + the integrated measured palm error (clipped): the arm sags under gravity
        when it reaches out, the commanded pose is reached by the IK but not by the joints (sub-test O3)"""
        from tools.g1.arm_ik import T_to_pose7, interp_T, pose7_to_T
        sv = self.servo
        a = min(1.0, (float(obs["t"]) - sv["t0"]) / sv["dur"])
        Tw = interp_T(sv["T0"], sv["T1"], a)
        Tb = self.base_T(obs)
        ik_err = ((obs.get("ee_ik") or {}).get("right") or {}).get("pos_err_m", 0.0)
        if SERVO_GAIN > 0 and a > 0.3 and ik_err < SERVO_REACH_OK:
            meas = Tb @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
            prev = sv.get("cmd", Tw)
            self.corr = np.clip(getattr(self, "corr", np.zeros(3)) + SERVO_GAIN * (prev[:3, 3] - meas[:3, 3]),
                                -SERVO_CLIP, SERVO_CLIP)
        Tc = Tw.copy()
        Tc[:3, 3] += getattr(self, "corr", np.zeros(3))
        sv["cmd"] = Tw
        return {"ee": {"right": [T_to_pose7(np.linalg.inv(Tb) @ Tc)]}}

    def quick_cost(self, T, free_waist):
        """rough reach of one palm pose: one seed, one ik_whole round (waist yaw free or held at 0) -> (cost, waist)
        (12-08: the full ik_cost of all ~200 grasp options x 3 poses x 2 seeds took 40-80 s per plan)"""
        from tools.g1.arm_ik import ik_whole
        kin = self.armkin()
        lim = WAIST_YAW_LIM if free_waist else 0.0
        bounds = {"waist_yaw_joint": (-lim, lim), "waist_roll_joint": (0.0, 0.0), "waist_pitch_joint": (0.0, 0.0)}
        q = {j: 0.0 for j in kin.jp}
        q.update({f"right_{k}": v for k, v in SEEDS[0].items()})
        q, r = ik_whole(kin, {"right": T}, q, iters=80, max_step=0.6, waist_step=0.5, bounds=bounds)
        return r["right"][0] + r["right"][1] / 300, float(q["waist_yaw_joint"])

    def waist_solve(self, Ts, w0=0.0):
        """best waist yaw for the palm targets Ts (pelvis frame, one shared waist): ik_whole on each target with the
        waist yaw free (roll / pitch held at 0) proposes yaws, candidates around them are scored with ik_cost.
        Returns (cost incl. the waist-turn penalty, waist yaw, pure IK cost)"""
        from tools.g1.arm_ik import ik_whole
        kin = self.armkin()
        bounds = {"waist_yaw_joint": (-WAIST_YAW_LIM, WAIST_YAW_LIM), "waist_roll_joint": (0.0, 0.0),
                  "waist_pitch_joint": (0.0, 0.0)}
        props = {round(w0, 3), 0.0}
        for T in Ts[:2]:                                   # grasp + pre (lift is above the grasp)
            for sd in SEEDS[:1]:
                q = {j: 0.0 for j in kin.jp}
                q["waist_yaw_joint"] = w0
                q.update({f"right_{k}": v for k, v in sd.items()})
                for _ in range(2):
                    q, _r = ik_whole(kin, {"right": T}, q, iters=80, max_step=0.6, waist_step=0.5, bounds=bounds)
                props.add(round(float(q["waist_yaw_joint"]), 3))
        best = None
        tried = set()

        def score(w):
            w = round(float(np.clip(w, -WAIST_YAW_LIM, WAIST_YAW_LIM)), 3)
            if any(abs(w - t) < 0.02 for t in tried):
                return
            tried.add(w)
            c = self.ik_cost(Ts, w)
            nonlocal best
            if best is None or c + WAIST_COST_PER_RAD * abs(w) < best[0]:
                best = (c + WAIST_COST_PER_RAD * abs(w), w, c)
        for w in sorted(props, key=abs):
            score(w)
        if best[2] > 0.002:                                # refine around the best proposal
            w1 = best[1]
            for d in (-0.08, 0.08):
                score(w1 + d)
        return best

    def q_rows(self, obs, T_pel, dur, waist=0.0):
        """joint rows (right arm + waist) from the measured arm to the oracle IK solution of palm pose T_pel (pelvis
        frame): the runner's ee IK starts from the current arm and stalled 8-24 cm off targets the oracle IK reaches
        from its seeds (12-07 GRS-1 place / raise); returns (action, IK cost)"""
        kin = self.armkin()
        jn = list(obs["joint_names"])
        q_now = {n: float(obs["q"][jn.index(n)]) for n in ARM_R + ["waist_yaw_joint"] if n in jn}
        best = None
        seeds = [{k[len("right_"):]: v for k, v in q_now.items() if k.startswith("right_")}] + SEEDS
        for sd in seeds:
            q = {j: 0.0 for j in kin.jp}
            q["waist_yaw_joint"] = waist
            q.update(self.waist_rp(obs))
            q.update({f"right_{k}": v for k, v in sd.items()})
            for _ in range(4):
                q, pe, re = kin.ik("right", T_pel, q, iters=60, max_step=0.6)
            c = pe + re / 300
            if best is None or c < best[0] - 0.004:      # the current-arm branch unless another is 4 mm better
                best = (c, q)
        c, q = best
        names = ARM_R + ["waist_yaw_joint"]
        q0 = np.array([q_now.get(n, 0.0) for n in names])
        q1 = np.array([float(q[n]) if n != "waist_yaw_joint" else waist for n in names])
        n = max(1, int(round(dur * 25)))
        rows = [(q0 + (q1 - q0) * 0.5 * (1 - math.cos(math.pi * (i + 1) / n))).tolist() for i in range(n)]
        return {"joint_names": names, "q": rows}, c

    def q_path(self, obs, Tw_list, dur, waist=0.0, step_m=0.03):
        """joint rows along straight world-frame lines through the palm poses Tw_list (from the measured palm): IK every
        step_m from the previous solution, joints linear between them (clear / squat raise). A single joint move
        between two poses swung the hand along an arc that dipped into the table edge (12-08 c1: squatting)."""
        from tools.g1.arm_ik import interp_T, pose7_to_T
        kin = self.armkin()
        Tb = self.base_T(obs)
        Tb_inv = np.linalg.inv(Tb)
        jn = list(obs["joint_names"])
        q = {j: 0.0 for j in kin.jp}
        q.update({n: float(obs["q"][jn.index(n)]) for n in ARM_R if n in jn})
        q["waist_yaw_joint"] = waist
        names = ARM_R + ["waist_yaw_joint"]
        Tprev = Tb @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
        knots, cost = [np.array([float(obs["q"][jn.index(n)]) if n in jn else 0.0 for n in names])], 0.0
        for Tw in Tw_list:
            k = max(1, int(math.ceil(np.linalg.norm(Tw[:3, 3] - Tprev[:3, 3]) / step_m)))
            for i in range(1, k + 1):
                Ti = interp_T(Tprev, Tw, i / k)
                for _ in range(2):
                    q, pe, re = kin.ik("right", Tb_inv @ Ti, q, iters=60, max_step=0.3)
                cost = max(cost, pe + re / 300)
                knots.append(np.array([q[n] if n != "waist_yaw_joint" else waist for n in names]))
            Tprev = Tw
        n = max(len(knots), int(round(dur * 25)))
        rows = []
        for i in range(n):
            u = 0.5 * (1 - math.cos(math.pi * (i + 1) / n)) * (len(knots) - 1)
            a = min(int(u), len(knots) - 2)
            rows.append((knots[a] + (knots[a + 1] - knots[a]) * (u - a)).tolist())
        return {"joint_names": names, "q": rows}, cost

    def cart_path(self, obs, T_world, dur, n=CART_N):
        """joint rows along the straight line (position; orientation slerped) from the last commanded palm pose (or the
        measured one) to T_world, each waypoint solved by the oracle IK seeded with the previous solution (branch kept);
        q_rows' joint-space interpolation curves the palm off the line between the neighbours of a slot"""
        from tools.g1.arm_ik import interp_T, pose7_to_T
        kin = self.armkin()
        Tb = self.base_T(obs)
        Tb_inv = np.linalg.inv(Tb)
        jn = list(obs["joint_names"])
        q_now = {n_: float(obs["q"][jn.index(n_)]) for n_ in ARM_R + ["waist_yaw_joint"] if n_ in jn}
        T0 = getattr(self, "cmdW", None)
        if T0 is None:
            T0 = Tb @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
        q = {j: 0.0 for j in kin.jp}
        q.update(q_now)
        names = ARM_R + ["waist_yaw_joint"]
        sols, cmax = [np.array([q_now.get(n_, 0.0) for n_ in names])], 0.0
        for k in range(1, n + 1):
            Tk = interp_T(T0, T_world, k / n)
            for _ in range(3):
                q, pe, re = kin.ik("right", Tb_inv @ Tk, q, iters=60, max_step=0.3)
            cmax = max(cmax, pe + re / 300)
            sols.append(np.array([float(q[n_]) if n_ != "waist_yaw_joint" else q_now.get(n_, 0.0) for n_ in names]))
        steps = max(n, int(round(dur * 25)))
        rows = []
        for i in range(steps):
            a = 0.5 * (1 - math.cos(math.pi * (i + 1) / steps)) * n
            k = min(int(a), n - 1)
            rows.append((sols[k] + (sols[k + 1] - sols[k]) * (a - k)).tolist())
        self.cmdW = T_world.copy()
        return {"joint_names": names, "q": rows}, cmax

    def enter_tuck(self, obs):
        """at the place stage: palm low and close (TUCK_PALM, pelvis frame, orientation kept) for the straight walk to
        the place stance: the item stays well behind the neighbour line (carry: item front 4 cm behind the cans at
        the stance, SONIC overshoots 5 cm)"""
        from tools.g1.arm_ik import pose7_to_T
        Tp = pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
        # high: item bottom ~TUCK_ITEM_UP over the place surface, above the neighbour tops, so a SONIC overshoot of
        # the approach (s5 L2: 13 cm forward + sideways, the low tucked item hit a neighbour) passes over them
        dz = float(self.site("place")["xyz"][2]) + TUCK_ITEM_UP - float(self.obj_T(obs)[2, 3])
        z0 = min(TUCK_Z_MAX, float(Tp[2, 3]) + dz)
        for z in (z0, z0 - 0.04, z0 - 0.08, z0 - 0.12):          # s5b L2: the high tuck out of reach for that grasp
            Tp[:3, 3] = [TUCK_PALM[0], TUCK_PALM[1], z]
            act, c = self.q_rows(obs, Tp, DUR["tuck"])
            if c <= 0.01:
                break
        if c > 0.01:
            self.log(f"tuck pose IK cost {c:.4f}: keep the carry pose")
            return {"gripper": [[0.0, 1.0]]}
        self.log(f"tuck: palm (pelvis) {np.round(Tp[:3, 3], 3).tolist()}, IK cost {c:.4f}", cost=c)
        return {**act, "gripper": [[0.0, 1.0]]}

    def enter_hoist(self, obs):
        """at the place stance (after the tucked approach): item straight up to the place_pre height, palm yaw square to the slot (first of PLACE_YAWS whose
        hoist / over-the-slot / place poses the oracle IK reaches, the last two in the frame of the place stance)"""
        from tools.g1.arm_ik import pose7_to_T
        Tb = self.base_T(obs)
        Tm = Tb @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
        To = self.obj_T(obs)
        p_in = Tm[:3, :3].T @ (To[:3, 3] - Tm[:3, 3])        # item centre in the palm frame (grasp as it is)
        if np.linalg.norm(p_in) > 0.25:
            self.log(f"hoist: item {np.linalg.norm(p_in):.2f} m from the palm, not held: failed")
            self.nxt(obs, "failed")
            return {"gripper": [[0.0, 0.0]]}
        x, y, yd = self.stance("place")
        tgt = np.asarray(self.site("place")["xyz"], float)
        zh = float(tgt[2]) + PLACE_ABOVE + PLACE_PRE_UP
        Ts = Tb                                  # hoisted standing at the place stance (stage9: walking hoisted swayed)
        by = math.atan2(Tb[1, 0], Tb[0, 0])
        ohw = To[:, 3].copy()                    # straight up from the tucked item
        ohw[2] = zh
        best = None
        for dyaw in PLACE_YAWS:
            R = upright_R(Tm, To, math.radians(yd + dyaw))
            Th, Tp, Tl = np.eye(4), np.eye(4), np.eye(4)
            for T_, o_ in ((Th, ohw[:3]), (Tp, tgt + [0, 0, PLACE_ABOVE + PLACE_PRE_UP]), (Tl, tgt + [0, 0, PLACE_ABOVE])):
                T_[:3, :3], T_[:3, 3] = R, np.asarray(o_, float) - R @ p_in
            # the over-the-slot / place poses decide (s1 L0: +30 deg chosen by the hoist alone, place IK 0.077,
            # released 5 cm short); the hoist is far from everything and may be approximate
            c = self.ik_cost([np.linalg.inv(Ts) @ Tp, np.linalg.inv(Ts) @ Tl], 0.0) + 0.25 * self.ik_cost([np.linalg.inv(Tb) @ Th], 0.0)
            if best is None or c < best[0] - 0.002:
                best = (c, dyaw, R, Th)
            if c < 0.004:
                break
        c, dyaw, R, Th = best
        self.plan_k.update(place_Rw=R, obj_in_palm=p_in)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(To[2, 2])))))
        self.cmdW = None
        act, c2 = self.cart_path(obs, Th, DUR["hoist"], n=4)
        self.log(f"hoist: item {np.round(To[:3, 3], 3).tolist()} -> {np.round(ohw[:3], 3).tolist()}, palm yaw "
                 f"{dyaw:+d} deg vs the stance (base yaw {math.degrees(by):.0f}, stance {yd:.0f}), item tilt {tilt:.1f} deg "
                 f"(palm turned to stand it upright), plan IK cost {c:.4f}, path {c2:.4f}", cost=c, dyaw=dyaw, tilt=tilt)
        return {**act, "gripper": [[0.0, 1.0]]}

    def lift_target(self, obs):
        """palm LIFT straight up from where it is now (world)"""
        from tools.g1.arm_ik import pose7_to_T
        Tm = self.base_T(obs) @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
        Tm[2, 3] += LIFT
        return Tm

    def obj_T(self, obs):
        return pose_T(obs["truth"]["objects"][self.p["obj"]])

    # ------------------------------------------------------------------ grasp planning
    def grasp_options(self, obs):
        To = self.obj_T(obs)
        support_z = float(To[2, 3]) - float(self.p.get("bottom_offset_m") or 0.0)
        Tb = self.base_T(obs)
        Tb_inv = np.linalg.inv(Tb)
        opts = []
        for gi, g in enumerate(self.p["grasps"]):
            pw = To[:3, :3] @ np.asarray(g["pos"]) + To[:3, 3]
            ap = To[:3, :3] @ np.asarray(g["approach"], float)
            ap /= np.linalg.norm(ap)
            cl = To[:3, :3] @ np.asarray(g["closing"], float)
            cl = cl - ap * (cl @ ap)
            cl /= np.linalg.norm(cl)
            tip = pw + ap * TIP_BEYOND
            if ap[2] < -0.3 and tip[2] < support_z + TIP_CLEAR:       # top-ish: raise until the tips clear the support
                pw = pw - ap * (support_z + TIP_CLEAR - tip[2]) / (-ap[2])
            if abs(ap[2]) < 0.5:                       # side grasp: level palm, yaw searched (K03 drinks: R = Rz(yaw))
                size = self.p.get("size_m") or [0, 0, 0]
                round_ = size[0] and abs(size[0] - size[1]) < 0.2 * max(size[0], size[1])
                yb = math.atan2(*(Tb_inv[:3, :3] @ ap)[1::-1])           # the grasp's approach yaw, pelvis frame
                base_yaw = math.atan2(Tb[1, 0], Tb[0, 0])
                yaws = [math.radians(d) for d in SIDE_YAWS] if round_ else [yb + math.radians(d) for d in (-30, -15, 0, 15, 30)]
                Rs = [np.array([[math.cos(base_yaw + y), -math.sin(base_yaw + y), 0], [math.sin(base_yaw + y), math.cos(base_yaw + y), 0],
                                [0, 0, 1.0]]) for y in yaws]
            else:                                      # top grasp: fingers down, either jaw direction
                Rs = [np.column_stack([ap, cl * f, np.cross(ap, cl * f)]) for f in (1.0, -1.0)]
            gc_ = GRIP_ROUND if (ROUND_CL and abs(ap[2]) < 0.5 and self.is_round()) else GRIP_CENTRE
            for flip, R in enumerate(Rs):
                Tg = np.eye(4)
                Tg[:3, :3], Tg[:3, 3] = R, pw - R @ gc_
                Tp = Tg.copy()
                Tp[:3, 3] += -R[:, 0] * PRE_BACK + np.array([0, 0, PRE_UP])
                Tl = Tg.copy()
                Tl[2, 3] += LIFT
                opts.append({"g": gi, "kind": g["kind"], "flip": flip, "pw": pw, "Tw": [Tg, Tp, Tl],
                             "Tp": [Tb_inv @ T for T in (Tg, Tp, Tl)]})
        return opts

    def plan_grasp(self, obs, keep=False):
        """keep: re-solve the current grasp option at the current waist only (correction in the measured frame)"""
        best = None
        k_opt, k_w = (self.plan_k.get("opt"), self.plan_k.get("waist")) if keep and self.plan_k.get("opt") else (None, None)
        if k_opt is not None:                          # settle re-solve: same grasp option and waist, measured frame
            for o in self.grasp_options(obs):
                if (o["g"], o["flip"]) != tuple(k_opt):
                    continue
                c = self.ik_cost(o["Tp"], k_w, obs)
                if best is None or c < best[0]:
                    best = (c, k_w, o)
        if best is None:
            opts = self.grasp_options(obs)
            bad = getattr(self, "bad_opts", set())        # ORACLE_ARM_STOP: options whose reach was blocked
            if bad and not all((o["g"], o["flip"]) in bad for o in opts):
                opts = [o for o in opts if (o["g"], o["flip"]) not in bad]
            if WAIST_FREE:
                quick = sorted(((self.quick_cost(o["Tp"][0], True), i) for i, o in enumerate(opts)), key=lambda x: x[0][0])
                quick = quick[:QUICK_TOP]
                scored = sorted(((self.ik_cost(opts[i]["Tp"], 0.0, obs), i, qw) for (qc, qw), i in quick), key=lambda x: x[0])
                best = (scored[0][0], 0.0, opts[scored[0][1]])
                arm_only = best[0]
                if best[0] > WAIST_FREE_ABOVE:
                    for c0, i, qw in sorted(scored, key=lambda x: next(q[0][0] for q in quick if q[1] == x[1]))[:WAIST_TOP_OPTS]:
                        _s, w, c = self.waist_solve(opts[i]["Tp"], qw)
                        if c < best[0] - (0.002 if w else 0.0):
                            best = (c, w, opts[i])
                        if best[0] < 0.002:
                            break
                self.log(f"grasp plan: arm only {arm_only:.4f}, with the waist {best[0]:.4f} at {math.degrees(best[1]):.1f} deg",
                         arm_only=arm_only, waist_cost=best[0])
            else:
                for w in WAISTS:
                    for o in opts:
                        c = self.ik_cost(o["Tp"], w, obs)
                        if best is None or c < best[0] - (0.008 if w else 0.0):
                            best = (c, w, o)
                    if best and best[0] < 0.005:
                        break
        c, w, o = best
        self.plan_k = {"round": self.is_round(), "obj0": self.obj_T(obs)[:3, 3].copy(), "objR0": self.obj_T(obs)[:3, :3].copy(), "cost": c, "waist": w, "grasp": o["Tw"][0], "pre": o["Tw"][1], "lift": o["Tw"][2], "g": o["g"],
                       "kind": o["kind"], "pw": o["pw"], "base": list(obs["base_pose"][:2]), "Tb": self.base_T(obs),
                       "opt": (o["g"], o["flip"]), "obj_z0": float(self.obj_T(obs)[2, 3])}
        rel = np.linalg.inv(o["Tw"][0])[:3, :3] @ (self.obj_T(obs)[:3, 3] - o["Tw"][0][:3, 3])
        self.max_drift = 0.0                     # drift statistics per grasp attempt (12-08: the walk-backs counted)
        self.log(f"grasp plan: grasp #{o['g']} {o['kind']} option {o['flip']} waist {math.degrees(w):.0f} deg IK cost {c:.4f} "
                 f"obj-in-palm(plan) {np.round(rel, 3).tolist()}",
                 cost=c, waist=w, grasp=o["g"])
        return c

    # ------------------------------------------------------------------ phases
    def nxt(self, obs, phase):
        ev = {}
        if self.servo is not None:              # how well the palm reached the target of the phase that ends
            from tools.g1.arm_ik import pose7_to_T
            Tm = self.base_T(obs) @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
            ev["palm_err_world"] = [round(float(v), 4) for v in Tm[:3, 3] - self.servo["T1"][:3, 3]]
            ev["ee_ik"] = (obs.get("ee_ik") or {}).get("right")
        bp = obs["base_pose"]
        if self.base0 is not None:
            ev["base_moved"] = [round(bp[0] - self.base0[0], 4), round(bp[1] - self.base0[1], 4)]
        if self.plan_k.get("base") is not None:
            ev["drift_plan"] = round(math.hypot(bp[0] - self.plan_k["base"][0], bp[1] - self.plan_k["base"][1]), 4)
            self.max_drift = max(getattr(self, "max_drift", 0.0), ev["drift_plan"])
            ev["max_drift"] = round(self.max_drift, 4)
        self.log(f"{self.phase} -> {phase} {json.dumps(ev) if ev else ''}", **ev)
        self.phase, self.t_phase = phase, float(obs["t"])

    def staged(self):
        return PLACE_STAGE == "all" or (PLACE_STAGE == "slot" and self.p.get("template") == "place_slot")

    def stance(self, key):
        """site stance [x, y, yaw_deg]; place_stage = the place stance STAGE_BACK behind along its heading"""
        if key == "place_stage":
            x, y, yd = self.site("place")["stance"]
            return [x - STAGE_BACK * math.cos(math.radians(yd)), y - STAGE_BACK * math.sin(math.radians(yd)), yd]
        return self.site(key)["stance"]

    def walk_cmd(self, obs, key):
        st = self.stance(key)
        g = self.rel_goal(obs, st)
        self.stop_base = False
        if math.hypot(g[0], g[1]) > 0.6:
            self.log(f"nav_goal to the {key} stance {st}: {np.round(g, 3).tolist()}")
            return {"nav_goal": [float(v) for v in g]}
        self.log(f"base_goal to the {key} stance {st}: {np.round(g, 3).tolist()}")
        return {"base_goal": [float(v) for v in g]}

    def walk_step(self, obs, el, key, after):
        if not (obs.get("goal_done") or obs.get("goal_blocked")) and el < (20.0 if self.phase == "approach_p" else 40.0):
            return {}
        if el < 0.5:
            return {}
        st = self.stance(key)
        g = self.rel_goal(obs, st)
        # the hoisted approach gets more stand corrections (s4 L2: SONIC wandered 40 s, stopped 8 cm short, place out
        # of reach, the item released in the air)
        tries_max = BASE_TRIES + (3 if self.phase == "approach_p" else 0)
        if math.hypot(g[0], g[1]) > 0.6 and self.base_tries < tries_max:
            self.base_tries += 1
            self.t_phase = float(obs["t"])
            self.log(f"stand point {np.round(g, 3).tolist()} away after the walk: nav_goal again ({self.base_tries})")
            return self.walk_cmd(obs, key)
        tol, tries = (PRECISE_TOL, max(PRECISE_TRIES, tries_max)) if PRECISE else (STAND_TOL, tries_max)
        if (math.hypot(g[0], g[1]) > tol[0] or abs(g[2]) > tol[1]) and self.base_tries < tries:
            self.base_tries += 1
            self.t_phase = float(obs["t"])
            d = g if (PRECISE or math.hypot(g[0], g[1]) > 0.25) else one_axis(g)
            self.log(f"stand point off by {np.round(g, 3).tolist()}, base_goal {np.round(d, 3).tolist()} ({self.base_tries})")
            self.stop_base = False
            return {"base_goal": [float(v) for v in d]}
        self.base_tries = 0
        self.log(f"at the {key} stance, residual {np.round(g, 3).tolist()}", residual=[float(v) for v in g])
        self.nxt(obs, after)
        return self.enter(obs, after)

    def site(self, key):
        return next(s for s in self.p["sites"] if s["key"] == key)

    def enter(self, obs, phase):
        """the action that starts `phase`"""
        if phase == "walk_g":
            return self.walk_cmd(obs, "grasp")
        if phase in ("squat_g", "squat_p"):
            z = float(self.site("grasp" if phase == "squat_g" else "place").get("pelvis_z", STAND_Z))
            if z >= SQUAT_BELOW:                  # standing height: nothing to do
                nx = "plan_g" if phase == "squat_g" else "place_pre"
                self.nxt(obs, nx)
                return self.enter(obs, nx)
            self.stop_base = True
            self.squat_z = z
            self.log(f"squat to pelvis {z:.3f} m")
            return {"base_height": z, "gripper": [[0.0, 1.0 if phase == "squat_p" else 0.0]]}
        if phase == "stand":
            self.stop_base = True
            self.log("stand up")
            return {"base_height": STAND_Z}
        if phase == "walk_p":
            return self.walk_cmd(obs, "place_stage" if self.staged() else "place")
        if phase == "approach_p":
            return self.walk_cmd(obs, "place")
        self.stop_base = True
        if phase == "plan_g":
            self.servo = None
            c = self.plan_grasp(obs)
            if c > MAX_IK_COST and getattr(self, "item_restands", 0) < ITEM_RESTANDS:
                # out of reach from where SONIC put the pelvis (5-10 cm / 8 deg off the stance, 12-07 batch 4: 22-34
                # plans per project): stand relative to the item instead (K03 grasp_stand), the item at ITEM_AT
                self.item_restands = getattr(self, "item_restands", 0) + 1
                To = self.obj_T(obs)
                yaw = self.yaw(obs)
                c_, s_ = math.cos(yaw), math.sin(yaw)
                gx = To[0, 3] - (c_ * ITEM_AT[0] - s_ * ITEM_AT[1])
                gy = To[1, 3] - (s_ * ITEM_AT[0] + c_ * ITEM_AT[1])
                g = self.rel_goal(obs, [gx, gy, math.degrees(yaw)])
                self.log(f"IK cost {c:.4f} > {MAX_IK_COST}: re-stand relative to the item, base_goal {np.round(g, 3).tolist()} "
                         f"({self.item_restands}/{ITEM_RESTANDS})", cost=c)
                self.stop_base = False
                self.nxt(obs, "restand")
                return {"base_goal": [float(v) for v in g]}
            if c > MAX_IK_COST:                     # out of reach from here: back off and re-stand (counts as a retry)
                self.log(f"IK cost {c:.4f} > {MAX_IK_COST}: grasp out of reach from this stand, retry", cost=c)
                self.nxt(obs, "abort_back")
                return self.enter(obs, "abort_back")
            n = 30
            w = self.plan_k["waist"]
            self.nxt(obs, "waist")
            return {"joint_names": ["waist_yaw_joint"], "q": [[w * (i + 1) / n] for i in range(n)], "gripper": [[0.0, 0.0]]}
        if phase == "clear":                   # squatting only (see CLEAR_X): palm up past the support top first
            from tools.g1.arm_ik import pose7_to_T
            To = self.obj_T(obs)
            support_z = float(To[2, 3]) - float(self.p.get("bottom_offset_m") or 0.0)
            Tb = self.base_T(obs)
            Tp = pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
            z_need = support_z + CLEAR_UP                                       # world
            if (Tb @ Tp)[2, 3] >= z_need:
                self.clear_ran = False
                return {}
            self.clear_ran = True
            Tp[0, 3] = min(Tp[0, 3], CLEAR_X)                                   # close to the body (pelvis x) ...
            Tw = Tb @ Tp
            Tup = Tw.copy()
            Tup[2, 3] = z_need                                                  # ... then straight up (world)
            act, c = self.q_path(obs, [Tw, Tup], DUR["clear"], self.plan_k["waist"])
            self.log(f"clear: palm up to {z_need:.3f} m (world, support top {support_z:.3f} m) before the raise, "
                     f"IK cost {c:.4f}", cost=c)
            return {**act, "gripper": [[0.0, 0.0]]}
        if phase == "raise" and getattr(self, "clear_ran", False) and not (
                self.plan_k.get("kind") == "top" and TOP_RAISE != "via"):
            # squatting past a support: straight world line to the via point, via height in the world (pitched pelvis)
            from tools.g1.arm_ik import pose7_to_T
            self.clear_ran = False
            Tv = self.plan_k["pre"].copy()
            Tb = self.base_T(obs)
            v_pel = np.linalg.inv(Tb) @ Tv
            v_pel[0, 3] = min(v_pel[0, 3], max(RAISE_MIN_X, v_pel[0, 3] - RAISE_BACK))
            Tvw = Tb @ v_pel
            Tvw[2, 3] = Tv[2, 3] + RAISE_UP
            Th = Tvw.copy()
            Th[2, 3] = max(Tvw[2, 3], (Tb @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float)))[2, 3])
            act, c = self.q_path(obs, [Th, Tvw], DUR["raise"], self.plan_k["waist"])
            self.log(f"raise (squat): straight line to the via point (pelvis) "
                     f"{np.round((np.linalg.inv(Tb) @ Tvw)[:3, 3], 3).tolist()} IK cost {c:.4f}", cost=c)
            return {**act, "gripper": [[0.0, 0.0]]}
        if phase == "raise":
            # via point above the pre-grasp, pulled 0.10 m towards the body but not closer than RAISE_MIN_X (sub-test
            # O3: x <= 0.06 from cart_push_policy put the palm inside the torso at counter height: IK residual 24 cm,
            # the arm pushed the robot 28 cm away)
            Tv = self.plan_k["pre"].copy()
            Tb = self.base_T(obs)
            v_pel = np.linalg.inv(Tb) @ Tv
            if self.plan_k.get("kind") == "top" and TOP_RAISE != "via":
                # top grasp (fingers down): the high via point swung the arm and the G1 fell (12-07 GRS-1 L0 batch 2);
                # sub-test T1 = straight to the pre-grasp, slowly; T2 = the runner's ee servo
                if TOP_RAISE == "ee":
                    return {**self.servo_to(obs, Tv, TOP_RAISE_S), "gripper": [[0.0, 0.0]]}
                act, c = self.q_rows(obs, v_pel, TOP_RAISE_S, self.plan_k["waist"])
                self.log(f"raise (top grasp): straight to the pre-grasp, IK cost {c:.4f}", cost=c)
                return {**act, "gripper": [[0.0, 0.0]]}
            v_pel[0, 3] = min(v_pel[0, 3], max(RAISE_MIN_X, v_pel[0, 3] - RAISE_BACK))
            v_pel[2, 3] += RAISE_UP
            act, c = self.q_rows(obs, v_pel, DUR["raise"], self.plan_k["waist"])
            self.log(f"raise: via point (pelvis) {np.round(v_pel[:3, 3], 3).tolist()} IK cost {c:.4f}", cost=c)
            return {**act, "gripper": [[0.0, 0.0]]}
        if phase in ("pre", "grasp", "lift") and JOINT_GRASP:
            self.servo = None
            Tb = self.plan_k["Tb"] if phase != "lift" else self.base_T(obs)
            T = self.plan_k[phase] if phase != "lift" else self.lift_target(obs)
            act, c = self.q_rows(obs, np.linalg.inv(Tb) @ T, DUR[phase], self.plan_k["waist"])
            self.log(f"{phase}: joint move, IK cost {c:.4f}", cost=c)
            return self.last_cmd(act)
        if phase in ("pre", "grasp", "lift"):
            return self.servo_to(obs, self.plan_k[phase], DUR[phase])
        if phase == "close":
            from tools.g1.arm_ik import pose7_to_T
            Tm = self.base_T(obs) @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
            jn = list(obs["joint_names"])
            wq = {n: round(float(obs["q"][jn.index(n)]), 3) for n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") if n in jn}
            Tb = self.base_T(obs)
            Tb0 = self.plan_k["Tb"]
            self.log(f"palm vs planned grasp (world) {np.round(Tm[:3, 3] - self.plan_k['grasp'][:3, 3], 3).tolist()}; pelvis z "
                     f"{Tb[2, 3]:.3f} (plan {Tb0[2, 3]:.3f}), pelvis tilt {math.degrees(math.acos(min(1.0, Tb[2, 2]))):.1f} deg "
                     f"(plan {math.degrees(math.acos(min(1.0, Tb0[2, 2]))):.1f}), waist {wq}",
                     palm_err=[float(v) for v in Tm[:3, 3] - self.plan_k['grasp'][:3, 3]], pelvis_z=float(Tb[2, 3]),
                     pelvis_z_plan=float(Tb0[2, 3]), waist_q=wq)
            return {"gripper": [[0.0, 1.0]]}
        if phase == "carry":
            self.servo = None
            from tools.g1.arm_ik import T_to_pose7, pose7_to_T
            Tp = pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
            Tp[:3, 3] = CARRY_POSE
            n = 30
            w = self.plan_k["waist"]
            return {"ee": {"right": [T_to_pose7(Tp)]}, "ee_duration_s": DUR["carry"],
                    "joint_names": ["waist_yaw_joint"], "q": [[w * (1 - (i + 1) / n)] for i in range(n)], "gripper": [[0.0, 1.0]]}
        if phase == "hoist":
            return self.enter_hoist(obs)
        if phase == "tuck":
            return self.enter_tuck(obs)
        if phase == "place_pre" and self.plan_k.get("place_Rw") is not None:
            # staged: item over the slot at the hoist height, palm orientation of the hoist, straight Cartesian path
            To = self.obj_T(obs)
            tgt = np.asarray(self.site("place")["xyz"], float)
            from tools.g1.arm_ik import pose7_to_T
            Tm = self.base_T(obs) @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
            Rw = self.plan_k["place_Rw"]          # re-level from the item as it sits in the hand now (it may slip)
            self.plan_k["place_Rw"] = upright_R(Tm, To, math.atan2(Rw[1, 0], Rw[0, 0]))
            self.plan_k["obj_in_palm"] = Tm[:3, :3].T @ (To[:3, 3] - Tm[:3, 3])
            Tpre = np.eye(4)
            Tpre[:3, :3] = self.plan_k["place_Rw"]
            Tpre[:3, 3] = tgt + np.array([0, 0, PLACE_ABOVE + PLACE_PRE_UP]) - Tpre[:3, :3] @ self.plan_k["obj_in_palm"]
            self.plan_k.update(obj_pre=tgt + np.array([0, 0, PLACE_ABOVE + PLACE_PRE_UP]))
            self.cmdW = None                    # the robot walked since the hoist: start from the measured palm
            act, c = self.cart_path(obs, Tpre, DUR["place_pre"])
            if c > REAPPROACH_COST and getattr(self, "reapproaches", 0) < REAPPROACH_MAX:
                self.reapproaches = getattr(self, "reapproaches", 0) + 1
                self.cmdW = None
                self.log(f"place_pre IK cost {c:.4f} > {REAPPROACH_COST}: out of reach from here, correct the stand again "
                         f"({self.reapproaches}/{REAPPROACH_MAX})", cost=c)
                self.base_tries = 0
                self.nxt(obs, "tuck")
                return self.enter(obs, "tuck")
            self.log(f"place_pre (staged): object {np.round(To[:3, 3], 3).tolist()} -> over the target "
                     f"{np.round(tgt, 3).tolist()}, IK cost {c:.4f}", cost=c)
            return {**act, "gripper": [[0.0, 1.0]]}
        if phase == "place_fix":                # measured item vs the point over the slot -> corrected command
            To = self.obj_T(obs)
            err = np.clip(self.plan_k["obj_pre"] - To[:3, 3], -FIX_CLIP, FIX_CLIP)
            err[np.abs(err) < 0.008] = 0.0
            T = self.cmdW.copy()
            T[:3, 3] += err
            act, c = self.cart_path(obs, T, DUR["place_fix"], n=3)
            self.log(f"place_fix: item off {np.round(self.plan_k['obj_pre'] - To[:3, 3], 3).tolist()}, corrected by "
                     f"{np.round(err, 3).tolist()}, IK cost {c:.4f}", cost=c, err=err.tolist())
            self.plan_k["up"] = T.copy()
            return {**act, "gripper": [[0.0, 1.0]]}
        if phase == "place" and self.plan_k.get("place_Rw") is not None:
            T = self.cmdW.copy()
            T[2, 3] -= PLACE_PRE_UP - TOUCH_ABOVE
            act, c = self.cart_path(obs, T, DUR["place"])
            self.log(f"place: straight down {PLACE_PRE_UP - TOUCH_ABOVE:.3f} m, IK cost {c:.4f}", cost=c)
            return {**act, "gripper": [[0.0, 1.0]]}
        if phase in ("place_touch", "place_touch2"):
            # the last centimetres by the measured item height (s2 L0 / L7: the sagging arm pressed the item into the
            # counter, opening the fingers shot it 5-6 cm forward and it tipped): item bottom RELEASE_GAP over the
            # target surface, small xy correction, then release
            To = self.obj_T(obs)
            tgt = np.asarray(self.site("place")["xyz"], float)
            # first pass in the air (TOUCH1_GAP), the second only lowers to RELEASE_GAP: xy moves with the item on the
            # counter stick-slipped (s5b L1: a 1.9 cm correction moved it 6.5 cm, placed 4.6 cm off)
            gap = TOUCH1_GAP if phase == "place_touch" else RELEASE_GAP
            want = tgt + np.array([0, 0, gap - 0.01])               # xyz is the item origin 1 cm above the surface
            err = want - To[:3, 3]
            # judge: item within 0.04 m of the slot centre (s4 L3 ended 4.5 cm off after a 2 cm clip); the correction
            # always moves the item towards the slot centre, i.e. away from the nearer neighbour
            err[:2] = np.clip(err[:2], -0.04, 0.04)
            if phase == "place_touch2":
                err[:2] = 0.0 if float(np.linalg.norm(err[:2])) < 0.025 else np.clip(err[:2], -0.015, 0.015)
            if phase == "place_touch2" and float(np.linalg.norm(err[:2])) < 0.01 and abs(err[2]) < 0.006:
                self.log(f"place_touch2: item {np.round(To[:3, 3], 3).tolist()} in place")
                return {"gripper": [[0.0, 1.0]]}
            err[2] = float(np.clip(err[2], -0.06, 0.01))
            T = self.cmdW.copy()
            T[:3, 3] += err
            act, c = self.cart_path(obs, T, DUR["place_touch"], n=3)
            self.log(f"{phase}: item {np.round(To[:3, 3], 3).tolist()}, moved {np.round(err, 3).tolist()}, IK cost {c:.4f}",
                     err=err.tolist())
            return {**act, "gripper": [[0.0, 1.0]]}
        if phase == "retreat":
            # open fingers straddle the item: slide the palm straight back along its own (level) x before going up
            # (s3 L0: straight up from the release pushed the item forward, it tipped after the release)
            To = self.obj_T(obs)
            self.log(f"released: item at {np.round(To[:3, 3], 3).tolist()}, target {np.round(self.site('place')['xyz'], 3).tolist()}")
            T = self.cmdW.copy()
            ax = T[:3, 0].copy()
            ax[2] = 0.0
            ax /= max(np.linalg.norm(ax), 1e-6)
            T[:3, 3] -= ax * RETREAT_M
            T[2, 3] += 0.005
            act, c = self.cart_path(obs, T, DUR["retreat"], n=4)
            up = T.copy()
            up[2, 3] += PLACE_PRE_UP
            self.plan_k["up"] = up
            return {**act, "gripper": [[0.0, 0.0]]}
        if phase == "up" and self.plan_k.get("place_Rw") is not None:
            To = self.obj_T(obs)
            self.log(f"retreated: item at {np.round(To[:3, 3], 3).tolist()}")
            act, c = self.cart_path(obs, self.plan_k["up"], DUR["up"])
            return act
        if phase == "place_pre":
            from tools.g1.arm_ik import pose7_to_T
            Tb = self.base_T(obs)
            Tm = Tb @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
            To = self.obj_T(obs)
            tgt = np.asarray(next(s for s in self.p["sites"] if s["key"] == "place")["xyz"], float)
            # upright the object: it tilts in the palm (the pinch slips while lifting / carrying) and was released
            # 7-38 deg tilted -> fell over (12-08 PLC-3 L1/L2/L4/L10/L11 with ORACLE_SETTLE; L6 ok at 3 deg).
            # Turn the palm about the object centre so the object's resting up axis is vertical again (object
            # rigid in the palm); fall back to a partial / no correction when the IK gets worse.
            R0 = self.plan_k.get("objR0")
            up_w = To[:3, :3] @ (R0.T @ np.array([0, 0, 1.0])) if R0 is not None else np.array([0, 0, 1.0])
            tilt = math.degrees(math.acos(float(np.clip(up_w[2], -1, 1))))
            cands = []
            for a in ((1.0, 0.5, 0.0) if UPRIGHT and tilt > UPRIGHT_MIN_DEG else (0.0,)):
                Rf = rot_between(up_w, np.array([0, 0, 1.0]), a, math.radians(UPRIGHT_MAX_DEG))
                Tpl = np.eye(4)
                Tpl[:3, :3] = Rf @ Tm[:3, :3]
                Tpl[:3, 3] = tgt + np.array([0, 0, PLACE_ABOVE]) + Rf @ (Tm[:3, 3] - To[:3, 3])
                Tab = Tpl.copy()
                Tab[2, 3] += PLACE_PRE_UP      # above the neighbours of a slot (0.06 knocked them, 12-07 PLC-2)
                c = self.ik_cost([np.linalg.inv(Tb) @ T for T in (Tab, Tpl)], 0.0, obs)
                cands.append((c, a, Tpl, Tab))
                if c < 0.005:
                    break
            c_u, a_u, Tpl, Tab = min(cands, key=lambda x: x[0] + 0.003 * (1.0 - x[1]))
            self.log(f"place: object tilted {tilt:.1f} deg in the palm, upright x{a_u:.1f} (IK {c_u:.4f})",
                     obj_tilt=round(tilt, 1), upright=a_u)
            self.plan_k.update(place=Tpl, place_pre=Tab, up=Tab, Tb_place=Tb)
            self.servo = None
            wp = 0.0
            if WAIST_FREE:
                Ts = [np.linalg.inv(Tb) @ T for T in (Tab, Tpl)]
                c0 = self.ik_cost(Ts, 0.0)
                if c0 > WAIST_FREE_ABOVE:
                    _s, w, c1 = self.waist_solve(Ts)
                    if c1 < c0 - 0.002:
                        wp = w
                    self.log(f"place plan: arm only {c0:.4f}, with the waist {c1:.4f} at {math.degrees(w):.1f} deg",
                             arm_only=c0, waist_cost=c1, waist=w)
            self.plan_k["waist_p"] = wp
            act, c = self.q_rows(obs, np.linalg.inv(Tb) @ Tab, DUR["place_pre"], wp)
            self.log(f"place: object {np.round(To[:3, 3], 3).tolist()} -> target {np.round(tgt, 3).tolist()}, "
                     f"waist {math.degrees(wp):.1f} deg, IK cost {c:.4f}", cost=c, waist=wp)
            return {**act, "gripper": [[0.0, 1.0]]}
        if phase == "place":
            act, c = self.q_rows(obs, np.linalg.inv(self.base_T(obs)) @ self.plan_k["place"], DUR["place"],
                                 self.plan_k.get("waist_p", 0.0))
            return {**act, "gripper": [[0.0, 1.0]]}
        if phase == "abort":                    # open, palm straight up 8 cm
            from tools.g1.arm_ik import pose7_to_T
            Tm = self.base_T(obs) @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
            Tm[2, 3] += 0.08
            return {**self.servo_to(obs, Tm, 1.0), "gripper": [[0.0, 0.0]]}
        if phase == "abort_home":
            self.servo = None
            n = 30
            w = self.plan_k.get("waist", 0.0)
            return {"joint_names": ARM_R, "q": [HOME_Q], "gripper": [[0.0, 0.0]],
                    **({"joint_names": ARM_R + ["waist_yaw_joint"], "q": [HOME_Q + [w * (1 - (i + 1) / n)] for i in range(n)]})}
        if phase == "unblock":                  # ORACLE_ARM_STOP: arm released, palm straight back (pelvis frame)
            from tools.g1.arm_ik import pose7_to_T
            Tp = pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
            Tp[0, 3] = max(RAISE_MIN_X - 0.04, Tp[0, 3] - UNBLOCK_BACK)
            Tp[2, 3] += UNBLOCK_UP
            self.servo = None
            act, c = self.q_rows(obs, Tp, UNBLOCK_S, self.plan_k.get("waist", 0.0))
            return {**act, "arm_release": "right", "gripper": [[0.0, 0.0]]}
        if phase == "abort_back":
            self.stop_base = False
            return {"base_goal": [-0.15, 0.0, 0.0]}
        if phase == "release":
            return {"gripper": [[0.0, 0.0]]}
        if phase == "up":
            act, c = self.q_rows(obs, np.linalg.inv(self.base_T(obs)) @ self.plan_k["up"], DUR["up"],
                                 self.plan_k.get("waist_p", 0.0))
            return act
        if phase == "back":                     # palm straight back towards the body before the arm goes home: the
            from tools.g1.arm_ik import pose7_to_T   # joint move home swept through the placed item / its neighbours
            Tp = pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))   # (12-07 PLC-2: knock_over after home)
            Tp[0, 3] = max(RAISE_MIN_X - 0.04, Tp[0, 3] - BACK_M)
            act, c = self.q_rows(obs, Tp, DUR["back"], self.plan_k.get("waist_p", 0.0))
            return act
        if phase == "home":
            self.servo = None
            wp = self.plan_k.get("waist_p", 0.0)
            if wp or self.plan_k.get("place_Rw") is not None:   # slow joint move (a one-row jump swung the hand, PLC-2);
                jn = list(obs["joint_names"])                    # the place waist back to straight with the arm (PLC-3)
                q0 = np.array([float(obs["q"][jn.index(n)]) for n in ARM_R])
                q1 = np.array(HOME_Q)
                n = max(1, int(round(DUR["home"] * 25)))
                f = [0.5 * (1 - math.cos(math.pi * (i + 1) / n)) for i in range(n)]
                return {"joint_names": ARM_R + ["waist_yaw_joint"],
                        "q": [(q0 + (q1 - q0) * fi).tolist() + [wp * (1 - fi)] for fi in f], "gripper": [[0.0, 0.0]]}
            return {"joint_names": ARM_R, "q": [HOME_Q], "gripper": [[0.0, 0.0]]}
        return {}

    SEQ_G = ["waist", "clear", "raise", "pre", "grasp", "close", "lift", "carry"]   # clear: squatting only
    SEQ_P = ["place_pre", "place", "release", "up", "back", "home"]
    # staged; place_hold lets the arm catch up before place_fix measures (s2 L0: measured 5.6 cm short at the end of
    # place_pre, corrected 4 cm, released 5.4 cm beyond the target)
    SEQ_PS = ["place_pre", "place_hold", "place_fix", "place", "touch_hold", "place_touch", "touch_hold2", "place_touch2", "release", "retreat", "up", "back", "home"]

    def posture_step(self, obs, el):
        """squat_g / squat_p / stand: wait until the pelvis is there (obs base_height) or POSTURE_S, then settle"""
        z = obs.get("base_height")
        if self.phase == "stand":
            there = z is not None and float(z) >= STAND_OK
        else:
            there = z is not None and float(z) <= self.squat_z + 0.03
        if not ((there and el > 1.0) or el > POSTURE_S):
            return {}
        self.log(f"{self.phase}: pelvis at {z} m after {el:.1f} s")
        nx = {"squat_g": "plan_g", "squat_p": "place_pre", "stand": "carry"}[self.phase]
        self.nxt(obs, nx)
        return self.enter(obs, nx)

    def nav_step(self, obs, el):
        """navigation plan: nav_goal to the goal stance (path around obstacles, tools/g1/nav.py), then one-axis base_goal
        corrections (cart_push_policy.one_axis: mixed small goals left SONIC stepping in place) until within NAV_TOL,
        then stand still (explicit zero base_vel) and idle; the judge ends the episode"""
        if self.phase == "start":
            if el < 0.5:
                return {"gripper": [[0.0, 0.0]]}
            self.nxt(obs, "walk_n")
            return self.walk_cmd(obs, "goal")
        if self.phase == "walk_n":
            if not (obs.get("goal_done") or obs.get("goal_blocked")) and el < 90.0:
                return {}
            if el < 0.5:
                return {}
            st = next(s for s in self.p["sites"] if s["key"] == "goal")["stance"]
            g = self.rel_goal(obs, st)
            if math.hypot(g[0], g[1]) > 0.6 and self.base_tries < BASE_TRIES:     # nav_goal stopped short: again
                self.base_tries += 1
                self.t_phase = float(obs["t"])
                self.log(f"nav_goal ended {np.round(g, 3).tolist()} short, again ({self.base_tries})")
                return self.walk_cmd(obs, "goal")
            if (math.hypot(g[0], g[1]) > NAV_TOL[0] or abs(g[2]) > NAV_TOL[1]) and self.base_tries < NAV_TRIES:
                self.base_tries += 1
                self.t_phase = float(obs["t"])
                d = one_axis(g)
                self.log(f"goal off by {np.round(g, 3).tolist()}, one-axis base_goal {np.round(d, 3).tolist()} ({self.base_tries})")
                return {"base_goal": d}
            self.log(f"at the goal, residual {np.round(g, 3).tolist()}", residual=[float(v) for v in g])
            self.stop_base = True
            self.nxt(obs, "done")
            return {"base_vel": [0.0, 0.0, 0.0]}
        if self.phase == "done" and self.idle_file and not os.path.exists(self.idle_file):
            open(self.idle_file, "w").write(self.phase)
        return {}

    def step(self, obs):
        t = float(obs["t"])
        if self.t_phase is None:
            self.t_phase = t
        el = t - self.t_phase
        if self.p.get("kind") == "nav":
            return self.nav_step(obs, el)
        if self.phase == "start":
            if el < 0.5:
                return {"gripper": [[0.0, 0.0]]}
            if self.mode in ("grasp", "reach"):          # already at the grasp stance
                self.base0 = list(obs["base_pose"][:2])
                self.nxt(obs, "squat_g")
                return self.enter(obs, "squat_g")
            self.nxt(obs, "walk_g")
            return self.enter(obs, "walk_g")
        if self.phase in ("squat_g", "squat_p", "stand"):
            return self.posture_step(obs, el)
        if self.phase == "walk_g":
            r = self.walk_step(obs, el, "grasp", "squat_g")
            if self.phase == "waist" and self.base0 is None:
                self.base0 = list(obs["base_pose"][:2])
            return r
        if self.phase == "walk_p":
            if self.staged():
                return self.walk_step(obs, el, "place_stage", "tuck")
            return self.walk_step(obs, el, "place", "squat_p")
        if self.phase in ("tuck", "hoist"):
            if el < DUR[self.phase]:
                return {}
            nx = "approach_p" if self.phase == "tuck" else "place_pre"
            self.nxt(obs, nx)
            return self.enter(obs, nx)
        if self.phase == "approach_p":
            return self.walk_step(obs, el, "place", "hoist")
        if self.phase == "unblock":
            if el < UNBLOCK_S + 0.3:
                return {}
            if getattr(self, "blocks", 0) <= BLOCK_REPLANS:
                self.nxt(obs, "plan_g")
                return self.enter(obs, "plan_g")
            self.log(f"arm blocked {self.blocks} times: abort, re-stand")
            self.blocks = 0
            self.nxt(obs, "abort_home")
            return self.enter(obs, "abort_home")
        if self.phase in ("abort", "abort_home"):
            if el < DUR[self.phase]:
                return self.servo_cmd(obs) if self.servo else {}
            nx = "abort_home" if self.phase == "abort" else "abort_back"
            self.nxt(obs, nx)
            return self.enter(obs, nx)
        if self.phase == "abort_back":
            if not (obs.get("goal_done") or obs.get("goal_blocked")) and el < 8.0:
                return {}
            self.tries = getattr(self, "tries", 0) + 1
            if self.tries > GRASP_TRIES:
                self.log(f"grasp failed after {GRASP_TRIES} retries")
                self.nxt(obs, "failed")
                return {}
            self.log(f"retry {self.tries}/{GRASP_TRIES}: back to the stance, new plan")
            self.settled_g = False
            self.base_tries = 0
            self.nxt(obs, "walk_g")
            return self.enter(obs, "walk_g")
        if self.phase == "settle":                     # base walks back with the arm out; then re-plan and descend
            if not (obs.get("goal_done") or obs.get("goal_blocked")) and el < 12.0:
                return self.servo_cmd(obs)
            if el < 0.8:
                return self.servo_cmd(obs)
            self.stop_base = True
            c = self.plan_grasp(obs)
            self.log(f"re-planned at the stance with the arm out: IK cost {c:.4f}")
            self.nxt(obs, "pre")
            return self.enter(obs, "pre")
        if self.phase in ("settle_g", "settle_p"):    # ORACLE_SETTLE: wait for a still pelvis, re-solve once
            bp = obs["base_pose"]
            lp = getattr(self, "last_bp", None)
            v = 0.0 if lp is None or float(obs["t"]) <= lp[2] else \
                math.hypot(bp[0] - lp[0], bp[1] - lp[1]) / (float(obs["t"]) - lp[2])
            self.last_bp = (bp[0], bp[1], float(obs["t"]))
            if not ((el >= SETTLE_MIN_S and v < SETTLE_V) or el >= SETTLE_MAX_S):
                return {}
            if self.phase == "settle_g":
                drift = math.hypot(bp[0] - self.plan_k["base"][0], bp[1] - self.plan_k["base"][1])
                old = self.plan_k["opt"]
                c = self.plan_grasp(obs, keep=KEEP_OPT)
                self.log(f"settled after {el:.1f} s (v {v:.3f} m/s), pelvis {drift:.3f} m from the plan: grasp re-solved "
                         f"in the measured frame, IK cost {c:.4f} (option {old} -> {self.plan_k['opt']})",
                         settle_drift=drift, cost=c)
                self.nxt(obs, "pre")
                return self.enter(obs, "pre")
            drift = math.hypot(bp[0] - self.plan_k["Tb_place"][0, 3], bp[1] - self.plan_k["Tb_place"][1, 3])
            self.log(f"settled after {el:.1f} s (v {v:.3f} m/s), pelvis {drift:.3f} m from the place plan: place re-solved",
                     settle_drift=drift)
            self.nxt(obs, "place")
            return self.enter(obs, "place")
        if self.phase == "restand":                    # re-plan from where the robot stands now, then continue
            if not (obs.get("goal_done") or obs.get("goal_blocked")) and el < 15.0:
                return {}
            if el < 0.8:
                return {}
            self.stop_base = True
            self.nxt(obs, "plan_g")
            return self.enter(obs, "plan_g")
        if self.round_cl() and self.mode != "reach" and self.phase in ("pre", "align", "approach", "backoff"):
            moved = math.hypot(obs["base_pose"][0] - self.plan_k["base"][0], obs["base_pose"][1] - self.plan_k["base"][1])
            if moved > DRIFT_MAX * 2.5:
                self.log(f"abort grasp: base moved {moved:.3f} m", moved=moved)
                self.nxt(obs, "abort")
                return self.enter(obs, "abort")
            r = self.round_step(obs, el)
            if r is not None:
                return r
        seq_g = {"grasp": self.SEQ_G[:-1], "reach": ["waist", "clear", "raise", "pre", "grasp"]}.get(self.mode, self.SEQ_G)
        after_g = "done" if self.mode in ("grasp", "reach") else "walk_p"
        seq_p = self.SEQ_PS if self.plan_k.get("place_Rw") is not None else self.SEQ_P
        for seq, after in ((seq_g, after_g), (seq_p, "done")):
            if self.phase in seq:
                dur = TOP_RAISE_S if (self.phase == "raise" and self.plan_k.get("kind") == "top" and TOP_RAISE != "via") \
                    else DUR[self.phase]
                if self.phase == "clear" and not getattr(self, "clear_ran", False):
                    dur = 0.0                                  # squatting, palm already above the support
                if el < dur or (self.phase == "pre" and self.round_cl() and self.mode != "reach"):
                    return self.servo_cmd(obs) if self.servo else {}
                i = seq.index(self.phase)
                nx = seq[i + 1] if i + 1 < len(seq) else after
                if nx == "clear" and getattr(self, "squat_z", None) is None:     # standing: no clear phase
                    nx = seq[i + 2]
                if SETTLE and self.phase == "pre" and not getattr(self, "settled_g", False):
                    self.settled_g, self.last_bp = True, None
                    self.nxt(obs, "settle_g")
                    return {}
                if SETTLE and self.phase == "place_pre" and not getattr(self, "settled_p", False):
                    self.settled_p, self.last_bp = True, None
                    self.nxt(obs, "settle_p")
                    return {}
                if False and self.phase == "waist":
                    st = next(x for x in self.p["sites"] if x["key"] == "grasp")["stance"]
                    g = self.rel_goal(obs, st)
                    if math.hypot(g[0], g[1]) > DRIFT_TOL:
                        self.restood = True
                        self.log(f"base drifted {np.round(g, 3).tolist()} from the stance during the waist turn: re-stand")
                        self.nxt(obs, "restand")
                        self.stop_base = False
                        return {"base_goal": [float(v) for v in g]}
                if self.phase in ("raise", "pre", "grasp") and self.mode != "reach":
                    moved = math.hypot(obs["base_pose"][0] - self.plan_k["base"][0], obs["base_pose"][1] - self.plan_k["base"][1])
                    off = None
                    if self.phase == "grasp":
                        from tools.g1.arm_ik import pose7_to_T
                        Tm = self.base_T(obs) @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
                        gc = Tm[:3, :3] @ GRIP_CENTRE + Tm[:3, 3]
                        off = float(np.linalg.norm(gc - self.plan_k["pw"]))
                    if JOINT_GRASP and self.phase == "grasp" and off is not None and off > GRASP_TOL * 0.5 \
                            and getattr(self, "regrasps", 0) < REGRASP_MAX:
                        self.regrasps = getattr(self, "regrasps", 0) + 1
                        To = self.obj_T(obs)
                        c = self.plan_grasp(obs, keep=KEEP_OPT)
                        self.log(f"grip centre {off:.3f} m off: re-planned from here (cost {c:.4f}), grasp move again "
                                 f"({self.regrasps}/{REGRASP_MAX})", off=off, cost=c)
                        self.t_phase = float(obs["t"])
                        act, c2 = self.q_rows(obs, np.linalg.inv(self.plan_k["Tb"]) @ self.plan_k["grasp"], DUR["grasp"], self.plan_k["waist"])
                        return act
                    if moved > DRIFT_MAX * (2.5 if JOINT_GRASP else 1.0) or (off is not None and off > GRASP_TOL):
                        self.log(f"abort grasp: base moved {moved:.3f} m, grip centre off {off}", moved=moved, off=off)
                        self.nxt(obs, "abort")
                        return self.enter(obs, "abort")
                if False and self.phase == "pre":
                    st = next(x for x in self.p["sites"] if x["key"] == "grasp")["stance"]
                    g = self.rel_goal(obs, st)
                    if math.hypot(g[0], g[1]) > DRIFT_TOL and getattr(self, "settles", 0) < 2:
                        self.settles = getattr(self, "settles", 0) + 1
                        self.log(f"base drifted {np.round(g, 3).tolist()} while reaching: back to the stance, palm held at the pre-grasp")
                        self.nxt(obs, "settle")
                        self.stop_base = False
                        return {**self.servo_to(obs, self.plan_k["pre"], 0.5), "base_goal": [float(v) for v in g]}
                if self.phase == "lift":
                    To = self.obj_T(obs)
                    self.log(f"lifted: object at {np.round(To[:3, 3], 3).tolist()}, gripper {obs.get('gripper')}")
                    rise = float(To[2, 3]) - self.plan_k.get("obj_z0", float(To[2, 3]))
                    if self.mode == "full" and rise < 0.04:
                        # empty grip (12-08 PLC-2 s2 L6: walked to the slot with nothing held, the place plan from the
                        # item 5 m away swung the arm into a neighbour): retry the grasp instead of placing
                        self.log(f"item not lifted (rose {rise:.3f} m): abort, retry the grasp", rise=rise)
                        self.nxt(obs, "abort")
                        return self.enter(obs, "abort")
                    if nx == "carry" and getattr(self, "squat_z", None) is not None:
                        self.squat_z = None
                        self.nxt(obs, "stand")
                        return self.enter(obs, "stand")
                self.nxt(obs, nx)
                return self.enter(obs, nx)
        if self.phase in ("done", "failed") and self.idle_file and not os.path.exists(self.idle_file):
            open(self.idle_file, "w").write(self.phase)
        return {}

    def is_round(self):
        size = self.p.get("size_m") or [0, 0, 0]
        return bool(size[0]) and abs(size[0] - size[1]) < 0.2 * max(size[0], size[1])

    def round_cl(self):
        return ROUND_CL and self.plan_k.get("kind") != "top" and self.plan_k.get("round")

    def q_line(self, obs, T0_pel, T1_pel, dur, waist=0.0, q_start=None, step_m=0.01):
        """joint rows along the straight palm line T0 -> T1 (pelvis frame): the oracle IK at waypoints every step_m,
        each seeded with the previous one (12-08 GRS-1: the joint interpolation of q_rows bent the palm path near the
        apple); starts from q_start (the last commanded row) or the measured arm; returns (action, worst IK cost)"""
        from tools.g1.arm_ik import interp_T
        kin = self.armkin()
        jn = list(obs["joint_names"])
        names = ARM_R + ["waist_yaw_joint"]
        q_now = dict(q_start) if q_start else {n: float(obs["q"][jn.index(n)]) for n in names if n in jn}
        q = {j: 0.0 for j in kin.jp}
        q.update(q_now)
        q["waist_yaw_joint"] = waist
        dist = float(np.linalg.norm(T1_pel[:3, 3] - T0_pel[:3, 3]))
        k = max(2, int(math.ceil(dist / step_m)))
        wps, worst = [np.array([q_now.get(n, 0.0) if n != "waist_yaw_joint" else waist for n in names])], 0.0
        for i in range(1, k + 1):
            T = interp_T(T0_pel, T1_pel, i / k)
            for _ in range(3):
                q, pe, re = kin.ik("right", T, q, iters=60, max_step=0.6)
            worst = max(worst, pe + re / 300)
            wps.append(np.array([float(q[n]) if n != "waist_yaw_joint" else waist for n in names]))
        n = max(2, int(round(dur * 25)))
        rows = []
        for r in range(n):                       # cosine time law along the waypoint polyline
            u = 0.5 * (1 - math.cos(math.pi * (r + 1) / n)) * k
            i = min(int(u), k - 1)
            rows.append((wps[i] + (wps[i + 1] - wps[i]) * (u - i)).tolist())
        return {"joint_names": names, "q": rows}, worst

    def last_cmd(self, act):
        """remember the last commanded arm row (joint targets, pelvis frame) of an action"""
        if act and act.get("joint_names") and act.get("q") and "right_shoulder_pitch_joint" in act["joint_names"]:
            self.cmd_q = dict(zip(act["joint_names"], act["q"][-1]))
        return act

    def palm_obj(self, obs):
        """(measured palm 4x4 pelvis frame, object centre pelvis frame, object centre in the palm frame)"""
        from tools.g1.arm_ik import pose7_to_T
        Tm = pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
        o = (np.linalg.inv(self.base_T(obs)) @ np.r_[self.obj_T(obs)[:3, 3], 1.0])[:3]
        return Tm, o, Tm[:3, :3].T @ (o - Tm[:3, 3])

    def round_move(self, obs, rel_goal, dur, tag):
        """closed-loop palm move: the palm displacement that puts the object at rel_goal (palm frame) is added to the
        last commanded palm (FK of the last commanded row) -> a static tracking error / pelvis drift is compensated;
        palm orientation kept; straight line"""
        kin = self.armkin()
        Tm, o, rel = self.palm_obj(obs)
        e = o - (Tm[:3, 3] + Tm[:3, :3] @ rel_goal)            # pelvis frame
        q0 = {j: 0.0 for j in kin.jp}
        q0.update(self.cmd_q)
        Tc = kin.fk("right", q0)
        T1 = Tc.copy()
        T1[:3, 3] += e
        act, c = self.q_line(obs, Tc, T1, dur, self.plan_k["waist"], q_start=self.cmd_q)
        self.log(f"{tag}: object in palm {np.round(rel, 3).tolist()} -> {np.round(rel_goal, 3).tolist()}, palm move "
                 f"{np.round(e, 3).tolist()} IK cost {c:.4f}", rel=rel.tolist(), move=e.tolist(), cost=c)
        self.obj_ref = self.obj_T(obs)[:3, 3].copy()
        return self.last_cmd(act), float(np.linalg.norm(e))

    def round_check(self, rel):
        return ROUND_OK["x"][0] < rel[0] < ROUND_OK["x"][1] and abs(rel[1]) < ROUND_OK["y"] and abs(rel[2]) < ROUND_OK["z"]

    def round_step(self, obs, el):
        """phases align / approach / backoff of the round-object closed loop; returns an action or None"""
        ph = self.phase
        if ph in ("pre", "align", "backoff") and el >= {"pre": DUR["pre"], "align": ALIGN_S, "backoff": ALIGN_S}[ph] + SETTLE_S:
            dr = math.hypot(obs["base_pose"][0] - self.plan_k["base"][0], obs["base_pose"][1] - self.plan_k["base"][1])
            if dr > ROUND_DRIFT:
                r = self.round_replan(obs, f"pelvis {dr:.3f} m from the grasp plan")
                if r is not None:
                    return r
        if ph == "pre" and el >= DUR["pre"] + SETTLE_S:
            self.aligns = 0
            self.nxt(obs, "align")
            return self.round_enter(obs, "align")
        if ph in ("align", "approach", "backoff"):
            if ph == "approach" and el < ALIGN_S * 1.6:
                mv = float(np.linalg.norm((self.obj_T(obs)[:3, 3] - self.obj_ref)[:2]))
                if mv > PUSH_TOL:
                    self.log(f"object pushed {mv:.3f} m during the approach: back off and re-align", moved=mv)
                    return self.round_backoff(obs)
                return {}
            dur = {"align": ALIGN_S, "approach": ALIGN_S * 1.6, "backoff": ALIGN_S}[ph]
            if el < dur + SETTLE_S:
                return {}
            if ph == "backoff":
                self.aligns = 0
                self.nxt(obs, "align")
                return self.round_enter(obs, "align")
            if ph == "align":
                return self.round_enter(obs, "align")
            # approach done: check per palm axis
            _, _, rel = self.palm_obj(obs)
            if self.round_check(rel):
                self.log(f"round grasp check ok: object in palm {np.round(rel, 3).tolist()}", rel=rel.tolist())
                self.nxt(obs, "close")
                return self.enter(obs, "close")
            if abs(rel[1]) < ROUND_OK["y"] * 1.3 and abs(rel[2]) < ROUND_OK["z"] and getattr(self, "deepens", 0) < DEEPEN_TRIES:
                self.deepens = getattr(self, "deepens", 0) + 1       # only the depth is off: move along the fingers
                self.t_phase = float(obs["t"])
                act, _ = self.round_move(obs, GRIP_ROUND, ALIGN_S, f"depth correction {self.deepens}/{DEEPEN_TRIES}")
                return act
            if getattr(self, "regrasps", 0) < REGRASP_MAX:
                self.log(f"round grasp check failed: object in palm {np.round(rel, 3).tolist()}: back off, re-align")
                return self.round_backoff(obs)
            self.log(f"round grasp check failed after {REGRASP_MAX} re-aligns: object in palm {np.round(rel, 3).tolist()}, "
                     f"close anyway")
            self.nxt(obs, "close")
            return self.enter(obs, "close")
        return None

    def round_replan(self, obs, why):
        """pelvis drifted / alignment did not converge: re-plan the grasp from here (plan_g), at most ROUND_REPLANS"""
        self.round_replans = getattr(self, "round_replans", 0) + 1
        if self.round_replans > ROUND_REPLANS:
            return None
        self.log(f"{why}: re-plan the grasp from here ({self.round_replans}/{ROUND_REPLANS})")
        self.deepens = 0
        self.nxt(obs, "plan_g")
        return self.enter(obs, "plan_g")

    def round_backoff(self, obs):
        self.regrasps = getattr(self, "regrasps", 0) + 1
        self.deepens = 0
        kin = self.armkin()
        q0 = {j: 0.0 for j in kin.jp}
        q0.update(self.cmd_q)
        Tc = kin.fk("right", q0)
        T1 = Tc.copy()
        T1[:3, 3] += -Tc[:3, 0] * BACKOFF + np.array([0, 0, 0.01])
        act, c = self.q_line(obs, Tc, T1, ALIGN_S, self.plan_k["waist"], q_start=self.cmd_q)
        self.nxt(obs, "backoff")
        return self.last_cmd(act)

    def round_enter(self, obs, phase):
        if phase == "align":
            pre_rel = GRIP_ROUND + np.array([PRE_BACK, 0.0, 0.0])
            _, _, rel = self.palm_obj(obs)
            err = float(np.linalg.norm(rel - pre_rel))
            if self.aligns >= ALIGN_TRIES and err > ALIGN_ACCEPT:
                r = self.round_replan(obs, f"alignment error {err:.3f} m after {ALIGN_TRIES} corrections")
                if r is not None:
                    return r
            if err < ALIGN_OK or self.aligns >= ALIGN_TRIES:
                self.log(f"aligned at the pre-grasp ({self.aligns} corrections): object in palm {np.round(rel, 3).tolist()}"
                         f", error {err:.3f}", rel=rel.tolist(), err=err)
                self.nxt(obs, "approach")
                act, _ = self.round_move(obs, GRIP_ROUND, ALIGN_S * 1.6, "approach")
                return act
            self.aligns += 1
            self.t_phase = float(obs["t"])
            act, _ = self.round_move(obs, pre_rel, ALIGN_S, f"align {self.aligns}/{ALIGN_TRIES}")
            return act
        return {}

    def grip_dbg(self, obs):
        """GRIPDBG (sub-test G0): while reaching / grasping, every 0.25 s: the object centre in the palm frame of the
        measured arm (x along the fingers, y ~ jaw axis; GRIP_CENTRE is where it should be at the close) and how far
        the object moved since the grasp plan"""
        if self.phase not in ("raise", "pre", "align", "approach", "backoff", "grasp", "close", "lift") or not GRIP_DBG \
                or "obj0" not in self.plan_k:
            return
        t = float(obs["t"])
        if t - getattr(self, "_dbg_t", -1.0) < 0.25:
            return
        self._dbg_t = t
        from tools.g1.arm_ik import pose7_to_T
        Tm = self.base_T(obs) @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
        o = self.obj_T(obs)[:3, 3]
        rel = np.linalg.inv(Tm)[:3, :3] @ (o - Tm[:3, 3])
        mv = float(np.linalg.norm((o - self.plan_k["obj0"])[:2]))
        dr = float(np.hypot(*(np.asarray(obs["base_pose"][:2]) - np.asarray(self.plan_k["base"]))))
        self.log(f"GRIPDBG {self.phase} t={t:.2f} obj-in-palm {np.round(rel, 3).tolist()} obj moved {mv:.3f} drift {dr:.3f}",
                 rel=rel.tolist(), moved=mv, drift=dr)

    def act(self, obs):
        self.t_now = float(obs.get("t", 0.0))
        if self.policy == "stand_still":
            return {}
        if self.policy == "declare_done":
            return {"done": True}
        if self.policy == "flail":
            t = float(obs["t"])
            row = [0.3 * math.sin(1.3 * t), -0.3 + 0.2 * math.sin(0.9 * t), 0.0, 0.6 + 0.3 * math.sin(1.1 * t), 0.0, 0.0, 0.0]
            return {"joint_names": ARM_R, "q": [row], "gripper": [[0.0, float(int(t) % 2)]]}
        if self.plan_k.get("base") is not None:          # max base drift since the grasp plan (sub-tests)
            bp = obs["base_pose"]
            d = math.hypot(bp[0] - self.plan_k["base"][0], bp[1] - self.plan_k["base"][1])
            if d > getattr(self, "max_drift", 0.0):
                self.max_drift = d
        self.grip_dbg(obs)
        blk = (obs.get("arm_blocked") or {}).get("right") if ARM_STOP else None
        if blk and blk.get("t") != getattr(self, "blk_t", None):
            self.blk_t = blk["t"]
            if self.phase in ("clear", "raise", "pre", "grasp", "align", "backoff"):
                self.blocks = getattr(self, "blocks", 0) + 1
                self.bad_opts = getattr(self, "bad_opts", set()) | {self.plan_k.get("opt")}
                self.log(f"arm blocked in {self.phase} by {blk.get('with')} ({blk.get('link')}, {blk.get('force_n')} N): "
                         f"release, palm back, re-plan without grasp option {self.plan_k.get('opt')} "
                         f"({self.blocks}/{BLOCK_REPLANS})", blocked=blk)
                self.nxt(obs, "unblock")
                out = self.enter(obs, "unblock")
            else:
                self.log(f"arm blocked in {self.phase} by {blk.get('with')} ({blk.get('link')}): release, go on", blocked=blk)
                out = dict(self.step(obs), arm_release="right")
        else:
            out = self.step(obs)
        if ARM_STOP and not getattr(self, "arm_stop_sent", False):
            self.arm_stop_sent = True
            out = dict(out, arm_contact_stop="right")
        if "gripper" in out:                       # every reply carries the gripper command (open / closed)
            self.grip = out["gripper"][-1]
        elif getattr(self, "grip", None) is not None:
            out = dict(out, gripper=[self.grip])
        if self.stop_base and not PRECISE and not any(k in out for k in ("base_goal", "nav_goal")):
            out = dict(out, base_vel=[0.0, 0.0, 0.0])
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--port", type=int, default=19471)
    ap.add_argument("--code", required=True, help="evaluate_sim_bmk checkout (tools.g1.arm_ik)")
    ap.add_argument("--robot-usd", default="/geniesim_assets/robot/unitree_g1/g1-29dof_wholebody_dex1/g1_29dof_with_dex1_rev_1_0.usd")
    ap.add_argument("--policy", default="oracle", choices=["oracle", "stand_still", "declare_done", "flail"])
    ap.add_argument("--log", default="")
    ap.add_argument("--idle-file", default="")
    ap.add_argument("--mode", default="full", choices=["full", "grasp", "reach"])
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    plan = json.load(open(a.plan))
    if plan.get("error") and a.policy == "oracle":
        print(f"[ORACLE] plan error: {plan['error']}", flush=True)
        sys.exit(2)
    import msgpack
    from websockets.sync.server import serve
    logf = open(a.log, "a") if a.log else None

    def handler(ws):
        o = Oracle(plan, a.robot_usd, logf, a.policy, a.idle_file, a.mode)
        for msg in ws:
            ws.send(msgpack.packb(o.act(msgpack.unpackb(msg, raw=False)), use_bin_type=True))

    with serve(handler, "0.0.0.0", a.port, max_size=None) as server:
        print(f"[ORACLE] listening on :{a.port} ({a.policy}, {plan['task_id']} {plan['layout']}) place {PLACE_VER}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
