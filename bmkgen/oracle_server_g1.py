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
           PLACE_ABOVE higher, then release -> up -> home -> hold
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
# runner ARM_CONTACT_STOP (evaluate_sim_bmk 61c7238): the oracle switches it on; a hand / arm touching furniture
# freezes the arm (obs arm_blocked) instead of pushing the pelvis away (12-08 g1-squat-loco: table edge, squatting
# 16 -> 0.5 cm; the "34-40 cm squat drift" of sub_c1D-c3D was the hand pushing + the walk-back counted as drift).
# While reaching (raise / pre / grasp): release, palm back + up, re-plan without that grasp option (BLOCK_REPLANS),
# then the usual abort / re-stand; in any other phase: release and go on.
ARM_STOP = os.environ.get("ORACLE_ARM_STOP", "1") == "1"
BLOCK_REPLANS = 2
UNBLOCK_BACK, UNBLOCK_UP, UNBLOCK_S = 0.10, 0.0, 1.0   # straight back (up hit the table underside, 12-08 c1)
# "clear" before the raise: squatting, the hand hangs below the support top and the joint move to the via point swept
# it into the table edge (12-08 c1: blocked in every raise). Palm straight up close to the body to the support top
# + CLEAR_UP first (only when it is lower than that).
CLEAR_X, CLEAR_UP = 0.18, 0.08
TOP_RAISE = os.environ.get("ORACLE_TOP_RAISE", "direct")   # via | direct | ee (top grasps, sub-tests T1 / T2)
TOP_RAISE_S = 3.0
ITEM_AT = (0.37, -0.12)                       # item in the pelvis frame after a re-stand (K03 DRINK_AHEAD / RIGHT_SHIFT)
ITEM_RESTANDS = 2
BACK_M = 0.15
PLACE_PRE_UP = 0.15
SLOW = float(os.environ.get("ORACLE_SLOW", "1.0"))          # arm phase durations x this (sub-test B / C, 12-07)
RAISE_UP = float(os.environ.get("ORACLE_RAISE_UP", str(RAISE_UP)))   # via point height over the pre-grasp
DUR = {"abort": 1.2, "abort_home": 1.6, "waist": 1.4, "raise": 1.5, "pre": 2.0, "grasp": 1.5, "close": 1.2, "lift": 1.6, "carry": 1.8,
       "place_pre": 2.5, "place": 2.5, "release": 1.0, "up": 1.0, "back": 1.5, "home": 2.0, "clear": 1.4}
DUR = {k: (v * SLOW if k in ("waist", "raise", "pre", "grasp", "lift", "carry", "place_pre", "place", "up", "home") else v)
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
            self.logf.write(json.dumps({"t": time.time(), "phase": self.phase, "msg": msg, **kv}) + "\n")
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

    def ik_cost(self, Ts, waist):
        kin, cost = self.armkin(), 0.0
        for T in Ts:
            res = None
            for sd in SEEDS:
                q = {j: 0.0 for j in kin.jp}
                q["waist_yaw_joint"] = waist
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
        step_m from the previous solution, joints linear between them. A single joint move between two poses swung
        the hand along an arc that dipped into the table edge (12-08 c1: squatting, pelvis pitched ~15 deg)."""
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
        knots, cost = [np.array([q[n] if n != "waist_yaw_joint" else waist for n in names])], 0.0
        for Tw in Tw_list:
            k = max(1, int(math.ceil(np.linalg.norm(Tw[:3, 3] - Tprev[:3, 3]) / step_m)))
            for i in range(1, k + 1):
                Ti = interp_T(Tprev, Tw, i / k)
                for _ in range(2):
                    q, pe, re = kin.ik("right", Tb_inv @ Ti, q, iters=60, max_step=0.3)
                cost = max(cost, pe + re / 300)
                knots.append(np.array([q[n] if n != "waist_yaw_joint" else waist for n in names]))
            Tprev = Tw
        jn0 = list(obs["joint_names"])
        knots[0] = np.array([float(obs["q"][jn0.index(n)]) if n in jn0 else 0.0 for n in names])
        n = max(len(knots), int(round(dur * 25)))
        rows = []
        for i in range(n):
            u = 0.5 * (1 - math.cos(math.pi * (i + 1) / n)) * (len(knots) - 1)
            a = min(int(u), len(knots) - 2)
            rows.append((knots[a] + (knots[a + 1] - knots[a]) * (u - a)).tolist())
        return {"joint_names": names, "q": rows}, cost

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
            for flip, R in enumerate(Rs):
                Tg = np.eye(4)
                Tg[:3, :3], Tg[:3, 3] = R, pw - R @ GRIP_CENTRE
                Tp = Tg.copy()
                Tp[:3, 3] += -R[:, 0] * PRE_BACK + np.array([0, 0, PRE_UP])
                Tl = Tg.copy()
                Tl[2, 3] += LIFT
                opts.append({"g": gi, "kind": g["kind"], "flip": flip, "pw": pw, "Tw": [Tg, Tp, Tl],
                             "Tp": [Tb_inv @ T for T in (Tg, Tp, Tl)]})
        return opts

    def plan_grasp(self, obs):
        best = None
        bad = getattr(self, "bad_opts", set())
        opts = self.grasp_options(obs)
        if bad and all((o["g"], o["flip"]) in bad for o in opts):
            bad = set()                                # every option was blocked once: allow them again
        for w in WAISTS:
            for o in opts:
                if (o["g"], o["flip"]) in bad:
                    continue
                c = self.ik_cost(o["Tp"], w)
                if best is None or c < best[0] - (0.008 if w else 0.0):
                    best = (c, w, o)
            if best and best[0] < 0.005:
                break
        c, w, o = best
        self.plan_k = {"cost": c, "waist": w, "grasp": o["Tw"][0], "pre": o["Tw"][1], "lift": o["Tw"][2], "g": o["g"],
                       "kind": o["kind"], "pw": o["pw"], "base": list(obs["base_pose"][:2]), "Tb": self.base_T(obs),
                       "opt": (o["g"], o["flip"])}
        self.max_drift = 0.0                     # drift statistics per grasp attempt (12-08: the walk-backs counted)
        self.log(f"grasp plan: grasp #{o['g']} {o['kind']} option {o['flip']} waist {math.degrees(w):.0f} deg IK cost {c:.4f}",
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

    def walk_cmd(self, obs, key):
        st = next(s for s in self.p["sites"] if s["key"] == key)["stance"]
        g = self.rel_goal(obs, st)
        self.stop_base = False
        if math.hypot(g[0], g[1]) > 0.6:
            self.log(f"nav_goal to the {key} stance {st}: {np.round(g, 3).tolist()}")
            return {"nav_goal": [float(v) for v in g]}
        self.log(f"base_goal to the {key} stance {st}: {np.round(g, 3).tolist()}")
        return {"base_goal": [float(v) for v in g]}

    def walk_step(self, obs, el, key, after):
        if not (obs.get("goal_done") or obs.get("goal_blocked")) and el < 40.0:
            return {}
        if el < 0.5:
            return {}
        st = next(s for s in self.p["sites"] if s["key"] == key)["stance"]
        g = self.rel_goal(obs, st)
        if math.hypot(g[0], g[1]) > 0.6 and self.base_tries < BASE_TRIES:
            self.base_tries += 1
            self.t_phase = float(obs["t"])
            self.log(f"stand point {np.round(g, 3).tolist()} away after the walk: nav_goal again ({self.base_tries})")
            return self.walk_cmd(obs, key)
        if (math.hypot(g[0], g[1]) > STAND_TOL[0] or abs(g[2]) > STAND_TOL[1]) and self.base_tries < BASE_TRIES:
            self.base_tries += 1
            self.t_phase = float(obs["t"])
            d = g if math.hypot(g[0], g[1]) > 0.25 else one_axis(g)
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
        if phase == "clear":
            from tools.g1.arm_ik import pose7_to_T
            To = self.obj_T(obs)
            support_z = float(To[2, 3]) - float(self.p.get("bottom_offset_m") or 0.0)
            Tb = self.base_T(obs)
            Tp = pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
            z_need = support_z + CLEAR_UP                                       # world
            self.clear_skip = (Tb @ Tp)[2, 3] >= z_need
            if self.clear_skip:
                return {}
            Tp[0, 3] = min(Tp[0, 3], CLEAR_X)                                   # close to the body (pelvis x) ...
            Tw = Tb @ Tp
            Tup = Tw.copy()
            Tup[2, 3] = z_need                                                  # ... then straight up (world)
            act, c = self.q_path(obs, [Tw, Tup], DUR["clear"], self.plan_k["waist"])
            self.log(f"clear: palm up to {z_need:.3f} m (world, support top {support_z:.3f} m) before the raise, "
                     f"IK cost {c:.4f}", cost=c)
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
            Tvw = Tb @ v_pel
            Tvw[2, 3] = Tv[2, 3] + RAISE_UP                                     # via height in the world (pitched pelvis)
            if getattr(self, "clear_skip", True):
                act, c = self.q_rows(obs, np.linalg.inv(Tb) @ Tvw, DUR["raise"], self.plan_k["waist"])
            else:                                                               # squatting past a support: straight line
                Th = Tvw.copy()
                from tools.g1.arm_ik import pose7_to_T
                Th[2, 3] = max(Tvw[2, 3], (Tb @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float)))[2, 3])
                act, c = self.q_path(obs, [Th, Tvw], DUR["raise"], self.plan_k["waist"])
            v_pel = np.linalg.inv(Tb) @ Tvw
            self.log(f"raise: via point (pelvis) {np.round(v_pel[:3, 3], 3).tolist()} IK cost {c:.4f}", cost=c)
            return {**act, "gripper": [[0.0, 0.0]]}
        if phase in ("pre", "grasp", "lift") and JOINT_GRASP:
            self.servo = None
            Tb = self.plan_k["Tb"] if phase != "lift" else self.base_T(obs)
            T = self.plan_k[phase] if phase != "lift" else self.lift_target(obs)
            act, c = self.q_rows(obs, np.linalg.inv(Tb) @ T, DUR[phase], self.plan_k["waist"])
            self.log(f"{phase}: joint move, IK cost {c:.4f}", cost=c)
            return act
        if phase in ("pre", "grasp", "lift"):
            return self.servo_to(obs, self.plan_k[phase], DUR[phase])
        if phase == "close":
            from tools.g1.arm_ik import pose7_to_T
            Tm = self.base_T(obs) @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
            self.log(f"palm vs planned grasp (world) {np.round(Tm[:3, 3] - self.plan_k['grasp'][:3, 3], 3).tolist()}")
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
        if phase == "place_pre":
            from tools.g1.arm_ik import pose7_to_T
            Tb = self.base_T(obs)
            Tm = Tb @ pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))
            To = self.obj_T(obs)
            tgt = np.asarray(next(s for s in self.p["sites"] if s["key"] == "place")["xyz"], float)
            d = tgt - To[:3, 3]
            Tpl = Tm.copy()
            Tpl[:3, 3] += d + np.array([0, 0, PLACE_ABOVE])
            Tab = Tpl.copy()
            Tab[2, 3] += PLACE_PRE_UP          # above the neighbours of a slot (0.06 knocked them, 12-07 PLC-2)
            self.plan_k.update(place=Tpl, place_pre=Tab, up=Tab, Tb_place=Tb)
            self.servo = None
            act, c = self.q_rows(obs, np.linalg.inv(Tb) @ Tab, DUR["place_pre"])
            self.log(f"place: object {np.round(To[:3, 3], 3).tolist()} -> target {np.round(tgt, 3).tolist()}, IK cost {c:.4f}", cost=c)
            return {**act, "gripper": [[0.0, 1.0]]}
        if phase == "place":
            act, c = self.q_rows(obs, np.linalg.inv(self.base_T(obs)) @ self.plan_k["place"], DUR["place"])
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
        if phase == "unblock":                  # arm released: palm back + up from where it stopped (pelvis frame)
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
            act, c = self.q_rows(obs, np.linalg.inv(self.base_T(obs)) @ self.plan_k["up"], DUR["up"])
            return act
        if phase == "back":                     # palm straight back towards the body before the arm goes home: the
            from tools.g1.arm_ik import pose7_to_T   # joint move home swept through the placed item / its neighbours
            Tp = pose7_to_T(np.asarray(obs["ee_pose"]["right"], dtype=float))   # (12-07 PLC-2: knock_over after home)
            Tp[0, 3] = max(RAISE_MIN_X - 0.04, Tp[0, 3] - BACK_M)
            act, c = self.q_rows(obs, Tp, DUR["back"])
            return act
        if phase == "home":
            self.servo = None
            return {"joint_names": ARM_R, "q": [HOME_Q], "gripper": [[0.0, 0.0]]}
        return {}

    SEQ_G = ["waist", "clear", "raise", "pre", "grasp", "close", "lift", "carry"]
    SEQ_P = ["place_pre", "place", "release", "up", "back", "home"]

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
            return self.walk_step(obs, el, "place", "squat_p")
        if self.phase == "unblock":
            if el < UNBLOCK_S + 0.3:
                return {}
            self.blocks = getattr(self, "blocks", 0)
            if self.blocks <= BLOCK_REPLANS:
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
        if self.phase == "restand":                    # re-plan from where the robot stands now, then continue
            if not (obs.get("goal_done") or obs.get("goal_blocked")) and el < 15.0:
                return {}
            if el < 0.8:
                return {}
            self.stop_base = True
            self.nxt(obs, "plan_g")
            return self.enter(obs, "plan_g")
        seq_g = {"grasp": self.SEQ_G[:-1], "reach": ["waist", "clear", "raise", "pre", "grasp"]}.get(self.mode, self.SEQ_G)
        after_g = "done" if self.mode in ("grasp", "reach") else "walk_p"
        for seq, after in ((seq_g, after_g), (self.SEQ_P, "done")):
            if self.phase in seq:
                dur = TOP_RAISE_S if (self.phase == "raise" and self.plan_k.get("kind") == "top" and TOP_RAISE != "via") \
                    else DUR[self.phase]
                if self.phase == "clear" and getattr(self, "clear_skip", False):
                    dur = 0.0
                if el < dur:
                    return self.servo_cmd(obs) if self.servo else {}
                i = seq.index(self.phase)
                nx = seq[i + 1] if i + 1 < len(seq) else after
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
                        off = float(np.linalg.norm((gc - self.plan_k["pw"])[:2]))
                    if JOINT_GRASP and self.phase == "grasp" and off is not None and off > GRASP_TOL * 0.5 \
                            and getattr(self, "regrasps", 0) < REGRASP_MAX:
                        self.regrasps = getattr(self, "regrasps", 0) + 1
                        To = self.obj_T(obs)
                        c = self.plan_grasp(obs)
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
                    if nx == "carry" and getattr(self, "squat_z", None) is not None:
                        self.squat_z = None
                        self.nxt(obs, "stand")
                        return self.enter(obs, "stand")
                self.nxt(obs, nx)
                return self.enter(obs, nx)
        if self.phase in ("done", "failed") and self.idle_file and not os.path.exists(self.idle_file):
            open(self.idle_file, "w").write(self.phase)
        return {}

    def act(self, obs):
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
        blk = (obs.get("arm_blocked") or {}).get("right") if ARM_STOP else None
        if blk and blk.get("t") != getattr(self, "blk_t", None):
            self.blk_t = blk["t"]
            if self.phase in ("clear", "raise", "pre", "grasp"):
                self.blocks = getattr(self, "blocks", 0) + 1
                self.bad_opts = getattr(self, "bad_opts", set()) | {self.plan_k.get("opt")}
                self.log(f"arm blocked in {self.phase} by {blk.get('with')} ({blk.get('link')}): release, palm back, "
                         f"re-plan without grasp option {self.plan_k.get('opt')} ({self.blocks}/{BLOCK_REPLANS})",
                         blocked=blk)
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
        if self.stop_base and not any(k in out for k in ("base_goal", "nav_goal")):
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
        print(f"[ORACLE] listening on :{a.port} ({a.policy}, {plan['task_id']} {plan['layout']})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
