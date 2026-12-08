"""G1 reach model of the reference solution (bmkgen/oracle_server_g1.py), shared by the oracle and s5's G1 plan check.

The oracle grasps with the runner's arm IK (evaluate_sim_bmk tools/g1/arm_ik.ArmKin: damped least squares over the 7
right-arm joints, waist yaw held, palm frame x along the fingers) and rejects a grasp plan whose IK residual is above
MAX_IK_COST (K03: such plans missed or the robot fell). s5's own reach model (s3 card kinematics, waist pitch searched,
free palm orientation) is looser: feas1 apple L0 passed s5, then the oracle's best plan at that stance cost 0.035-0.07.
So s5 runs this module on every G1 layout: the same grasp poses, palm orientations, waist yaws and IK as the oracle.

ArmKin here is a copy of tools/g1/arm_ik.ArmKin (fk / ik unchanged) that also loads its joint frames from
g1_arm_frames.json (extracted from the walking G1 USD with pxr), so s5 needs neither pxr nor the eval checkout;
the oracle passes the runner's own ArmKin built from the USD. tests/test_g1_reach.py compares both when it can.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

GRIP_CENTRE = np.array([0.095, 0.0, 0.014])   # pad centre in the runner's palm frame (cart_push_policy GRIP_CENTRE)
TIP_BEYOND = 0.0273                           # fingertip beyond the pad centre along the fingers (Dex1 embodiment)
TIP_CLEAR = 0.006                             # fingertips above the support at the grasp
PRE_BACK, PRE_UP, LIFT, PLACE_ABOVE = 0.10, 0.04, 0.12, 0.012
SIDE_YAWS = range(-60, 41, 10)                # side grasps: level palm (z up), yaw in the pelvis frame (K03 drinks)
MAX_IK_COST = 0.015                           # K03: grasp plan residual above this missed / fell
WAISTS = [0.0, math.radians(15), math.radians(-15)]
WAIST_BIAS = 0.008                            # a turned waist must beat the straight one by this much
SEEDS = [dict(shoulder_pitch_joint=0.2, shoulder_roll_joint=-0.2, elbow_joint=0.6),
         dict(shoulder_pitch_joint=-0.6, shoulder_roll_joint=-0.3, shoulder_yaw_joint=0.3, elbow_joint=0.0)]

SHOULDER_R = np.array([0.0, -0.17, 0.42])     # right shoulder, pelvis frame (approx.; only orders s5's search)
REACH_SWEET_M = 0.38                          # shoulder-to-palm distance the arm reaches most easily (approx.)
FRAMES = Path(__file__).with_name("g1_arm_frames.json")
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM_J = ["shoulder_pitch_joint", "shoulder_roll_joint", "shoulder_yaw_joint", "elbow_joint", "wrist_roll_joint",
         "wrist_pitch_joint", "wrist_yaw_joint"]
AXIS = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}
PALM_OFFSET = {"right": [0.0415, -0.003, 0.0], "left": [0.0415, 0.003, 0.0]}


_EYE4 = np.eye(4)


def _axis_rot(ax, a):
    c, s = math.cos(a), math.sin(a)
    R = _EYE4.copy()
    i, k = [(1, 2), (2, 0), (0, 1)][ax]
    R[i, i], R[i, k], R[k, i], R[k, k] = c, -s, s, c
    return R


def _rotvec(R):
    """rotation vector of a rotation matrix (= scipy Rotation.from_matrix(R).as_rotvec())"""
    c = max(-1.0, min(1.0, (R[0, 0] + R[1, 1] + R[2, 2] - 1.0) / 2.0))
    th = math.acos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-6:
        return w / 2.0
    if th > math.pi - 1e-4:                     # near pi: axis from the diagonal
        return Rot.from_matrix(R).as_rotvec()
    return w * (th / (2.0 * math.sin(th)))


def arm_joints(side):
    return [f"{side}_{j}" for j in ARM_J]


class ArmKin:
    """copy of evaluate_sim_bmk tools/g1/arm_ik.ArmKin; ArmKin.from_json() needs no USD"""

    def __init__(self, stage=None, robot_prim="/World/Robot", frames=None):
        self.jp = {}
        if stage is not None:
            from pxr import UsdPhysics
            for jn in WAIST + arm_joints("left") + arm_joints("right"):
                j = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"{robot_prim}/joints/{jn}"))
                q = j.GetLocalRot0Attr().Get()
                im = q.GetImaginary()
                self._add(jn, list(j.GetLocalPos0Attr().Get()), [im[0], im[1], im[2], q.GetReal()], j.GetAxisAttr().Get(),
                          j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get())
        else:
            for jn, f in (frames or json.loads(FRAMES.read_text()))["joints"].items():
                self._add(jn, f["pos"], f["quat_xyzw"], f["axis"], f["lo_deg"], f["hi_deg"])
        self.palm = {}
        for side, off in PALM_OFFSET.items():
            P = np.eye(4)
            P[:3, 3] = off
            self.palm[side] = P

    @classmethod
    def from_json(cls, path=None):
        return cls(frames=json.loads(Path(path or FRAMES).read_text()))

    def _add(self, jn, pos, quat_xyzw, axis, lo_deg, hi_deg):
        T = np.eye(4)
        T[:3, :3] = Rot.from_quat(quat_xyzw).as_matrix()
        T[:3, 3] = np.array(pos, dtype=float)
        self.jp[jn] = dict(T0=T, axis=AXIS[axis], ax="XYZ".index(axis), lo=math.radians(lo_deg), hi=math.radians(hi_deg))

    def fk(self, side, q):
        """same as arm_ik.ArmKin.fk; the joint rotations about the frame's x / y / z axis in closed form (scipy's
        Rotation per joint made s5's check ~10x slower)"""
        T = _EYE4
        for jn in WAIST + arm_joints(side):
            j = self.jp[jn]
            T = T @ j["T0"] @ _axis_rot(j["ax"], q.get(jn, 0.0))
        return T @ self.palm[side]

    def fk_jac(self, side, q, w_rot):
        """palm pose and the geometric Jacobian of the 7 arm joints in one pass (arm_ik differentiates the rotation
        vector numerically with a 1e-4 rad step: 7 more FK per IK iteration; costs agree to ~1e-7, test_g1_reach)"""
        T = np.eye(4)
        cols = []
        for jn in WAIST + arm_joints(side):
            j = self.jp[jn]
            T = T @ j["T0"]
            if jn not in WAIST:
                cols.append((T[:3, j["ax"]].copy(), T[:3, 3].copy()))
            T = T @ _axis_rot(j["ax"], q.get(jn, 0.0))
        T = T @ self.palm[side]
        J = np.empty((6, 7))
        for k, (a, o) in enumerate(cols):
            J[:3, k] = np.cross(a, T[:3, 3] - o)
            J[3:, k] = a * w_rot
        return T, J

    def ik(self, side, T_target, q0, iters=60, w_rot=0.35, lam=0.03, max_step=0.12, w_rest=0.1):
        arm = arm_joints(side)
        q = dict(q0)

        def err(qq):
            T = self.fk(side, qq)
            return T, np.r_[T_target[:3, 3] - T[:3, 3],
                            _rotvec(T_target[:3, :3] @ T[:3, :3].T) * w_rot]
        T, e = err(q)
        for _ in range(iters):
            if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-3:
                break
            J = self.fk_jac(side, q, w_rot)[1]
            Jp = J.T @ np.linalg.inv(J @ J.T + lam ** 2 * np.eye(6))
            dqv = Jp @ e + w_rest * (np.eye(7) - Jp @ J) @ np.array([q0[jn] - q[jn] for jn in arm])
            for alpha in (1.0, 0.5, 0.25, 0.125):
                qn = dict(q)
                for k, jn in enumerate(arm):
                    lo = max(self.jp[jn]["lo"], q0[jn] - max_step)
                    hi = min(self.jp[jn]["hi"], q0[jn] + max_step)
                    qn[jn] = float(np.clip(q[jn] + alpha * dqv[k], lo, hi))
                Tn, en = err(qn)
                if np.linalg.norm(en) < np.linalg.norm(e) - 1e-6:
                    q, T, e = qn, Tn, en
                    break
            else:
                break
        T = self.fk(side, q)
        rot_err = np.degrees(np.linalg.norm(_rotvec(T_target[:3, :3] @ T[:3, :3].T)))
        return q, float(np.linalg.norm(T_target[:3, 3] - T[:3, 3])), float(rot_err)


def planar_T(x, y, yaw_rad, z):
    T = np.eye(4)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1.0]]
    T[:3, 3] = [x, y, z]
    return T


def ik_cost(kin, Ts, waist, bound=math.inf):
    """worst over the poses Ts (pelvis frame) of the best seed's position error + rotation error / 300 (deg); stops
    as soon as the worst reaches `bound` (the caller only needs to know it is not better)"""
    cost = 0.0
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
        if cost >= bound:
            break
    return cost


def grasp_options(plan, To, Tb):
    """palm poses (world, and pelvis frame for Tb) of every grasp of the plan on the object at To: grasp, pre-grasp
    (PRE_BACK back along the fingers, PRE_UP up), lift. Side grasps: level palm, yaw searched (round objects: SIDE_YAWS
    in the pelvis frame, else the approach yaw +-30 deg); top grasps: fingers along the approach, both jaw directions,
    raised until the fingertips clear the support by TIP_CLEAR."""
    support_z = float(To[2, 3]) - float(plan.get("bottom_offset_m") or 0.0)
    Tb_inv = np.linalg.inv(Tb)
    opts = []
    for gi, g in enumerate(plan["grasps"]):
        pw = To[:3, :3] @ np.asarray(g["pos"]) + To[:3, 3]
        ap = To[:3, :3] @ np.asarray(g["approach"], float)
        ap /= np.linalg.norm(ap)
        cl = To[:3, :3] @ np.asarray(g["closing"], float)
        cl = cl - ap * (cl @ ap)
        cl /= np.linalg.norm(cl)
        tip = pw + ap * TIP_BEYOND
        if ap[2] < -0.3 and tip[2] < support_z + TIP_CLEAR:
            pw = pw - ap * (support_z + TIP_CLEAR - tip[2]) / (-ap[2])
        if abs(ap[2]) < 0.5:
            size = plan.get("size_m") or [0, 0, 0]
            round_ = size[0] and abs(size[0] - size[1]) < 0.2 * max(size[0], size[1])
            yb = math.atan2(*(Tb_inv[:3, :3] @ ap)[1::-1])
            base_yaw = math.atan2(Tb[1, 0], Tb[0, 0])
            yaws = [math.radians(d) for d in SIDE_YAWS] if round_ else [yb + math.radians(d) for d in (-30, -15, 0, 15, 30)]
            Rs = [planar_T(0, 0, base_yaw + y, 0)[:3, :3] for y in yaws]
        else:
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


def plan_grasp(kin, plan, To, Tb, good=0.005, accept=None, prefer=None):
    """the oracle's choice: lowest IK cost over grasp options x WAISTS (a turned waist must win by WAIST_BIAS); stops
    after the first waist that has a plan below `good`. Returns (cost, waist, option) or None without grasps.
    accept (s5 feasibility): the first plan with cost <= accept instead; the most promising options first, IK of an
    option stops once it is worse than accept (the returned cost of a failure is then a lower bound); prefer =
    (grasp index, option index, waist) of a plan to try first."""
    opts = grasp_options(plan, To, Tb)
    if accept is not None:
        opts.sort(key=lambda o: abs(np.linalg.norm(o["Tp"][0][:3, 3] - SHOULDER_R) - REACH_SWEET_M))
        best = None
        if prefer is not None:
            o = next((o for o in opts if (o["g"], o["flip"]) == tuple(prefer[:2])), None)
            if o is not None:
                c = ik_cost(kin, o["Tp"], prefer[2], accept + 1e-9)
                if c <= accept:
                    return c, prefer[2], o
        for w in WAISTS:
            for o in opts:
                c = ik_cost(kin, o["Tp"], w, accept + 1e-9)
                if c <= accept:
                    return c, w, o
                if best is None or c < best[0]:
                    best = (c, w, o)
        return best
    best = None
    for w in WAISTS:
        for o in opts:
            bound = math.inf if best is None else best[0] - (WAIST_BIAS if w else 0.0)
            c = ik_cost(kin, o["Tp"], w, bound)
            if c < bound:
                best = (c, w, o)
        if best and best[0] < good:
            break
    return best


def place_palm(plan, To_grasp, Tg_world, Tb_grasp, Tb_place):
    """palm pose (world) at the place: the palm keeps its grasp orientation in the pelvis frame through the carry
    (oracle carry phase: same ee orientation, waist back to 0), the held object keeps its offset in the palm, and
    the palm moves so that the object origin lands PLACE_ABOVE over the plan's place target (oracle place_pre)"""
    R_pel = Tb_grasp[:3, :3].T @ Tg_world[:3, :3]
    obj_in_palm = np.linalg.inv(Tg_world) @ To_grasp
    Tpl = np.eye(4)
    Tpl[:3, :3] = Tb_place[:3, :3] @ R_pel
    tgt = np.asarray(next(s for s in plan["sites"] if s["key"] == "place")["xyz"], float) + [0, 0, PLACE_ABOVE]
    Tpl[:3, 3] = tgt - Tpl[:3, :3] @ obj_in_palm[:3, 3]
    return Tpl


def check(kin, plan, To, pelvis_z, jitter_m=0.04, max_cost=MAX_IK_COST):
    """s5 plan check of one G1 pick_place layout from the s5 stances (nominal pelvis at pelvis_z): grasp plan cost at
    the stance and at the stance moved +-jitter_m along and across the robot's heading (SONIC stands to ~5 cm,
    the oracle plans from where the pelvis is), then the place reach (waist 0) with the nominal grasp."""
    st_g = next(s for s in plan["sites"] if s["key"] == "grasp")["stance"]
    st_p = next(s for s in plan["sites"] if s["key"] == "place")["stance"]
    yaw = math.radians(st_g[2])
    site_g = next(s for s in plan["sites"] if s["key"] == "grasp")
    site_p = next(s for s in plan["sites"] if s["key"] == "place")
    pz_g = float(site_g.get("pelvis_z", pelvis_z))           # squat height of the grasp / place (g1_task.pelvis_for)
    pz_p = float(site_p.get("pelvis_z", pelvis_z))
    Tb = planar_T(st_g[0], st_g[1], yaw, pz_g)
    out = {"model": "g1_oracle_ik", "max_cost": max_cost, "pelvis_z": [round(pz_g, 3), round(pz_p, 3)]}
    best = plan_grasp(kin, plan, To, Tb, accept=max_cost)
    if best is None:
        return {**out, "ok": False, "kind": "no_grasp"}
    c, w, o = best
    out.update(grasp_cost=round(c, 4), waist_deg=round(math.degrees(w)), grasp=o["g"], grasp_kind=o["kind"])
    if c > max_cost:
        return {**out, "ok": False, "kind": "grasp_reach"}
    jit = []
    if jitter_m:
        c_, s_ = math.cos(yaw), math.sin(yaw)
        for dx, dy in ((jitter_m, 0), (-jitter_m, 0), (0, jitter_m), (0, -jitter_m)):
            Tj = planar_T(st_g[0] + c_ * dx - s_ * dy, st_g[1] + s_ * dx + c_ * dy, yaw, pz_g)
            bj = plan_grasp(kin, plan, To, Tj, accept=max_cost, prefer=(o["g"], o["flip"], w))
            jit.append(round(bj[0], 4) if bj else None)
            if sum(1 for v in jit if v is None or v > max_cost) > 1:
                break
    out["jitter_costs"] = jit
    n_bad = sum(1 for v in jit if v is None or v > max_cost)
    if n_bad > 1:                                   # one bad side is tolerated (the oracle re-stands and re-plans)
        return {**out, "ok": False, "kind": "grasp_margin"}
    Tbp = planar_T(st_p[0], st_p[1], math.radians(st_p[2]), pz_p)
    Tpl = place_palm(plan, To, o["Tw"][0], Tb, Tbp)
    cp = ik_cost(kin, [np.linalg.inv(Tbp) @ Tpl], 0.0)
    out["place_cost"] = round(cp, 4)
    if cp > max_cost:
        return {**out, "ok": False, "kind": "place_reach"}
    return {**out, "ok": True, "kind": ""}
