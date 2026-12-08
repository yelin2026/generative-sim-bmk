"""R1 Pro + Wuji reach model of the reference solution, used by s5's plan check (robot.preset r1pro) and by s6 for the
plan's torso_hint: every grasp option of the plan (pre-grasp, grasp, lift TCP poses) and the place (pre-place, place)
must be reachable with arm + torso IK at the s5 stances (bmkgen.kin on the R1 Pro URDF, chain base_link ->
right_arm_link7 + the Wuji pinch-point TCP, torso joints 1-3 inside TORSO_SEARCH, joint 4 held; as
tools/xrobot/plan_xrobot.py). Unlike the G1 the base needs no squat table: the torso lowers / leans the shoulder.

Body clearance proxy: the torso and upper-arm collision spheres (r1pro.COLLISION_SPHERES) that are ahead of the chassis
front must stay above the support the hand works on (a leaning torso may hang over a table, not sink into it).

Stance jitter: the base runs on virtual joints (xrobot: TCP tracking 0.3 cm), so a small jitter (JITTER_M, default 3 cm)
on 4 sides; one bad side is tolerated (the oracle re-plans from where the base is).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from . import r1pro as R1

TIP_BEYOND = 0.03          # fingertips beyond the pinch point along the approach (Wuji: thumb / index tips)
TIP_CLEAR = 0.008          # top grasp: tips above the support
PRE_BACK, PRE_UP, LIFT = 0.10, 0.04, 0.10
PLACE_ABOVE, PRE_PLACE_UP = 0.012, 0.06
MAX_POS_M, MAX_ROT_DEG = 0.005, 3.0
MAX_COST = 0.015           # pe + re_deg / 300 (same scale as g1_reach)
SIDE_YAWS = range(-60, 41, 10)     # round objects, side grasp: approach yaw in the base frame (right arm: from the right)
PLACE_YAWS = (0, -30, 30, -60, 60)  # hand turned about the vertical at the place (the object turns with it)
JITTER_M = 0.03
N_SEEDS = 10
BODY_SPHERES = [s for s in R1.COLLISION_SPHERES if s[0] != "base_link"]
BODY_CLEAR_M = 0.02
ELBOW_ABOVE_M = 0.07       # elbow joint centre above the support (link sphere 0.06 + 1 cm)
KNEE_BEHIND_M = 0.13       # torso_link2 origin this far behind the chassis front (sphere 0.13)
# Wuji hand body (palm + curled fingers) in right_arm_link7: between the mount (-0.03, 0, -0.03) and the pinch point
# (-0.01, 0.079, -0.127); only for the ceiling (shelf board above) check
HAND_SPHERES = [["right_arm_link7", [-0.02, 0.035, -0.08], 0.06]]
CEIL_CLEAR_M = 0.04        # board thickness under a surface top (~2.5 cm) + margin

_CH: Dict[str, object] = {}


def chain(urdf_path: str):
    if urdf_path not in _CH:
        _CH[urdf_path] = R1.chain(urdf_path)
    return _CH[urdf_path]


def planar_T(x, y, yaw_rad, z=0.0):
    T = np.eye(4)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1.0]]
    T[:3, 3] = [x, y, z]
    return T


def _frame(ap, cl):
    z = np.asarray(ap, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(cl, float)
    y = y - z * (y @ z)
    n = np.linalg.norm(y)
    if n < 1e-6:
        y = np.cross(z, [0, 0, 1.0]) if abs(z[2]) < 0.9 else np.array([0, 1.0, 0])
        n = np.linalg.norm(y)
    y = y / n
    return np.column_stack([np.cross(y, z), y, z])


class Solver:
    """batched arm + torso IK on the R1 Pro chain"""

    def __init__(self, urdf_path: str):
        from .. import kin
        self.ch = chain(urdf_path)
        self.P = kin.IKParams(iters=120)
        self.active, self.lo, self.hi = self.ch._active(R1.ARM, R1.TORSO_SEARCH, self.P.joint_margin)
        q0 = self.ch.vec({**R1.TORSO_UPRIGHT, **R1.Q_REST})
        self.q_rest = q0
        known = [self.ch.vec({**R1.Q_REST, **dict(zip(R1.TORSO, t))}) for t in R1.TORSO_POSES.values()]
        rnd = self.ch._seeds(q0, self.active, self.lo, self.hi, R1.TORSO_SEARCH, N_SEEDS, 0)
        self.seeds = np.clip(np.vstack([known, rnd]), self.lo, self.hi)
        self.sph = [(l, np.array([*o, 1.0]), r) for l, o, r in BODY_SPHERES]
        self.hand_sph = [(l, np.array([*o, 1.0]), r) for l, o, r in HAND_SPHERES]

    def solve(self, Ts: List[np.ndarray], support_z: Optional[float] = None, seeds: Optional[np.ndarray] = None,
              ceiling_z: Optional[float] = None, front_x: float = R1.FOOTPRINT_FB[0]):
        """best IK per base-frame TCP pose: (Q (k, n), cost (k,), pe (k,), re_deg (k,)); with support_z the elbow
        (right_arm_link4) is kept ELBOW_ABOVE_M above the support (an IK constraint: the free IK drops the elbow
        below a table top for a level-palm grasp at table height); cost includes the violation"""
        from .. import kin
        S = self.seeds if seeds is None else seeds
        # the "knee" (torso_link2 origin) stays behind the chassis front: ahead of it, it is under / inside the
        # furniture (counters and shelves are solid down to the floor in the nav grid)
        cons = [kin.Constraint("point", hi=R1.FOOTPRINT_FB[0] - KNEE_BEHIND_M, link="torso_link2", frame="", axis=0, name="knee_back")]
        if support_z is not None:
            cons.append(kin.Constraint("point", lo=float(support_z) + ELBOW_ABOVE_M, link="right_arm_link4", frame="",
                                       axis=2, name="elbow_above"))
        k, m = len(Ts), len(S)
        if k == 0:
            return np.zeros((0, self.ch.n)), np.zeros(0), np.zeros(0), np.zeros(0)
        Ta = np.asarray(Ts, float)
        p = np.repeat(Ta[:, :3, 3], m, 0)
        R = np.repeat(Ta[:, :3, :3], m, 0)
        Q0 = np.tile(S, (k, 1))
        Q, pe, re, viol = self.ch.solve_batch(p, R, Q0, self.active, self.lo, self.hi, "pose", cons, self.q_rest, self.P)
        cost = pe + np.degrees(re) / 300.0 + viol + self.sink_batch(Q, support_z, front_x, ceiling_z)
        cost = cost.reshape(k, m)
        j = cost.argmin(axis=1)
        idx = np.arange(k) * m + j
        return Q[idx], cost[np.arange(k), j], pe[idx], np.degrees(re[idx])

    def sink_batch(self, Q: np.ndarray, support_z, front_x, ceiling_z=None) -> np.ndarray:
        """body_low for every row of Q at once (one batched FK)"""
        N = Q.shape[0]
        out = np.zeros(N)
        if support_z is None and ceiling_z is None:
            return out
        frames, _ = self.ch.fk_frames(Q)
        for (link, o, r) in self.sph + self.hand_sph:
            i, Tf = self.ch.link_frame_index(link)
            po = Tf @ o
            c = (frames[:, i] @ po)[:, :3] if i >= 0 else np.broadcast_to(po[:3], (N, 3))
            ahead = c[:, 0] + r > front_x
            if support_z is not None and link.startswith(("torso", "right_arm_link2", "right_arm_link3", "right_arm_link4")):
                out = np.maximum(out, np.where(ahead, support_z + BODY_CLEAR_M - (c[:, 2] - r), 0.0))
            if ceiling_z is not None and link.startswith("right_arm"):
                out = np.maximum(out, np.where(ahead, (c[:, 2] + r) - (ceiling_z - CEIL_CLEAR_M), 0.0))
        return np.maximum(out, 0.0)

    def body_low(self, q: np.ndarray, support_z: Optional[float], front_x: float, ceiling_z: Optional[float] = None) -> float:
        """how far (m) the torso / upper-arm spheres ahead of front_x (base frame, i.e. over the furniture) sink below
        support_z + BODY_CLEAR_M, or the arm / hand spheres rise above ceiling_z - CEIL_CLEAR_M (the shelf board
        above); 0 = clear"""
        if support_z is None and ceiling_z is None:
            return 0.0
        qd = self.ch.dict(q)
        worst = 0.0
        for link, o, r in self.sph + self.hand_sph:
            c = (self.ch.link_pose(qd, link) @ o)[:3]
            if c[0] + r <= front_x:
                continue
            if support_z is not None and link.startswith(("torso", "right_arm_link2", "right_arm_link3", "right_arm_link4")):
                worst = max(worst, support_z + BODY_CLEAR_M - (c[2] - r))
            if ceiling_z is not None and link.startswith("right_arm"):
                worst = max(worst, (c[2] + r) - (ceiling_z - CEIL_CLEAR_M))
        return worst


def grasp_options(plan: dict, To: np.ndarray, Tb: np.ndarray) -> List[dict]:
    """TCP poses (world and base frame) of every grasp of the plan on the object at To: pre-grasp (PRE_BACK back along
    the approach, PRE_UP up), grasp, lift. Side grasps of round objects: approach yaw searched (SIDE_YAWS in the base
    frame), closing horizontal or vertical; others: the grasp's approach, both closing directions. Top grasps are
    raised until the fingertips clear the support by TIP_CLEAR."""
    support_z = float(To[2, 3]) - float(plan.get("bottom_offset_m") or 0.0)
    ceiling = next((s.get("ceiling_z") for s in plan.get("sites") or [] if s.get("key") == "grasp"), None)
    Tb_inv = np.linalg.inv(Tb)
    base_yaw = math.atan2(Tb[1, 0], Tb[0, 0])
    size = plan.get("size_m") or [0, 0, 0]
    round_ = bool(size[0]) and abs(size[0] - size[1]) < 0.2 * max(size[0], size[1])
    opts, seen = [], set()
    for gi, g in enumerate(plan.get("grasps") or []):
        pw = To[:3, :3] @ np.asarray(g["pos"], float) + To[:3, 3]
        ap = To[:3, :3] @ np.asarray(g["approach"], float)
        ap /= np.linalg.norm(ap)
        cl = To[:3, :3] @ np.asarray(g["closing"], float)
        if ap[2] < -0.3:
            tip = pw + ap * TIP_BEYOND
            if tip[2] < support_z + TIP_CLEAR:
                pw = pw - ap * (support_z + TIP_CLEAR - tip[2]) / (-ap[2])
        frames = []
        if abs(ap[2]) < 0.5 and round_:
            key = ("round", round(float(pw[2]), 3))
            if key in seen:                       # same height on a round object: same option set
                continue
            seen.add(key)
            for d in SIDE_YAWS:
                a = base_yaw + math.radians(d)
                apw = np.array([math.cos(a), math.sin(a), 0.0])
                for clw in (np.array([-math.sin(a), math.cos(a), 0.0]), np.array([0, 0, 1.0])):
                    frames.append((d, _frame(apw, clw)))
        else:
            for f in (1.0, -1.0):
                frames.append((0, _frame(ap, cl * f)))
        for d, Rw in frames:
            Tg = np.eye(4)
            Tg[:3, :3], Tg[:3, 3] = Rw, pw
            Tp = Tg.copy()
            Tp[:3, 3] += -Rw[:, 2] * PRE_BACK + np.array([0, 0, PRE_UP])
            Tl = Tg.copy()
            Tl[2, 3] += LIFT
            opts.append({"g": gi, "kind": g.get("kind"), "yaw": d, "Tw": [Tg, Tp, Tl], "Tb": [Tb_inv @ T for T in (Tg, Tp, Tl)],
                         "support_z": support_z, "ceiling_z": ceiling})
    return opts


def plan_grasp(sv: Solver, plan, To, Tb, front_x, accept=MAX_COST, prefer=None):
    """lowest-cost grasp option at the base pose Tb whose body stays above the support; (cost, option, q) or None"""
    opts = grasp_options(plan, To, Tb)
    if prefer is not None:
        o = [x for x in opts if (x["g"], x["yaw"]) == prefer[:2]]
        o = [x for x in o if np.allclose(x["Tw"][0][:3, :3], prefer[2], atol=1e-6)] or o
        opts = o or opts
    if not opts:
        return None
    Ts = [T for o in opts for T in o["Tb"]]
    Q, cost, _, _ = sv.solve(Ts, opts[0]["support_z"], ceiling_z=opts[0]["ceiling_z"], front_x=front_x)
    best = None
    for i, o in enumerate(opts):
        c = float(cost[3 * i: 3 * i + 3].max())
        if best is None or c < best[0]:
            sink = max(sv.body_low(Q[3 * i + k], o["support_z"], front_x, o["ceiling_z"]) for k in range(3))
            best = (c, o, Q[3 * i], sink)
    return best


def place_poses(plan, To_grasp, Tg_world, Tb_grasp, Tb_place, yaw_deg=0.0):
    """TCP poses (world) at the place: the hand keeps its grasp orientation in the base frame through the carry, turned
    by yaw_deg about the vertical; the object keeps its offset in the hand; its origin lands PLACE_ABOVE over the
    target (pre-place PRE_PLACE_UP higher)"""
    R_base = Tb_grasp[:3, :3].T @ Tg_world[:3, :3]
    obj_in_tcp = np.linalg.inv(Tg_world) @ To_grasp
    Rz = planar_T(0, 0, math.radians(yaw_deg))[:3, :3]
    Tpl = np.eye(4)
    Tpl[:3, :3] = Rz @ Tb_place[:3, :3] @ R_base
    site = next(s for s in plan["sites"] if s["key"] == "place")
    tgt = np.asarray(site["xyz"], float) + [0, 0, PLACE_ABOVE]
    Tpl[:3, 3] = tgt - Tpl[:3, :3] @ obj_in_tcp[:3, 3]
    Tpp = Tpl.copy()
    Tpp[2, 3] += PRE_PLACE_UP
    return [Tpl, Tpp]


def torso_of(sv: Solver, q) -> List[float]:
    d = sv.ch.dict(q)
    return [round(float(d[j]), 4) for j in R1.TORSO]


def check(urdf_path: str, plan: dict, To: np.ndarray, jitter_m: float = JITTER_M, max_cost: float = MAX_COST) -> dict:
    """s5 plan check of one R1 Pro pick / place layout from the plan's stances: grasp cost at the grasp stance and at
    the stance moved +-jitter_m along / across the heading, then the place (yaw options) with the chosen grasp.
    detail.kind: no_grasp, grasp_reach, grasp_body (torso sinks into the support), grasp_margin, place_reach"""
    sv = Solver(urdf_path)
    front_x = R1.FOOTPRINT_FB[0]
    site_g = next(s for s in plan["sites"] if s["key"] == "grasp")
    site_p = next(s for s in plan["sites"] if s["key"] == "place")
    st_g, st_p = site_g["stance"], site_p["stance"]
    yaw = math.radians(st_g[2])
    Tb = planar_T(st_g[0], st_g[1], yaw)
    out = {"model": "r1pro_arm_torso_ik", "max_cost": max_cost}
    best = plan_grasp(sv, plan, To, Tb, front_x, accept=max_cost)
    if best is None:
        return {**out, "ok": False, "kind": "no_grasp"}
    c, o, q, sink = best
    out.update(grasp_cost=round(c, 4), grasp=o["g"], grasp_kind=o["kind"], grasp_yaw_deg=o["yaw"],
               body_sink_m=round(float(sink), 3), torso_grasp=torso_of(sv, q),
               grasp_tcp=[round(float(v), 4) for v in (np.linalg.inv(Tb) @ o["Tw"][0])[:3, 3]])
    if c > max_cost:
        return {**out, "ok": False, "kind": "grasp_body" if sink > 0 else "grasp_reach"}
    jit = []
    if jitter_m:
        c_, s_ = math.cos(yaw), math.sin(yaw)
        for dx, dy in ((jitter_m, 0), (-jitter_m, 0), (0, jitter_m), (0, -jitter_m)):
            Tj = planar_T(st_g[0] + c_ * dx - s_ * dy, st_g[1] + s_ * dx + c_ * dy, yaw)
            bj = plan_grasp(sv, plan, To, Tj, front_x, accept=max_cost, prefer=(o["g"], o["yaw"], o["Tw"][0][:3, :3]))
            jit.append(round(bj[0], 4) if bj else None)
            if sum(1 for v in jit if v is None or v > max_cost) > 1:
                break
    out["jitter_costs"] = jit
    if sum(1 for v in jit if v is None or v > max_cost) > 1:
        return {**out, "ok": False, "kind": "grasp_margin"}
    Tbp = planar_T(st_p[0], st_p[1], math.radians(st_p[2]))
    sup_p = None
    if site_p.get("mode", "place") == "place":
        sup_p = float(site_p["xyz"][2]) - float(plan.get("bottom_offset_m") or 0.0) - 0.01
    bestp = None
    Tbp_inv = np.linalg.inv(Tbp)
    for yd in PLACE_YAWS:
        Tw = place_poses(plan, To, o["Tw"][0], Tb, Tbp, yd)
        Q, cost, _, _ = sv.solve([Tbp_inv @ T for T in Tw], sup_p, ceiling_z=site_p.get("ceiling_z"), front_x=front_x)
        cp = float(cost.max())
        if bestp is None or cp < bestp[0]:
            bestp = (cp, yd, Q[0])
        if bestp[0] <= max_cost:
            break
    out.update(place_cost=round(bestp[0], 4), place_yaw_deg=bestp[1], torso_place=torso_of(sv, bestp[2]))
    if bestp[0] > max_cost:
        return {**out, "ok": False, "kind": "place_reach"}
    return {**out, "ok": True, "kind": ""}
