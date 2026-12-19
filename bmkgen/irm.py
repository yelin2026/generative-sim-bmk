"""Inverse reachability map (IRM) of the oracle planner's arm: which base poses (x, y, yaw) let the planning arm grasp
or place at a world target - computed once per robot card, then inverted per target instead of drawing stances at
random and checking them one by one (s5 rejection sampling: 794 plan:drive + 191 plan:carry + plan:ik rejections,
1904 s on kosmo_teahouse, 2026-11-27).

Model (the same as reach_check.HostPlanner, i.e. primitives.expand): one arm (rc["arm"]), every body joint pinned at
the plan's init body_state (the planner never moves the waist; waist yaw = body_state[4] must lie in
rules.WAIST_YAW_SEARCH_DEG), joint margin primitives.JOINT_MARGIN, elbow keep-out |y| >= primitives.ELBOW_ABS_Y_MIN,
exact-pose IK with kin.PoseTracker. Poses are the gripper centre in base_link (rules.BASE_LINK_Z_M above the floor).

Offline map (build / load_or_build, cached as <cache_dir>/irm_<hash>.npz, hash = robot card + URDF + init state +
the constants below):
  cells   : base_link grid X_RANGE_M x Y_RANGE_M x Z_RANGE_M at STEP_M (pruned beyond SHOULDER_PRUNE_M of the shoulder)
  classes : hand orientation classes - "top" (approach straight down, hand x-axis yaw in TOP_YAW_BINS) and "side"
            (horizontal approach in SIDE_APPROACH_BINS x roll about the approach in SIDE_ROLL_BINS)
  per (cell, class), on up to MAX_BRANCHES IK branches (seeds: nearest poses of an FK-sampled library):
      grasp_ok : grasp -> pre-grasp (PRE_GRASP_M back along the approach) and lift (LIFT_M) -> one of the planner's
                 carry options (primitives.carry_options) marched at fixed orientation (MARCH_STEP_M) on one branch
      place_ok : above (PLACE_ABOVE_M) -> release point -> retreat (RETREAT_M) on one branch
      j6       : best branch's smallest joint-6 margin beyond JOINT_MARGIN along the grasp path [rad] (11-26 batch: the
                 3 genie plan errors were joint 6 at its +-1.01 rad limit during lift/carry where the host DLS
                 found a branch; a large j6 margin keeps a layout away from that edge)
      jm       : smallest normalised joint margin of the grasp configuration (0 at the margin, 1 at mid range)
      manip    : Yoshikawa manipulability sqrt(det(J J^T)) at the grasp configuration
      q_carry  : arm joints of that branch at the carry pose (carry envelope for the scene clearance)
Query (IRM.stances): every yaw in YAW_STEP_DEG steps x every cell whose class matches the target's hand frame (world
frames rotated into the base) -> base pose = target - R(yaw) cell; further targets at the same stance are looked up
(min score); footprint clearance on the nav grid >= rules.ROBOT_START_CLEARANCE_M; optional main-region test, nav
cost (geodesic distance field) and scene clearance of base + arms (+ held object at the carry pose) at the stance
(>= rules.DRIVE_SCENE_CLEAR_M / CARRY_SCENE_CLEAR_M, the first pose of HostPlanner's drive / carry sweeps).
Ranked by W_IRM * cell score + W_CLEAR * clearance - W_NAV * nav cost, spread by non-maximum suppression.
The IRM proposes; HostPlanner / genie expand still decide.

API
    irm = IRM.load_or_build(card, rc, cache_dir)             # rc = genie_task.robot_cfg(project, card)
    tg  = Target(xyz=(x, y, z), frames=[(approach, x_axis), ...], kind="grasp")   # world frame
    tg  = Target.from_grasp_step(step)                       # primitives grasp step (xyz, yaw, grasps, size, ...)
    c   = irm.stances([tg, ...], grid=nav_grid, fp=footprint, k=20, scene=SceneCloud, dfield=D, walkable=fn)
          -> [{"stance": [x, y, yaw_deg], "score", "irm", "j6", "clear", "nav_m", "scene_clear", "classes"}]
    ok  = irm.lookup(p_base (N,3), cls (N,), kind)            # bool per row (nearest cell)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import kin, rules

VERSION = 2

# ---------------------------------------------------------------- map constants (part of the cache key)
X_RANGE_M = (0.10, 1.02)          # base_link x sampled: the G2 right shoulder is ~0.1 m ahead of base_link, arm ~0.75 m
Y_RANGE_M = (-0.86, 0.46)         # right arm (mirrored for the left): mostly its own side, a little across the centre
Z_RANGE_M = (0.36, 1.32)          # base_link z: floor carts (~0.4 m) .. bar counters + tall bottles (~1.2 m)
STEP_M = rules.REACH_GRID_M       # 0.04, the s3 reach-map grid
SHOULDER_PRUNE_M = 0.95           # cells farther than this from the shoulder are not solved (arm + gripper ~0.85 m)
TOP_YAW_BINS = 8                  # top grasp: hand x-axis yaw bins over 360 deg (45 deg)
SIDE_APPROACH_BINS = 8            # side grasp: approach direction bins over 360 deg (45 deg)
SIDE_ROLL_BINS = 4                # side grasp: roll of the hand x-axis about the approach (x up / right / down / left)
APPROACH_TOL_DEG = 25.0           # a hand frame is "top" within this of straight down, "side" within this of horizontal
LIB_SIZE = 60000                  # FK seed library: random arm configurations that pass the planner's joint checks
SEEDS_PER_TARGET = 8              # nearest library poses used as IK seeds per (cell, class)
MAX_BRANCHES = 3                  # distinct IK branches marched per (cell, class)
MARCH_STEP_M = 0.04               # marching step of the path checks (planner: 2 cm; the IRM only proposes)
PROCS = 12                        # build worker processes (the workstation CPU is shared)

# ---------------------------------------------------------------- query constants
YAW_STEP_DEG = 10.0               # stance yaws tried per target
J6_SAFE_RAD = 0.15                # joint-6 margin (beyond JOINT_MARGIN) at which the j6 term saturates
CLEAR_CAP_M = 0.30                # footprint clearance at which the clearance term saturates
NAV_SCALE_M = 6.0                 # nav cost = geodesic distance / this
W_IRM, W_CLEAR, W_NAV = 1.0, 0.35, 0.25
NMS_XY_M, NMS_YAW_DEG = 0.10, 15.0    # returned stances differ by at least this (position or yaw)


# ============================================================================ planner model
def _planner_consts():
    """planner constants (primitives.py) with the values of 2026-11-27 as fallback if primitives cannot be imported"""
    try:
        from . import primitives as PR
        return {"margin": PR.JOINT_MARGIN, "elbow": PR.ELBOW_ABS_Y_MIN, "pre": PR.PRE_GRASP_M, "lift": PR.LIFT_M,
                "carry": [list(o[1]) + [0 if o[0] == "rel" else 1] for o in
                          PR.carry_options({"carry": [-PR.CARRY_BACK_M, 0.0, PR.CARRY_UP_M]})],
                "above": PR.PLACE_ABOVE_M, "retreat": PR.RETREAT_M, "base_z": PR.BASE_Z_M,
                "links": ("link2", "link4", "link6", "end_link")}
    except Exception:  # noqa: BLE001
        return {"margin": 0.05, "elbow": 0.17, "pre": 0.12, "lift": rules.LIFT_M,
                "carry": [[-0.20, 0.0, 0.25, 0], [-0.10, 0.0, 0.20, 0], [-0.20, 0.0, 0.15, 0], [0.0, 0.0, 0.15, 0],
                          [-0.10, 0.0, 0.10, 0]], "above": 0.06, "retreat": rules.PRE_GRASP_BACK_M,
                "base_z": rules.BASE_LINK_Z_M, "links": ("link2", "link4", "link6", "end_link")}


def _side(arm: str) -> str:
    return "right" if arm.lower()[0] == "r" else "left"


def tracker(card, side: str, body_state, consts=None) -> "kin.PoseTracker":
    """PoseTracker of one arm with the body pinned at body_state, joint margin and elbow keep-out (HostPlanner.tracker)"""
    c = consts or _planner_consts()
    a = kin.arm_ik_from_card(card, next(x.name for x in card.arms if x.name.lower().startswith(side[0])))
    ch = a.chain
    body = {n: float(body_state[int(n.split("body_joint")[1]) - 1]) for n in ch.names if "body_joint" in n}
    link = "arm_%s_link4" % side[0]
    ko = (link, 1, None, -c["elbow"]) if side == "right" else (link, 1, c["elbow"], None)
    return kin.PoseTracker(ch, a.arm_joints, body, margin=c["margin"], keepout=[ko])


def link_points(T: "kin.PoseTracker", side: str, Qa, links=("link2", "link4", "link6", "end_link")) -> np.ndarray:
    """(N, 5, 3) base_link points shoulder, elbow, wrist, flange, gripper centre (HostPlanner.link_points)"""
    ch = T.ch
    frames, _ = ch.fk_frames(T.full(Qa))
    out = []
    for l in ["arm_%s_%s" % (side[0], k) for k in links]:
        i, Tf = ch.link_frame_index(l)
        out.append((frames[:, i] @ Tf)[:, :3, 3])
    out.append((frames[:, -1] @ ch.T_post_link)[:, :3, 3])
    return np.stack(out, 1)


def manipulability(T: "kin.PoseTracker", Q) -> np.ndarray:
    """Yoshikawa sqrt(det(J J^T)) of the arm joints (6 x 7 geometric Jacobian, base frame) for rows Q (N, chain.n)"""
    ch = T.ch
    frames, ee = ch.fk_frames(np.atleast_2d(Q))
    pe = ee[:, :3, 3]
    cols = []
    for i in T.arm_idx:
        z = np.einsum("nij,j->ni", frames[:, i, :3, :3], ch.axes[i])
        o = frames[:, i, :3, 3]
        cols.append(np.concatenate([np.cross(z, pe - o), z], 1))
    J = np.stack(cols, 2)                                    # (N, 6, 7)
    return np.sqrt(np.clip(np.linalg.det(J @ J.transpose(0, 2, 1)), 0, None))


# ============================================================================ orientation classes
N_TOP = TOP_YAW_BINS
N_CLS = TOP_YAW_BINS + SIDE_APPROACH_BINS * SIDE_ROLL_BINS


def class_frames() -> np.ndarray:
    """(N_CLS, 3, 3) canonical hand rotation (columns x, y, z = approach) of every class, base_link frame"""
    out = []
    for k in range(TOP_YAW_BINS):
        a = 2 * math.pi * k / TOP_YAW_BINS
        out.append(_frame([0, 0, -1.0], [math.cos(a), math.sin(a), 0.0]))
    for k in range(SIDE_APPROACH_BINS):
        a = 2 * math.pi * k / SIDE_APPROACH_BINS - math.pi
        app = np.array([math.cos(a), math.sin(a), 0.0])
        e1, e2 = np.array([0, 0, 1.0]), np.cross(app, [0, 0, 1.0])
        for r in range(SIDE_ROLL_BINS):
            ro = 2 * math.pi * r / SIDE_ROLL_BINS
            out.append(_frame(app, math.cos(ro) * e1 + math.sin(ro) * e2))
    return np.array(out)


def _frame(z, x) -> np.ndarray:
    z = np.asarray(z, float); z = z / np.linalg.norm(z)
    x = np.asarray(x, float); x = x - (x @ z) * z; x = x / np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def classify(app, x) -> np.ndarray:
    """class index per row of base-frame approach / hand x-axis vectors (N, 3); -1 = neither top nor side"""
    app, x = np.atleast_2d(app).astype(float), np.atleast_2d(x).astype(float)
    app = app / np.linalg.norm(app, axis=1, keepdims=True)
    tol = math.radians(APPROACH_TOL_DEG)
    out = np.full(len(app), -1, int)
    top = app[:, 2] < -math.cos(tol)
    yaw = np.arctan2(x[:, 1], x[:, 0])
    out[top] = np.round(yaw[top] / (2 * math.pi / TOP_YAW_BINS)).astype(int) % TOP_YAW_BINS
    side = np.abs(app[:, 2]) < math.sin(tol)
    a = np.arctan2(app[:, 1], app[:, 0])
    ab = np.round((a + math.pi) / (2 * math.pi / SIDE_APPROACH_BINS)).astype(int) % SIDE_APPROACH_BINS
    ah = app.copy(); ah[:, 2] = 0
    ah /= np.maximum(np.linalg.norm(ah, axis=1, keepdims=True), 1e-9)
    e2 = np.cross(ah, [0, 0, 1.0])
    roll = np.arctan2(np.einsum("ni,ni->n", x, e2), x[:, 2])
    rb = np.round(roll / (2 * math.pi / SIDE_ROLL_BINS)).astype(int) % SIDE_ROLL_BINS
    out[side] = N_TOP + ab[side] * SIDE_ROLL_BINS + rb[side]
    return out


def bearing_mask(S, xy, max_deg: float):
    """stances S (n, 3) [x, y, yaw_rad] that see xy within max_deg of their heading"""
    b = np.degrees(np.arctan2(float(xy[1]) - S[:, 1], float(xy[0]) - S[:, 0])) - np.degrees(S[:, 2])
    return np.abs((b + 180.0) % 360.0 - 180.0) <= float(max_deg)


def face_mask(S, polygon, max_deg: float, step_m: float = 0.01):
    """stances S (n, 3) [x, y, yaw_rad] whose heading is within max_deg of the direction to the nearest point of the
    support polygon: the base faces the work surface squarely, as a person stands at a table (layout.face_surface_max_deg;
    12-16 hotel: the bearing limit alone left the G2 turned 40-55 deg off the table, the work at its right side)"""
    P = np.asarray(polygon, float)[:, :2]
    if len(P) < 2 or not len(S):
        return np.ones(len(S), bool)
    if np.allclose(P[0], P[-1]):
        P = P[:-1]
    seg = np.roll(P, -1, axis=0) - P
    pts = [P[i] + seg[i] * t for i in range(len(P))
           for t in np.linspace(0.0, 1.0, max(2, int(np.ceil(np.linalg.norm(seg[i]) / step_m))), endpoint=False)]
    B = np.asarray(pts)
    mask = np.zeros(len(S), bool)
    for i in range(0, len(S), 4096):                      # chunks: candidates x boundary samples
        s = S[i:i + 4096]
        d = ((s[:, None, :2] - B[None, :, :]) ** 2).sum(-1)
        q = B[np.argmin(d, axis=1)]
        b = np.degrees(np.arctan2(q[:, 1] - s[:, 1], q[:, 0] - s[:, 0])) - np.degrees(s[:, 2])
        mask[i:i + 4096] = np.abs((b + 180.0) % 360.0 - 180.0) <= float(max_deg)
    return mask


# ============================================================================ targets
@dataclass
class Target:
    """a world-frame hand target: xyz of the gripper centre and the candidate hand frames (approach, x-axis) - any
    one of them suffices (primitives._grasp_candidates). kind "grasp" (needs grasp_ok) or "place" (needs place_ok).
    classes_base: hand classes fixed in the base frame instead of world frames (a place keeps the base-frame hand
    orientation of its grasp). obj: {"size", "bottom_offset", "round", "off"} of the held object (carry envelope)."""
    xyz: Sequence[float]
    frames: List[Tuple[Sequence[float], Sequence[float]]] = field(default_factory=list)
    kind: str = "grasp"
    classes_base: Optional[Sequence[int]] = None
    obj: Optional[dict] = None

    @classmethod
    def from_grasp_step(cls, step: dict, kind: str = "grasp") -> "Target":
        """hand frames of a primitives grasp step in the world frame (stance yaw 0 -> base frame = world frame up to
        the translation); the grasp point z follows primitives._grasp_candidates (support clamp etc.)"""
        from . import primitives as PR
        st0 = [0.0, 0.0, 0.0]
        cands = PR._grasp_candidates(dict(step, xyz=[0.0, 0.0, step["xyz"][2]]), st0)
        g = np.asarray(cands[0][0], float)
        xyz = [step["xyz"][0] + g[0], step["xyz"][1] + g[1], g[2] + PR.BASE_Z_M]
        frames = [(Rc.as_matrix()[:, 2].tolist(), Rc.as_matrix()[:, 0].tolist()) for _, Rc, _ in cands]
        if step.get("side_fwd") and not step.get("shelf"):   # level grasp along the base +x: base-fixed hand classes
            cb = [int(c) for c in classify(np.array([f[0] for f in frames]), np.array([f[1] for f in frames])) if c >= 0]
            size = step.get("size") or [0.05, 0.05, 0.1]
            obj = {"size": size, "bottom_offset": step.get("bottom_offset", size[2] / 2), "round": step.get("round"),
                   "off": [float(g[0]), float(g[1]), float(g[2] - (step["xyz"][2] - PR.BASE_Z_M))]}
            return cls(xyz=[step["xyz"][0] + g[0], step["xyz"][1] + g[1], g[2] + PR.BASE_Z_M], frames=frames, kind=kind,
                       classes_base=cb or None, obj=obj)
        size = step.get("size") or [0.05, 0.05, 0.1]
        obj = {"size": size, "bottom_offset": step.get("bottom_offset", size[2] / 2), "round": step.get("round"),
               "off": [float(g[0]), float(g[1]), float(g[2] - (step["xyz"][2] - PR.BASE_Z_M))]}
        return cls(xyz=xyz, frames=frames, kind=kind, obj=obj)

    def classes_at(self, yaw: np.ndarray) -> np.ndarray:
        """(len(yaw), n_frames) class indices of the hand frames for base yaws (rad); -1 where none matches"""
        yaw = np.atleast_1d(yaw)
        if self.classes_base is not None:
            return np.repeat(np.asarray(self.classes_base, int)[None], len(yaw), 0)
        out = []
        c, s = np.cos(-yaw), np.sin(-yaw)
        for app, x in self.frames:
            app, x = np.asarray(app, float), np.asarray(x, float)
            ab = np.column_stack([c * app[0] - s * app[1], s * app[0] + c * app[1], np.full(len(yaw), app[2])])
            xb = np.column_stack([c * x[0] - s * x[1], s * x[0] + c * x[1], np.full(len(yaw), x[2])])
            out.append(classify(ab, xb))
        return np.stack(out, 1) if out else np.full((len(yaw), 0), -1, int)


# ============================================================================ build
_W: dict = {}                      # worker globals (fork)


def supported(arm) -> bool:
    """the map's arm model (link names arm_<s>_link2..6, wrist = 6th arm joint, 7 arm joints) is the G2's"""
    arm_j = [j for j in arm.joints if "_arm_" in j]
    return len(arm_j) == 7 and all("_arm_" in j and "idx" in j for j in arm_j)


def spec(card, rc) -> dict:
    """everything the map depends on (hashed into the cache key)"""
    side = _side(rc["arm"])
    arm = next(a for a in card.arms if a.name.lower().startswith(side[0]))
    if not supported(arm):
        raise NotImplementedError(f"IRM models the G2 arm only (7 joints idx2x/idx6x_arm_*); {card.robot_id} arm "
                                  f"{arm.name} has {len(arm.joints)} joints: s4 / s5 fall back to stance checks")
    from .kin import resolve
    urdf = Path(resolve(card.urdf))
    return {"version": VERSION, "side": side, "arm": arm.to_dict(), "ik": (card.reach.get(arm.name) or {}).get("ik"),
            "urdf_sha": hashlib.sha256(urdf.read_bytes()).hexdigest() if urdf.exists() else str(urdf),
            "body_state": [round(float(v), 9) for v in rc["init_state"]["body_state"]],
            "consts": {k: globals()[k] for k in ("X_RANGE_M", "Y_RANGE_M", "Z_RANGE_M", "STEP_M", "SHOULDER_PRUNE_M",
                                                 "TOP_YAW_BINS", "SIDE_APPROACH_BINS", "SIDE_ROLL_BINS", "LIB_SIZE",
                                                 "SEEDS_PER_TARGET", "MAX_BRANCHES", "MARCH_STEP_M")},
            "planner": _planner_consts()}


def spec_hash(sp: dict) -> str:
    return hashlib.sha256(json.dumps(sp, sort_keys=True, default=str).encode()).hexdigest()[:16]


def grid_axes(side: str):
    xs = np.round(np.arange(X_RANGE_M[0], X_RANGE_M[1] + 1e-9, STEP_M), 4)
    ys = np.round(np.arange(Y_RANGE_M[0], Y_RANGE_M[1] + 1e-9, STEP_M), 4)
    if side == "left":
        ys = np.round(-ys[::-1], 4)
    zs = np.round(np.arange(Z_RANGE_M[0], Z_RANGE_M[1] + 1e-9, STEP_M), 4)
    return xs, ys, zs


def _library(T, n: int, rng) -> Tuple[np.ndarray, np.ndarray]:
    """(Q (m, chain.n), feature (m, 9)) of random arm configurations inside the margin with the elbow keep-out held"""
    lo, hi = T.lo[T.arm_idx] + T.margin, T.hi[T.arm_idx] - T.margin
    Qs = []
    m = 0
    while m < n:
        Q = T.full(rng.uniform(lo, hi, (n, len(lo))))
        Q = Q[T.ok(Q)]
        Qs.append(Q)
        m += len(Q)
    Q = np.concatenate(Qs)[:n]
    return Q, _feature(T.fk(Q))


def _feature(F) -> np.ndarray:
    """pose feature for the seed search: position + 0.15 x (approach, x-axis)"""
    return np.concatenate([F[:, :3, 3], 0.15 * F[:, :3, 2], 0.15 * F[:, :3, 0]], 1)


def _march(T, Q, alive, p0, p1, R, step=MARCH_STEP_M):
    """rows march p0 -> p1 at fixed orientation R; a row dies on IK failure / limits / elbow (HostPlanner.march);
    returns Q, alive, min joint-6 margin along the way"""
    d = np.linalg.norm(p1 - p0, axis=1)
    n = max(1, int(np.ceil((d[alive].max() if alive.any() else 0.0) / step)))
    Q = Q.copy()
    j6 = np.full(len(Q), np.inf)
    i6 = T.arm_idx[5]
    for k in range(1, n + 1):
        idx = np.nonzero(alive)[0]
        if idx.size == 0:
            break
        p = p0[idx] + (p1[idx] - p0[idx]) * (k / n)
        Qn, conv = T.solve(p, R[idx], Q[idx])
        good = conv & T.ok(Qn)
        Q[idx[good]] = Qn[good]
        alive[idx[~good]] = False
        j6[idx[good]] = np.minimum(j6[idx[good]], T.hi[i6] - T.margin - np.abs(Qn[good, i6]))
    return Q, alive, j6


def _solve_chunk(args):
    """worker: rows (cell index, class index) -> per-row results"""
    rows = args
    T, lib_Q, tree, P_all, Rcls, c = _W["T"], _W["lib_Q"], _W["tree"], _W["P"], _W["R"], _W["c"]
    T.rng = np.random.default_rng(0)
    n = len(rows)
    P = P_all[rows[:, 0]]
    R = Rcls[rows[:, 1]]
    feat = np.concatenate([P, 0.15 * R[:, :, 2], 0.15 * R[:, :, 0]], 1)
    _, nn = tree.query(feat, k=SEEDS_PER_TARGET)
    rid = np.repeat(np.arange(n), SEEDS_PER_TARGET)
    Q0 = lib_Q[nn.reshape(-1)]
    Pr, Rr = P[rid], R[rid]
    T.retries = 0                    # the seeds are the nearest library poses: no perturbed retries for the first solve
    Q, conv = T.solve(Pr, Rr, Q0)
    T.retries = _W["retries"]        # marching keeps the planner's retries
    alive = conv & T.ok(Q)
    # keep up to MAX_BRANCHES distinct branches per row
    keep = np.zeros(len(Q), bool)
    seen: Dict[tuple, int] = {}
    cnt = np.zeros(n, int)
    for r in np.nonzero(alive)[0]:
        key = (rid[r],) + tuple(np.round(Q[r, T.arm_idx], 1))
        if key in seen or cnt[rid[r]] >= MAX_BRANCHES:
            continue
        seen[key] = 1
        cnt[rid[r]] += 1
        keep[r] = True
    idx = np.nonzero(keep)[0]
    out = {"grasp_ok": np.zeros(n, bool), "place_ok": np.zeros(n, bool), "reach": np.zeros(n, bool),
           "j6": np.full(n, -1.0, np.float32), "jm": np.zeros(n, np.float32), "manip": np.zeros(n, np.float32),
           "q_carry": np.zeros((n, 7), np.float32), "carry_opt": np.full(n, -1, np.int8)}
    if idx.size == 0:
        return rows, out
    out["reach"][rid[idx]] = True
    Qg, Pg, Rg, rg = Q[idx], Pr[idx], Rr[idx], rid[idx]
    i6 = T.arm_idx[5]
    j6_0 = T.hi[i6] - T.margin - np.abs(Qg[:, i6])
    lo, hi = T.lo[T.arm_idx] + T.margin, T.hi[T.arm_idx] - T.margin
    a = Qg[:, T.arm_idx]
    jm = np.min(np.minimum(a - lo, hi - a) / ((hi - lo) / 2), axis=1)
    man = manipulability(T, Qg)
    m = len(idx)
    # ---- grasp path: pre-grasp, then lift + first feasible carry option (one branch)
    al = np.ones(m, bool)
    _, al, j6p = _march(T, Qg, al, Pg, Pg - Rg[:, :, 2] * c["pre"], Rg)
    up = Pg + [0, 0, c["lift"]]
    Ql, al, j6l = _march(T, Qg, al, Pg, up, Rg)
    j6g = np.minimum(np.minimum(j6_0, j6p), j6l)
    todo = al.copy()
    Qc = np.zeros_like(Qg)
    copt = np.full(m, -1)
    j6c = np.full(m, -np.inf)
    for oi, (dx, dy, dz, absolute) in enumerate(c["carry"]):        # every option, in the planner's order
        if not todo.any():
            break
        tgt = np.broadcast_to([dx, dy, dz], up.shape).copy() if absolute else up + [dx, dy, dz]
        Qo, ok, j6o = _march(T, Ql, todo.copy(), up, tgt, Rg)
        Qc[ok], copt[ok], j6c[ok] = Qo[ok], oi, j6o[ok]
        todo &= ~ok
    gok = copt >= 0
    j6g = np.where(gok, np.minimum(j6g, j6c), -1.0)
    # ---- place path: above -> release point -> retreat
    alp = np.ones(m, bool)
    above = Pg + [0, 0, c["above"]]
    Qa, alp, _ = _march(T, Qg, alp, Pg, above, Rg)          # reachability of the above point from the release config
    _, alp, _ = _march(T, Qg, alp, Pg, Pg + [0, 0, c["retreat"]], Rg)
    # ---- best branch per row (grasp first, then j6 margin)
    sc = np.where(gok, 10.0, 0.0) + j6g
    order = np.lexsort((-sc, rg))
    first = np.r_[True, rg[order][1:] != rg[order][:-1]]
    best = order[first]
    r = rg[best]
    out["grasp_ok"][r] = gok[best]
    out["j6"][r] = np.where(gok[best], j6g[best], j6_0[best])
    out["jm"][r] = jm[best]
    out["manip"][r] = man[best]
    out["q_carry"][r] = np.where(gok[best][:, None], Qc[best][:, T.arm_idx], Qg[best][:, T.arm_idx])
    out["carry_opt"][r] = copt[best]
    for k in np.nonzero(alp)[0]:
        out["place_ok"][rg[k]] = True
    return rows, out


def build(card, rc, procs: int = PROCS, log=print) -> "IRM":
    """compute the map (CPU, numpy kin; ~minutes with PROCS workers)"""
    from scipy.spatial import cKDTree
    sp = spec(card, rc)
    side = sp["side"]
    c = sp["planner"]
    T = tracker(card, side, rc["init_state"]["body_state"], c)
    t0 = time.time()
    xs, ys, zs = grid_axes(side)
    G = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
    sh = link_points(T, side, T.fixed[T.arm_idx][None])[0, 0]
    cell_ok = np.linalg.norm(G - sh, axis=1) <= SHOULDER_PRUNE_M
    rng = np.random.default_rng(0)
    lib_Q, lib_f = _library(T, LIB_SIZE, rng)
    Rcls = class_frames()
    cells = np.nonzero(cell_ok)[0]
    rows = np.array([(ci, k) for ci in cells for k in range(N_CLS)], int)
    log(f"[irm] {side} arm: {len(G)} cells ({len(cells)} within {SHOULDER_PRUNE_M} m of the shoulder) x {N_CLS} "
        f"classes = {len(rows)} rows; library {len(lib_Q)} ({time.time() - t0:.0f} s)")
    _W.update(T=T, lib_Q=lib_Q, tree=cKDTree(lib_f), P=G, R=Rcls, c=c, retries=T.retries)
    chunks = np.array_split(rows, max(1, len(rows) // 400))
    res = {"grasp_ok": np.zeros((len(G), N_CLS), bool), "place_ok": np.zeros((len(G), N_CLS), bool),
           "reach": np.zeros((len(G), N_CLS), bool), "j6": np.full((len(G), N_CLS), -1.0, np.float32),
           "jm": np.zeros((len(G), N_CLS), np.float32), "manip": np.zeros((len(G), N_CLS), np.float32),
           "q_carry": np.zeros((len(G), N_CLS, 7), np.float16), "carry_opt": np.full((len(G), N_CLS), -1, np.int8)}

    def take(rows_, out):
        for k, v in out.items():
            res[k][rows_[:, 0], rows_[:, 1]] = v

    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(procs) as pool:
            for i, (rows_, out) in enumerate(pool.imap_unordered(_solve_chunk, chunks)):
                take(rows_, out)
                if i % max(1, len(chunks) // 10) == 0:
                    log(f"[irm] {i + 1}/{len(chunks)} chunks ({time.time() - t0:.0f} s)")
    else:
        for rows_ in chunks:
            take(*_solve_chunk(rows_))
    _W.clear()
    sh3 = (len(xs), len(ys), len(zs), N_CLS)
    data = {k: v.reshape(sh3 + v.shape[2:]) for k, v in res.items()}
    data.update(xs=xs, ys=ys, zs=zs, home=T.fixed[T.arm_idx], build_s=np.array(time.time() - t0))
    log(f"[irm] built in {time.time() - t0:.0f} s: grasp_ok {data['grasp_ok'].sum()} / place_ok "
        f"{data['place_ok'].sum()} / ik {data['reach'].sum()} of {len(rows)} rows")
    return IRM(data, sp, card=card, rc=rc)


# ============================================================================ map + query
def _g2():
    from . import nav
    return nav.G2


class IRM:
    def __init__(self, data: dict, sp: dict, card=None, rc=None):
        self.d, self.spec = data, sp
        self.side = sp["side"]
        self.xs, self.ys, self.zs = data["xs"], data["ys"], data["zs"]
        self.card, self.rc = card, rc
        self.base_z = sp["planner"]["base_z"]
        j6 = np.clip(data["j6"], 0, None) / J6_SAFE_RAD
        man = data["manip"] / max(float(np.percentile(data["manip"][data["reach"]], 95)) if data["reach"].any() else 1.0, 1e-9)
        # cell score in [0, 1]: joint-6 margin (the genie failure mode) first, then joint margin and manipulability
        self.score = (0.5 * np.minimum(j6, 1.0) + 0.3 * np.clip(data["jm"], 0, 1) + 0.2 * np.minimum(man, 1.0)).astype(np.float32)
        self._T = None
        self._idle = None

    def robust(self, key: str) -> np.ndarray:
        """key map eroded for s5's robust check (object moved ROBUST_PERTURB_M ~ one cell, or turned
        ROBUST_PERTURB_DEG ~ one class bin): a cell / class stays only if its 4 xy neighbours (same class) and its
        neighbouring hand classes (same cell: yaw ring for top, approach ring for side) are reachable too"""
        if not hasattr(self, "_rob"):
            self._rob = {}
        if key not in self._rob:
            ok = self.d[key]
            xy = ok.copy()
            xy[1:] &= ok[:-1]; xy[:-1] &= ok[1:]; xy[:, 1:] &= ok[:, :-1]; xy[:, :-1] &= ok[:, 1:]
            xy[0] = xy[-1] = False
            xy[:, 0] = xy[:, -1] = False
            ring = ok.copy()
            top = ok[..., :N_TOP]
            ring[..., :N_TOP] = top & np.roll(top, 1, -1) & np.roll(top, -1, -1)
            side = ok[..., N_TOP:].reshape(ok.shape[:3] + (SIDE_APPROACH_BINS, SIDE_ROLL_BINS))
            ring[..., N_TOP:] = (side & np.roll(side, 1, 3) & np.roll(side, -1, 3)).reshape(ok.shape[:3] + (-1,))
            self._rob[key] = xy & ring
        return self._rob[key]

    # ---------------------------------------------------------------- cache
    @classmethod
    def load_or_build(cls, card, rc, cache_dir, procs: int = PROCS, log=print) -> "IRM":
        sp = spec(card, rc)
        f = Path(cache_dir) / f"irm_{spec_hash(sp)}.npz"
        from . import shared_cache
        if shared_cache.fetch(f, "irm"):        # same robot in another project: same map
            with np.load(f, allow_pickle=False) as z:
                data = {k: z[k] for k in z.files if k != "spec"}
            return cls(data, sp, card=card, rc=rc)
        m = build(card, rc, procs=procs, log=log)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, spec=np.array(json.dumps(sp, default=str)), **m.d)
        os.replace(tmp, f)
        shared_cache.publish(f, "irm")
        log(f"[irm] cached {f}")
        return m

    # ---------------------------------------------------------------- lookup
    def cell_index(self, p_base) -> Tuple[np.ndarray, np.ndarray]:
        """(ijk (N, 3), inside (N,)) nearest grid cell of base_link points"""
        p = np.atleast_2d(np.asarray(p_base, float))
        ijk = np.stack([np.round((p[:, a] - ax[0]) / STEP_M).astype(int) for a, ax in enumerate((self.xs, self.ys, self.zs))], 1)
        n = np.array([len(self.xs), len(self.ys), len(self.zs)])
        inside = np.all((ijk >= 0) & (ijk < n), axis=1)
        return np.clip(ijk, 0, n - 1), inside

    def lookup(self, p_base, cls, kind: str = "grasp") -> np.ndarray:
        """bool per row: the nearest cell of p_base (base_link) is reachable in class cls for kind grasp / place / ik"""
        ijk, inside = self.cell_index(p_base)
        cls = np.atleast_1d(np.asarray(cls, int))
        key = {"grasp": "grasp_ok", "place": "place_ok", "ik": "reach"}[kind]
        ok = self.d[key][ijk[:, 0], ijk[:, 1], ijk[:, 2], np.clip(cls, 0, N_CLS - 1)]
        return ok & inside & (cls >= 0)

    def cell_score(self, p_base, cls) -> np.ndarray:
        ijk, _ = self.cell_index(p_base)
        return self.score[ijk[:, 0], ijk[:, 1], ijk[:, 2], np.clip(np.asarray(cls, int), 0, N_CLS - 1)]

    def target_ok(self, tg: Target, stances) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(ok (S,), score (S,), class (S,)) of one target from stances (S, 3) [x, y, yaw_rad]: best matching class"""
        S = np.atleast_2d(np.asarray(stances, float))
        c, s = np.cos(S[:, 2]), np.sin(S[:, 2])
        d = np.asarray(tg.xyz[:2], float)[None] - S[:, :2]
        pb = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1],
                              np.full(len(S), float(tg.xyz[2]) - self.base_z)])
        C = tg.classes_at(S[:, 2])
        best_ok, best_sc, best_c = np.zeros(len(S), bool), np.full(len(S), -1.0), np.full(len(S), -1, int)
        for j in range(C.shape[1]):
            ok = self.lookup(pb, C[:, j], tg.kind)
            sc = np.where(ok, self.cell_score(pb, C[:, j]), -1.0)
            better = sc > best_sc
            best_ok |= ok
            best_sc = np.where(better, sc, best_sc)
            best_c = np.where(better, C[:, j], best_c)
        return best_ok, best_sc, best_c

    def target_classes(self, tg: Target, stance) -> List[int]:
        """hand classes of tg reachable (tg.kind) from one stance [x, y, yaw_deg]"""
        th = math.radians(stance[2])
        d = np.asarray(tg.xyz[:2], float) - np.asarray(stance[:2], float)
        pb = np.array([[math.cos(th) * d[0] + math.sin(th) * d[1], -math.sin(th) * d[0] + math.cos(th) * d[1],
                        float(tg.xyz[2]) - self.base_z]])
        C = tg.classes_at(np.array([th]))[0]
        if not len(C):
            return []
        ok = self.lookup(np.repeat(pb, len(C), 0), C, tg.kind)
        return sorted({int(c) for c, o in zip(C, ok) if o})

    # ---------------------------------------------------------------- inversion
    def candidates(self, tg: Target, yaw_step_deg: float = YAW_STEP_DEG, robust: bool = False
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """all stances (S, 3) [x, y, yaw_rad] whose cell + class reaches the first target, with cell score and class
        (robust: the eroded map, IRM.robust)"""
        key = {"grasp": "grasp_ok", "place": "place_ok", "ik": "reach"}[tg.kind]
        okmap = self.robust(key) if robust else self.d[key]
        kz = int(round((float(tg.xyz[2]) - self.base_z - self.zs[0]) / STEP_M))
        if kz < 0 or kz >= len(self.zs):
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
        yaws = np.radians(np.arange(0.0, 360.0, yaw_step_deg))
        C = tg.classes_at(yaws)
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        out_s, out_sc, out_c = [], [], []
        for yi, th in enumerate(yaws):
            best = np.full(X.shape, -1.0)
            bc = np.full(X.shape, -1, int)
            for cl in set(C[yi].tolist()):
                if cl < 0:
                    continue
                ok = okmap[:, :, kz, cl]
                sc = np.where(ok, self.score[:, :, kz, cl], -1.0)
                bc = np.where(sc > best, cl, bc)
                best = np.maximum(best, sc)
            ii, jj = np.nonzero(best >= 0)
            if not ii.size:
                continue
            cx, cy = X[ii, jj], Y[ii, jj]
            c, s = math.cos(th), math.sin(th)
            bx = tg.xyz[0] - (c * cx - s * cy)
            by = tg.xyz[1] - (s * cx + c * cy)
            out_s.append(np.column_stack([bx, by, np.full(ii.size, th)]))
            out_sc.append(best[ii, jj])
            out_c.append(bc[ii, jj])
        if not out_s:
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
        return np.concatenate(out_s), np.concatenate(out_sc), np.concatenate(out_c)

    def stances(self, targets: Sequence[Target], grid=None, fp=None, k: int = 20, scene=None, dfield=None,
                walkable: Optional[Callable] = None, yaw_step_deg: float = YAW_STEP_DEG, min_clear=None,
                scene_top: int = 60, log=None, max_exact: Optional[int] = None, robust: bool = False,
                bearing: Optional[tuple] = None, face: Optional[tuple] = None) -> List[dict]:
        """ranked stances from which every target is reachable (see module doc). grid: nav.NavGrid (footprint
        clearance), fp: nav.Footprint, scene: primitives.SceneCloud (arm / carry clearance at the stance),
        dfield: nav.distance_field from the previous stance (nav cost), walkable(xy) -> bool (e.g. World.on_main),
        max_exact: stop after this many exact footprint tests (quick feasibility probes, s4); robust: the first
        (grasp) target in the eroded map (IRM.robust: survives s5's object perturbations); bearing = (xy, max_deg):
        only stances that see xy within max_deg of their heading, applied before the ranking (the sampler's bearing
        limit; filtering the k best afterwards rejected 30-60 % of the fine / frc / grs draws, 12-04); face = (xy or
        polygon, max_deg): only stances heading at the work - xy: within max_deg of that point (the centre of the
        task's grasp + place targets, s5 face_work); polygon: squarely at that support (face_mask) - before the ranking"""
        S, sc, cls0 = self.candidates(targets[0], yaw_step_deg, robust=robust and targets[0].kind == "grasp")
        info = {"irm_cand": len(S)}
        if not len(S):
            return []
        classes = [cls0]
        for tg in targets[1:]:
            ok, s2, c2 = self.target_ok(tg, S)
            S, sc, classes = S[ok], np.minimum(sc[ok], s2[ok]), [c[ok] for c in classes] + [c2[ok]]
        info["all_targets"] = len(S)
        if bearing is not None and len(S):
            keep = bearing_mask(S, *bearing)
            S, sc, classes = S[keep], sc[keep], [c[keep] for c in classes]
            info["bearing"] = len(S)
            if not len(S):
                return []
        if face is not None and len(S):
            fx = np.asarray(face[0], float)
            keep = bearing_mask(S, fx, face[1]) if fx.ndim == 1 else face_mask(S, fx, face[1])
            S, sc, classes = S[keep], sc[keep], [c[keep] for c in classes]
            info["face"] = len(S)
            if not len(S):
                return []
        # dedupe on a 2 cm / yaw grid
        q = np.column_stack([np.round(S[:, 0] / 0.02), np.round(S[:, 1] / 0.02), np.round(np.degrees(S[:, 2]) / yaw_step_deg)])
        _, first = np.unique(q, axis=0, return_index=True)
        S, sc, classes = S[first], sc[first], [c[first] for c in classes]
        min_clear = rules.ROBOT_START_CLEARANCE_M if min_clear is None else min_clear
        # cheap bounds for everything (centre clearance on the grid, nav cost), exact checks lazily in rank order
        cc = np.full(len(S), np.inf)
        r_in = min((fp or _g2()).front, (fp or _g2()).back, (fp or _g2()).half_width)
        if grid is not None:
            cc = self._centre_clear(grid, S)
            ok = cc >= r_in + min_clear - grid.res            # the footprint contains a disk of r_in
            S, sc, cc, classes = S[ok], sc[ok], cc[ok], [c[ok] for c in classes]
        nav_m = np.zeros(len(S))
        if dfield is not None and grid is not None and len(S):
            ij = np.array([grid.to_cell(p) for p in S[:, :2]])
            ij = np.clip(ij, 0, np.array(dfield.shape) - 1)
            nav_m = dfield[ij[:, 0], ij[:, 1]]
            fin = np.isfinite(nav_m)
            S, sc, cc, nav_m, classes = S[fin], sc[fin], cc[fin], nav_m[fin], [c[fin] for c in classes]
        info["bounded"] = len(S)
        circ = (fp or _g2()).circumradius
        clear_ub = np.minimum(np.clip(cc - r_in, 0, None), CLEAR_CAP_M) if grid is not None else np.full(len(S), CLEAR_CAP_M)
        mid = self.midline_penalty(targets[0], S)
        total_ub = W_IRM * sc + W_CLEAR * clear_ub / CLEAR_CAP_M - W_NAV * nav_m / NAV_SCALE_M - mid
        order = np.argsort(-total_ub, kind="stable")
        want = scene_top if scene is not None else k
        picked, out, n_exact = [], [], 0
        for i in order:
            if len(picked) >= want or (max_exact is not None and n_exact >= max_exact):
                break
            if not self._nms_ok(S, picked, i):
                continue
            clear = CLEAR_CAP_M
            if grid is not None:
                if cc[i] - circ >= CLEAR_CAP_M:
                    clear = CLEAR_CAP_M
                else:
                    clear = min(grid.rect_clearance(S[i, :2], float(S[i, 2]), fp or _g2()), CLEAR_CAP_M)
                    n_exact += 1
                if clear < min_clear:
                    continue
            if walkable is not None and not walkable((S[i, 0], S[i, 1])):
                continue
            total = W_IRM * sc[i] + W_CLEAR * clear / CLEAR_CAP_M - W_NAV * nav_m[i] / NAV_SCALE_M - mid[i]
            picked.append(i)
            out.append({"stance": [round(float(S[i, 0]), 4), round(float(S[i, 1]), 4), round(math.degrees(S[i, 2]), 2)],
                        "score": round(float(total), 4), "irm": round(float(sc[i]), 4),
                        "clear": round(float(clear), 3), "nav_m": round(float(nav_m[i]), 3),
                        "classes": [int(c[i]) for c in classes]})
        # exact scores can only be lower than the bounds used for the order: re-sort what was picked
        out.sort(key=lambda d: -d["score"])
        info["exact_rect"] = n_exact
        if scene is not None:
            out = self._scene_filter(out, targets, scene)[:k]
        if log:
            log(f"[irm] {info} -> {len(out)} stances")
        return out

    def midline_penalty(self, tg: Target, S) -> np.ndarray:
        """soft penalty of stances S (N, 3) [x, y, yaw_rad] whose grasp target lies towards / across the body midline
        for the planning arm (rules.IRM_MIDLINE_*: the right hand swings across the chest and stalls, never_grasped
        midline class 2026-11-28); 0 for place targets"""
        if tg.kind != "grasp" or not len(S):
            return np.zeros(len(S))
        c, s = np.cos(S[:, 2]), np.sin(S[:, 2])
        dx, dy = float(tg.xyz[0]) - S[:, 0], float(tg.xyz[1]) - S[:, 1]
        yb = -s * dx + c * dy
        y_side = yb if self.side == "right" else -yb
        w = getattr(self, "midline_w", rules.IRM_MIDLINE_W)      # s5: project layout.irm_midline_w
        return w * np.clip((y_side - rules.IRM_MIDLINE_Y_M) / rules.IRM_MIDLINE_RAMP_M, 0.0, 1.0)

    @staticmethod
    def _nms_ok(S, picked, i) -> bool:
        for j in picked:
            dy = abs((math.degrees(S[i, 2] - S[j, 2]) + 180) % 360 - 180)
            if math.hypot(S[i, 0] - S[j, 0], S[i, 1] - S[j, 1]) < NMS_XY_M and dy < NMS_YAW_DEG:
                return False
        return True

    @staticmethod
    def _centre_clear(grid, S) -> np.ndarray:
        C = grid.clear
        ij = np.floor((S[:, :2] - np.asarray(grid.origin)[None]) / grid.res).astype(int)
        inside = np.all((ij >= 0) & (ij < np.array(C.shape)), axis=1)
        ijc = np.clip(ij, 0, np.array(C.shape) - 1)
        return np.where(inside, C[ijc[:, 0], ijc[:, 1]], -1.0)

    # ---------------------------------------------------------------- scene clearance at the stance
    def _tracker(self):
        if self._T is None:
            self._T = tracker(self.card, self.side, self.rc["init_state"]["body_state"], self.spec["planner"])
            idle = "left" if self.side == "right" else "right"
            Ti = tracker(self.card, idle, self.rc["init_state"]["body_state"], self.spec["planner"])
            ia = np.asarray(self.rc["init_state"]["init_arm"], float)
            qi = ia[0:7] if idle == "left" else ia[7:14]
            self._idle = link_points(Ti, idle, qi[None])[0]
            self._home = ia[7:14] if self.side == "right" else ia[0:7]
        return self._T

    def _scene_filter(self, cands: List[dict], targets: Sequence[Target], scene) -> List[dict]:
        """base box + idle arm + planning arm at home >= DRIVE_SCENE_CLEAR_M at the stance (end of the drive leg) and,
        for grasp targets, held object + arm at the IRM carry configuration >= CARRY_SCENE_CLEAR_M (start of the carry
        sweep); cands keep their order"""
        from . import primitives as PR
        T = self._tracker()
        home_links = link_points(T, self.side, self._home[None])[0]
        pts_d, rad_d = PR.drive_envelope([self._idle, home_links])
        out = []
        for cd in cands:
            pose = cd["stance"]
            cl, _ = PR.sweep_clearance(pts_d, rad_d, [pose], scene=scene, cap=rules.DRIVE_SCENE_CLEAR_M + 0.05)
            cd["scene_clear"] = round(cl, 3)
            if cl < rules.DRIVE_SCENE_CLEAR_M:
                continue
            ok = True
            for tg, cls in zip(targets, cd["classes"]):
                if tg.kind != "grasp" or tg.obj is None or cls < 0:
                    continue
                th = math.radians(pose[2])
                c, s = math.cos(th), math.sin(th)
                d = np.asarray(tg.xyz[:2], float) - pose[:2]
                pb = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], float(tg.xyz[2]) - self.base_z])
                ijk, _ = self.cell_index(pb)
                i, j, kk = ijk[0]
                qc = self.d["q_carry"][i, j, kk, cls].astype(float)
                opt = int(self.d["carry_opt"][i, j, kk, cls])
                if opt < 0:
                    continue
                L = link_points(T, self.side, qc[None])[0]
                off = np.asarray(tg.obj["off"], float)          # world-aligned -> base frame of this stance
                ob = dict(tg.obj, off=[c * off[0] + s * off[1], -s * off[0] + c * off[1], off[2]])
                pts, rad = PR.carry_envelope(None, None, L[-1], ob, L=L)
                cl2, _ = PR.sweep_clearance(pts, rad, [pose], scene=scene, cap=rules.CARRY_SCENE_CLEAR_M + 0.05)
                cd["carry_clear"] = round(cl2, 3)
                if cl2 < rules.CARRY_SCENE_CLEAR_M:
                    ok = False
                    break
            if ok:
                out.append(cd)
        return out
