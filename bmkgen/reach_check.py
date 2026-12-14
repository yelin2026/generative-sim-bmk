"""Planner-consistent reachability for s5: run the oracle planner (primitives.build_plan + expand, genie HardIK +
WaistChain) on candidate layouts, in a batch, inside the geniesim4 container.

Why: s5's host reach model (kin.reachable) is a fast prefilter, but only expand() decides whether the reference
solution can execute a layout (one IK branch for the whole grasp..release block, elbow keep-out, joint margins,
carry / place / door-arc keyframes). s5 calls verify() on the layouts that passed its static checks and rejects
the ones expand cannot plan.

Host side
    plans = build_plans(task, layouts, scene, assets, rc)        # primitives.build_plan (pure python + pxr for hinges)
    res   = verify(plans, work_dir, path_map)                     # {key: {"ok", "error", "sec"}}  (docker exec)
Container side
    python3 -m bmkgen.reach_check --expand <in.json> --out <out.json> [--procs N]
        in.json = [{"key": str, "plan": plan dict} | {"key": str, "plan_file": path}, ...]
"""
from __future__ import annotations

import argparse
import math
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
EXPAND_PROCS = 16                 # worker processes in the container (CPU only; genie IK is single threaded)
VERIFY_TIMEOUT_S = 3600
PLAN_TIMEOUT_S = float(os.environ.get("BMKGEN_PLAN_TIMEOUT_S") or 300)
                                   # one plan's genie expand: longer = not plannable (s5 resamples the layout). 11-28 s5
                                   # recheck: median 8 s, max 143 s over 211 plans, one plan ran > 8 min (a layout the
                                   # oracle would also spend that long planning in s8); 0 = no limit. Project
                                   # layout.plan_timeout_s / env BMKGEN_PLAN_TIMEOUT_S / --plan-timeout override it
LAZY_CARRY = os.environ.get("BMKGEN_LAZY_CARRY", "1") != "0"
SEED_CALIB = os.environ.get("BMKGEN_SEED_CALIB") or ""
SEED_LIB_N = 30000                # layout.ik_seed_lib: FK sample library of one arm (irm._library; ~1 s to build)
SEED_RAND = int(os.environ.get("BMKGEN_IK_SEED_RAND") or 0)   # uniform random seeds kept alongside the library ones.
# Measured on kosmo_teahouse (235 accepted layouts + 563 rejected draws, 12-12), against the 240 random seeds:
#   lib 96            verdicts 786/798, 4 accept->reject, 8 reject->accept, plan-check CPU 1314 -> 713 s (x1.8)
#   lib 96 + rand 48  verdicts 789/798, 2 accept->reject, 7 reject->accept, plan-check CPU 1314 -> 1044 s (x1.3)
# The random seeds buy two of the four back for half the saving, so they are off; raise ik_seed_rand where a layout
# that s5 accepts is expensive to lose (the flips are a different branch set, not a different judgement).
SEED_GATE_M = 0.0                 # ... and an optional gate on the nearest library pose (0 = off): a grasp candidate
                                  # with no library configuration within this (position [m] + 0.15 x approach /
                                  # x-axis, the irm._feature metric) would be out of the arm's workspace. Measured
                                  # 12-12 on nine_art_mw: the metric barely separates (reachable candidates
                                  # 0.065-0.136, unreachable 0.058-0.163 at SEED_LIB_N), so a safe gate (0.15) drops
                                  # only 8 % of the unreachable ones and buys no measurable time - off by default.
                                  # bmkgen/irm.py (a real reachability map, built per card) is the tool for that job   # HostPlanner: strict carry pass evaluated lazily in cost order (_block_lazy)


# ----------------------------------------------------------------------------- host: plans
def build_plans(task, layouts, scene, assets, rc: dict) -> Dict[str, dict]:
    """{layout key: plan} for layouts that passed s5's checks (needs checks.nav legs); a build error becomes a plan
    with "error" (expand then reports it as a failure)"""
    import copy

    from . import genie_task, primitives
    out = {}
    for key, L in layouts.items():
        L2 = copy.deepcopy(L)
        try:
            genie_task.normalize(task, L2)
            out[key] = primitives.build_plan(task, L2, scene, assets, rc)
        except Exception as e:  # noqa: BLE001 - reported as a planner failure of this layout
            out[key] = {"error": f"build_plan {type(e).__name__}: {e}"[:300]}
    return out


def verify(plans: Dict[str, dict], work_dir: Path, path_map=None, procs: int = EXPAND_PROCS,
           container: Optional[str] = None, log=print, scene: Optional[str] = None,
           plan_timeout: Optional[float] = None) -> Dict[str, dict]:
    """expand every plan inside the container; returns {key: {"ok": bool, "error": str, "sec": float}}.
    work_dir must be visible from the container (inside a path_map host prefix). scene: the scene USD (host path):
    expand then picks carry poses by their clearance like oracle_server --scene, i.e. exactly what s8 executes
    (11-26 batch: 3 layouts the host replica accepted failed in s8 on genie IK joint 6)."""
    if not plans:
        return {}
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{time.strftime('%Y%m%d%H%M%S')}_{os.getpid()}"
    fin, fout = work_dir / f"expand_in_{stamp}.json", work_dir / f"expand_out_{stamp}.json"
    fin.write_text(json.dumps([{"key": k, "plan": p} for k, p in plans.items()]))
    os.chmod(fin, 0o666)
    os.chmod(work_dir, 0o777)

    def ctr(p):
        for h, c in (path_map or []):
            if str(p).startswith(h):
                return c + str(p)[len(h):]
        return str(p)

    env = dict(os.environ)
    if container:
        env["BMKGEN_CONTAINER"] = container
    t0 = time.time()
    cmd = [str(REPO / "tools" / "run_in_isaac.sh"), "-m", "bmkgen.reach_check", "--expand", ctr(fin),
           "--out", ctr(fout), "--procs", str(procs)] + (["--scene", ctr(scene)] if scene else []) \
        + (["--plan-timeout", str(plan_timeout)] if plan_timeout is not None else [])
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=VERIFY_TIMEOUT_S)
    if not fout.exists():
        raise RuntimeError(f"container expand failed (exit {r.returncode}): {(r.stderr or r.stdout)[-800:]}")
    res = json.loads(fout.read_text())
    for f in (fin, fout):
        try:
            f.unlink()
        except OSError:
            pass
    log(f"[reach_check] expand {sum(v['ok'] for v in res.values())}/{len(res)} plannable ({time.time() - t0:.0f} s)")
    return res


# ----------------------------------------------------------------------------- host: expand emulation (kin)
class HostPlanner:
    """host replica of primitives.expand on bmkgen.kin (no genie): the same grasp candidates (primitives
    _grasp_candidates), the same 240 random IK seeds per candidate, the same keyframes and 2 cm marching
    (grasp->pre-grasp, lift + carry with its fallbacks, transit, place waypoints/above/down, release retreat, door arc
    with the hand-rotation fallbacks and the 64 deg early stop), the same checks (joint margin 0.05, elbow
    |y| >= 0.17 in base_link, 5 cm elbow slack on the joint-space approach) with the waist pinned at the plan's
    init body_state. All branches of all candidates run as rows of one batched IK. The cart block (hold .. push_to ..
    release) replays primitives._plan_cart: each arm needs one rim branch (approach, descend, back off, home).
    With a scene (primitives.SceneCloud) it also checks every drive leg like the oracle executes it (s5 arm-aware
    nav): base box + idle arm + planning arm (empty-handed: at the current posture) swept along primitives.drive_poses
    >= DRIVE_SCENE_CLEAR_M; the lift picks the carry option per branch like primitives._try_block (first IK-feasible
    option whose object + arm envelope clears CARRY_SCENE_CLEAR_M along the drive) and the block is accepted only if
    the oracle's strict pass would find a branch (fewer than CARRY_STRICT_BRANCHES clearance failures before it)."""

    def __init__(self, card, arm: str, body_state, init_arm, n_seeds: int = 240, scene=None, lazy_carry: bool = LAZY_CARRY,
                 precheck: bool = False, seed_lib: int = 0, seed_gate_m: float = SEED_GATE_M, seed_rand: int = SEED_RAND):
        import numpy as np
        from . import kin, primitives as PR, rules
        self.np, self.PR = np, PR
        side = "right" if "r" == arm.lower()[0] else "left"
        self.side, self.card, self.kin = side, card, kin
        self.body_state, self.init_arm = list(body_state), np.asarray(init_arm, float)
        self._trackers = {}
        self.T, self.home = self.tracker(side)
        self.n_seeds = n_seeds
        # layout.ik_seed_lib: k nearest configurations of an FK sample library instead of n_seeds uniform random
        # seeds per grasp candidate (bmkgen/irm.py builds the IRM the same way), and the unreachable-target gate
        # that comes free with the same query (see lib_seeds)
        self.seed_lib = int(seed_lib or 0)
        self.seed_gate = float(seed_gate_m)
        self.seed_rand = int(seed_rand)
        self._seed_libs = {}
        self.seed_stats = {"targets": 0, "gated": 0, "rows": 0, "rows_random": 0}
        # drive clearance (s5, arm-aware nav): scene = primitives.SceneCloud of the static colliders. Every drive leg
        # sweeps base box + both arms (+ the held object) along primitives.drive_poses: empty legs at the current
        # posture, carry legs at the carry pose primitives._try_block would pick (its strict pass, emulated per branch)
        self.scene = scene
        self.lazy_carry = lazy_carry
        self.precheck = precheck              # layout.plan_precheck: cheap necessary-failure tests before a block's IK
        self.precheck_stats = {"carry": 0, "drive": 0, "pass": 0}
        self._wrist = None
        self._drive_memo = {}
        self.drive_clear = rules.DRIVE_SCENE_CLEAR_M
        self.carry_clear = rules.CARRY_SCENE_CLEAR_M
        self.idle = "left" if side == "right" else "right"
        self.drives = []
        # human-like posture filter (bmkgen/posture.py), as primitives.Arm: kills branches; _pk counts the rows it
        # killed in the current block (block failure kind "posture" instead of "ik")
        from . import posture as PO
        self.PO = PO
        self._post = {}
        self._post_cfg = None                 # plan["posture"] of the plan being run (project robot.posture)
        self._pk = 0

    LINKS = ("link2", "link4", "link6", "end_link")      # + gripper centre: primitives.Arm.link_points

    def posture(self, side: str):
        """posture.Posture of one arm (None when the check is off)"""
        pr = self.PO.plan_rules(self._post_cfg, getattr(self.card, "robot_id", None) or self.card.urdf)
        if pr is None:
            return None
        if side not in self._post:
            self._post[side] = self.PO.Posture(self.card.urdf, side, self.body_state, pr)
        return self._post[side]

    def _side_of(self, T) -> str:
        return next((s for s, (t, _) in self._trackers.items() if t is T), self.side)

    def posture_ok(self, T, Q, ends_up=None, prev=None):
        """rows: full-chain Q (N, n) hold the posture criteria (and no jump from prev); counts posture-only kills"""
        np = self.np
        pa = self.posture(self._side_of(T))
        if pa is None or not len(Q):
            return np.ones(len(Q), bool)
        A = Q[:, T.arm_idx]
        ok = pa.ok(A, ends_up)
        if prev is not None:
            ok &= self.PO.jump_ok(prev[:, T.arm_idx], A, pa.R)
        return ok

    def posture_cost(self, *Qs):
        """rows: rules.POSTURE_BRANCH_W x soft penalty summed over the given arm postures (N, 7) (primitives.Arm.posture_cost)"""
        from . import rules
        pa = self.posture(self.side)
        if pa is None:
            return 0.0
        return rules.POSTURE_BRANCH_W * sum(pa.soft_penalty(q) for q in Qs)

    def link_points(self, side: str, Qa):
        """(N, 5, 3) base_link points of shoulder, elbow, wrist, flange, gripper centre for arm joints Qa (N, 7)"""
        np = self.np
        T, _ = self.tracker(side)
        ch = T.ch
        frames, _ = ch.fk_frames(T.full(Qa))
        out = []
        for l in ["arm_%s_%s" % (side[0], k) for k in self.LINKS]:
            i, Tf = ch.link_frame_index(l)
            out.append((frames[:, i] @ Tf)[:, :3, 3])
        out.append((frames[:, -1] @ ch.T_post_link)[:, :3, 3])
        return np.stack(out, 1)

    def _idle_links(self):
        _, h = self.tracker(self.idle)
        return self.link_points(self.idle, h[None])[0]

    def drive_check(self, stance, step, q=None, holding=False):
        """sweep one navigate step: base box + idle arm (+ the planning arm at q when empty-handed; while holding,
        the planning arm and the object are the carry selection's job). -> failure dict or None"""
        if self.scene is None or not step.get("path"):
            return None
        PR = self.PR
        links = [self._idle_links()] + ([] if holding else [self.link_points(self.side, q[None])[0]])
        pts, rad = PR.drive_envelope(links)
        poses = PR.drive_poses(stance, [step], start=True)
        cl, k = PR.sweep_clearance(pts, rad, poses, scene=self.scene, cap=self.drive_clear + 0.05)
        self.drives.append({"site": step.get("site"), "holding": holding, "clearance": round(cl, 3)})
        if cl < self.drive_clear:
            return {"ok": False, "kind": "drive", "site": step.get("site"), "holding": holding, "drives": self.drives,
                    "error": f"drive to {step.get('site')} ({'holding' if holding else 'empty'}): base / arms "
                             f"{cl:.3f} m from the scene < {self.drive_clear} at base {[round(v, 2) for v in poses[k]]}"}
        return None

    def tracker(self, side: str):
        """(PoseTracker, home arm joints) of one arm: waist pinned, joint margin, elbow keep-out of that side"""
        if side not in self._trackers:
            PR, kin = self.PR, self.kin
            a = kin.arm_ik_from_card(self.card, next(x.name for x in self.card.arms if x.name.lower().startswith(side[0])))
            ch = a.chain
            body = {n: float(self.body_state[int(n.split("body_joint")[1]) - 1]) for n in ch.names if "body_joint" in n}
            link = "arm_%s_link4" % side[0]
            ko = (link, 1, None, -PR.ELBOW_ABS_Y_MIN) if side == "right" else (link, 1, PR.ELBOW_ABS_Y_MIN, None)
            T = kin.PoseTracker(ch, a.arm_joints, body, margin=PR.JOINT_MARGIN, keepout=[ko])
            self._trackers[side] = (T, self.init_arm[7:14] if side == "right" else self.init_arm[0:7])
        return self._trackers[side]

    # ------------------------------------------------------------------ seed library (layout.ik_seed_lib)
    def seed_tree(self, side: str):
        """(library configurations (m, chain.n), cKDTree of their pose features) of one arm - built once per process
        (~1 s for SEED_LIB_N rows); build it before a worker pool forks and the children share it copy-on-write"""
        if side not in self._seed_libs:
            from scipy.spatial import cKDTree
            from .irm import _library
            T, _ = self.tracker(side)
            Q, f = _library(T, SEED_LIB_N, self.np.random.default_rng(0))
            self._seed_libs[side] = (Q, cKDTree(f))
        return self._seed_libs[side]

    def lib_seeds(self, side, G, R, k: int):
        """nearest library configurations as IK seeds for the targets (G (n,3), R (n,3,3)) of one arm.
        -> (Q0 (m, chain.n) full chain rows, tid (m,) target of each row, reach (n,) bool, d0 (n,) nearest feature
        distance). reach is the free unreachable-target gate: no library configuration within seed_gate of the
        target pose means the arm cannot be there at all, so its rows are dropped before the IK runs."""
        np = self.np
        Q, tree = self.seed_tree(side)
        feat = np.concatenate([np.asarray(G, float), 0.15 * R[:, :, 2], 0.15 * R[:, :, 0]], 1)
        d, nn = tree.query(feat, k=k)
        d = np.atleast_2d(d.reshape(len(feat), -1))
        nn = np.atleast_2d(nn.reshape(len(feat), -1))
        d0 = d[:, 0]
        reach = d0 <= self.seed_gate if self.seed_gate > 0 else np.ones(len(d0), bool)
        self.seed_stats["targets"] += len(feat)
        self.seed_stats["gated"] += int((~reach).sum())
        tid = np.repeat(np.nonzero(reach)[0], k)
        Q0 = Q[nn[reach].reshape(-1)] if reach.any() else np.zeros((0, Q.shape[1]))
        self.seed_stats["rows"] += len(Q0)
        return Q0, tid, reach, d0

    def _calib(self, cands, cid, alive):
        """BMKGEN_SEED_CALIB=<file>: one json line per grasp candidate with its nearest library distance and whether
        the planner's own random seeds found a branch there - the data the seed gate is set from"""
        np = self.np
        try:
            G = np.asarray([c[0] for c in cands], float)
            R = np.asarray([c[1].as_matrix() for c in cands], float)
            _, _, _, d0 = self.lib_seeds(self.side, G, R, 1)
            ok = np.zeros(len(cands), bool)
            for r in np.nonzero(alive)[0]:
                ok[cid[r]] = True
            with open(SEED_CALIB, "a") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                for i in range(len(cands)):
                    fh.write(json.dumps({"d0": round(float(d0[i]), 5), "ok": bool(ok[i])}) + "\n")
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ batched marching
    def march(self, Q, alive, p0, p1, R, step=0.02, T=None, slack=0.0):
        """rows march p0 -> p1 (N,3) at fixed orientation R (N,3,3); a row dies on IK failure / limit / elbow
        (slack: elbow keep-out slack in m, see fix_slack)"""
        np = self.np
        T = T or self.T
        d = np.linalg.norm(p1 - p0, axis=1)
        n = max(1, int(np.ceil((d[alive].max() if alive.any() else 0.0) / step)))
        Q = Q.copy()
        pa = self.posture(self._side_of(T))
        up = np.broadcast_to(np.maximum(pa.up_of_base(p0), pa.up_of_base(p1)), (len(Q),)) if pa is not None else None
        for k in range(1, n + 1):
            idx = np.nonzero(alive)[0]
            if idx.size == 0:
                break
            p = p0[idx] + (p1[idx] - p0[idx]) * (k / n)
            Qn, conv = T.solve(p, R[idx], Q[idx])
            good = conv & T.ok(Qn, slack=slack)
            if pa is not None:
                pg = self.posture_ok(T, Qn, up[idx], prev=Q[idx])
                self._pk += int((good & ~pg).sum())
                good &= pg
            Q[idx[good]] = Qn[good]
            alive[idx[~good]] = False
        return Q, alive

    def chain_pts(self, Q, alive, pts, R, T=None):
        for p0, p1 in zip(pts[:-1], pts[1:]):
            Q, alive = self.march(Q, alive, p0, p1, R, T=T)
        return Q, alive

    def _rrt_pick(self, gstep, stance0, q0, Qpre, cost):
        """primitives._plan_block's rescue pass: pick(alive) -> mask of the rows, in cost order, whose approach
        q0 -> pre-grasp has a searched joint path (bmkgen/jrrt.py) under the same frame checks (elbow keep-out 5 cm
        slack, posture, open gripper vs the object / its container, wrist vs the scene); searches stop at the first
        success or after jrrt.MAX_ROWS searches (eager: all rows of the budget, for the lazy carry path)"""
        np, PR, T = self.np, self.PR, self.T
        from . import jrrt, rules
        keep, ckeep = PR.object_keepout(gstep, stance0), PR.container_keepout(gstep, stance0)
        pa = self.posture(self.side)
        thr = rules.APPROACH_AXIS_SCENE_CLEAR_M
        lo = T.lo[T.arm_idx] + T.margin
        hi = T.hi[T.arm_idx] - T.margin

        def found(r) -> bool:
            qp = Qpre[r, T.arm_idx]
            up = np.maximum(pa.hand_up(q0[None])[0], pa.hand_up(qp[None])[0]) if pa is not None else None

            def frames_ok(F7):
                if np.any(T.keepout_values(T.full(F7)) < -0.05):
                    return False
                if pa is not None and not pa.ok(F7, up).all():
                    return False
                L = list(self.link_points(self.side, F7))
                if max(PR.approach_object_intrusion(L, keep), PR.approach_object_intrusion(L, ckeep)) > 0:
                    return False
                if self.scene is not None and PR.approach_clearance(L, stance0, scene=self.scene, cap=thr + 0.05) < thr:
                    return False
                return True

            return jrrt.plan(q0, qp, lo, hi, frames_ok) is not None

        def pick(alive, eager=False):
            m = np.zeros(len(alive), bool)
            n = 0
            for r in np.argsort(cost, kind="stable"):
                if n >= jrrt.MAX_ROWS:
                    break
                if not (np.isfinite(cost[r]) and alive[r]):
                    continue
                n += 1
                if found(r):
                    m[r] = True
                    self._rrt_n = getattr(self, "_rrt_n", 0) + 1
                    if not eager:
                        break
            return m

        return pick

    def _hover_routes(self, gstep, stance0, q0, Qpre, alive, idx, appr, PRE, R):
        """primitives._approach_route for the rows idx: rows whose joint-space approach (appr: list of (len(idx), 7))
        puts the open gripper into the target object get the hover route (APPROACH_HOVER_M above the pre-grasp,
        joint-space there, vertical down) or die when no hover height works. -> {row: link points (n, 5, 3) of the
        route} for the rows that use one (the scene check sweeps those instead of the joint path)"""
        np, PR, T = self.np, self.PR, self.T
        from . import rules
        keep = PR.object_keepout(gstep, stance0)
        ckeep = PR.container_keepout(gstep, stance0)       # the container the target rests in (joint-space parts only)
        out = {}
        live = np.nonzero(alive[idx])[0]
        if (keep is None and ckeep is None) or not live.size:
            return out
        L = np.stack([self.link_points(self.side, qa[live]) for qa in appr], 1)
        bad = [idx[j] for k, j in enumerate(live)
               if max(PR.approach_object_intrusion(L[k], keep), PR.approach_object_intrusion(L[k], ckeep)) > 0]
        todo = set(bad)
        pa = self.posture(self.side)
        for h in rules.APPROACH_HOVER_M:
            if not todo:
                break
            rows = np.array(sorted(todo))
            al = np.zeros(len(Qpre), bool)
            al[rows] = True
            Qh, al = self.march(Qpre, al, PRE, PRE + np.array([0.0, 0.0, h]), R)
            for r_ in rows[al[rows]]:
                qb = Qh[r_, T.arm_idx]
                n = max(1, int(np.ceil(np.abs(qb - q0).max() / 0.06)))
                qs = np.stack([q0 + (qb - q0) * (k / n) for k in range(1, n + 1)])
                if np.any(T.keepout_values(T.full(qs)) < -0.05):
                    continue
                if pa is not None and not pa.ok(qs, float(pa.hand_up(np.stack([q0, qb])).max())).all():
                    continue                                  # primitives.Arm.interp posture check
                Lq = self.link_points(self.side, qs)
                Lr = np.concatenate([Lq, self.link_points(self.side, Qpre[r_, T.arm_idx][None])])
                if PR.approach_object_intrusion(Lr, keep) <= 0 and PR.approach_object_intrusion(Lq, ckeep) <= 0:
                    out[int(r_)] = Lr
                    todo.discard(r_)
        for r_ in todo:
            alive[r_] = False
        return out

    def interp_ok(self, T, qa, qb, slack=0.05, max_dq=0.06):
        """rows: joint interpolation qa -> qb (N,7) keeps the elbow keep-out within `slack` (Arm.interp)"""
        np = self.np
        n = max(1, int(np.ceil(np.abs(qb - qa).max() / max_dq))) if len(qa) else 1
        ok = np.ones(len(qa), bool)
        for k in range(1, n + 1):
            ok &= np.all(T.keepout_values(T.full(qa + (qb - qa) * (k / n))) >= -slack, axis=1)
        return ok

    def fix_slack(self) -> float:
        """elbow keep-out slack (m) for the host replicas of push / cloth: primitives.Arm.solve pushes an elbow up to
        ELBOW_FIX_MAX_M inside the keep-out back out through the null space (elbow_fix), the host IK cannot (12-10
        audit: without it 20 of 33 fold plans that ran ok in s8 failed the host check)"""
        return float(getattr(self.PR, "ELBOW_FIX_MAX_M", 0.0))

    def _slerp_march(self, T, Q, alive, p0, p1, R0, R1, step=0.02, deg=6.0, slack=0.0):
        """rows march p0 -> p1 (N,3) while the hand turns R0 -> R1 (N,3,3), like primitives.Arm.march with R0"""
        np = self.np
        from scipy.spatial.transform import Rotation as Rot
        ang = np.degrees((Rot.from_matrix(R1) * Rot.from_matrix(R0).inv()).magnitude())
        d = np.linalg.norm(p1 - p0, axis=1)
        n = max(1, int(np.ceil(d[alive].max() / step)) if alive.any() else 1,
                int(np.ceil(ang[alive].max() / deg)) if alive.any() else 1)
        rv = (Rot.from_matrix(R1) * Rot.from_matrix(R0).inv()).as_rotvec()
        Q = Q.copy()
        for k in range(1, n + 1):
            idx = np.nonzero(alive)[0]
            if idx.size == 0:
                break
            p = p0[idx] + (p1[idx] - p0[idx]) * (k / n)
            Rk = (Rot.from_rotvec(rv[idx] * (k / n)) * Rot.from_matrix(R0[idx])).as_matrix()
            Qn, conv = T.solve(p, Rk, Q[idx])
            good = conv & T.ok(Qn, slack=slack)
            Q[idx[good]] = Qn[good]
            alive[idx[~good]] = False
        return Q, alive

    def door_push(self, s, stance, q0) -> dict:
        """primitives._plan_door_push on the host: top-down closed hand at the sweep start, joint-space approach, the
        door arc (hand turning about the vertical, PUSH_TWIST_DEG), back-off and lift"""
        np, PR, T = self.np, self.PR, self.T
        from scipy.spatial.transform import Rotation as Rot
        last = {"ok": False, "error": f"door push {s['to']}: no height works", "kind": "ik"}
        for dz in getattr(PR, "DOOR_PUSH_DZ", (0.0,)):
            r = self._door_push_at(s, stance, q0, dz)
            if r["ok"]:
                return r
            last = r
        return last

    def _door_push_at(self, s, stance, q0, dz) -> dict:
        np, PR, T = self.np, self.PR, self.T
        from scipy.spatial.transform import Rotation as Rot
        try:
            pre, pts, back, post, _arc = PR.door_push_points(s, stance, dz)
        except PR.PlanError as e:
            return {"ok": False, "error": str(e)[:300], "kind": "ik"}
        pts = [np.asarray(v, float) for v in pts]
        cands = [(pts[0], PR.frame([0, 0, -1.0], [float(x[0]), float(x[1]), 0.0]), np.asarray(pre, float))
                 for x in PR.door_push_dirs(pts)]
        Qg, Qpre, alive, cid, G, R = self.branches(T, cands, q0, self.n_seeds)
        idx = np.nonzero(alive)[0]
        if idx.size:
            alive[idx] &= self.interp_ok(T, np.repeat(np.asarray(q0, float)[None], idx.size, 0), Qpre[idx][:, T.arm_idx])
        if not alive.any():
            return {"ok": False, "error": f"door push {s['to']}: no IK branch at the sweep start", "kind": "ik"}
        N = len(Qg)
        for tw in PR.PUSH_TWIST_DEG:
            R1 = np.einsum("ij,njk->nik", Rot.from_euler("z", tw, degrees=True).as_matrix(), R)
            Qm, al = Qg, alive.copy()
            for k in range(1, len(pts)):
                A, B = np.repeat(pts[k - 1][None], N, 0), np.repeat(pts[k][None], N, 0)
                if k == 1:
                    Qm, al = self._slerp_march(T, Qm, al, A, B, R, R1, slack=self.fix_slack())
                else:
                    Qm, al = self.march(Qm, al, A, B, R1, T=T, slack=self.fix_slack())
                if not al.any():
                    break
            if not al.any():
                continue
            for A_, B_ in ((pts[-1], np.asarray(back, float)), (np.asarray(back, float), np.asarray(post, float))):
                Qm, al = self.march(Qm, al, np.repeat(A_[None], N, 0), np.repeat(B_[None], N, 0), R1, T=T,
                                    slack=self.fix_slack())
            if al.any():
                r_ = int(np.nonzero(al)[0][0])
                return {"ok": True, "q": Qm[r_, T.arm_idx]}
        return {"ok": False, "error": f"door push {s['to']}: no IK branch for the door sweep (host)", "kind": "ik"}

    def push(self, s, stance, q0) -> dict:
        """primitives._plan_push on the host: top-down closed hand, finger axis along / against / across the push,
        branches solved at the contact start and marched up to the pre point, joint-space approach (elbow slack), the
        push line with the hand turning about the vertical (PUSH_TWIST_DEG), up to the post point"""
        np, PR, T = self.np, self.PR, self.T
        from scipy.spatial.transform import Rotation as Rot
        try:
            pre, a0, a1p, postp = (np.asarray(v, float) for v in PR.push_points(s, stance))
        except PR.PlanError as e:
            return {"ok": False, "error": str(e)[:300], "kind": "ik"}
        d = (a1p - a0)[:2] / max(1e-9, float(np.linalg.norm((a1p - a0)[:2])))
        cands = [(a0, PR.frame([0, 0, -1.0], [float(x[0]), float(x[1]), 0.0]), pre)
                 for x in (d, -d, np.array([-d[1], d[0]]), np.array([d[1], -d[0]]))]
        Qg, Qpre, alive, cid, G, R = self.branches(T, cands, q0, self.n_seeds)
        idx = np.nonzero(alive)[0]
        if idx.size:
            alive[idx] &= self.interp_ok(T, np.repeat(np.asarray(q0, float)[None], idx.size, 0), Qpre[idx][:, T.arm_idx])
        if not alive.any():
            return {"ok": False, "error": f"push {s.get('obj')}: no IK branch at the contact start", "kind": "ik"}
        N = len(Qg)
        # s5 keeps only layouts whose overshoot line plans (room for the closed-loop stop); the executor still falls
        # back to the plain line (primitives.PUSH_OVERSHOOT_M) for layouts accepted before
        for ov in getattr(PR, "PUSH_OVERSHOOT_M", (0.0,))[:1]:
            a1, post = a1p + np.r_[d * ov, 0.0], postp + np.r_[d * ov, 0.0]
            A0, A1, PO = (np.repeat(v[None], N, 0) for v in (a0, a1, post))
            for tw in PR.PUSH_TWIST_DEG:
                R1 = np.einsum("ij,njk->nik", Rot.from_euler("z", tw, degrees=True).as_matrix(), R)
                Qm, al = self._slerp_march(T, Qg, alive.copy(), A0, A1, R, R1, slack=self.fix_slack())
                Qu, al = self.march(Qm, al, A1, PO, R1, T=T, slack=self.fix_slack())
                if al.any():
                    r_ = int(np.nonzero(al)[0][0])
                    return {"ok": True, "q": Qu[r_, T.arm_idx]}
        return {"ok": False, "error": f"push {s.get('obj')}: no IK branch for the push line (host, twists "
                                      f"{list(PR.PUSH_TWIST_DEG)})", "kind": "ik"}


    def _push_line(self, T, pre, a0, a1, post, q0) -> dict:
        """branches at the contact start marched up to the pre point, joint-space approach, the push line with the
        hand free to turn about the vertical (PUSH_TWIST_DEG), up to the post point (the body of self.push)"""
        np, PR = self.np, self.PR
        from scipy.spatial.transform import Rotation as Rot
        d = (a1 - a0)[:2] / max(1e-9, float(np.linalg.norm((a1 - a0)[:2])))
        cands = [(a0, PR.frame([0, 0, -1.0], [float(x[0]), float(x[1]), 0.0]), pre)
                 for x in (d, -d, np.array([-d[1], d[0]]), np.array([d[1], -d[0]]))]
        Qg, Qpre, alive, cid, G, R = self.branches(T, cands, q0, self.n_seeds)
        idx = np.nonzero(alive)[0]
        if idx.size:
            alive[idx] &= self.interp_ok(T, np.repeat(np.asarray(q0, float)[None], idx.size, 0), Qpre[idx][:, T.arm_idx])
        if not alive.any():
            return {"ok": False, "error": "no IK branch at the contact start", "kind": "ik"}
        N = len(Qg)
        A0, A1, PO = (np.repeat(v[None], N, 0) for v in (a0, a1, post))
        for tw in PR.PUSH_TWIST_DEG:
            R1 = np.einsum("ij,njk->nik", Rot.from_euler("z", tw, degrees=True).as_matrix(), R)
            Qm, al = self._slerp_march(T, Qg, alive.copy(), A0, A1, R, R1, slack=self.fix_slack())
            Qu, al = self.march(Qm, al, A1, PO, R1, T=T, slack=self.fix_slack())
            if al.any():
                r_ = int(np.nonzero(al)[0][0])
                return {"ok": True, "q": Qu[r_, T.arm_idx]}
        return {"ok": False, "error": f"no IK branch for the push line (host, twists {list(PR.PUSH_TWIST_DEG)})",
                "kind": "ik"}

    def push_pose(self, s, stance, q0) -> dict:
        """primitives._plan_push_pose on the host: the stroke sequence of the pusher-slider model
        (bmkgen/pushing.py) from the planned pose, every stroke planned like self.push. The executor re-plans its
        strokes from the measured pose, so this only answers "can this layout be pushed into pose at all"."""
        import math
        np, PR = self.np, self.PR
        spec = PR.push_pose_spec(s, stance)
        pose, q = list(spec["nominal"]), np.asarray(q0, float)
        for k in range(int(s.get("max_strokes") or PR.PUSH_POSE_BUDGET)):
            if PR.push_pose_done(spec, pose):
                return {"ok": True, "q": q}
            opts = PR.stroke_options(spec, pose)
            if not opts:
                dp, dth = PR.push_pose_err(spec, pose)
                return {"ok": False, "kind": "ik",
                        "error": f"push_pose {s.get('obj')}: stroke {k}: no stroke gets closer "
                                 f"({dp * 100:.1f} cm, {math.degrees(dth):.0f} deg off)"}
            got = None
            for q0 in (q, self.home.copy()):   # as the executor: from here, else from the home posture
                for st_ in opts:               # ... the best stroke the arm can actually run
                    pts = [np.asarray(v, float) for v in PR.stroke_points(spec, st_)]
                    r = self._push_line(self.T, pts[0], pts[1], pts[2], pts[3], q0)
                    if r["ok"]:
                        got = (r, st_)
                        break
                if got is not None:
                    break
            if got is None:
                return {"ok": False, "kind": "ik",
                        "error": f"push_pose {s.get('obj')}: stroke {k}: none of the {len(opts)} options has an "
                                 f"IK branch ({r['error']})"}
            r, st_ = got
            q, pose = r["q"], list(st_["pose_after"])
        dp, dth = PR.push_pose_err(spec, pose)
        return {"ok": False, "kind": "ik",
                "error": f"push_pose {s.get('obj')}: {dp * 100:.1f} cm / {math.degrees(dth):.0f} deg left after "
                         f"the stroke budget"}
    def cloth_fold(self, s, stance, q0) -> dict:
        """primitives._plan_cloth (fold) on the host: per hand a top-down branch (finger yaw in CLOTH_YAWS) solved at
        the first phase point, joint-space approach (elbow slack), straight lines through every phase point; a hand
        that cannot keep its yaw on a segment may turn to another CLOTH_YAWS yaw (as the executor does)"""
        np, PR = self.np, self.PR
        mode = s.get("mode")
        try:
            phases = s["phases"] if s.get("phases") else PR.cloth_fold_phases(s, stance)   # = primitives._plan_cloth
        except PR.PlanError as e:
            return {"ok": False, "error": str(e)[:300], "kind": "ik"}
        rng = np.random.default_rng(0)
        q_out = np.asarray(q0, float)
        for sd in s["hands"]:
            T, home = self.tracker(sd)
            qa0 = np.asarray(home, float)
            P = [np.asarray(PR._yaw_to_base(stance, ph["pts"][sd]), float) for ph in phases]
            Rs = [PR.frame([0, 0, -1], [np.cos(np.radians(y)), np.sin(np.radians(y)), 0]).as_matrix() for y in PR.CLOTH_YAWS]
            lo, hi = T.lo[T.arm_idx], T.hi[T.arm_idx]
            n = max(1, self.n_seeds // 2)
            seeds = rng.uniform(lo, hi, (n * len(Rs), len(lo)))
            R = np.concatenate([np.repeat(Rr[None], n, 0) for Rr in Rs])
            sk = self.fix_slack()
            Q, conv = T.solve(np.repeat(P[0][None], len(R), 0), R, T.full(seeds))
            alive = conv & T.ok(Q, slack=sk)
            idx = np.nonzero(alive)[0]
            if idx.size:
                alive[idx] &= self.interp_ok(T, np.repeat(qa0[None], idx.size, 0), Q[idx][:, T.arm_idx])
            if not alive.any():
                return {"ok": False, "error": f"cloth {mode}: {sd} hand cannot reach {np.round(P[0], 3).tolist()} "
                                              f"top-down (host)", "kind": "ik"}
            for a, b in zip(P[:-1], P[1:]):
                A, B = np.repeat(a[None], len(Q), 0), np.repeat(b[None], len(Q), 0)
                Qn, al = self.march(Q, alive.copy(), A, B, R, T=T, slack=sk)
                for Rr in Rs:                         # rows that lost the segment: another finger yaw
                    left = alive & ~al
                    if not left.any():
                        break
                    R2 = R.copy()
                    R2[left] = Rr
                    Qt, at = self._slerp_march(T, Q, left.copy(), A, B, R, R2, slack=sk)
                    Qn[at], R[at], al = Qt[at], R2[at], al | at
                Q, alive = Qn, al
                if not alive.any():
                    return {"ok": False, "error": f"cloth {mode}: no {sd}-hand branch through the phases (host)",
                            "kind": "ik"}
        return {"ok": True, "q": q_out}

    def side_ok(self, side, qa, qb, max_dq=0.06, stride=2):
        """rows: the joint interpolation qa -> qb (N, 7) of a two-arm plan keeps wrist / flange / gripper centre on the
        arm's own side (primitives.side_violation, same interpolation as Arm.interp)"""
        np, PR = self.np, self.PR
        n = max(1, int(np.ceil(np.abs(qb - qa).max() / max_dq))) if len(qa) else 1
        ks = list(range(1, n + 1))[::stride] + [n]
        sgn = 1.0 if side == "left" else -1.0
        ok = np.ones(len(qa), bool)
        for k in ks:
            L = self.link_points(side, qa + (qb - qa) * (k / n))
            ok &= np.all(PR.SIDE_MARGIN_M - sgn * L[:, 2:, 1] <= 0.0, axis=1)
        return ok

    def box_clear(self, side, qa, qb, step, stance, max_dq=0.06, stride=2):
        """rows: the joint interpolation qa -> qb (N, 7) keeps wrist / fingers out of the grasp2 box
        (primitives.bim_box_intrusion, same sampling as _plan_bimanual)"""
        np, PR = self.np, self.PR
        n = max(1, int(np.ceil(np.abs(qb - qa).max() / max_dq))) if len(qa) else 1
        ok = np.ones(len(qa), bool)
        for k in list(range(1, n + 1))[::stride] + [n]:
            ok &= PR.bim_box_intrusion(self.link_points(side, qa + (qb - qa) * (k / n)), step, stance) <= 0.0
        return ok

    def _branch_rows(self, cands, T=None, side=None, n_seeds=None):
        """IK rows of the grasp candidates [(g, Rc, pre)]: (G, R, PRE, cid, Q0), one row per (candidate, seed).
        Seeds are n_seeds uniform random configurations per candidate (the planner's Arm.branches) or, with
        layout.ik_seed_lib = k, the k nearest configurations of the arm's FK library - which also gates out the
        candidates no library configuration comes near (G is None when that leaves nothing)."""
        np = self.np
        T = T or self.T
        side = side or self._side_of(T)
        n_seeds = self.n_seeds if n_seeds is None else n_seeds
        Gc = np.asarray([c[0] for c in cands], float)
        Rc = np.asarray([c[1].as_matrix() for c in cands], float)
        Pc = np.asarray([c[2] for c in cands], float)
        rng = np.random.default_rng(0)
        lo, hi = T.lo[T.arm_idx], T.hi[T.arm_idx]
        if self.seed_lib:
            Q0, tid, reach, _ = self.lib_seeds(side, Gc, Rc, self.seed_lib)
            if self.seed_rand:             # a few uniform random seeds as well, for branches the library misses
                r = self.seed_rand
                keep = np.nonzero(reach)[0]
                rid = np.repeat(keep, r)
                QR = T.full(np.tile(rng.uniform(lo, hi, (r, len(lo))), (len(keep), 1)))
                self.seed_stats["rows_random"] += len(rid)
                tid, Q0 = np.concatenate([tid, rid]), np.concatenate([Q0, QR])
            if not len(Q0):
                return None, None, None, None, None
            return Gc[tid], Rc[tid], Pc[tid], tid, Q0
        seeds = rng.uniform(lo, hi, (n_seeds, len(lo)))
        cid = np.repeat(np.arange(len(cands)), n_seeds)
        self.seed_stats["rows_random"] += len(cid)
        return Gc[cid], Rc[cid], Pc[cid], cid, T.full(np.tile(seeds, (len(cands), 1)))

    def branches(self, T, cands, q0, n_seeds):
        """Arm.branches for every candidate (g, Rc, pre) at once: rng-0 seeds, solve at g, ok, dedupe, march g->pre.
        returns Qg (at g), Qpre, alive, cid, G, R"""
        np = self.np
        G, R, PRE, cid, Q0 = self._branch_rows(cands, T=T, n_seeds=n_seeds)
        if G is None:                      # every candidate outside the arm's workspace (seed gate)
            z = np.zeros((0, T.ch.n))
            return z, z, np.zeros(0, bool), np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 3, 3))
        Q, conv = T.solve(G, R, Q0)
        alive = conv & T.ok(Q)
        seen = set()
        for r in np.nonzero(alive)[0]:
            key = (cid[r],) + tuple(np.round(Q[r, T.arm_idx], 1))
            if key in seen:
                alive[r] = False
            seen.add(key)
        Qpre, alive = self.march(Q, alive, G, PRE, R, T=T)
        return Q, Qpre, alive, cid, G, R

    def cart(self, block, stance0, q0) -> dict:
        """primitives._plan_cart: each arm needs one rim branch that approaches (joint interp), descends, backs off
        along the fingers + lifts, and returns home, the joint moves on the arm's own side (side_ok); push_to moves
        the stance; both arms end at home"""
        np, PR = self.np, self.PR
        h = block[0]
        try:
            cands = PR._cart_grip_candidates(h, stance0)
        except PR.PlanError as e:
            return {"ok": False, "error": str(e)[:300], "kind": "ik"}
        for sd in ("left", "right"):
            T, home = self.tracker(sd)
            qs = q0 if sd == self.side else home
            c = [(g, Rc, pre) for g, Rc, pre, zf in cands[sd]]
            Qg, Qpre, alive, cid, G, R = self.branches(T, c, qs, 120)
            ZF = np.asarray([zf for *_, zf in cands[sd]], float)[cid]
            idx = np.nonzero(alive)[0]
            alive[idx[~self.interp_ok(T, np.repeat(qs[None], idx.size, 0), Qpre[idx][:, T.arm_idx])]] = False
            idx = np.nonzero(alive)[0]
            alive[idx[~self.side_ok(sd, np.repeat(qs[None], idx.size, 0), Qpre[idx][:, T.arm_idx])]] = False
            back = G - ZF * PR.CART_PRE_M
            Qr, alive = self.chain_pts(Qg, alive, [G, back, back + [0, 0, PR.CART_RETREAT_UP_M]], R, T=T)
            idx = np.nonzero(alive)[0]
            alive[idx[~self.interp_ok(T, Qr[idx][:, T.arm_idx], np.repeat(home[None], idx.size, 0))]] = False
            idx = np.nonzero(alive)[0]
            alive[idx[~self.side_ok(sd, Qr[idx][:, T.arm_idx], np.repeat(home[None], idx.size, 0))]] = False
            if not alive.any():
                return {"ok": False, "error": f"hold {h.get('obj')}: no {sd}-arm branch reaches the cart rim and backs off",
                        "kind": "ik"}
        stance = list(stance0)
        for s in block[1:]:
            if s["op"] == "push_to":
                if s["path"]:
                    stance = list(s["path"][-1])
            elif s["op"] == "release":
                return {"ok": True, "error": "", "stance": stance, "q": self.home.copy()}
            else:
                return {"ok": False, "error": f"primitive {s['op']} not supported while holding the cart", "kind": "unsupported"}
        return {"ok": False, "error": "hold without release", "kind": "unsupported"}

    def bimanual(self, block, stance0, q0) -> dict:
        """primitives._plan_bimanual: each arm needs one wall-rim candidate x branch that approaches (joint interp),
        descends, lifts, moves to / lowers at the release point, backs off and returns home; with a scene the strafe
        (navigate legs inside the block) sweeps base box + both arms at the lifted posture + the box itself"""
        np, PR = self.np, self.PR
        g0 = block[0]
        try:
            lift, place, stance1 = PR.bim_block_parts(block)
            cands = PR.bim_grip_candidates(g0, stance0)
        except PR.PlanError as e:
            return {"ok": False, "error": str(e)[:300], "kind": "unsupported"}
        stance1 = stance1 or list(stance0)
        n = PR.BIM_BRANCH_SEEDS
        lifted = {}
        for sd in ("left", "right"):
            T, home = self.tracker(sd)
            qs = q0 if sd == self.side else home
            c = [(g, Rc, pre) for g, Rc, pre, _ in cands[sd]]
            Qg, Qpre, alive, cid, G, R = self.branches(T, c, qs, n)
            GP = np.asarray([PR.bim_place_point(gw, g0, place, stance1, stance0) for *_, gw in cands[sd]], float)[cid]
            PRE = np.asarray([x[2] for x in c], float)[cid]
            Qh, alive = self.march(Qpre, alive, PRE, PRE + np.array([0.0, 0.0, PR.BIM_HOVER_M]), R, T=T)
            idx = np.nonzero(alive)[0]
            alive[idx[~self.interp_ok(T, np.repeat(qs[None], idx.size, 0), Qh[idx][:, T.arm_idx])]] = False
            idx = np.nonzero(alive)[0]
            alive[idx[~self.side_ok(sd, np.repeat(qs[None], idx.size, 0), Qh[idx][:, T.arm_idx])]] = False
            idx = np.nonzero(alive)[0]
            alive[idx[~self.box_clear(sd, np.repeat(qs[None], idx.size, 0), Qh[idx][:, T.arm_idx], g0, stance0)]] = False
            up = G + np.array([0.0, 0.0, lift])
            Ql, alive = self.chain_pts(Qg, alive, [G, up], R, T=T)
            PREs = PRE
            Gs = np.asarray([x[0] for x in c], float)[cid]
            back = [GP + [0.0, 0.0, PR.BIM_RETREAT_M]] if not PR.bim_squeeze(g0) else [
                GP + (PREs - Gs) / np.maximum(np.linalg.norm(PREs - Gs, axis=1, keepdims=True), 1e-9) * PR.BIM_SQUEEZE_BACK_M,
                GP + (PREs - Gs) / np.maximum(np.linalg.norm(PREs - Gs, axis=1, keepdims=True), 1e-9) * PR.BIM_SQUEEZE_BACK_M
                + [0.0, 0.0, PR.BIM_RETREAT_M]]
            Qr, alive = self.chain_pts(Ql, alive, [up, GP + [0.0, 0.0, lift], GP] + back, R, T=T)
            idx = np.nonzero(alive)[0]
            alive[idx[~self.interp_ok(T, Qr[idx][:, T.arm_idx], np.repeat(home[None], idx.size, 0))]] = False
            idx = np.nonzero(alive)[0]
            alive[idx[~self.side_ok(sd, Qr[idx][:, T.arm_idx], np.repeat(home[None], idx.size, 0))]] = False
            if not alive.any():
                return {"ok": False, "kind": "ik",
                        "error": f"grasp2 {g0.get('obj')}: no {sd}-arm branch pinches the wall, lifts, releases and backs off"}
            r = int(np.nonzero(alive)[0][0])               # first candidate in the planner's order
            lifted[sd] = (Ql[r, T.arm_idx], up[r])
        legs = [s for s in block if s["op"] == "navigate" and s.get("path")]
        if self.scene is not None and legs:
            links = [self.link_points(sd, lifted[sd][0][None])[0] for sd in ("left", "right")]
            pts, rad = PR.drive_envelope(links)
            pb = PR.bim_box_points(g0, stance0, lift)
            pts, rad = np.concatenate([pts, pb]), np.concatenate([rad, np.zeros(len(pb))])
            poses = PR.drive_poses(stance0, legs, start=True)
            cl, k = PR.sweep_clearance(pts, rad, poses, scene=self.scene, cap=self.drive_clear + 0.05)
            # the leg the worst pose lies on (s5 re-plans that leg's yaw profile; the last leg was blamed for a
            # collision on the via leg, 12-04 bc4)
            site = legs[-1].get("site")
            for i in range(len(legs) - 1):
                if k < len(PR.drive_poses(stance0, legs[:i + 1], start=True)):
                    site = legs[i].get("site")
                    break
            self.drives.append({"site": site, "holding": True, "clearance": round(cl, 3)})
            if cl < self.drive_clear:
                return {"ok": False, "kind": "drive", "site": site, "holding": True, "drives": self.drives,
                        "error": f"bimanual strafe: base / arms / box {cl:.3f} m from the scene < {self.drive_clear} "
                                 f"at base {[round(v, 2) for v in poses[k]]}"}
        return {"ok": True, "error": "", "stance": stance1, "q": self.home.copy()}

    # ------------------------------------------------------------------ plan
    def run(self, plan) -> dict:
        """-> {"ok": bool, "error": str}; mirrors primitives.expand step by step"""
        np = self.np
        if plan.get("posture") != self._post_cfg:      # project posture config changed: rebuild the arm models
            self._post_cfg, self._post = plan.get("posture"), {}
        if plan.get("error"):
            return {"ok": False, "error": plan["error"], "kind": "build"}
        for T, _ in self._trackers.values():          # same retry perturbations for every plan (deterministic)
            T.rng = np.random.default_rng(0)
        steps = plan["steps"]
        stance = list(plan["start"])
        q = self.home.copy()
        self.drives = []
        i = 0
        while i < len(steps):
            s = steps[i]
            if s["op"] == "answer":
                i += 1
                continue
            if s["op"] == "push_pose":           # NPH push to a pose: the model's strokes, each one's IK (12-11)
                r = self.push_pose(s, stance, q)
                if not r["ok"]:
                    return r
                q = r["q"]
                i += 1
                continue
            if s["op"] == "door_push":
                # arm home before and after (primitives.expand): a joint move from the door / cavity posture swept
                # the arm through the open door (12-10 BMK-1 sim)
                r = self.door_push(s, stance, self.home.copy())
                if not r["ok"]:
                    return r
                q = self.home.copy()
                i += 1
                continue
            if s["op"] in ("push", "cloth"):
                # 12-10: these were left to the genie verify alone (2 layouts a round, 3 rounds): push / fold tasks
                # with a low feasible share ran out of rounds and kept unverified layouts (sr33 FRC-2, DFM-2).
                # 12-14: cloth steps with their own phases (cloth_carry: in / cover) too. They fell through to
                # "unsupported", which s5 keeps, so only the genie verify judged them: 841 verify rounds, 13.5 h on
                # the devboxes for dt_cloth_in / dt_pants (12-10..13), 88% of the plans "no arm branch through the phases"
                r = self.push(s, stance, q) if s["op"] == "push" else self.cloth_fold(s, stance, q)
                if not r["ok"]:
                    return r
                q = r["q"]
                i += 1
                continue
            if s["op"] == "navigate":
                bad = self.drive_check(stance, s, q)
                if bad:
                    return bad
                stance = list(s["path"][-1])
                i += 1
                continue
            if s["op"] == "grasp2":
                j = next((k for k in range(i + 1, len(steps)) if steps[k]["op"] == "release2"), len(steps) - 1)
                r = self.bimanual(steps[i:j + 1], stance, q)
                if not r["ok"]:
                    return r
                stance, q = r["stance"], r["q"]
                i = j + 1
                continue
            if s["op"] in ("grasp", "grasp_handle", "hold"):
                j = next((k for k in range(i + 1, len(steps)) if steps[k]["op"] == "release"), len(steps) - 1)
                cart = s["op"] == "hold" and hasattr(self.PR, "_plan_cart")
                r = self.cart(steps[i:j + 1], stance, q) if cart else self.block(steps[i:j + 1], stance, q)
                if not r["ok"]:
                    return r
                stance, q = r["stance"], r["q"]
                if s["op"] == "grasp_handle" and j + 1 < len(steps):     # primitives.expand: arm home after a door
                    q = self.home.copy()
                i = j + 1
                continue
            if s["op"] == "retreat":
                Q = self.T.full(q)
                F = self.T.fk(Q)
                p = F[:, :3, 3]
                Q, al = self.march(Q, np.ones(1, bool), p, p + [0, 0, s["dz"]], F[:, :3, :3])
                if not al[0]:
                    return {"ok": False, "error": "retreat: IK / limits", "kind": "ik"}
                q = Q[0, self.T.arm_idx]
                i += 1
                continue
            return {"ok": False, "error": f"primitive {s['op']} outside a grasp..release block is not supported",
                    "kind": "unsupported"}
        return {"ok": True, "error": "", "drives": self.drives}

    def block(self, block, stance0, q0) -> dict:
        """grasp .. release block; an IK failure where the posture filter killed branches is reported as kind
        "posture" (without the filter a branch would have gone on: the layout only allows non-human postures)"""
        self._pk = 0
        r = self._block(block, stance0, q0)
        if not r["ok"] and r.get("kind") in ("ik", "approach") and self._pk:
            r = dict(r, kind="posture", error=f"posture: {self._pk} IK rows rejected as non-human postures; "
                                              + r.get("error", ""))
        return r

    def _block(self, block, stance0, q0) -> dict:
        np, PR, T = self.np, self.PR, self.T
        from scipy.spatial.transform import Rotation as Rot
        g0 = block[0]
        self._drive_memo = {}
        if self.precheck and self.scene is not None and g0["op"] == "grasp" \
                and any(x["op"] == "navigate" for x in block):
            bad = self.lazy_precheck(block, stance0)
            if bad:
                return bad
        if g0["op"] in ("grasp_handle", "hold"):
            h = g0.get("handle") or {}
            if not h.get("pos"):
                return {"ok": False, "error": f"{g0['op']}: layout.params.handle {{pos, approach, closing}} (world) missing",
                        "kind": "unsupported"}
            gstep = dict(g0, xyz=h["pos"], yaw=0.0, round=False,
                         grasps=[{"pos": [0, 0, 0], "approach": h.get("approach", [1, 0, 0]),
                                  "closing": h.get("closing", [0, 0, 1]), "kind": "handle"}])
        else:
            gstep = g0
        cands = PR._grasp_candidates(gstep, stance0)
        # ---- branches: n_seeds random seeds per candidate (rng 0 each, as Arm.branches), or layout.ik_seed_lib
        # nearest library configurations (lib_seeds, which also drops candidates outside the arm's workspace),
        # solve at g, dedupe, ok
        G, R, PRE, cid, Q0 = self._branch_rows(cands)
        if G is None:
            return {"ok": False, "error": f"no IK branch reaches the grasp of {gstep.get('obj')} "
                                          f"(every candidate outside the arm's workspace)", "kind": "ik"}
        Q, conv = T.solve(G, R, Q0)
        alive = conv & T.ok(Q)
        if SEED_CALIB:                              # tools/ik_prof.py gate calibration (random-seed runs only)
            self._calib(cands, cid, alive)
        pg = self.posture_ok(T, Q)                  # the grasp posture itself (primitives.Arm.branches)
        self._pk += int((alive & ~pg).sum())
        alive &= pg
        cid = np.asarray(cid)
        seen = set()
        for r in np.nonzero(alive)[0]:
            key = (cid[r],) + tuple(np.round(Q[r, T.arm_idx], 1))
            if key in seen:
                alive[r] = False
            seen.add(key)
        if not alive.any():
            return {"ok": False, "error": f"no IK branch reaches the grasp of {gstep.get('obj')}", "kind": "ik"}
        Qg = Q.copy()
        Qpre, alive = self.march(Q, alive, G, PRE, R)          # path g -> pre (reversed later: approach from pre)
        if not alive.any():
            return {"ok": False, "error": f"no IK branch reaches the grasp of {gstep.get('obj')}", "kind": "ik"}
        idx = np.nonzero(alive)[0]
        cost = np.full(len(Q), np.inf)
        dq = np.abs(Qpre[idx][:, T.arm_idx] - q0[None]).max(axis=1)
        cost[idx] = dq + self.posture_cost(Qpre[idx][:, T.arm_idx], Qg[idx][:, T.arm_idx])
        pre_appr = alive.copy()                 # rows alive before the approach checks (rrt rescue candidates)
        rescue = PR.approach_rrt_on()          # primitives._plan_block's rrt rescue: see need / _rrt_pick below
        # ---- joint-space approach q0 -> pre: elbow slack 5 cm (Arm.interp, max_dq 0.06) + posture (Arm.interp)
        n = max(1, int(np.ceil(dq.max() / 0.06)))
        appr = []
        pa = self.posture(self.side)
        up = np.maximum(pa.hand_up(q0[None])[0], pa.hand_up(Qpre[idx][:, T.arm_idx])) if pa is not None else None
        for k in range(1, n + 1):
            qa = q0[None] + (Qpre[idx][:, T.arm_idx] - q0[None]) * (k / n)
            bad = np.any(T.keepout_values(T.full(qa)) < -0.05, axis=1)
            if pa is not None:
                pb = ~pa.ok(qa, up)
                self._pk += int((pb & ~bad & alive[idx]).sum())
                bad |= pb
            alive[idx[bad]] = False
            appr.append(qa)
        # ---- approach vs the target object (primitives._approach_route): a joint path whose open gripper enters the
        # object's cylinder is replaced by the hover route (joint-space above the pre-grasp, then straight down)
        hover = self._hover_routes(gstep, stance0, q0, Qpre, alive, idx, appr, PRE, R)
        if not alive.any() and not rescue:
            return {"ok": False, "kind": "approach", "error": f"approach of {gstep.get('obj')}: every grasp branch "
                    "sweeps the open gripper through the object and no hover route works"}
        if self.scene is not None:      # approach sweep vs the static scene (primitives._try_block, side reach class)
            from . import rules
            thr = rules.APPROACH_AXIS_SCENE_CLEAR_M
            live = np.nonzero(alive[idx])[0]
            if live.size:
                L = np.stack([self.link_points(self.side, qa[live]) for qa in appr], 1)     # (rows, n, 5, 3)
                for j, r_ in enumerate(live):
                    Lr = hover[idx[r_]] if idx[r_] in hover else L[j]
                    if self.PR.approach_clearance(Lr, stance0, scene=self.scene, cap=thr + 0.05) < thr:
                        alive[idx[r_]] = False
            if not alive.any() and not rescue:
                return {"ok": False, "kind": "approach", "error": f"approach of {gstep.get('obj')}: every grasp branch "
                        f"sweeps the wrist / gripper within {thr} m of the scene"}
        carrying = any(x["op"] == "navigate" for x in block) and g0["op"] == "grasp"
        # rrt rescue: rows whose straight / hover approach failed stay in; the rest of the block runs on all of
        # them and only rows that complete it get the approach search (_rrt_pick), plain rows always first
        need = (pre_appr & ~alive) if rescue else None
        if need is not None and not need.any():
            need = None
        if need is not None:
            alive = pre_appr.copy()
            pick = self._rrt_pick(gstep, stance0, q0, Qpre, cost)
        if self.scene is not None and carrying and self.lazy_carry:
            if need is not None:    # the lazy carry path picks its own row: plain rows, else the searched ones
                plain = alive & ~need
                alive = plain if plain.any() else alive & pick(alive, eager=True)
                if not alive.any():
                    return {"ok": False, "kind": "approach", "error": f"approach of {gstep.get('obj')}: no straight, "
                            "hover or searched (rrt) approach within the checks"}
            return self._block_lazy(block, g0, gstep, Qg, alive, cost, G, R, stance0, idx)
        r = self._rest(block, g0, gstep, Qg, alive, G, R, stance0, carrying)
        if r.get("fail"):
            return r["fail"]
        alive, clear_fail, Q, stance, err, best_cl = r["alive"], r["clear_fail"], r["Q"], r["stance"], r["err"], r["best_cl"]
        if need is not None:    # rows that complete the rest: plain ones first, else the cheapest with a searched approach
            plain = alive & ~need
            alive = plain if plain.any() else alive & pick(alive)
            clear_fail = clear_fail & ~need
            if not alive.any():
                err = "approach: no straight, hover or searched (rrt) approach for a branch that completes the block"
        sites = [x.get("site") for x in block if x["op"] == "navigate"]
        if self.scene is not None and carrying:
            # primitives._plan_block strict pass: branches in cost order, the first that completes wins; it gives up
            # (relaxed pass = best clearance, not accepted here) after CARRY_STRICT_BRANCHES scene-clearance failures
            from . import rules
            n_clear = 0
            for r_ in np.argsort(cost, kind="stable"):
                if not np.isfinite(cost[r_]):
                    break
                if alive[r_]:
                    return {"ok": True, "error": "", "stance": stance, "q": Q[r_, T.arm_idx].copy()}
                if clear_fail[r_]:
                    n_clear += 1
                    if n_clear >= rules.CARRY_STRICT_BRANCHES:
                        break
            if clear_fail.any():
                return {"ok": False, "kind": "carry", "sites": sites, "drives": self.drives, "error": f"carry: no grasp branch within the "
                        f"oracle's strict budget clears the scene along the drive (best {best_cl:.3f} m < "
                        f"{self.carry_clear}; {int(clear_fail.sum())} branches failed on clearance)"}
        if not alive.any():
            return {"ok": False, "error": f"{len(idx)} grasp branches, none completes the block ({err})", "kind": "ik"}
        b = int(np.argmin(np.where(alive, cost, np.inf)))
        return {"ok": True, "error": "", "stance": stance, "q": Q[b, T.arm_idx].copy()}

    # ------------------------------------------------------------------ lazy precheck (layout.plan_precheck)
    def wrist_offsets(self):
        """(gripper centre, end_link) positions in the IK tool frame. Both are rigid after the last arm joint, so the
        last arm capsule of link_points (end_link .. gripper centre) is fixed once the tool pose is known; end_link is
        None when the check at two configurations finds it is not rigid"""
        if self._wrist is None:
            np, T = self.np, self.T
            ch = T.ch
            i, Tf = ch.link_frame_index("arm_%s_end_link" % self.side[0])
            out = []
            for q in (self.home, 0.5 * (T.lo[T.arm_idx] + T.hi[T.arm_idx])):
                frames, tool = ch.fk_frames(T.full(q[None]))
                inv = np.linalg.inv(tool[0])
                out.append(((inv @ (frames[0, -1] @ ch.T_post_link))[:3, 3], (inv @ (frames[0, i] @ Tf))[:3, 3]))
            (gc, el), (gc2, el2) = out
            rigid = np.allclose(gc, gc2, atol=1e-6) and np.allclose(el, el2, atol=1e-6)
            self._wrist = (gc, el if rigid else None)
        return self._wrist

    def lazy_precheck(self, block, stance0):
        """necessary-failure tests of a carrying grasp block before any IK (lazy collision checking): a failure here
        means _block fails for every branch.
        1. carry: per grasp candidate x carry option the carry point is known without IK (primitives.carry_point of
           the grasp point), and with it the held object and the last arm capsule (end_link .. gripper centre, rigid
           in the tool frame at the grasp orientation the lift keeps). They are a subset of _rest's carry envelope,
           so their clearance along the drive bounds every branch's from above: all below CARRY_SCENE_CLEAR_M -> no
           branch survives the lift (kind carry, as _rest reports it when a branch is IK-feasible there).
        2. drive (holding): base box + idle arm at home along each navigate leg of the block = drive_check(holding)
           of _rest, computed first and memoised (_rest reuses the verdict).
        -> failure dict or None"""
        np, PR = self.np, self.PR
        g0 = block[0]
        bi = next((k for k in range(1, len(block)) if block[k]["op"] == "lift"), None)
        stance = list(stance0)
        if bi is not None and all(x["op"] == "navigate" for x in block[1:bi]):
            for x in block[1:bi]:
                if x.get("path"):
                    stance = list(x["path"][-1])
            s = block[bi]
            poses = PR.drive_poses(stance, block[bi + 1:])
            if poses:
                o = np.array(PR._yaw_to_base(stance0, g0["xyz"]))
                obj = {"size": g0.get("size", [0.05, 0.05, 0.1]), "bottom_offset": g0.get("bottom_offset", 0.05),
                       "round": g0.get("round")}
                gc, el = self.wrist_offsets()
                best = -np.inf
                for g, Rc, _pre in PR._grasp_candidates(g0, stance0):
                    g = np.asarray(g, float)
                    Rm = Rc.as_matrix()
                    off = g - o
                    for opt in PR.carry_options(s):
                        c = PR.carry_point(opt, g, s)
                        po = PR.object_points(c, dict(obj, off=off))
                        pts, rad = po, np.zeros(len(po))
                        if el is not None:
                            pa, ra = PR.arm_capsules(np.stack([c + Rm @ el, c + Rm @ gc]))
                            pts, rad = np.concatenate([po, pa]), np.concatenate([rad, ra])
                        cl, _ = PR.sweep_clearance(pts, rad, poses, scene=self.scene, cap=self.carry_clear + 0.05)
                        best = max(best, cl)
                        if best >= self.carry_clear:
                            break
                    if best >= self.carry_clear:
                        break
                if best < self.carry_clear:
                    self.precheck_stats["carry"] += 1
                    return {"ok": False, "kind": "carry", "precheck": True, "drives": self.drives,
                            "sites": [x.get("site") for x in block if x["op"] == "navigate"],
                            "error": f"carry: no grasp candidate x carry option clears the scene along the drive even "
                                     f"with the arm cut at the wrist (best {best:.3f} m < {self.carry_clear}; precheck)"}
        stance = list(stance0)
        for k, x in enumerate(block[1:], 1):
            if x["op"] == "navigate":
                if k not in self._drive_memo:
                    self._drive_memo[k] = self.drive_check(stance, x, holding=True)
                if self._drive_memo[k]:
                    self.precheck_stats["drive"] += 1
                    return dict(self._drive_memo[k], precheck=True)
            if x["op"] in ("navigate", "push_to") and x.get("path"):
                stance = list(x["path"][-1])
        self.precheck_stats["pass"] += 1
        return None

    LAZY_CHUNK = 8                 # branches per batch of the lazy strict pass
    TURN_STEPS = 6                 # lift 'turn' (lying item stood up in the hand): orientation steps at the carry pose

    def _block_lazy(self, block, g0, gstep, Qg, alive, cost, G, R, stance0, idx) -> dict:
        """the strict pass of a carrying block, evaluated LAZY_CHUNK branches at a time in cost order: the lift / carry
        clearance sweeps and the later keyframes run only for branches the oracle would actually try. The decision
        rule is the same as block(); only the IK batches differ (march step count and retry perturbations depend on
        the rows in a batch), see tools/bench_reach.py --sweep-agree"""
        from . import rules
        np, T = self.np, self.T
        order = [r for r in np.argsort(cost, kind="stable") if np.isfinite(cost[r])]
        sites = [x.get("site") for x in block if x["op"] == "navigate"]
        n_clear, n_fail_clear, best_cl, err, stance = 0, 0, -np.inf, "approach: elbow", list(stance0)
        stop = False
        for a in range(0, len(order), self.LAZY_CHUNK):
            rows = np.array(order[a:a + self.LAZY_CHUNK])
            mask = np.zeros(len(alive), bool)
            mask[rows] = alive[rows]
            if not mask.any():
                continue
            r = self._rest(block, g0, gstep, Qg, mask, G, R, stance0, True)
            if r.get("fail"):
                return r["fail"]
            best_cl, err, stance = max(best_cl, r["best_cl"]), r["err"], r["stance"]
            for row in rows:
                if r["alive"][row]:
                    return {"ok": True, "error": "", "stance": r["stance"], "q": r["Q"][row, T.arm_idx].copy()}
                if r["clear_fail"][row]:
                    n_clear += 1
                    n_fail_clear += 1
                    if n_clear >= rules.CARRY_STRICT_BRANCHES:
                        stop = True
                        break
            if stop:
                break
        if n_fail_clear:
            return {"ok": False, "kind": "carry", "sites": sites, "drives": self.drives, "error": f"carry: no grasp branch within the "
                    f"oracle's strict budget clears the scene along the drive (best {best_cl:.3f} m < "
                    f"{self.carry_clear}; {n_fail_clear} branches failed on clearance)"}
        return {"ok": False, "error": f"{len(idx)} grasp branches, none completes the block ({err})", "kind": "ik"}

    def _rest(self, block, g0, gstep, Qg, alive, G, R, stance0, carrying) -> dict:
        """keyframes after the grasp (lift / carry selection, retreat, navigate, transit, place, door arc, release) for
        the rows in `alive`; {"alive", "clear_fail", "Q", "stance", "err", "best_cl"} or {"fail": block failure}"""
        np, PR, T = self.np, self.PR, self.T
        alive = alive.copy()
        err = "approach: elbow"
        Q = Qg
        hand = G.copy()
        o = np.array(PR._yaw_to_base(stance0, gstep["xyz"]))
        off = G - o[None]
        stance = list(stance0)
        clear_fail = np.zeros(len(Q), bool)       # rows whose lift found IK-feasible carry poses, none clear
        best_cl = -np.inf
        for bi, s in enumerate(block[1:], 1):
            op = s["op"]
            if not alive.any():
                break
            if op == "lift":
                # primitives._try_block: first carry option that is IK-feasible and (with a scene and a drive ahead)
                # whose swept envelope (object + arm) clears the scene by CARRY_SCENE_CLEAR_M
                poses = PR.drive_poses(stance, block[bi + 1:]) if self.scene is not None and carrying else []
                obj = {"size": gstep.get("size", [0.05, 0.05, 0.1]), "bottom_offset": gstep.get("bottom_offset", 0.05),
                       "round": gstep.get("round")}
                todo = alive.copy()
                feas = np.zeros(len(Q), bool)
                newQ, newH = Q.copy(), hand.copy()
                for opt in PR.carry_options(s):          # same order as primitives
                    if not todo.any():
                        break
                    carry = PR.carry_point(opt, hand, s)
                    Qs, al = self.chain_pts(Q, todo.copy(), [hand, hand + [0, 0, s["dz"]], carry], R)
                    if poses:
                        ii = np.nonzero(al)[0]
                        feas[ii] = True
                        if ii.size:
                            Lr = self.link_points(self.side, Qs[ii][:, T.arm_idx])
                            for j, r in enumerate(ii):
                                pts, rad = PR.carry_envelope(None, None, carry[r], dict(obj, off=off[r]), L=Lr[j])
                                cl, _ = PR.sweep_clearance(pts, rad, poses, scene=self.scene, cap=self.carry_clear + 0.05)
                                best_cl = max(best_cl, cl)
                                if cl < self.carry_clear:
                                    al[r] = False
                    newQ[al], newH[al] = Qs[al], carry[al]
                    todo &= ~al
                clear_fail |= todo & feas
                alive &= ~todo
                Q, hand = newQ, newH
                if s.get("turn") and alive.any():       # primitives.turn_frame at the carry pose, in TURN_STEPS
                    from scipy.spatial.transform import Rotation as Rot, Slerp
                    R, off = R.copy(), off.copy()
                    for r_ in np.nonzero(alive)[0]:
                        rot = PR.turn_frame(Rot.from_matrix(R[r_]), gstep, stance, s["turn"]["roll"])
                        sl = Slerp([0.0, 1.0], Rot.concatenate([Rot.from_matrix(R[r_]), rot * Rot.from_matrix(R[r_])]))
                        q_, ok_ = Q[r_:r_ + 1], True
                        for k in range(1, self.TURN_STEPS + 1):
                            Qn, conv = T.solve(hand[r_:r_ + 1], sl([k / self.TURN_STEPS]).as_matrix(), q_)
                            if not (conv[0] and T.ok(Qn)[0]):
                                ok_ = False
                                break
                            q_ = Qn
                        if not ok_:
                            alive[r_] = False
                            continue
                        Q[r_] = q_[0]
                        R[r_] = (rot * Rot.from_matrix(R[r_])).as_matrix()
                        off[r_] = rot.apply(off[r_])
                    err = "lift/carry: upright turn IK / limits"
                err = "lift/carry: IK / limits" if not poses else \
                    f"lift/carry: IK / limits or scene clearance (best {best_cl:.3f} m < {self.carry_clear})"
            elif op == "retreat":
                Q, alive = self.chain_pts(Q, alive, [hand, hand + [0, 0, s["dz"]]], R)
                hand = hand + [0, 0, s["dz"]]
                err = "retreat: IK / limits"
            elif op in ("navigate", "push_to"):
                if op == "navigate":
                    if bi not in self._drive_memo:
                        self._drive_memo[bi] = self.drive_check(stance, s, holding=True)
                    bad = self._drive_memo[bi]
                    if bad:
                        return {"fail": bad}
                if s.get("path"):
                    stance = list(s["path"][-1])
            elif op == "transit":
                t = np.array(PR._yaw_to_base(stance, s["target"]))
                dst = np.column_stack([np.full(len(hand), t[0]), np.full(len(hand), t[1]), hand[:, 2]])
                if s.get("obj_center"):         # primitives.expand: the held item, not the hand, over the site (nest_in)
                    dst[:, :2] += off[:, :2]    # (lost in a merge 12-11..14; the oracle still applies it)
                Q, alive = self.chain_pts(Q, alive, [hand, dst], R)
                hand = dst
                err = "transit: IK / limits"
            elif op in ("place", "place_in"):
                t = np.array(PR._yaw_to_base(stance, s["target"]))
                gd = np.array([t[0], t[1], t[2] + s["bottom_offset"] + s["release_dz"]])[None] + off * [1, 1, 1]
                pts, above = PR.place_waypoints(hand, gd, s, stance)
                Q, alive = self.chain_pts(Q, alive, pts + [gd], R)
                hand = gd
                err = f"{op}: IK / limits"
            elif op in ("upright", "twist", "press_twist"):   # in-hand turn / FRC twist: checked by primitives.expand (verify_expand)
                continue
            elif op == "push":                  # held-tool push: checked by primitives.expand (verify_expand)
                continue
            elif op == "pour":
                # primitives._pour: carry -> pre-pour pose (lip above the receiver). The tilt itself (wrist roll about
                # the lip) is left to the genie expand of s5's verify / s8: only the pre-pour pose is checked here.
                lip0, dl, _, Tl = PR._pour_geom(s, gstep, stance, np.zeros(3))
                pre = (PR.pour_lip(s, Tl, dl, 0.0) - lip0)[None] + G
                up = hand.copy()
                up[:, 2] = np.maximum(hand[:, 2], pre[:, 2])
                Q, alive = self.chain_pts(Q, alive, [hand, up, pre], R)
                hand = pre
                err = "pour: pre-pour pose IK / limits"
            elif op == "follow_joint":
                Q, alive, hand = self.arc(Q, alive, hand, R, s, gstep, stance)
                err = "door arc: no orientation solves"
            elif op == "release":
                if g0["op"] == "grasp_handle" or s.get("axis") or gstep.get("preshape_w"):      # primitives: back off along the gripper axis
                    F = T.fk(Q)
                    Rn = F[:, :3, :3]
                    if g0["op"] == "grasp_handle":     # primitives: shorter back-offs off a door handle when needed
                        Q0, a0, ok = Q.copy(), alive.copy(), np.zeros(len(Q), bool)
                        for rr in self.PR.handle_retreats(s["retreat"]):
                            Qr, ar = self.march(Q0, a0 & ~ok, hand, hand - Rn[:, :, 2] * rr, Rn)
                            Q = np.where((ar & ~ok)[:, None], Qr, Q)
                            ok |= ar
                        alive = alive & ok
                    else:
                        Q, alive = self.march(Q, alive, hand, hand - Rn[:, :, 2] * s["retreat"], Rn)
                    err = "release retreat: IK / limits"
                    continue
                Q, alive = self.chain_pts(Q, alive, [hand, hand + [0, 0, s["retreat"]]], R)
                hand = hand + [0, 0, s["retreat"]]
                err = "release retreat: IK / limits"
            else:
                return {"fail": {"ok": False, "error": f"primitive {op} not supported inside a block", "kind": "unsupported"}}
        return {"alive": alive, "clear_fail": clear_fail, "Q": Q, "stance": stance, "err": err, "best_cl": best_cl}

    def arc(self, Q, alive, hand, Rc, s, gstep, stance):
        np, T = self.np, self.T
        from scipy.spatial.transform import Rotation as Rot
        h = gstep.get("handle") or {}
        d = self.PR.slide_dir_base(gstep, stance)
        if d is not None:      # drawer: straight pull; the oracle may stop past DRAWER_MIN_M, so that much must be reachable
            dist = min(float(s.get("open_m", 0.21)), float(s.get("min_m", self.PR.DRAWER_MIN_M)))
            p1 = hand + np.asarray(d, float)[None] * dist
            Q, alive = self.march(Q, alive, hand, p1, Rc)
            return Q, alive, p1
        hinge = h.get("hinge_xy")
        if hinge is None:
            alive = alive & False
            return Q, alive, hand
        hb = np.column_stack([np.array(self.PR._yaw_to_base(stance, [hinge[0], hinge[1], 0.0]))[None, :2].repeat(len(hand), 0),
                              hand[:, 2]])
        sign = float(h.get("sign", 1.0))
        od = float(s["open_deg"])
        n = max(2, int(abs(od) / 5))
        min_deg = s.get("min_deg", self.PR.DOOR_MIN_DEG)
        frac = np.ones(len(Q))
        a_end = np.full(len(Q), math.radians(sign * od))
        running = alive.copy()
        Q = Q.copy()
        Rz = lambda ang: Rot.from_euler("z", ang).as_matrix()
        gd = float(h.get("grip_d") or 0.0)                 # bar contact ahead of the gripper centre (primitives._arc)
        contact = hand + Rc[:, :, 2] * gd
        for k in range(1, n + 1):
            idx = np.nonzero(running)[0]
            if idx.size == 0:
                break
            a = math.radians(sign * od * k / n)
            p = hb[idx] + (Rz(a) @ (contact[idx] - hb[idx]).T).T
            solved = np.zeros(idx.size, bool)
            opts = [[1.0] if (self.PR.ARC_RIGID and gd) else sorted({frac[r], 0.75, 0.5, 0.25, 0.0}, key=lambda v: abs(v - frac[r])) for r in idx]
            for m in range(max(len(o) for o in opts)):
                sub = np.array([j for j in range(idx.size) if not solved[j] and m < len(opts[j])], int)
                if sub.size == 0:
                    break
                f = np.array([opts[j][m] for j in sub])
                Rt = np.array([Rz(a * fj) @ Rc[idx[j]] for j, fj in zip(sub, f)])
                Qn, conv = T.solve(p[sub] - Rt[:, :, 2] * gd, Rt, Q[idx[sub]])
                good = conv & T.ok(Qn) & (np.abs(Qn - Q[idx[sub]]).max(axis=1) < 0.5)
                Q[idx[sub[good]]] = Qn[good]
                frac[idx[sub[good]]] = f[good]
                solved[sub[good]] = True
            done = abs(od) * (k - 1) / n
            for j in np.nonzero(~solved)[0]:
                r = idx[j]
                running[r] = False
                if done >= min_deg:
                    a_end[r] = math.radians(sign * done)
                else:
                    alive[r] = False
        c, sn = np.cos(a_end), np.sin(a_end)
        d = contact - hb
        hand = hb + np.column_stack([c * d[:, 0] - sn * d[:, 1], sn * d[:, 0] + c * d[:, 1], d[:, 2]])
        if gd:
            Re = np.array([Rz(a_end[r] * frac[r]) @ Rc[r] for r in range(len(Q))])
            hand = hand - Re[:, :, 2] * gd
        return Q, alive, hand


def host_check(card, plan: dict, planner: Optional[HostPlanner] = None) -> dict:
    """expand emulation on the host; plan as primitives.build_plan returns it"""
    if plan.get("error"):
        return {"ok": False, "error": plan["error"], "kind": "build"}
    hp = planner or HostPlanner(card, plan["arm"], plan["init_state"]["body_state"], plan["init_state"]["init_arm"])
    try:
        return hp.run(plan)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"host planner {type(e).__name__}: {e}"[:300], "kind": "crash"}


# ----------------------------------------------------------------------------- container: expand
class _PlanTimeout(BaseException):
    """BaseException: the planner's own `except Exception` (per branch) must not swallow it"""


def _alarm(signum, frame):
    raise _PlanTimeout()


def posture_of_steps(plan: dict, steps: list, urdf: Optional[str] = None) -> Optional[dict]:
    """posture.check_segments over the jt trajectories of primitives.expand (both arms); None when the check is off.
    urdf: default the genie solver's (container)"""
    from . import posture as PO
    if PO.plan_rules(plan.get("posture")) is None or not plan.get("ik_cfg") or not (plan.get("init_state") or {}).get("body_state"):
        return None
    segs = PO.jt_segments([s for s in steps if isinstance(s, dict)])
    if not segs:
        return None
    try:
        if urdf is None:
            from . import primitives as PR
            urdf = str(PR._genie(plan["ik_cfg"])[0].urdf_path)
        return PO.check_segments(segs, PO.arms_for_plan(plan, urdf))
    except Exception as e:  # noqa: BLE001 - a broken check must not make a plannable layout unplannable
        print(f"[reach_check] posture check failed ({type(e).__name__}: {e})"[:300])
        return None


def _expand_one(item) -> tuple:
    import contextlib
    import io
    import signal
    key, plan = item
    t0 = time.time()
    if plan.get("error"):
        return key, {"ok": False, "error": plan["error"], "sec": 0.0}
    from . import primitives as PR
    old = signal.signal(signal.SIGALRM, _alarm) if PLAN_TIMEOUT_S else None
    if PLAN_TIMEOUT_S:
        signal.alarm(int(PLAN_TIMEOUT_S))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            steps = PR.expand(plan, log=lambda m: None)
        post = posture_of_steps(plan, steps)
        if post and not post["ok"]:
            from . import posture as PO
            return key, {"ok": False, "kind": "posture", "error": f"posture of the expanded plan: {PO.summary(post)}"[:300],
                         "sec": round(time.time() - t0, 1), "posture": post}
        return key, {"ok": True, "error": "", "sec": round(time.time() - t0, 1), "n_steps": len(steps)}
    except _PlanTimeout:
        return key, {"ok": False, "error": f"expand timeout: no plan within {PLAN_TIMEOUT_S} s", "sec": round(time.time() - t0, 1)}
    except PR.PlanError as e:
        return key, {"ok": False, "error": str(e)[:300], "sec": round(time.time() - t0, 1),
                     "kind": "posture" if "posture" in str(e) else "ik"}
    except Exception as e:  # noqa: BLE001 - any planner crash = not plannable
        return key, {"ok": False, "error": f"{type(e).__name__}: {e}"[:300], "sec": round(time.time() - t0, 1)}
    finally:
        if PLAN_TIMEOUT_S:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)


def expand_batch(items: List[dict], procs: int = EXPAND_PROCS, scene: Optional[str] = None) -> Dict[str, dict]:
    """expand in worker processes; scene: load primitives.SCENE (SceneCloud + distance field) once before forking"""
    if scene:
        from . import primitives as PR
        try:
            PR.SCENE = PR.SceneCloud.cached(scene, log=print)      # content-keyed cache (BMKGEN_SCENE_CACHE)
        except Exception as e:  # noqa: BLE001 - as oracle_server: plan without the clearance check rather than not at all
            print(f"[reach_check] scene {scene} not loaded ({type(e).__name__}: {e}); expanding without clearance")
            PR.SCENE = None
    work = []
    for it in items:
        plan = it.get("plan") or json.loads(Path(it["plan_file"]).read_text())
        work.append((it["key"], plan))
    if procs <= 1 or len(work) <= 1:
        return dict(_expand_one(w) for w in work)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(procs, len(work))) as pool:
        return dict(pool.imap_unordered(_expand_one, work))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--expand", required=True, help="json list of {key, plan | plan_file}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=EXPAND_PROCS)
    ap.add_argument("--scene", default="", help="scene USD: carry poses by clearance (as oracle_server --scene)")
    ap.add_argument("--plan-timeout", type=float, default=None, help=f"seconds per plan (default {PLAN_TIMEOUT_S:g}; 0 = none)")
    a = ap.parse_args(argv)
    if a.plan_timeout is not None:              # module global: the forked expand workers inherit it
        globals()["PLAN_TIMEOUT_S"] = a.plan_timeout
    res = expand_batch(json.loads(Path(a.expand).read_text()), a.procs, a.scene or None)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"[reach_check] {sum(v['ok'] for v in res.values())}/{len(res)} plannable")


if __name__ == "__main__":
    main()
