"""GPU batched IK + scene clearance for s5 stance checks: NVIDIA cuRobo v0.7.8 (pinned tag, the last release of the
v0.7 API; cuRobo's newer line is an API rewrite) in its own venv OUTSIDE the repo (/home/yelin/codes/venvs/curobo_bmk:
tools/run_in_isaac.sh tars and tools/p110_run.sh rsyncs the whole repo minus .venv; torch 2.8 cu128, kernels built
for sm_90 + PTX with CUDA 12.6 nvcc, JIT-compiled by the driver on the RTX 5090 / sm_120). Without torch / cuRobo / a GPU every call falls back
to the host model (kin.PoseTracker = reach_check.HostPlanner's IK), so the module imports in the main .venv too.

Robot model = the planner's (reach_check.HostPlanner / primitives.expand): one arm (rc["arm"]), chain base_link ->
gripper_*_center_link, every body joint locked at the init body_state, arm joint limits = the URDF limits genie's
HardIKFKSolver uses (G2_crsB_90D.urdf via G2_crsB_90d_wbc.json; joint 6 +-1.0123 rad) shrunk by
primitives.JOINT_MARGIN (written to a margin URDF in the cache dir), elbow keep-out |y| >= ELBOW_ABS_Y_MIN checked on
the solutions (cuRobo returns RETURN_SEEDS solutions per pose; the first that passes PoseTracker.ok wins, preferring
the largest joint-6 margin). cuRobo solves without world collision (the planner has none at the grasp either);
clearance is measured separately against the scene: arm capsules (primitives.ARM_LINK_RADIUS_M, through the joint
origins) vs the SceneCloud of the scene USD's static colliders (what oracle_server --scene / HostPlanner use), lower
bound from its voxel distance field on the GPU, exact (KD tree) below the threshold.

API
    gr  = GpuReach(card, rc, scene=SceneCloud | None, cache_dir=...)    # gr.backend: "curobo" | "host"
    r   = gr.solve(P (N,3), R (N,3,3))                  # base_link -> {"ok", "q" (N,7), "j6", "pos_err"}
    r   = gr.march(Q0 (N,7), P0, P1, R, alive)          # fixed-orientation marching (seeded, one branch per row)
    r   = gr.check(stances (S,3) [x, y, yaw_deg], P_w (K,3), R_w (K,3,3))   # every target from every stance
          -> {"reachable" (S,K), "q" (S,K,7), "clearance" (S,K), "j6" (S,K)}
    r   = gr.grasp_block(step, stance)                  # grasp candidates -> pre-grasp, lift + carry (primitives) per
          branch -> {"ok", "n_branches", "j6", "error"}  (prefilter for HostPlanner / genie expand)
    cl  = gr.sweep(pts_b, rad, poses)                   # min clearance of a base-frame envelope along base poses
CLI (from the main .venv): /home/yelin/codes/venvs/curobo_bmk/bin/python -m bmkgen.gpu_reach --solve in.json --out out.json
    in.json = {"project": yaml, "P": [[x,y,z]...], "R": [[[...]]...]} (base_link)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from . import kin, rules

CUROBO_TAG = "v0.7.8"
CACHE_DIR = Path.home() / ".cache" / "bmkgen" / "curobo"     # margin URDF
NUM_SEEDS = 32                    # cuRobo IK seeds per pose (random + particle init)
RETURN_SEEDS = 8                  # solutions returned per pose, filtered by the planner's joint margin + elbow keep-out
POS_TOL_M = 1e-3                  # cuRobo convergence (genie: 1e-5 m; the reachability decision does not need more)
ROT_TOL = 0.01                    # cuRobo geodesic rotation error (~0.6 deg)
BATCH = 1024                      # poses per cuRobo call (4096 x 32 seeds took 10 GB on the RTX 5090)
GPU_MEM_FRACTION = 0.15           # hard cap of this process on the shared workstation GPU (~4.9 of 32 GB)
MARCH_STEP_M = 0.02               # marching step = the planner's 2 cm
SPHERE_STEP_M = 0.03              # capsule sampling along the links (primitives.arm_capsules)
FALLBACK_SEEDS = 16               # host fallback: nearest FK-library seeds per pose


def available() -> bool:
    try:
        import torch
        import curobo  # noqa: F401
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def _consts():
    try:
        from . import primitives as PR
        return {"margin": PR.JOINT_MARGIN, "elbow": PR.ELBOW_ABS_Y_MIN, "radius": PR.ARM_LINK_RADIUS_M,
                "base_z": PR.BASE_Z_M}
    except Exception:  # noqa: BLE001
        return {"margin": 0.05, "elbow": 0.17, "radius": 0.055, "base_z": rules.BASE_LINK_Z_M}


def margin_urdf(urdf: str, joints, margin: float, out_dir: Path) -> Path:
    """copy of the URDF with the given joints' limits shrunk by margin and all geometry removed (cuRobo parses the
    kinematics only; the genie package:// meshes do not resolve on the host)"""
    src = Path(urdf).read_bytes()
    h = hashlib.sha256(src + json.dumps([sorted(joints), margin]).encode()).hexdigest()[:12]
    out = Path(out_dir) / f"{Path(urdf).stem}_margin_{h}.urdf"
    if out.exists():
        return out
    root = ET.fromstring(src)
    for link in root.findall("link"):
        for tag in ("visual", "collision"):
            for e in link.findall(tag):
                link.remove(e)
    for j in root.findall("joint"):
        if j.get("name") in joints and j.find("limit") is not None:
            lim = j.find("limit")
            lo, hi = float(lim.get("lower")), float(lim.get("upper"))
            lim.set("lower", repr(lo + margin))
            lim.set("upper", repr(hi - margin))
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out)
    return out


def chain_spheres(u: "kin.URDF", base: str, ee: str, first_link: str, radius: float, step: float = SPHERE_STEP_M):
    """{link: [{"center", "radius"}]}: capsules of `radius` from each link origin to its child joint origin along the
    chain (constant in the link frame), from first_link to the end effector (primitives.arm_capsules analogue)"""
    path = u.path_joints(base, ee)
    names = [j.child for j in path]
    out = {}
    started = False
    for k, j in enumerate(path):
        if j.child == first_link:
            started = True
        if not started:
            continue
        nxt = path[k + 1] if k + 1 < len(path) else None
        end = nxt.origin[:3, 3] if nxt is not None else np.zeros(3)
        n = max(1, int(math.ceil(np.linalg.norm(end) / step)))
        out[j.child] = [{"center": (end * t / n).round(5).tolist(), "radius": radius} for t in range(n + 1)]
    return out, names


class SceneESDF:
    """GPU lookup of SceneCloud's lower-bound voxel distance field (+ exact CPU refinement below a cap)"""

    def __init__(self, scene, device="cuda"):
        import torch
        scene.dist_lb(np.zeros((1, 3)))                   # builds the field
        self.scene, self.torch = scene, torch
        self.field = torch.as_tensor(scene._field, device=device)
        self.f0 = torch.as_tensor(scene._f0, dtype=torch.float32, device=device)
        self.h = float(scene.FIELD_M)
        self.pad = float(scene.FIELD_PAD_M)
        self.dims = torch.as_tensor(scene._field.shape, device=device)
        self.device = device

    def dist_lb(self, P):
        t = self.torch
        P = t.as_tensor(P, dtype=t.float32, device=self.device)
        ijk = t.floor((P - self.f0) / self.h).long()
        inside = ((ijk >= 0) & (ijk < self.dims)).all(-1)
        ijk = t.minimum(t.clamp(ijk, min=0), self.dims - 1)
        d = self.field[ijk[..., 0], ijk[..., 1], ijk[..., 2]]
        return t.where(inside, d, t.full_like(d, self.pad))

    def dist(self, P, cap: float) -> np.ndarray:
        """SceneCloud.dist(P, cap) with the lower bound on the GPU"""
        P = np.asarray(P, float)
        lb = self.dist_lb(P).cpu().numpy().astype(float)
        out = np.maximum(lb, cap)
        near = np.nonzero(lb < cap)[0]
        if near.size:
            d, _ = self.scene.tree.query(P[near], k=1, distance_upper_bound=cap)
            out[near] = np.minimum(d, cap)
        return out


class GpuReach:
    def __init__(self, card, rc, scene=None, cache_dir=None, device: str = "cuda", force_host: bool = False,
                 log=print):
        self.card, self.rc, self.log = card, rc, log
        self.c = _consts()
        self.side = "right" if rc["arm"].lower()[0] == "r" else "left"
        from .irm import tracker, link_points
        self._link_points = link_points
        self.T = tracker(card, self.side, rc["init_state"]["body_state"], {**self.c, **_irm_planner()})
        self.arm_joints = [self.T.ch.names[i] for i in self.T.arm_idx]
        self.scene = scene
        self.cache_dir = Path(cache_dir or CACHE_DIR)
        self.backend = "host"
        self.esdf = None
        self.device = device
        if not force_host and available():
            try:
                self._init_curobo()
                self.backend = "curobo"
            except Exception as e:  # noqa: BLE001 - clean fallback to the host model
                log(f"[gpu_reach] cuRobo unavailable ({type(e).__name__}: {str(e)[:300]}); host IK")
        if self.backend == "host":
            self._init_host()
        if scene is not None and self.backend == "curobo":
            try:
                self.esdf = SceneESDF(scene, device)
            except Exception as e:  # noqa: BLE001
                log(f"[gpu_reach] GPU scene field unavailable ({type(e).__name__}: {e}); CPU clearance")

    # ------------------------------------------------------------------ cuRobo
    def _init_curobo(self):
        import torch
        from curobo.types.base import TensorDeviceType
        from curobo.types.robot import RobotConfig
        from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
        self.torch = torch
        try:
            torch.cuda.set_per_process_memory_fraction(GPU_MEM_FRACTION)
        except Exception:  # noqa: BLE001
            pass
        self.ta = TensorDeviceType(device=torch.device(self.device))
        ac = next(a for a in self.card.arms if a.name.lower().startswith(self.side[0]))
        urdf = margin_urdf(self.card.urdf, self.arm_joints, self.c["margin"], self.cache_dir)
        u = kin.URDF(self.card.urdf)
        spheres, _ = chain_spheres(u, ac.base_link, ac.ee_link, "arm_%s_link1" % self.side[0], self.c["radius"])
        bs = self.rc["init_state"]["body_state"]
        lock = {n: float(bs[int(n.split("body_joint")[1]) - 1]) for n in self.T.ch.names if "body_joint" in n}
        names = list(self.T.ch.names)
        home = self.T.fixed.copy()
        home[self.T.arm_idx] = self._home()
        cfg = {"kinematics": {
            "urdf_path": str(urdf), "asset_root_path": str(urdf.parent), "base_link": ac.base_link,
            "ee_link": ac.ee_link, "lock_joints": lock, "collision_link_names": list(spheres),
            "collision_spheres": spheres, "collision_sphere_buffer": 0.0, "self_collision_ignore": {},
            "self_collision_buffer": {}, "use_global_cumul": True,
            "cspace": {"joint_names": names, "retract_config": home.tolist(), "null_space_weight": [1.0] * len(names),
                       "cspace_distance_weight": [1.0] * len(names), "max_acceleration": 15.0, "max_jerk": 500.0}}}
        robot = RobotConfig.from_dict(cfg, self.ta)

        def make(num_seeds, particle):
            conf = IKSolverConfig.load_from_robot_config(
                robot, None, tensor_args=self.ta, num_seeds=num_seeds, position_threshold=POS_TOL_M,
                rotation_threshold=ROT_TOL, self_collision_check=False, self_collision_opt=False,
                use_cuda_graph=False, use_particle_opt=particle, collision_checker_type=None,
                regularization=False, high_precision=True)
            return IKSolver(conf)
        self.ik = make(NUM_SEEDS, True)
        self.ik_track = make(1, False)
        self.cu_names = list(self.ik.joint_names)
        self.cu_arm = [self.cu_names.index(n) for n in self.arm_joints]
        from curobo.types.math import Pose
        self.Pose = Pose

    def _home(self):
        ia = np.asarray(self.rc["init_state"]["init_arm"], float)
        return ia[7:14] if self.side == "right" else ia[0:7]

    def _pose(self, P, R):
        from scipy.spatial.transform import Rotation
        q = Rotation.from_matrix(np.asarray(R, float)).as_quat()           # xyzw
        t = self.torch
        return self.Pose(position=t.as_tensor(np.asarray(P, float), dtype=t.float32, device=self.ta.device),
                         quaternion=t.as_tensor(q[:, [3, 0, 1, 2]], dtype=t.float32, device=self.ta.device))

    def _to_full(self, Qa):
        return self.T.full(Qa)

    def _j6(self, Qfull):
        i6 = self.T.arm_idx[5]
        return self.T.hi[i6] - self.c["margin"] - np.abs(Qfull[:, i6])

    def _solve_curobo(self, P, R):
        N = len(P)
        ok = np.zeros(N, bool)
        q = np.zeros((N, 7))
        j6 = np.full(N, -1.0)
        err = np.full(N, np.inf)
        for a in range(0, N, BATCH):
            sl = slice(a, min(N, a + BATCH))
            res = self.ik.solve_batch(self._pose(P[sl], R[sl]), return_seeds=RETURN_SEEDS)
            sol = res.solution.reshape(-1, RETURN_SEEDS, len(self.cu_names)).cpu().numpy()[..., self.cu_arm]
            succ = res.success.reshape(-1, RETURN_SEEDS).cpu().numpy()
            pe = res.position_error.reshape(-1, RETURN_SEEDS).cpu().numpy()
            n, k = succ.shape
            Qf = self._to_full(sol.reshape(-1, 7))
            good = (succ.reshape(-1) & self.T.ok(Qf)).reshape(n, k)
            jj = self._j6(Qf).reshape(n, k)
            sc = np.where(good, jj, -np.inf)
            b = np.argmax(sc, 1)
            r = np.arange(n)
            ok[sl] = good[r, b]
            q[sl] = sol[r, b]
            j6[sl] = np.where(good[r, b], jj[r, b], -1.0)
            err[sl] = pe[r, b]
        return {"ok": ok, "q": q, "j6": j6, "pos_err": err}

    def _track_curobo(self, Q0, P, R):
        """one seeded local solve per row (num_seeds 1, no particles): the planner's warm-started step"""
        t = self.torch
        N = len(P)
        Qn = np.array(Q0, float)
        conv = np.zeros(N, bool)
        for a in range(0, N, BATCH):
            sl = slice(a, min(N, a + BATCH))
            seed = np.repeat(self.T.fixed[None], sl.stop - sl.start, 0)
            seed[:, self.T.arm_idx] = Q0[sl]
            seed_cu = np.zeros((seed.shape[0], len(self.cu_names)))
            for i, nme in enumerate(self.cu_names):
                seed_cu[:, i] = seed[:, self.T.ch.names.index(nme)]
            st = t.as_tensor(seed_cu, dtype=t.float32, device=self.ta.device).unsqueeze(1)    # (B, 1, dof)
            res = self.ik_track.solve_batch(self._pose(P[sl], R[sl]), seed_config=st.transpose(0, 1).contiguous())
            Qn[sl] = res.solution.reshape(-1, len(self.cu_names)).cpu().numpy()[:, self.cu_arm]
            conv[sl] = res.success.reshape(-1).cpu().numpy()
        return Qn, conv

    # ------------------------------------------------------------------ host fallback
    def _init_host(self):
        from scipy.spatial import cKDTree
        from .irm import _library
        self.lib_Q, f = _library(self.T, 30000, np.random.default_rng(0))
        self.lib_tree = cKDTree(f)

    def _solve_host(self, P, R):
        N = len(P)
        feat = np.concatenate([P, 0.15 * R[:, :, 2], 0.15 * R[:, :, 0]], 1)
        _, nn = self.lib_tree.query(feat, k=FALLBACK_SEEDS)
        rid = np.repeat(np.arange(N), FALLBACK_SEEDS)
        Q, conv = self.T.solve(P[rid], R[rid], self.lib_Q[nn.reshape(-1)])
        good = conv & self.T.ok(Q)
        jj = np.where(good, self._j6(Q), -np.inf).reshape(N, FALLBACK_SEEDS)
        b = np.argmax(jj, 1)
        r = np.arange(N)
        Qb = Q.reshape(N, FALLBACK_SEEDS, -1)[r, b]
        ok = good.reshape(N, FALLBACK_SEEDS)[r, b]
        return {"ok": ok, "q": Qb[:, self.T.arm_idx], "j6": np.where(ok, jj[r, b], -1.0),
                "pos_err": np.where(ok, 0.0, np.inf)}

    # ------------------------------------------------------------------ public
    def solve(self, P, R) -> Dict[str, np.ndarray]:
        """IK for base_link poses (gripper centre) -> best valid solution per row (largest joint-6 margin)"""
        P = np.atleast_2d(np.asarray(P, float))
        R = np.asarray(R, float).reshape(-1, 3, 3)
        if not len(P):
            return {"ok": np.zeros(0, bool), "q": np.zeros((0, 7)), "j6": np.zeros(0), "pos_err": np.zeros(0)}
        return self._solve_curobo(P, R) if self.backend == "curobo" else self._solve_host(P, R)

    def march(self, Q0, P0, P1, R, alive=None, step: float = MARCH_STEP_M):
        """rows march P0 -> P1 at fixed orientation R from arm joints Q0 (N,7); a row dies on IK failure, joint
        margin, elbow keep-out or a jump > 0.5 rad. -> (Q (N,7), alive, min joint-6 margin)"""
        Q = np.array(Q0, float)
        P0, P1, R = np.atleast_2d(P0), np.atleast_2d(P1), np.asarray(R, float).reshape(-1, 3, 3)
        alive = np.ones(len(Q), bool) if alive is None else alive.copy()
        j6 = np.full(len(Q), np.inf)
        d = np.linalg.norm(P1 - P0, axis=1)
        n = max(1, int(np.ceil((d[alive].max() if alive.any() else 0.0) / step)))
        for k in range(1, n + 1):
            idx = np.nonzero(alive)[0]
            if not idx.size:
                break
            p = P0[idx] + (P1[idx] - P0[idx]) * (k / n)
            if self.backend == "curobo":
                Qn, conv = self._track_curobo(Q[idx], p, R[idx])
            else:
                Qf, conv = self.T.solve(p, R[idx], self.T.full(Q[idx]))
                Qn = Qf[:, self.T.arm_idx]
            Qf = self.T.full(Qn)
            good = conv & self.T.ok(Qf) & (np.abs(Qn - Q[idx]).max(1) < 0.5)
            Q[idx[good]] = Qn[good]
            alive[idx[~good]] = False
            j6[idx[good]] = np.minimum(j6[idx[good]], self._j6(Qf[good]))
        return Q, alive, j6

    def arm_clearance(self, stances, Qa) -> np.ndarray:
        """min clearance of the planning arm's capsules at joints Qa (N,7) for base poses stances (N,3) [deg]"""
        from . import primitives as PR
        if self.scene is None:
            return np.full(len(Qa), np.inf)
        L = self._link_points(self.T, self.side, Qa)
        out = np.empty(len(Qa))
        cap = max(rules.DRIVE_SCENE_CLEAR_M, rules.CARRY_SCENE_CLEAR_M) + 0.05
        pts_all, rad = [], None
        for i in range(len(Qa)):
            pts, rad = PR.arm_capsules(L[i])
            pts_all.append(PR._base_to_world(stances[i], pts))
        W = np.concatenate(pts_all)
        d = (self.esdf.dist(W, cap + float(rad.max())) if self.esdf is not None else
             self.scene.dist(W, cap + float(rad.max())))
        d = d.reshape(len(Qa), -1) - rad[None]
        out[:] = d.min(1)
        return out

    def check(self, stances, P_w, R_w) -> Dict[str, np.ndarray]:
        """every world target (K) from every stance (S): IK + arm clearance at the solution"""
        S = np.atleast_2d(np.asarray(stances, float))
        P_w, R_w = np.atleast_2d(np.asarray(P_w, float)), np.asarray(R_w, float).reshape(-1, 3, 3)
        K = len(P_w)
        th = np.radians(S[:, 2])
        c, s = np.cos(th), np.sin(th)
        d = P_w[None, :, :2] - S[:, None, :2]
        Pb = np.stack([c[:, None] * d[..., 0] + s[:, None] * d[..., 1], -s[:, None] * d[..., 0] + c[:, None] * d[..., 1],
                       np.broadcast_to(P_w[None, :, 2] - self.c["base_z"], (len(S), K))], -1)
        Rz = np.zeros((len(S), 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, s, -s, c, 1.0     # world -> base
        Rb = np.einsum("sij,kjl->skil", Rz, R_w)
        r = self.solve(Pb.reshape(-1, 3), Rb.reshape(-1, 3, 3))
        out = {k: v.reshape((len(S), K) + v.shape[1:]) for k, v in r.items()}
        out["reachable"] = out.pop("ok")
        cl = np.full(len(S) * K, np.inf)
        okf = out["reachable"].reshape(-1)
        if self.scene is not None and okf.any():
            st = np.repeat(S, K, 0)
            cl[okf] = self.arm_clearance(st[okf], out["q"].reshape(-1, 7)[okf])
        out["clearance"] = cl.reshape(len(S), K)
        return out

    def grasp_block(self, step: dict, stance) -> dict:
        """prefilter of one grasp block like HostPlanner.block without the scene: candidates (primitives
        _grasp_candidates) -> IK branches -> pre-grasp march -> lift + first feasible carry option march, all on one
        branch. Returns {"ok", "n_branches", "j6" (best branch's min joint-6 margin), "error"}"""
        from . import primitives as PR
        cands = PR._grasp_candidates(step, stance)
        G = np.array([c[0] for c in cands], float)
        R = np.array([c[1].as_matrix() for c in cands])
        PRE = np.array([c[2] for c in cands], float)
        if self.backend == "curobo":
            Gs, Rs, PREs = np.repeat(G, RETURN_SEEDS, 0), np.repeat(R, RETURN_SEEDS, 0), np.repeat(PRE, RETURN_SEEDS, 0)
            Qa, ok = self._branches_curobo(G, R)
        else:
            Gs, Rs, PREs = G, R, PRE
            r = self.solve(G, R)
            Qa, ok = r["q"], r["ok"]
        if not ok.any():
            return {"ok": False, "n_branches": 0, "j6": -1.0, "error": "no IK branch at the grasp"}
        _, al, j6p = self.march(Qa, Gs, PREs, Rs, ok)
        if not al.any():
            return {"ok": False, "n_branches": int(ok.sum()), "j6": -1.0, "error": "pre-grasp: IK / limits"}
        up = Gs + [0, 0, PR.LIFT_M]
        Ql, al, j6l = self.march(Qa, Gs, up, Rs, al)
        lift = {"carry": [-PR.CARRY_BACK_M, 0.0, PR.CARRY_UP_M]}
        todo, best = al.copy(), np.full(len(al), -np.inf)
        for opt in PR.carry_options(lift):
            if not todo.any():
                break
            tgt = PR.carry_point(opt, up)
            _, okc, j6c = self.march(Ql, up, tgt, Rs, todo)
            best[okc] = np.minimum(np.minimum(j6p[okc], j6l[okc]), j6c[okc])
            todo &= ~okc
        good = np.isfinite(best)
        if not good.any():
            return {"ok": False, "n_branches": int(ok.sum()), "j6": -1.0, "error": "lift/carry: IK / limits"}
        return {"ok": True, "n_branches": int(ok.sum()), "j6": float(best[good].max()), "error": ""}

    def _branches_curobo(self, G, R):
        """RETURN_SEEDS distinct cuRobo solutions per candidate (rows candidate-major), validity per row"""
        res = self.ik.solve_batch(self._pose(G, R), return_seeds=RETURN_SEEDS)
        sol = res.solution.reshape(-1, len(self.cu_names)).cpu().numpy()[:, self.cu_arm]
        succ = res.success.reshape(-1).cpu().numpy()
        ok = succ & self.T.ok(self.T.full(sol))
        seen = set()
        for i in np.nonzero(ok)[0]:
            key = (i // RETURN_SEEDS,) + tuple(np.round(sol[i], 1))
            if key in seen:
                ok[i] = False
            seen.add(key)
        return sol, ok

    def sweep(self, pts_b, rad, poses, cap: Optional[float] = None):
        """primitives.sweep_clearance with the distance-field lower bound on the GPU: (clearance, pose index)"""
        from . import primitives as PR
        if self.scene is None or not len(poses):
            return float("inf"), -1
        W = np.concatenate([PR._base_to_world(p, pts_b) for p in poses])
        cap = (max(rules.DRIVE_SCENE_CLEAR_M, rules.CARRY_SCENE_CLEAR_M) + 0.05) if cap is None else cap
        cap_r = cap + float(np.max(rad))
        d = (self.esdf.dist(W, cap_r) if self.esdf is not None else self.scene.dist(W, cap_r))
        d = d.reshape(len(poses), len(pts_b)) - np.asarray(rad)[None]
        k = int(np.argmin(d.min(1)))
        return float(d[k].min()), k


def _irm_planner():
    from .irm import _planner_consts
    return _planner_consts()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--solve", required=True, help="json {project, P, R} (base_link)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from . import genie_task
    from .pipeline import Project, Ctx  # noqa: F401
    from .schema import RobotCard
    req = json.loads(Path(a.solve).read_text())
    p = Project.load(req["project"])
    card = RobotCard.load(Path(p.out) / "artifacts" / "s3_robot" / "robot_card.json")
    gr = GpuReach(card, genie_task.robot_cfg(p, card))
    t0 = time.time()
    r = gr.solve(np.asarray(req["P"], float), np.asarray(req["R"], float))
    Path(a.out).write_text(json.dumps({"backend": gr.backend, "sec": time.time() - t0,
                                       **{k: np.asarray(v).tolist() for k, v in r.items()}}))


if __name__ == "__main__":
    main()
