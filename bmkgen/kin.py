"""Generic serial-chain kinematics read from a robot URDF: FK, batched damped-least-squares IK with joint limits,
inequality constraints (elbow away from the torso, torso pitch) and multi-seed search over extra joints (the G2
body / the G1 waist), reach-map sampling. Pure numpy, no simulator.

Checked against genie_sim's HardIKFKSolver (ik_solver SDK FK) + WaistChain for the G2 crsB 90d: see
stages/s3_robot.py `fk_check_genie` (error recorded in the robot card).

API
    urdf  = URDF(path)                                       # xml.etree parse, fixed joints folded into chains
    chain = urdf.chain(base_link, ee_link, ee_offset=None)   # -> Chain over the movable joints on the path
    T     = chain.fk(q: dict | array) -> 4x4                 # missing joints = chain.q_default
    q, pos_err, rot_err = chain.ik(T_target, q0, w_rot=0.3, joints=None, extra_search=None, mode="pose")
    maps  = reach_map(chain, bounds, step, approaches=("top", "side"), ik=IKParams) -> dict of arrays
    ok, residual = reachable(card, arm, p_base, approach="top", fixed=None)   # uses card.urdf / card.arms / card.reach[arm]["ik"];
                                                             # fixed = pinned joints (planner body posture)
    T = PoseTracker(chain, arm_joints, fixed, margin, keepout)   # batched exact-pose IK = the oracle planner's model
                                                             # (bmkgen/reach_check.HostPlanner replays expand on it)

Conventions
    target "approach" = direction the gripper moves when closing in on the object (tool +z axis of the ee frame for
    the G2 gripper_*_center_link); "top" = (0, 0, -1), "side" = horizontal, from the shoulder towards the target;
    for approach targets the rotation about the approach axis is free (5-DoF task).
"""
from __future__ import annotations

import dataclasses as dc
import functools
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import kin_fast as _fast
from . import rules

PKG_PREFIX = "bmkgen:"          # robot files shipped in the package (bmkgen/robots/*): valid on every host the code runs on
PLUGIN_PREFIX = "robots:"       # robot files of a robot plugin package: robots:<bmk_robot_*>/<file> (bmkgen/robot_api.py)


def _plugin_dirs():
    import os
    root = Path(__file__).resolve().parents[1] / "robots"
    out = sorted(d for d in root.iterdir() if d.is_dir()) if root.is_dir() else []
    return out + [Path(os.path.expanduser(e)) for e in os.environ.get("BMKGEN_ROBOT_PLUGINS", "").split(os.pathsep) if e]


def resolve(path) -> str:
    """'bmkgen:robots/x.urdf' -> <this package>/robots/x.urdf; 'robots:bmk_robot_unitree_g1/data/g1_dex1.urdf' -> that file
    of the installed plugin (robots/<repo>/ or BMKGEN_ROBOT_PLUGINS, without importing it); any other path unchanged.
    A 'bmkgen:robots/<file>' that moved into a plugin package (cards written before the G1 split) is looked up there."""
    s = str(path)
    if s.startswith(PKG_PREFIX):
        p = Path(__file__).resolve().parent / s[len(PKG_PREFIX):]
        if p.exists():
            return str(p)
        for d in _plugin_dirs():
            for q in sorted(d.glob(f"bmk_robot_*/data/{p.name}")) + sorted(d.glob(f"bmk_robot_*/{p.name}")):
                return str(q)
        return str(p)
    if s.startswith(PLUGIN_PREFIX):
        rel = s[len(PLUGIN_PREFIX):]
        for d in _plugin_dirs():
            if (d / rel).exists():
                return str(d / rel)
        return rel
    return s


# ----------------------------------------------------------------------------- small math
def rpy_matrix(rpy) -> np.ndarray:
    """URDF rpy (fixed-axis roll, pitch, yaw) -> 3x3 = Rz(y) Ry(p) Rx(r)"""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def make_T(xyz=(0, 0, 0), R=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = xyz
    return T


def _skew(a) -> np.ndarray:
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], float)


def rotvec_batch(Rm: np.ndarray) -> np.ndarray:
    """(N,3,3) rotation matrices -> (N,3) rotation vectors"""
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(Rm).as_rotvec()


def axis_error_batch(z_cur: np.ndarray, z_des: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """rotation vector turning z_cur onto z_des (component about the axes free) and the angle between them"""
    c = np.clip(np.einsum("ni,ni->n", z_cur, z_des), -1, 1)
    ang = np.arccos(c)
    x = np.cross(z_cur, z_des)
    s = np.linalg.norm(x, axis=1)
    small = s < 1e-9
    if np.any(small & (c < 0)):              # opposite: any perpendicular axis
        ref = np.where(np.abs(z_cur[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
        x = np.where((small & (c < 0))[:, None], np.cross(z_cur, ref), x)
        s = np.linalg.norm(x, axis=1)
    return np.where((s > 1e-12)[:, None], x / np.maximum(s, 1e-12)[:, None] * ang[:, None], 0.0), ang


# ----------------------------------------------------------------------------- URDF
@dc.dataclass
class JointSpec:
    name: str
    kind: str                      # revolute | continuous | prismatic | fixed
    parent: str
    child: str
    origin: np.ndarray             # 4x4 parent link -> joint frame
    axis: np.ndarray               # unit, joint frame
    lo: float
    hi: float


class URDF:
    """minimal URDF reader: joints (origin, axis, limits) and link geometry (meshes / primitives)"""

    def __init__(self, path, package_dirs: Optional[Dict[str, str]] = None, search_roots: Sequence[str] = ()):
        self.path = Path(resolve(path))
        self.root = ET.parse(self.path).getroot()
        self.name = self.root.get("name", "")
        self.package_dirs = dict(package_dirs or {})
        self.search_roots = [str(r) for r in search_roots]
        self.joints: Dict[str, JointSpec] = {}
        for j in self.root.findall("joint"):
            o = j.find("origin")
            xyz = _floats(o.get("xyz") if o is not None else None, 3)
            rpy = _floats(o.get("rpy") if o is not None else None, 3)
            a = j.find("axis")
            axis = _floats(a.get("xyz") if a is not None else None, 3, (1.0, 0, 0))
            kind = j.get("type")
            if kind != "fixed" and np.linalg.norm(axis) > 0:
                axis = axis / np.linalg.norm(axis)
            lim = j.find("limit")
            lo, hi = -np.pi, np.pi
            if kind == "continuous":
                lo, hi = -2 * np.pi, 2 * np.pi
            elif lim is not None and lim.get("lower") is not None:
                lo, hi = float(lim.get("lower")), float(lim.get("upper"))
            self.joints[j.get("name")] = JointSpec(j.get("name"), kind, j.find("parent").get("link"),
                                                   j.find("child").get("link"), make_T(xyz, rpy_matrix(rpy)), axis, lo, hi)
        self.parent_joint = {js.child: js for js in self.joints.values()}
        self.links = [l.get("name") for l in self.root.findall("link")]
        self.root_link = next((l for l in self.links if l not in self.parent_joint), self.links[0] if self.links else "")

    # ------------------------------------------------------------------ topology
    def path_joints(self, base: str, tip: str) -> List[JointSpec]:
        """joints from base to tip (tip must be a descendant of base)"""
        out, link, seen = [], tip, set()
        while link != base:
            if link in seen or link not in self.parent_joint:
                raise ValueError(f"{tip} is not a descendant of {base} in {self.path.name}")
            seen.add(link)
            js = self.parent_joint[link]
            out.append(js)
            link = js.parent
        return out[::-1]

    def children(self, link: str) -> List[JointSpec]:
        return [js for js in self.joints.values() if js.parent == link]

    def movable(self) -> List[str]:
        return [n for n, js in self.joints.items() if js.kind != "fixed"]

    def chain(self, base: str, tip: str, ee_offset=None, q_default: Optional[Dict[str, float]] = None) -> "Chain":
        return Chain(self, base, tip, ee_offset, q_default)

    def link_transform(self, base: str, tip: str, q: Optional[Dict[str, float]] = None) -> np.ndarray:
        """pose of `tip` in the `base` link frame (any two links of the tree, through the root)"""
        q = q or {}
        Tb = self.chain(self.root_link, base).fk(q) if base != self.root_link else np.eye(4)
        Tt = self.chain(self.root_link, tip).fk(q) if tip != self.root_link else np.eye(4)
        return np.linalg.inv(Tb) @ Tt

    # ------------------------------------------------------------------ geometry
    def link_geometry(self, link: str, kind: str = "collision") -> List[dict]:
        """[{"origin": 4x4, "mesh": resolved path | None, "scale": (3,), "box"/"cylinder"/"sphere": dims}]"""
        el = next((l for l in self.root.findall("link") if l.get("name") == link), None)
        out = []
        if el is None:
            return out
        for g in el.findall(kind):
            o = g.find("origin")
            T = make_T(_floats(o.get("xyz") if o is not None else None, 3),
                       rpy_matrix(_floats(o.get("rpy") if o is not None else None, 3)))
            geo = g.find("geometry")
            if geo is None:
                continue
            item = {"origin": T}
            m = geo.find("mesh")
            if m is not None:
                item["mesh"] = self.resolve(m.get("filename"))
                item["scale"] = _floats(m.get("scale"), 3, (1.0, 1.0, 1.0))
            for prim in ("box", "cylinder", "sphere"):
                p = geo.find(prim)
                if p is not None:
                    item[prim] = {k: (_floats(v, 3) if k == "size" else float(v)) for k, v in p.attrib.items()}
            out.append(item)
        return out

    def resolve(self, uri: Optional[str]) -> Optional[str]:
        """package://pkg/rel | file:// | relative path -> existing local file (None when not found)"""
        if not uri:
            return None
        if uri.startswith("file://"):
            uri = uri[7:]
        if uri.startswith("package://"):
            pkg, _, rel = uri[len("package://"):].partition("/")
            base = self.package_dirs.get(pkg) or _find_package(pkg, tuple(self.search_roots + [str(a) for a in self.path.parents[:6]]))
            if base:
                self.package_dirs[pkg] = base
                p = Path(base) / rel
                return str(p) if p.exists() else None
            return None
        p = Path(uri) if os.path.isabs(uri) else self.path.parent / uri
        return str(p) if p.exists() else None

    def load_link_mesh(self, link: str, kind: str = "collision", q_frame: Optional[np.ndarray] = None):
        """trimesh of a link's geometry in the link frame (transformed by q_frame when given); None if unavailable"""
        import trimesh
        parts = []
        for g in self.link_geometry(link, kind) or self.link_geometry(link, "visual"):
            m = None
            if g.get("mesh"):
                path = g["mesh"]
                stl = Path(path).with_suffix(".STL")
                try:
                    m = trimesh.load(str(stl if stl.exists() else path), force="mesh")
                except Exception:
                    m = None
                if m is not None:
                    m.apply_scale(g["scale"])
            elif "box" in g:
                m = trimesh.creation.box(extents=g["box"]["size"])
            elif "cylinder" in g:
                m = trimesh.creation.cylinder(radius=g["cylinder"]["radius"], height=g["cylinder"]["length"])
            elif "sphere" in g:
                m = trimesh.creation.icosphere(radius=g["sphere"]["radius"])
            if m is None or len(m.vertices) == 0:
                continue
            m.apply_transform(g["origin"])
            parts.append(m)
        if not parts:
            return None
        mesh = trimesh.util.concatenate(parts)
        if q_frame is not None:
            mesh.apply_transform(q_frame)
        return mesh


def _floats(text, n, default=None) -> np.ndarray:
    if not text:
        return np.array(default if default is not None else [0.0] * n, float)
    return np.array([float(v) for v in text.split()], float)


@functools.lru_cache(maxsize=64)
def _find_package(pkg: str, roots: Tuple[str, ...]) -> Optional[str]:
    """first directory named `pkg` (containing a package.xml or meshes) under the roots, depth <= 9"""
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        if (root / pkg).is_dir():
            return str(root / pkg)
        base_depth = len(root.parts)
        for dirpath, dirnames, _ in os.walk(root):
            if len(Path(dirpath).parts) - base_depth >= 9:
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("__pycache__", "node_modules", "build", "install", "log")]
            if pkg in dirnames:
                return str(Path(dirpath) / pkg)
    return None


# ----------------------------------------------------------------------------- chain
@dc.dataclass
class Constraint:
    """inequality kept by the IK.
    kind "point":  lo <= (R_f^T (p_link - p_f))[axis] <= hi, with frame f = the link frame `frame` (chain base if "")
    kind "linear": lo <= sum(coef[j] * q[j]) <= hi
    """
    kind: str
    lo: float = -np.inf
    hi: float = np.inf
    link: str = ""
    frame: str = ""
    axis: int = 1
    coef: Dict[str, float] = dc.field(default_factory=dict)
    name: str = ""

    def to_dict(self) -> dict:
        d = dc.asdict(self)
        d["lo"] = None if not np.isfinite(self.lo) else float(self.lo)
        d["hi"] = None if not np.isfinite(self.hi) else float(self.hi)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Constraint":
        d = dict(d)
        d["lo"] = -np.inf if d.get("lo") is None else d["lo"]
        d["hi"] = np.inf if d.get("hi") is None else d["hi"]
        return cls(**{k: v for k, v in d.items() if k in {f.name for f in dc.fields(cls)}})


@dc.dataclass
class IKParams:
    w_rot: float = 0.3                 # metres per radian of orientation error
    iters: int = 160
    damping: float = 0.03
    max_step: float = 0.25             # rad per iteration (largest joint)
    null_gain: float = 0.05            # pull towards q_rest in the task null space
    pos_tol: float = rules.REACH_POS_TOL_M
    rot_tol_deg: float = rules.REACH_ROT_TOL_DEG
    joint_margin: float = 0.05         # stay this far inside the URDF limits
    constraint_weight: float = 2.0
    stall_iters: int = 25
    done_pos: float = 0.001            # a row stops iterating below these
    done_rot_deg: float = 0.5
    null_until: float = 0.01           # null-space posture pull only while the position error is above this


class Chain:
    """serial chain base_link -> ee_link over the movable joints on the path (fixed joints folded in)"""

    def __init__(self, urdf: URDF, base: str, ee: str, ee_offset=None, q_default: Optional[Dict[str, float]] = None):
        self.urdf, self.base, self.ee = urdf, base, ee
        path = urdf.path_joints(base, ee)
        self.names: List[str] = []
        self.kinds: List[str] = []
        self.child_links: List[str] = []
        pre, T = [], np.eye(4)
        axes, lo, hi = [], [], []
        for js in path:
            T = T @ js.origin
            if js.kind == "fixed":
                self.fixed_links = getattr(self, "fixed_links", {})
                self.fixed_links[js.child] = (len(self.names) - 1, T.copy())
                continue
            pre.append(T)
            T = np.eye(4)
            self.names.append(js.name)
            self.kinds.append(js.kind)
            self.child_links.append(js.child)
            axes.append(js.axis)
            lo.append(js.lo)
            hi.append(js.hi)
        self.fixed_links = getattr(self, "fixed_links", {})
        self.T_post_link = T                                  # last movable frame -> ee_link
        self.ee_offset = np.eye(4) if ee_offset is None else np.asarray(ee_offset, float).reshape(4, 4)
        self.T_post = self.T_post_link @ self.ee_offset
        self.T_pre = np.array(pre).reshape(-1, 4, 4)
        self.axes = np.array(axes, float).reshape(-1, 3)
        self.K = np.array([_skew(a) for a in self.axes]).reshape(-1, 3, 3)
        self.K2 = np.einsum("nij,njk->nik", self.K, self.K)
        self.lo, self.hi = np.array(lo, float), np.array(hi, float)
        self.n = len(self.names)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.q_default = np.zeros(self.n)
        if q_default:
            self.set_default(q_default)

    def set_default(self, q: Dict[str, float]):
        for k, v in q.items():
            if k in self.index:
                self.q_default[self.index[k]] = v

    # ------------------------------------------------------------------ helpers
    def vec(self, q) -> np.ndarray:
        if q is None:
            return self.q_default.copy()
        if isinstance(q, dict):
            v = self.q_default.copy()
            for k, x in q.items():
                if k in self.index:
                    v[self.index[k]] = x
            return v
        q = np.asarray(q, float)
        assert q.shape[-1] == self.n, f"expected {self.n} joints, got {q.shape}"
        return q

    def dict(self, v) -> Dict[str, float]:
        return {n: float(x) for n, x in zip(self.names, v)}

    def link_frame_index(self, link: str) -> Tuple[int, np.ndarray]:
        """(movable joint index whose frame the link hangs off, fixed transform); index -1 = chain base"""
        if link == self.base:
            return -1, np.eye(4)
        if link in self.child_links:
            return self.child_links.index(link), np.eye(4)
        if link in self.fixed_links:
            return self.fixed_links[link]
        raise ValueError(f"link {link} is not on the chain {self.base} -> {self.ee}")

    # ------------------------------------------------------------------ FK
    def _motion(self, i: int, x: np.ndarray) -> np.ndarray:
        N = x.shape[0]
        M = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
        if self.kinds[i] == "prismatic":
            M[:, :3, 3] = x[:, None] * self.axes[i]
        else:
            s, c = np.sin(x), np.cos(x)
            M[:, :3, :3] += s[:, None, None] * self.K[i] + (1 - c)[:, None, None] * self.K2[i]
        return M

    def fk_frames(self, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Q (N,n) -> frames (N,n,4,4) of every movable joint (after its motion), ee (N,4,4)"""
        Q = np.atleast_2d(Q)
        N = Q.shape[0]
        T = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
        frames = np.empty((N, self.n, 4, 4))
        for i in range(self.n):
            T = T @ self.T_pre[i]
            T = T @ self._motion(i, Q[:, i])
            frames[:, i] = T
        return frames, T @ self.T_post

    def fk(self, q=None) -> np.ndarray:
        return self.fk_frames(self.vec(q)[None])[1][0]

    def fk_batch(self, Q) -> np.ndarray:
        return self.fk_frames(np.asarray(Q, float))[1]

    def link_pose(self, q, link: str) -> np.ndarray:
        i, Tf = self.link_frame_index(link)
        if i < 0:
            return Tf
        return self.fk_frames(self.vec(q)[None])[0][0, i] @ Tf

    # ------------------------------------------------------------------ IK
    def ik(self, T_target, q0=None, w_rot: float = 0.3, joints: Optional[Sequence[str]] = None,
           extra_search: Optional[Dict[str, Tuple[float, float]]] = None, mode: str = "pose",
           approach=None, constraints: Sequence[Constraint] = (), q_rest=None, n_seeds: int = 12,
           params: Optional[IKParams] = None, rng_seed: int = 0) -> Tuple[Dict[str, float], float, float]:
        """solve for the ee pose T_target (4x4, base frame).
        joints       : joints the IK may move (default: all of the chain minus nothing); others stay at q0
        extra_search : {joint: (lo, hi)} extra joints (body / waist) moved by the IK inside that range and seeded at
                       several values across it
        mode         : "pose" (full 6D) | "axis" (tool z onto `approach`, free about it) | "pos"
        returns      : (q dict, position error m, rotation error rad) of the best seed (constraint-satisfying first,
                       then lowest residual, then closest to q0)"""
        P = params or IKParams(w_rot=w_rot)
        P = dc.replace(P, w_rot=w_rot)
        q0v = self.vec(q0)
        active, lo, hi = self._active(joints, extra_search, P.joint_margin)
        seeds = self._seeds(q0v, active, lo, hi, extra_search, n_seeds, rng_seed)
        T_target = np.asarray(T_target, float)
        N = len(seeds)
        p_t = np.repeat(T_target[None, :3, 3], N, 0)
        if mode == "axis":
            z = np.asarray(approach if approach is not None else T_target[:3, 2], float)
            rot_t = np.repeat((z / np.linalg.norm(z))[None], N, 0)
        else:
            rot_t = np.repeat(T_target[None, :3, :3], N, 0)
        Q, pe, re, viol = self.solve_batch(p_t, rot_t, seeds, active, lo, hi, mode, constraints,
                                           self.vec(q_rest) if q_rest is not None else q0v, P)
        ok = (pe <= P.pos_tol) & (re <= np.radians(P.rot_tol_deg)) & (viol <= 1e-3)
        dist = np.abs(Q - q0v).max(axis=1)
        key = np.lexsort((dist, pe + P.w_rot * re + viol, ~ok))
        b = key[0]
        return self.dict(Q[b]), float(pe[b]), float(re[b])

    def _active(self, joints, extra_search, margin):
        active = np.zeros(self.n, bool)
        names = list(joints) if joints is not None else list(self.names)
        for n in names:
            active[self.index[n]] = True
        lo = self.lo + margin
        hi = self.hi - margin
        for n, (a, b) in (extra_search or {}).items():
            i = self.index[n]
            active[i] = b > a
            lo[i], hi[i] = max(a, self.lo[i]), min(b, self.hi[i])
        lo = np.minimum(lo, hi)
        return active, lo, hi

    def _seeds(self, q0, active, lo, hi, extra_search, n_seeds, rng_seed):
        rng = np.random.default_rng(rng_seed)
        seeds = [np.clip(q0, lo, hi)]
        ex = [self.index[n] for n in (extra_search or {}) if active[self.index[n]]]
        k = 0
        while len(seeds) < n_seeds:
            s = np.clip(q0.copy(), lo, hi)
            for i in ex:                                  # spread the extra joints over their range
                s[i] = lo[i] + (hi[i] - lo[i]) * ((k * 0.618 + 0.5 * (i % 2)) % 1.0)
            others = active.copy()
            others[ex] = False
            if k % 2 == 1:                                # every other seed also perturbs the arm
                s[others] = rng.uniform(lo[others], hi[others])
            seeds.append(s)
            k += 1
        return np.array(seeds[:n_seeds])

    def solve_batch(self, p_t, rot_t, Q0, active, lo, hi, mode="pose", constraints: Sequence[Constraint] = (),
                    q_rest=None, P: Optional[IKParams] = None):
        """batched DLS: N targets at once.
        p_t (N,3); rot_t (N,3,3) for mode "pose", (N,3) unit approach for "axis", ignored for "pos"; Q0 (N,n).
        returns Q (N,n), pos_err (N,), rot_err (N,) [rad], constraint violation (N,) [m or rad]
        Without constraints and with env BMKGEN_IK=cpu|cuda|auto the rows run on bmkgen/ik_kernel.cu (kin_fast)."""
        P = P or IKParams()
        if not constraints and _fast.backend() != "numpy":     # env BMKGEN_IK=cpu|cuda|auto: fused kernel (kin_fast)
            r = _fast.solve(self, p_t, rot_t, Q0, active, lo, hi, mode, q_rest, P)
            if r is not None:
                return r[:4]
        Q = np.clip(np.array(Q0, float), lo, hi)
        N = Q.shape[0]
        q_rest = np.clip(self.q_default if q_rest is None else np.asarray(q_rest, float), lo, hi)
        cons = [self._prep_constraint(c) for c in constraints]
        m = (3 if mode == "pos" else 6) + len(cons)
        best = np.full(N, np.inf)
        bestQ = Q.copy()
        stall = np.zeros(N, int)
        live = np.arange(N)
        act = active.astype(float)
        for it in range(P.iters):
            if live.size == 0:
                break
            q = Q[live]
            e, J, pe, re, viol = self._residual(q, p_t[live], None if mode == "pos" else rot_t[live], mode, cons, P)
            score = pe + P.w_rot * re + viol
            improved = score < best[live] - 1e-5
            best[live] = np.where(improved, score, best[live])
            bestQ[live] = np.where(improved[:, None], q, bestQ[live])
            stall[live] = np.where(improved, 0, stall[live] + 1)
            done = (pe <= P.done_pos) & (re <= np.radians(P.done_rot_deg)) & (viol <= 1e-4)
            done |= stall[live] >= P.stall_iters
            keep = ~done
            live, q, e, J, pe = live[keep], q[keep], e[keep], J[keep], pe[keep]
            if live.size == 0:
                break
            J = J * act[None, None, :]
            A = J @ J.transpose(0, 2, 1) + (P.damping ** 2) * np.eye(m)[None]
            X = np.linalg.solve(A, np.concatenate([e[:, :, None], J], axis=2))     # (L,m,1+n)
            dq = np.einsum("lmn,lm->ln", J, X[:, :, 0])
            if P.null_gain > 0:
                JpJ = np.einsum("lmi,lmj->lij", J, X[:, :, 1:])
                z = P.null_gain * (q_rest[None] - q) * act[None] * (pe > P.null_until)[:, None]
                dq += z - np.einsum("lij,lj->li", JpJ, z)
            mx = np.abs(dq).max(axis=1, keepdims=True)
            dq *= np.minimum(1.0, P.max_step / np.maximum(mx, 1e-12))
            Q[live] = np.clip(q + dq, lo, hi)
        # final evaluation of the best iterate of every row
        e, J, pe, re, viol = self._residual(bestQ, p_t, None if mode == "pos" else rot_t, mode, cons, P)
        e2, J2, pe2, re2, viol2 = self._residual(Q, p_t, None if mode == "pos" else rot_t, mode, cons, P)
        better = (pe2 + P.w_rot * re2 + viol2) < (pe + P.w_rot * re + viol)
        Qo = np.where(better[:, None], Q, bestQ)
        return (Qo, np.where(better, pe2, pe), np.where(better, re2, re), np.where(better, viol2, viol))

    def _prep_constraint(self, c: Constraint):
        if c.kind == "linear":
            coef = np.zeros(self.n)
            for k, v in c.coef.items():
                coef[self.index[k]] = v
            return ("linear", coef, c.lo, c.hi)
        li, lT = self.link_frame_index(c.link)
        fi, fT = self.link_frame_index(c.frame) if c.frame else (-1, np.eye(4))
        return ("point", li, lT[:3, 3], fi, fT, c.axis, c.lo, c.hi)

    def _residual(self, Q, p_t, rot_t, mode, cons, P):
        frames, ee = self.fk_frames(Q)
        L = Q.shape[0]
        p = ee[:, :3, 3]
        origins = frames[:, :, :3, 3]                                 # (L,n,3)
        axes_w = np.einsum("lnij,nj->lni", frames[:, :, :3, :3], self.axes)
        rev = np.array([k != "prismatic" for k in self.kinds])
        Jv = np.where(rev[None, :, None], np.cross(axes_w, p[:, None, :] - origins), axes_w)
        Jw = np.where(rev[None, :, None], axes_w, 0.0)
        e_p = p_t - p
        pe = np.linalg.norm(e_p, axis=1)
        rows_e, rows_J = [e_p], [Jv.transpose(0, 2, 1)]
        re = np.zeros(L)
        if mode == "pose":
            e_r = rotvec_batch(rot_t @ ee[:, :3, :3].transpose(0, 2, 1))
            re = np.linalg.norm(e_r, axis=1)
        elif mode == "axis":
            e_r, re = axis_error_batch(ee[:, :3, 2], rot_t)
        if mode != "pos":
            rows_e.append(P.w_rot * e_r)
            rows_J.append(P.w_rot * Jw.transpose(0, 2, 1))
        viol = np.zeros(L)
        for c in cons:
            if c[0] == "linear":
                _, coef, lo, hi = c
                v = Q @ coef
                jr = np.broadcast_to(coef, (L, self.n))
            else:
                _, li, loff, fi, fT, ax, lo, hi = c
                pl = frames[:, li, :3, :3] @ loff + frames[:, li, :3, 3] if li >= 0 else np.broadcast_to(loff, (L, 3))
                if fi >= 0:
                    Ff = frames[:, fi] @ fT
                else:
                    Ff = np.broadcast_to(fT, (L, 4, 4))
                Rf, pf = Ff[:, :3, :3], Ff[:, :3, 3]
                v = np.einsum("lji,lj->li", Rf, pl - pf)[:, ax]
                dp = np.where(rev[None, :, None], np.cross(axes_w, pl[:, None, :] - origins), axes_w)   # (L,n,3)
                mask = np.zeros(self.n)
                mask[fi + 1:li + 1] = 1.0                    # only joints between the frame and the link move it
                jr = np.einsum("lji,lnj->lni", Rf, dp)[:, :, ax] * mask[None]
            under, over = np.maximum(lo - v, 0), np.maximum(v - hi, 0)
            margin = 0.005
            err = np.where(over > 0, hi - margin - v, np.where(under > 0, lo + margin - v, 0.0))
            viol += under + over
            rows_e.append(P.constraint_weight * err[:, None])
            rows_J.append(P.constraint_weight * np.where((under + over > 0)[:, None], jr, 0.0)[:, None, :])
        e = np.concatenate(rows_e, axis=1)
        J = np.concatenate(rows_J, axis=1)
        return e, J, pe, re, viol

    def eval_constraints(self, q, constraints: Sequence[Constraint]) -> Dict[str, float]:
        """signed value of every constraint at q (for reports / tests)"""
        Q = self.vec(q)[None]
        frames, _ = self.fk_frames(Q)
        out = {}
        for c in constraints:
            pc = self._prep_constraint(c)
            if pc[0] == "linear":
                out[c.name or "linear"] = float(Q[0] @ pc[1])
            else:
                _, li, loff, fi, fT, ax, lo, hi = pc
                pl = frames[0, li, :3, :3] @ loff + frames[0, li, :3, 3] if li >= 0 else loff
                Ff = frames[0, fi] @ fT if fi >= 0 else fT
                out[c.name or c.link] = float((Ff[:3, :3].T @ (pl - Ff[:3, 3]))[ax])
        return out


# ----------------------------------------------------------------------------- arm IK setup + reach
@dc.dataclass
class ArmIK:
    """everything the reach queries need for one arm (stored in card.reach[arm]["ik"])"""
    chain: Chain
    arm_joints: List[str]
    search: Dict[str, Tuple[float, float]]          # body / waist joints searched, with their ranges
    constraints: List[Constraint]
    seeds: List[Dict[str, float]]                   # seed postures (tuck first)
    rest: Dict[str, float]
    shoulder_link: str = ""
    params: IKParams = dc.field(default_factory=IKParams)

    def active_limits(self):
        return self.chain._active(self.arm_joints, self.search, self.params.joint_margin)


def approach_vectors(approach, p: np.ndarray, shoulder: np.ndarray) -> np.ndarray:
    """(N,3) unit approach directions for "top" | "side" | explicit vector"""
    p = np.atleast_2d(p)
    if isinstance(approach, str):
        if approach == "top":
            return np.repeat([[0.0, 0.0, -1.0]], len(p), 0)
        if approach == "side":
            d = p[:, :2] - shoulder[None, :2]
            n = np.linalg.norm(d, axis=1, keepdims=True)
            d = np.where(n > 1e-6, d / np.maximum(n, 1e-9), np.array([[1.0, 0.0]]))
            return np.concatenate([d, np.zeros((len(p), 1))], axis=1)
        raise ValueError(f"unknown approach {approach}")
    v = np.asarray(approach, float).reshape(-1, 3)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return np.repeat(v, len(p), 0) if len(v) == 1 else v


def solve_points(arm: ArmIK, pts: np.ndarray, approach="top", seeds: Optional[List[Dict[str, float]]] = None,
                 chunk: int = 20000) -> Dict[str, np.ndarray]:
    """IK for many base-frame points with an approach direction; each seed only runs on points still unsolved.
    returns {"ok","pos_err","rot_err","viol","q"}"""
    ch, P = arm.chain, arm.params
    active, lo, hi = arm.active_limits()
    pts = np.atleast_2d(np.asarray(pts, float))
    N = len(pts)
    sh = ch.link_pose(arm.rest, arm.shoulder_link)[:3, 3] if arm.shoulder_link else np.zeros(3)
    z_t = approach_vectors(approach, pts, sh)
    rest = ch.vec(arm.rest)
    out = {"ok": np.zeros(N, bool), "pos_err": np.full(N, np.inf), "rot_err": np.full(N, np.inf),
           "viol": np.full(N, np.inf), "q": np.zeros((N, ch.n))}
    rtol = np.radians(P.rot_tol_deg)
    for s in (seeds or arm.seeds):
        todo = np.nonzero(~out["ok"])[0]
        if todo.size == 0:
            break
        q0 = np.clip(ch.vec(s), lo, hi)
        for a in range(0, todo.size, chunk):
            idx = todo[a:a + chunk]
            Q, pe, re, vi = ch.solve_batch(pts[idx], z_t[idx], np.repeat(q0[None], idx.size, 0), active, lo, hi,
                                           "axis", arm.constraints, rest, P)
            ok = (pe <= P.pos_tol) & (re <= rtol) & (vi <= 1e-3)
            sc = pe + P.w_rot * re + vi
            old = out["pos_err"][idx] + P.w_rot * out["rot_err"][idx] + out["viol"][idx]
            take = ok | (sc < old)
            for k, v in (("pos_err", pe), ("rot_err", re), ("viol", vi)):
                out[k][idx] = np.where(take, v, out[k][idx])
            out["q"][idx] = np.where(take[:, None], Q, out["q"][idx])
            out["ok"][idx] |= ok
    return out


def reach_map(arm: ArmIK, bounds, step: float = rules.REACH_GRID_M, approaches=("top", "side"),
              prune_radius: Optional[float] = None) -> Dict[str, np.ndarray]:
    """sample the base-frame grid bounds = ((x0,x1),(y0,y1),(z0,z1)) -> {"x","y","z", f"{ap}_ok", f"{ap}_pos_err",
    f"{ap}_rot_err" (deg)} with arrays shaped (nx,ny,nz). Points farther than prune_radius from the shoulder (at the
    rest posture, plus the reach the searched joints add) are marked unreachable without solving."""
    xs, ys, zs = (np.round(np.arange(a, b + 1e-9, step), 6) for a, b in bounds)
    G = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
    out = {"x": xs, "y": ys, "z": zs, "step": np.array(step)}
    cand = np.ones(len(G), bool)
    if prune_radius is not None and arm.shoulder_link:
        sh = arm.chain.link_pose(arm.rest, arm.shoulder_link)[:3, 3]
        cand = np.linalg.norm(G - sh, axis=1) <= prune_radius
    for ap in approaches:
        ok = np.zeros(len(G), bool)
        pe = np.full(len(G), np.nan)
        re = np.full(len(G), np.nan)
        idx = np.nonzero(cand)[0]
        r = solve_points(arm, G[idx], ap)
        ok[idx], pe[idx], re[idx] = r["ok"], r["pos_err"], np.degrees(r["rot_err"])
        shape = (len(xs), len(ys), len(zs))
        out[f"{ap}_ok"] = ok.reshape(shape)
        out[f"{ap}_pos_err"] = pe.reshape(shape).astype(np.float32)
        out[f"{ap}_rot_err"] = re.reshape(shape).astype(np.float32)
    return out


# ----------------------------------------------------------------------------- card-level queries
_ARM_CACHE: Dict[tuple, ArmIK] = {}


def arm_ik_from_spec(urdf_path: str, arm_chain: dict, spec: dict, urdf: Optional[URDF] = None) -> ArmIK:
    """ArmIK from plain data: arm_chain = ArmChain fields, spec = card.reach[arm]["ik"]
    ({"search": {joint: [lo, hi]}, "arm_joints": [...], "constraints": [...], "seeds": [...], "rest": {...},
      "shoulder_link": str, "params": {IKParams fields}})"""
    u = urdf or URDF(urdf_path)
    ch = u.chain(arm_chain["base_link"], arm_chain["ee_link"], arm_chain.get("ee_offset"), arm_chain.get("tuck"))
    search = {k: tuple(v) for k, v in (spec.get("search") or {}).items()}
    arm_joints = spec.get("arm_joints") or [j for j in arm_chain["joints"] if j not in search]
    params = IKParams(**(spec.get("params") or {}))
    tuck = arm_chain.get("tuck") or {}
    return ArmIK(ch, arm_joints, search, [Constraint.from_dict(c) for c in spec.get("constraints", [])],
                 spec.get("seeds") or [tuck], spec.get("rest") or tuck, spec.get("shoulder_link", ""), params)


def arm_ik_from_card(card, arm: str) -> ArmIK:
    """build (and cache) the ArmIK of `arm` from a RobotCard (urdf + ArmChain + card.reach[arm]["ik"])"""
    ac = next(a for a in card.arms if a.name == arm)
    spec = (card.reach.get(arm) or {}).get("ik", {})
    import json
    key = (card.urdf, arm, json.dumps(ac.to_dict(), sort_keys=True), json.dumps(spec, sort_keys=True, default=str))
    if key not in _ARM_CACHE:
        _ARM_CACHE[key] = arm_ik_from_spec(card.urdf, ac.to_dict(), spec)
    return _ARM_CACHE[key]


def reachable(card, arm: str, p_base, approach="top", fixed: Optional[Dict[str, float]] = None) -> Tuple[bool, float]:
    """is the base-frame point p_base reachable by `arm` with the given approach ("top" | "side" | 3-vector)?
    fixed = {joint: value} pins those chain joints (e.g. the G2 body at the planner's init body_state: the oracle
    planner never moves the waist, so searching it over its range accepts targets the planner cannot reach).
    returns (ok, residual) with residual = position error [m] + w_rot * axis error [rad] of the best solution"""
    a = arm_ik_from_card(card, arm)
    if fixed:
        a = fixed_arm(a, fixed)
    r = solve_points(a, np.asarray(p_base, float)[None], approach)
    return bool(r["ok"][0]), float(r["pos_err"][0] + a.params.w_rot * r["rot_err"][0])


_FIXED_CACHE: Dict[tuple, ArmIK] = {}


def fixed_arm(a: ArmIK, fixed: Dict[str, float]) -> ArmIK:
    """copy of `a` with the joints in `fixed` pinned (removed from the search, set in every seed and the rest pose);
    linear constraints over pinned joints only are dropped"""
    key = (id(a), tuple(sorted((k, round(float(v), 9)) for k, v in fixed.items())))
    if key in _FIXED_CACHE:
        return _FIXED_CACHE[key]
    fx = {k: float(v) for k, v in fixed.items() if k in a.chain.index}
    search = {k: (fx[k], fx[k]) if k in fx else v for k, v in a.search.items()}
    cons = [c for c in a.constraints if not (c.kind == "linear" and c.coef and all(k in fx for k in c.coef))]
    seen, seeds = set(), []
    for sd in (dict(s, **fx) for s in a.seeds):       # seeds that only differed in the body collapse
        k = tuple(sorted((n, round(v, 4)) for n, v in sd.items()))
        if k not in seen:
            seen.add(k)
            seeds.append(sd)
    b = dc.replace(a, search=search, constraints=cons, seeds=seeds, rest=dict(a.rest, **fx))
    _FIXED_CACHE[key] = b
    return b


class PoseTracker:
    """batched exact-pose IK of one arm with every other chain joint pinned - the model of the oracle planner
    (bmkgen/primitives.py: genie HardIKFKSolver started from the previous solution, 3 retries from a +-0.6 rad
    perturbed seed, URDF limits; joint margin and elbow keep-out are checked afterwards, not optimised).
    Rows are independent: Q (N, chain.n), targets P (N,3), R (N,3,3) in the chain base frame.
    keepout = [(link, axis, lo, hi)]: lo <= p_link[axis] (chain base frame) <= hi, None = open side."""

    def __init__(self, chain: Chain, arm_joints: Sequence[str], fixed: Dict[str, float], margin: float = 0.05,
                 keepout: Sequence[tuple] = (), pos_tol: float = 5e-4, rot_tol_deg: float = 0.2,
                 retries: int = 3, perturb: float = 0.6, rng_seed: int = 0):
        self.ch = chain
        arm = set(arm_joints)
        self.active = np.array([n in arm for n in chain.names])
        self.arm_idx = np.nonzero(self.active)[0]
        self.lo, self.hi = chain.lo.copy(), chain.hi.copy()
        self.margin = margin
        self.fixed = np.array([fixed.get(n, chain.q_default[i]) for i, n in enumerate(chain.names)], float)
        self.keepout = [(chain.link_frame_index(l), ax, lo, hi) for l, ax, lo, hi in keepout]
        self.pos_tol, self.rot_tol = pos_tol, np.radians(rot_tol_deg)
        self.retries, self.perturb = retries, perturb
        self.rng = np.random.default_rng(rng_seed)
        self.P = IKParams(w_rot=0.3, iters=200, damping=0.02, max_step=0.3, null_gain=0.0, pos_tol=pos_tol,
                          rot_tol_deg=rot_tol_deg, joint_margin=0.0, stall_iters=30, done_pos=1e-4, done_rot_deg=0.05)

    def full(self, arm_q) -> np.ndarray:
        """(N, n_arm) arm joints -> (N, chain.n) with the pinned joints"""
        arm_q = np.atleast_2d(np.asarray(arm_q, float))
        Q = np.repeat(self.fixed[None], len(arm_q), 0)
        Q[:, self.arm_idx] = arm_q
        return Q

    def solve(self, P, R, Q0) -> Tuple[np.ndarray, np.ndarray]:
        """-> (Q, converged); rows that do not converge keep Q0"""
        P, R, Q0 = np.atleast_2d(P), np.asarray(R, float).reshape(-1, 3, 3), np.atleast_2d(Q0)
        N = len(Q0)
        Q, conv = Q0.copy(), np.zeros(N, bool)
        for att in range(self.retries + 1):
            idx = np.nonzero(~conv)[0]
            if idx.size == 0:
                break
            S = Q0[idx].copy()
            if att:
                S[:, self.arm_idx] += self.rng.uniform(-self.perturb, self.perturb, (idx.size, self.arm_idx.size))
            S = np.clip(S, self.lo, self.hi)
            Qs, pe, re, _ = self.ch.solve_batch(P[idx], R[idx], S, self.active, self.lo, self.hi, "pose", (), None,
                                                self.P)
            ok = (pe <= self.pos_tol) & (re <= self.rot_tol)
            Q[idx[ok]] = Qs[ok]
            conv[idx[ok]] = True
        return Q, conv

    def keepout_values(self, Q) -> np.ndarray:
        """(N, n_keepout) signed slack of every keep-out (>= 0 is fine)"""
        frames, _ = self.ch.fk_frames(np.atleast_2d(Q))
        out = []
        for (li, Tf), ax, lo, hi in self.keepout:
            p = (frames[:, li] @ Tf)[:, ax, 3] if li >= 0 else np.full(len(frames), Tf[ax, 3])
            out.append(np.minimum(p - lo if lo is not None else np.inf, hi - p if hi is not None else np.inf))
        return np.stack(out, 1) if out else np.zeros((len(frames), 0))

    def ok(self, Q, slack: float = 0.0) -> np.ndarray:
        """joints more than `margin` inside the limits and every keep-out held (with `slack` m)"""
        Q = np.atleast_2d(Q)
        a = Q[:, self.arm_idx]
        lim = np.all((a > self.lo[self.arm_idx] + self.margin) & (a < self.hi[self.arm_idx] - self.margin), axis=1)
        return lim & np.all(self.keepout_values(Q) >= -slack, axis=1)

    def fk(self, Q) -> np.ndarray:
        return self.ch.fk_batch(np.atleast_2d(Q))


def reach_lookup(npz_path, p_base, approach="top") -> bool:
    """nearest-cell lookup in a saved reach map (fast pre-filter for samplers; confirm with reachable())"""
    d = _load_npz(str(npz_path))
    idx = []
    for ax, v in zip(("x", "y", "z"), p_base):
        g = d[ax]
        i = int(np.round((v - g[0]) / float(d["step"])))
        if i < 0 or i >= len(g):
            return False
        idx.append(i)
    return bool(d[f"{approach}_ok"][tuple(idx)])


@functools.lru_cache(maxsize=16)
def _load_npz(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}
