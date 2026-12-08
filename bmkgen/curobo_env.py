"""cuRobo scene world + R1 Pro robot model for s5 pre-planning (12-08 opt-s5-prefilter; the cuRobo trajectory session
opt-curobo-traj writes a module with the same name: merge the two behind this interface).

Runs in the cuRobo venv (site paths.curobo_python: torch + nvidia-curobo 0.7.8 + usd-core + trimesh), never imported by
the main .venv code paths (s5 talks to bmkgen/s5_curobo.py --serve over stdin / stdout).

Interface
    open_stage(usd, path_map)                 Usd.Stage with container prefixes (/geniesim_assets/...) mapped to host
    usd_meshes(usd, path_map, collision_only) [(prim path, V (n,3) in the USD's world frame, F (m,3))], cached per file
    SceneMeshes(bg_usd, path_map)             every collider triangle of the background (static furniture AND the props
                                              standing on it), crop(centres_xy, radius) -> (V, F) world frame
    object_meshes(objects, path_map)          {name: (V, F) world} for layout objects [{name, usd, xyz, yaw}]
    r1pro_robot_dict(urdf)                    cuRobo kinematics dict: base_link -> right_arm_link7, active torso 1-3 +
                                              right arm 1-7, everything else locked (left arm tucked = 0, torso_joint4 0);
                                              spheres = omnigibson-robot-assets r1pro curobo yaml (R1A) minus the right
                                              gripper + Wuji hand spheres (HAND_SPHERES) + an "attached_object" link
    R1World(urdf, device)                     MotionGen + RobotWorld on one mesh collision checker
        .set_world({name: (V, F)}, T_base)    world in the base frame of a stance (the robot root is base_link)
        .attach_box(size, T_l7_obj) / .detach()  held object as spheres on link "attached_object" (child of link7)
        .plan(q_start {joint: rad}, T_l7_goal (4x4 base frame), check_start=True) -> {ok, status, q_path, time_s}
        .collide(qs [{joint: rad}]) -> world penetration (m, summed over spheres) per config, self collision per config
"""
from __future__ import annotations

import hashlib
import math
import os
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

CACHE = Path(os.environ.get("BMKGEN_CUROBO_CACHE", Path.home() / ".cache" / "bmkgen" / "curobo_env"))
R1A_YAML = os.environ.get("R1PRO_CUROBO_YAML",
                          "/data/yelin/robot_models/r1pro/hf/models/r1pro/curobo/r1pro_description_curobo_default.yaml")
ACTIVE = ["torso_joint1", "torso_joint2", "torso_joint3"] + [f"right_arm_joint{i}" for i in range(1, 8)]
TORSO_LIMITS = {"torso_joint1": (-0.6, 1.7), "torso_joint2": (-2.6, 0.5), "torso_joint3": (-1.2, 1.2)}  # r1pro.TORSO_SEARCH
DROP_LINKS = ("right_gripper_link", "right_gripper_finger_link1", "right_gripper_finger_link2", "right_realsense_link",
              "attached_object_right_eef_link", "attached_object_left_eef_link")
# Wuji Hand 2.2 on right_arm_link7 (pre shape: fingers slightly curled; link7 frame: fingers along -z, palm normal +y,
# thumb on +x; mount (-0.0295, 0, -0.03), power grasp centre (-0.03, 0.056, -0.13), pinch point (-0.01, 0.079, -0.127))
HAND_SPHERES = [
    ([-0.055, 0.005, -0.055], 0.030), ([-0.010, 0.005, -0.055], 0.030),       # palm
    ([-0.055, 0.005, -0.095], 0.028), ([-0.010, 0.005, -0.095], 0.028),
    ([-0.062, 0.020, -0.140], 0.016), ([-0.038, 0.020, -0.145], 0.016),       # fingers (proximal)
    ([-0.014, 0.020, -0.140], 0.016),
    ([-0.062, 0.040, -0.175], 0.013), ([-0.038, 0.040, -0.180], 0.013),       # fingers (distal, curled)
    ([-0.014, 0.040, -0.175], 0.013),
    ([0.012, 0.035, -0.070], 0.018), ([0.004, 0.060, -0.100], 0.014),         # thumb
]
SPHERES = os.environ.get("BMKGEN_R1_SPHERES", "fit")     # fit (inside the URDF collision hulls) | r1a
SPHERE_BUFFER = -0.015     # every sphere 1.5 cm smaller (brushing contact is tolerated: the sim's convex hulls touch
                           # the cart wall / shelf front in successful runs); the hand spheres are stored 1.5 cm bigger
ATTACH_N = 32                      # pre-allocated spheres of the held object


# ---------------------------------------------------------------------------------------------- USD
def _remap(p: str, path_map) -> str:
    for host, ctr in path_map or []:
        if ctr and p.startswith(ctr.rstrip("/") + "/"):
            return host.rstrip("/") + p[len(ctr.rstrip("/")):]
    return p


def open_stage(usd: str, path_map=None):
    """Usd.Stage of usd with every composition arc that names a container prefix rewritten to the host path
    (in memory: the layers are edited, never saved)"""
    from pxr import Sdf, Usd
    keep, todo, seen = [], [str(usd)], set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        lay = Sdf.Layer.FindOrOpen(f)
        if lay is None:
            continue
        keep.append(lay)
        for dep in list(lay.GetCompositionAssetDependencies()):
            new = _remap(dep, path_map)
            if new != dep:
                lay.UpdateCompositionAssetDependency(dep, new)
            todo.append(new if os.path.isabs(new) else os.path.normpath(os.path.join(os.path.dirname(f), new)))
    st = Usd.Stage.Open(str(usd))
    st._bmk_layers = keep                     # noqa: SLF001 - keep the edited layers alive
    return st


def _has_collision(prim, root_path) -> bool:
    from pxr import UsdPhysics
    q = prim
    while q and q.GetPath() != root_path:
        if q.HasAPI(UsdPhysics.CollisionAPI) or q.HasAPI(UsdPhysics.MeshCollisionAPI):
            return True
        q = q.GetParent()
    return False


def _tris(prim) -> Tuple[np.ndarray, np.ndarray]:
    from pxr import UsdGeom
    m = UsdGeom.Mesh(prim)
    P = np.array(m.GetPointsAttr().Get() or [], float)
    if not len(P):
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    X = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0))
    P = (np.c_[P, np.ones(len(P))] @ X)[:, :3]
    cnt = np.array(m.GetFaceVertexCountsAttr().Get())
    idx = np.array(m.GetFaceVertexIndicesAttr().Get())
    starts = np.r_[0, np.cumsum(cnt)[:-1]]
    F = []
    for c in np.unique(cnt):
        if c < 3:
            continue
        s0 = starts[cnt == c]
        for j in range(1, c - 1):
            F.append(np.stack([idx[s0], idx[s0 + j], idx[s0 + j + 1]], 1))
    return P, (np.concatenate(F) if F else np.zeros((0, 3), int))


def _coll_enabled(prim) -> bool:
    a = prim.GetAttribute("physics:collisionEnabled")
    return not (a and a.HasAuthoredValue() and a.Get() is False)


def _prim_tris(prim) -> Tuple[np.ndarray, np.ndarray]:
    """collider primitives (Cube / Sphere / Cylinder / Capsule, as PhysX sees them) as triangles in the stage frame"""
    import trimesh
    from pxr import UsdGeom
    if prim.IsA(UsdGeom.Cube):
        m = trimesh.creation.box(extents=[float(prim.GetAttribute("size").Get() or 2.0)] * 3)
    elif prim.IsA(UsdGeom.Sphere):
        m = trimesh.creation.icosphere(subdivisions=2, radius=float(prim.GetAttribute("radius").Get() or 1.0))
    elif prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Capsule):
        r = float(prim.GetAttribute("radius").Get() or 1.0)
        h = float(prim.GetAttribute("height").Get() or 2.0)
        m = trimesh.creation.cylinder(radius=r, height=h + (2 * r if prim.IsA(UsdGeom.Capsule) else 0), sections=16)
        ax = str(prim.GetAttribute("axis").Get() or "Z")
        if ax == "X":
            m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
        elif ax == "Y":
            m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    else:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    X = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0))
    V = (np.c_[m.vertices, np.ones(len(m.vertices))] @ X)[:, :3]
    return V, np.asarray(m.faces)


def usd_meshes(usd: str, path_map=None, collision_only: bool = True, skip: Sequence[str] = ()) -> List[tuple]:
    """collision geometry of a USD (world frame of that stage) as PhysX sees it: meshes under a collision API with
    collisions enabled (physics:collisionEnabled false = off, e.g. a visual mesh replaced by bmkgen box colliders) and
    collider primitives (Cube / Sphere / Cylinder / Capsule); falls back to every visible mesh when the file has no
    collider; cached on path + mtime"""
    from pxr import Usd, UsdGeom
    f = Path(usd)
    key = hashlib.sha1(f"{f.resolve()}|{f.stat().st_mtime_ns}|{collision_only}|{sorted(skip)}|v2".encode()).hexdigest()[:16]
    cf = CACHE / f"usd_{key}.pkl"
    if cf.exists():
        try:
            return pickle.loads(cf.read_bytes())
        except Exception:  # noqa: BLE001
            pass
    st = open_stage(usd, path_map)
    root = st.GetPseudoRoot().GetPath()
    out_c, out_all = [], []
    it = iter(Usd.PrimRange(st.GetPseudoRoot()))
    for prim in it:
        ps = str(prim.GetPath())
        if any(ps.startswith(s) for s in skip):
            it.PruneChildren()
            continue
        is_mesh = prim.IsA(UsdGeom.Mesh)
        is_prim = prim.IsA(UsdGeom.Gprim) and not is_mesh
        if not (is_mesh or is_prim):
            continue
        coll = _has_collision(prim, root)
        if coll and not _coll_enabled(prim):
            continue
        if is_prim:
            if not coll:
                continue
            V, F = _prim_tris(prim)
        else:
            img = UsdGeom.Imageable(prim)
            if not coll and img.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            V, F = _tris(prim)
        if not len(F):
            continue
        (out_c if coll else out_all).append((ps, V.astype(np.float32), F.astype(np.int32)))
    out = out_c if (out_c or not collision_only) else out_all
    if not collision_only:
        out = out_c + out_all
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cf.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
    os.replace(tmp, cf)
    return out


def merge(meshes) -> Tuple[np.ndarray, np.ndarray]:
    Vs, Fs, n = [], [], 0
    for _, V, F in meshes:
        Vs.append(V)
        Fs.append(F + n)
        n += len(V)
    if not Vs:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
    return np.concatenate(Vs), np.concatenate(Fs)


class SceneMeshes:
    """collider triangles of the background USD in world frame"""

    def __init__(self, usd: str, path_map=None, z_max: float = 2.4):
        t0 = time.time()
        self.meshes = usd_meshes(usd, path_map, collision_only=True)
        f = Path(usd)
        self.key = f"{f.resolve()}|{f.stat().st_mtime_ns}"
        self.z_max = z_max
        self.box = np.array([[V.min(0), V.max(0)] for _, V, _ in self.meshes]).reshape(-1, 2, 3)
        self.n_tri = int(sum(len(F) for _, _, F in self.meshes))
        self.secs = time.time() - t0

    @staticmethod
    def _near(lo, hi, c, radius):
        m = np.zeros(len(lo), bool)
        for x, y in c:
            dx = np.maximum(0, np.maximum(lo[:, 0] - x, x - hi[:, 0]))
            dy = np.maximum(0, np.maximum(lo[:, 1] - y, y - hi[:, 1]))
            m |= dx * dx + dy * dy < radius * radius
        return m

    def occupancy(self, pitch: float):
        """(occ bool grid, origin) of every collider triangle between z 0.03 and z_max, built once per scene file
        (~1-2 min for the 33 M triangle store) and cached next to the mesh cache"""
        if getattr(self, "_occ", None) is not None and self._occ[2] == pitch:
            return self._occ[0], self._occ[1]
        key = hashlib.sha1(f"{self.key}|{pitch}|{self.z_max}|occ2".encode()).hexdigest()[:16]
        cf = CACHE / f"occ_{key}.npz"
        if cf.exists():
            z = np.load(cf)
            occ, o = np.unpackbits(z["bits"])[: int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool), z["origin"]
        else:
            lo = self.box[:, 0].min(0)
            hi = self.box[:, 1].max(0)
            lo[2], hi[2] = 0.03, self.z_max
            o = lo - pitch
            dims = np.ceil((hi - o) / pitch).astype(int) + 2
            occ = np.zeros(dims, bool)
            for _, V, F in self.meshes:
                P = surface_points(V, F, pitch * 0.5)
                P = P[(P[:, 2] > lo[2]) & (P[:, 2] < hi[2])]
                if not len(P):
                    continue
                idx = np.floor((P - o) / pitch).astype(np.int64)
                occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
            CACHE.mkdir(parents=True, exist_ok=True)
            tmp = CACHE / f"occ_{key}.{os.getpid()}.npz"
            np.savez_compressed(tmp, bits=np.packbits(occ.ravel()), shape=np.array(occ.shape), origin=o)
            os.replace(tmp, cf)
        self._occ = (occ, o, pitch)
        return occ, o

    def shell(self, centre_xy, radius: float, pitch: float) -> Tuple[np.ndarray, np.ndarray]:
        """closed voxel surface of the scene within a square of half side radius around centre_xy"""
        occ, o = self.occupancy(pitch)
        c = np.asarray(centre_xy, float)
        i0 = np.maximum(0, np.floor((np.r_[c - radius, 0] - o) / pitch).astype(int))
        i1 = np.minimum(occ.shape, np.ceil((np.r_[c + radius, 99] - o) / pitch).astype(int))
        i0[2], i1[2] = 0, occ.shape[2]
        sub = occ[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]]
        return occ_shell(sub, o + i0 * pitch, pitch)

    def crop(self, centres_xy, radius: float) -> Tuple[np.ndarray, np.ndarray]:
        """triangles within radius (xy) of any centre, above the floor (z > 2 cm) and below z_max"""
        c = np.asarray(centres_xy, float).reshape(-1, 2)
        sel = np.nonzero(self._near(self.box[:, 0], self.box[:, 1], c, radius))[0]
        Ts = []
        for i in sel:
            _, V, F = self.meshes[i]
            T = V[F]
            lo, hi = T.min(1), T.max(1)
            k = self._near(lo, hi, c, radius) & (lo[:, 2] < self.z_max) & (hi[:, 2] > 0.02)
            Ts.append(T[k])
        T = np.concatenate(Ts) if Ts else np.zeros((0, 3, 3), np.float32)
        return T.reshape(-1, 3), np.arange(len(T) * 3, dtype=np.int32).reshape(-1, 3)


def surface_points(V, F, pitch: float) -> np.ndarray:
    """points on the triangles no farther apart than pitch (vertices, centroids, barycentric grid on large ones)"""
    T = np.asarray(V, np.float32)[np.asarray(F)]
    if not len(T):
        return np.zeros((0, 3), np.float32)
    L = np.max(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2), axis=1)
    n = np.maximum(1, np.ceil(L / pitch)).astype(int)
    pts = [T.reshape(-1, 3), T.mean(1)]
    big = n > 1
    for k in np.unique(n[big]):
        Tk = T[n == k]
        ab = np.array([(a, b) for a in range(k + 1) for b in range(k + 1 - a)], np.float32) / k
        w = np.c_[ab, 1 - ab.sum(1)]
        pts.append(np.einsum("pk,tkd->tpd", w, Tk).reshape(-1, 3))
    return np.concatenate(pts)


def voxel_shell(V, F, pitch: float = 0.025, lo=None, hi=None) -> Tuple[np.ndarray, np.ndarray]:
    """watertight boxy surface (faces between occupied and free voxels) of the voxels the triangles touch: a few 100 k
    triangles instead of millions, closed (signed distance well defined), at most pitch / 2 fatter than the input"""
    P = surface_points(V, F, pitch * 0.5)
    if lo is not None:
        k = np.all((P >= lo) & (P <= hi), axis=1)
        P = P[k]
    if not len(P):
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
    o = P.min(0) - pitch
    idx = np.floor((P - o) / pitch).astype(np.int64)
    dims = idx.max(0) + 2
    occ = np.zeros(dims, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return occ_shell(occ, o, pitch)


_FACES = {(1, 0, 0): [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], (-1, 0, 0): [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
          (0, 1, 0): [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)], (0, -1, 0): [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
          (0, 0, 1): [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], (0, 0, -1): [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]}


def occ_shell(occ: np.ndarray, origin, pitch: float) -> Tuple[np.ndarray, np.ndarray]:
    """boundary faces (outward, counter-clockwise) of an occupancy grid whose voxel (0,0,0) starts at origin"""
    dims = np.array(occ.shape)
    pad = np.pad(occ, 1)
    quads = []
    for d, cor in _FACES.items():
        nb = pad[1 + d[0]: 1 + d[0] + dims[0], 1 + d[1]: 1 + d[1] + dims[1], 1 + d[2]: 1 + d[2] + dims[2]]
        c = np.argwhere(occ & ~nb)
        if len(c):
            quads.append(c[:, None, :] + np.asarray(cor)[None])
    if not quads:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
    Q = np.concatenate(quads).astype(np.float32) * pitch + np.asarray(origin, np.float32)
    Vq = Q.reshape(-1, 3)
    b = np.arange(len(Q)) * 4
    Fq = np.concatenate([np.stack([b, b + 1, b + 2], 1), np.stack([b, b + 2, b + 3], 1)]).astype(np.int32)
    return Vq.astype(np.float32), Fq


def planar(x, y, yaw_rad, z=0.0) -> np.ndarray:
    T = np.eye(4)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1.0]]
    T[:3, 3] = [x, y, z]
    return T


def object_meshes(objects: List[dict], path_map=None) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """{name: (V world, F)} of layout objects [{name, usd (host or container path), xyz, yaw (deg)}]"""
    out = {}
    for o in objects:
        usd = _remap(str(o["usd"]), path_map)
        if not usd or not Path(usd).exists():
            continue
        V, F = merge(usd_meshes(usd, path_map, collision_only=True))
        if not len(F):
            continue
        T = planar(o["xyz"][0], o["xyz"][1], math.radians(float(o.get("yaw", 0.0))), o["xyz"][2])
        out[o["name"]] = ((np.c_[V, np.ones(len(V))] @ T.T)[:, :3].astype(np.float32), F)
    return out


# ---------------------------------------------------------------------------------------------- robot
FIT_LINKS = ["base_link", "torso_link1", "torso_link2", "torso_link3", "torso_link4", "zed_link"] + \
    [f"{s}_arm_link{i}" for s in ("left", "right") for i in range(1, 8)]
FIT_PITCH = 0.01
FIT_COVER = 0.93            # stop when this share of the link's interior voxels is inside a sphere
FIT_MAX = 24                # spheres per link at most
FIT_RMIN = 0.012


def fit_link_spheres(urdf: str) -> Dict[str, list]:
    """spheres INSIDE each link's URDF collision mesh (the convex hulls PhysX collides with): greedy largest inscribed
    sphere (distance transform of the voxelised mesh) until FIT_COVER of the interior is covered. R1A's cuRobo spheres
    stick out 3-14 cm (torso_link4 one 0.15 m ball), which made successful baseline layouts collide; cached"""
    import xml.etree.ElementTree as ET
    import trimesh
    from scipy import ndimage
    f = Path(urdf)
    cf = CACHE / f"spheres_{hashlib.sha1(f.read_bytes()).hexdigest()[:10]}_{FIT_PITCH}_{FIT_COVER}_{FIT_MAX}_hull.json"
    if cf.exists():
        import json
        return json.loads(cf.read_text())
    root = ET.parse(urdf).getroot()
    out = {}
    for l in root.findall("link"):
        name = l.get("name")
        if name not in FIT_LINKS:
            continue
        parts = []
        els = [c for c in l.findall("collision") if c.find("geometry") is not None and c.find("geometry").find("mesh") is not None
               and (f.parent / c.find("geometry").find("mesh").get("filename")).exists()]
        if not els:            # collision meshes not shipped (WS copy of the R1A URDF): the visual meshes
            els = [c for c in l.findall("visual") if c.find("geometry") is not None and c.find("geometry").find("mesh") is not None
                   and (f.parent / c.find("geometry").find("mesh").get("filename")).exists()]
        for c in els:
            m = c.find("geometry").find("mesh")
            mesh = trimesh.load(str((f.parent / m.get("filename")).resolve()), force="mesh")
            sc = [float(v) for v in (m.get("scale") or "1 1 1").split()]
            mesh.apply_scale(sc)
            o = c.find("origin")
            if o is not None:
                xyz = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
                rpy = [float(v) for v in (o.get("rpy") or "0 0 0").split()]
                T = trimesh.transformations.euler_matrix(*rpy, axes="sxyz")
                T[:3, 3] = xyz
                mesh.apply_transform(T)
            parts.append(mesh)
        if not parts:
            continue
        mesh = trimesh.util.concatenate(parts).convex_hull     # PhysX: one convex hull per link (URDF *-col-0)
        vg = mesh.voxelized(FIT_PITCH).fill()
        occ = vg.matrix.copy()
        dist = ndimage.distance_transform_edt(np.pad(occ, 1))[1:-1, 1:-1, 1:-1] * FIT_PITCH
        idx = np.argwhere(occ)
        pts = vg.indices_to_points(idx)
        d = dist[occ]
        covered = np.zeros(len(pts), bool)
        sph = []
        while len(sph) < FIT_MAX and covered.mean() < FIT_COVER:
            cand = np.where(covered, -1.0, d)
            # the biggest sphere that still covers something new: score = radius among uncovered centres
            i = int(np.argmax(cand))
            r = float(d[i])
            if r < FIT_RMIN:
                break
            c = pts[i]
            sph.append({"center": [round(float(v), 4) for v in c], "radius": round(r, 4)})
            covered |= np.linalg.norm(pts - c, axis=1) <= r + FIT_PITCH * 0.5
        out[name] = sph
    import json
    CACHE.mkdir(parents=True, exist_ok=True)
    cf.write_text(json.dumps(out))
    return out


def r1pro_robot_dict(urdf: str, lock: Optional[Dict[str, float]] = None) -> dict:
    """cuRobo kinematics dict of the R1 Pro + Wuji hand (see the module doc)"""
    import xml.etree.ElementTree as ET
    import yaml
    r1a = yaml.safe_load(open(R1A_YAML))["robot_cfg"]["kinematics"]
    root = ET.parse(urdf).getroot()
    links = {l.get("name") for l in root.findall("link")}
    movable = [j.get("name") for j in root.findall("joint") if j.get("type") not in ("fixed",)]
    if SPHERES == "fit":
        spheres = fit_link_spheres(urdf)
    else:
        spheres = {k: v for k, v in r1a["collision_spheres"].items() if k in links and k not in DROP_LINKS}
    spheres["right_arm_link7"] = list(spheres.get("right_arm_link7", [])) + [{"center": c, "radius": r - SPHERE_BUFFER}
                                                                             for c, r in HAND_SPHERES]
    spheres["attached_object"] = [{"center": [0, 0, 0], "radius": -10.0}] * ATTACH_N
    parent = {j.find("child").get("link"): (j.get("name"), j.find("parent").get("link"), j.get("type"))
              for j in root.findall("joint")}
    used = set()
    for l in list(spheres) + ["right_arm_link7"]:
        while l in parent:
            jn, l, ty = parent[l]
            if ty != "fixed":
                used.add(jn)
    movable = [j for j in movable if j in used]
    lk = {j: 0.0 for j in movable if j not in ACTIVE}
    lk.update(lock or {})
    ign = {}
    for k, v in (r1a.get("self_collision_ignore") or {}).items():
        if k in spheres:
            ign[k] = [x for x in v if x in spheres]
    ign.setdefault("right_arm_link7", [])
    ign["right_arm_link7"] = sorted(set(ign["right_arm_link7"] + ["attached_object", "right_arm_link6", "right_arm_link5"]))
    ign["attached_object"] = ["right_arm_link6", "right_arm_link5"]
    ign.setdefault("torso_link4", [])
    ign["torso_link4"] = sorted(set(ign["torso_link4"] + ["right_arm_link1", "right_arm_link2", "left_arm_link1", "left_arm_link2"]))
    names = ACTIVE + sorted(lk)
    return {"kinematics": {
        "urdf_path": str(urdf), "asset_root_path": str(Path(urdf).parent), "base_link": "base_link",
        "ee_link": "right_arm_link7", "link_names": ["right_arm_link7"], "lock_joints": lk,
        "extra_links": {"attached_object": {"parent_link_name": "right_arm_link7", "link_name": "attached_object",
                                            "fixed_transform": [0, 0, 0, 1, 0, 0, 0], "joint_type": "FIXED",
                                            "joint_name": "attach_joint"}},
        "collision_link_names": sorted(spheres), "collision_spheres": spheres, "collision_sphere_buffer": SPHERE_BUFFER,
        "self_collision_ignore": ign, "self_collision_buffer": {}, "use_global_cumul": True,
        "cspace": {"joint_names": names, "retract_config": [0.0] * len(names),
                   "null_space_weight": [1.0] * len(names), "cspace_distance_weight": [1.0] * len(names),
                   "max_acceleration": 15.0, "max_jerk": 500.0}}}


def _limit_urdf(urdf: str) -> str:
    """copy of the URDF with the torso limits of the reference solution's IK (r1pro.TORSO_SEARCH) and the continuous
    wheel joints made revolute (cuRobo needs limits)"""
    import xml.etree.ElementTree as ET
    f = Path(urdf)
    out = CACHE / f"r1pro_{hashlib.sha1(f.read_bytes()).hexdigest()[:10]}_s5.urdf"
    if out.exists():
        return str(out)
    tree = ET.parse(urdf)
    for j in tree.getroot().findall("joint"):
        n = j.get("name")
        if j.get("type") == "continuous":
            j.set("type", "revolute")
            lim = j.find("limit")
            if lim is None:
                lim = ET.SubElement(j, "limit", {"effort": "10", "velocity": "10"})
            lim.set("lower", "-3.14")
            lim.set("upper", "3.14")
        if n in TORSO_LIMITS:
            lim = j.find("limit")
            lim.set("lower", str(TORSO_LIMITS[n][0]))
            lim.set("upper", str(TORSO_LIMITS[n][1]))
    for m in tree.getroot().iter("mesh"):                      # absolute mesh paths: the copy lives elsewhere
        fn = m.get("filename", "")
        if fn and not fn.startswith(("package:", "/")):
            m.set("filename", str((f.parent / fn).resolve()))
    CACHE.mkdir(parents=True, exist_ok=True)
    tree.write(out)
    return str(out)


class R1World:
    def __init__(self, urdf: str, device: str = "cuda:0", mesh_cache: int = 12, n_tri_hint: int = 0,
                 activation: float = 0.01, mem_fraction: float = 0.2):
        import torch
        from curobo.geom.sdf.world import CollisionCheckerType
        from curobo.geom.types import Mesh, WorldConfig
        from curobo.types.base import TensorDeviceType
        from curobo.types.math import Pose
        from curobo.types.robot import JointState, RobotConfig
        from curobo.wrap.model.robot_world import RobotWorld, RobotWorldConfig
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig
        self.torch, self.Mesh, self.WorldConfig, self.Pose, self.JointState = torch, Mesh, WorldConfig, Pose, JointState
        self.PlanConfig = MotionGenPlanConfig
        try:
            torch.cuda.set_per_process_memory_fraction(mem_fraction)
        except Exception:  # noqa: BLE001
            pass
        self.ta = TensorDeviceType(device=torch.device(device))
        self.robot_dict = r1pro_robot_dict(_limit_urdf(urdf))
        robot = RobotConfig.from_dict(self.robot_dict, self.ta)
        empty = WorldConfig(mesh=[Mesh(name="dummy", vertices=[[9, 9, 9], [9.01, 9, 9], [9, 9.01, 9]],
                                       faces=[[0, 1, 2]], pose=[0, 0, 0, 1, 0, 0, 0])])
        t0 = time.time()
        cfg = MotionGenConfig.load_from_robot_config(
            robot, empty, self.ta, collision_checker_type=CollisionCheckerType.MESH,
            collision_cache={"mesh": mesh_cache, "obb": 4}, use_cuda_graph=False, interpolation_dt=0.05,
            num_trajopt_seeds=4, num_graph_seeds=2, collision_activation_distance=activation,
            self_collision_check=True, self_collision_opt=True, position_threshold=0.01, rotation_threshold=0.05,
            trajopt_tsteps=32)
        self.mg = MotionGen(cfg)
        self.mg.warmup(enable_graph=True, warmup_js_trajopt=False)
        rw_cfg = RobotWorldConfig.load_from_config(robot, None, self.ta, world_collision_checker=self.mg.world_coll_checker,
                                                   collision_activation_distance=0.0)
        self.rw = RobotWorld(rw_cfg)
        self.rw.kinematics = self.mg.kinematics          # one sphere set (attached object shared)
        self.joint_names = list(self.mg.kinematics.joint_names)
        self.init_s = time.time() - t0

    # world
    def set_world(self, meshes: Dict[str, Tuple[np.ndarray, np.ndarray]], T_base: np.ndarray):
        """replace the world (cuRobo caches warp meshes by name: every update gets fresh names, the cache is cleared)"""
        Tinv = np.linalg.inv(T_base)
        self._gen = getattr(self, "_gen", 0) + 1
        self.names = {}
        obs = []
        for name, (V, F) in meshes.items():
            if not len(F):
                continue
            Vb = (np.c_[V, np.ones(len(V))] @ Tinv.T)[:, :3].astype(np.float32)
            nm = f"{name}__{self._gen}"
            self.names[name] = nm
            obs.append(self.Mesh(name=nm, vertices=Vb, faces=np.asarray(F, np.int32), pose=[0, 0, 0, 1, 0, 0, 0]))
        if not obs:
            obs = [self.Mesh(name=f"dummy__{self._gen}", vertices=np.array([[9, 9, 9], [9.01, 9, 9], [9, 9.01, 9]], np.float32),
                             faces=np.array([[0, 1, 2]], np.int32), pose=[0, 0, 0, 1, 0, 0, 0])]
        try:
            self.mg.world_coll_checker.clear_cache()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.mg.world_coll_checker._wp_mesh_cache = {}          # noqa: SLF001 - drop the old warp meshes
        except Exception:  # noqa: BLE001
            pass
        self.mg.update_world(self.WorldConfig(mesh=obs))

    def enable(self, name: str, on: bool):
        try:
            self.mg.world_coll_checker.enable_obstacle(self.names.get(name, name), on)
        except Exception:  # noqa: BLE001 - absent obstacle
            pass

    # held object
    def attach_box(self, size, T_l7_obj: np.ndarray, shrink: float = 0.01):
        """held object = box size (x, y, z) at T_l7_obj (object frame centre in link7) as spheres, radius shrunk"""
        sx, sy, sz = [max(0.01, float(v)) for v in size]
        r = max(0.008, min(sx, sy, sz) / 2 - shrink)
        nx, ny, nz = [max(1, int(math.ceil(v / (2 * r)))) for v in (sx, sy, sz)]
        ax = [np.linspace(-s / 2 + r, s / 2 - r, n) if n > 1 else np.zeros(1) for s, n in ((sx, nx), (sy, ny), (sz, nz))]
        P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        if len(P) > ATTACH_N:
            P = P[np.linspace(0, len(P) - 1, ATTACH_N).astype(int)]
        Pl = (np.c_[P, np.ones(len(P))] @ np.asarray(T_l7_obj, float).T)[:, :3]
        S = np.zeros((ATTACH_N, 4))
        S[:, 3] = -10.0
        S[:len(Pl), :3], S[:len(Pl), 3] = Pl, r
        self.mg.attach_spheres_to_robot(sphere_tensor=self.torch.as_tensor(S, dtype=torch_float(self.torch), device=self.ta.device))

    def detach(self):
        self.mg.detach_spheres_from_robot()

    # queries
    def _q(self, qs: List[Dict[str, float]]):
        return self.torch.as_tensor([[float(q.get(n, 0.0)) for n in self.joint_names] for q in qs],
                                    dtype=torch_float(self.torch), device=self.ta.device)

    def collide(self, qs: List[Dict[str, float]]):
        """per config: (deepest single-sphere world penetration (m), its link, self-collision value)"""
        if not qs:
            return np.zeros(0), [], np.zeros(0)
        Q = self._q(qs)
        st = self.mg.kinematics.get_state(Q)
        sph = st.link_spheres_tensor                                   # (B, n, 4)
        B, n = sph.shape[0], sph.shape[1]
        d = self.rw.get_collision_distance(sph.reshape(B * n, 1, 1, 4).contiguous()).view(B, n).cpu().numpy()
        d_s = self.rw.get_self_collision_distance(sph.view(B, 1, n, 4)).view(-1).cpu().numpy()
        j = d.argmax(1)
        if not hasattr(self, "_sph_link"):
            kc = self.mg.kinematics.kinematics_config
            self._sph_link = ["?"] * kc.link_spheres.shape[0]
            for ln in self.robot_dict["kinematics"]["collision_link_names"]:
                try:
                    for i in kc.get_sphere_index_from_link_name(ln).tolist():
                        self._sph_link[i] = ln
                except Exception:  # noqa: BLE001
                    pass
        return d.max(1), [self._sph_link[i] if i < len(self._sph_link) else "?" for i in j], d_s

    def plan(self, q_start: Dict[str, float], T_goal: np.ndarray, check_start: bool = True, attempts: int = 2,
             timeout: float = 2.0) -> dict:
        from scipy.spatial.transform import Rotation
        t0 = time.time()
        js = self.JointState.from_position(self._q([q_start]), joint_names=self.joint_names)
        qx = Rotation.from_matrix(np.asarray(T_goal)[:3, :3]).as_quat()
        goal = self.Pose(position=self.torch.as_tensor([T_goal[:3, 3]], dtype=torch_float(self.torch), device=self.ta.device),
                         quaternion=self.torch.as_tensor([[qx[3], qx[0], qx[1], qx[2]]], dtype=torch_float(self.torch),
                                                         device=self.ta.device))
        cfg = self.PlanConfig(max_attempts=attempts, enable_graph=True, enable_graph_attempt=1, timeout=timeout,
                              check_start_validity=check_start)
        try:
            r = self.mg.plan_single(js, goal, cfg)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "status": f"error {type(e).__name__}: {str(e)[:120]}", "time_s": round(time.time() - t0, 2)}
        ok = bool(r.success.view(-1)[0].item()) if r.success is not None else False
        out = {"ok": ok, "status": str(getattr(r, "status", "")), "time_s": round(time.time() - t0, 2)}
        if ok:
            p = r.get_interpolated_plan()
            out["q_end"] = dict(zip(p.joint_names, p.position[-1].cpu().numpy().tolist()))
            out["n"] = int(p.position.shape[0])
        return out


def torch_float(torch):
    return torch.float32
