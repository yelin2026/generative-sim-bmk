"""cuRobo world + robot models for create_bmk (shared by the R1 Pro reference solution's motion planner,
bmkgen/curobo_planner.py, and the s5 layout prefilter). Imports without cuRobo / torch: only numpy, and pxr for the scene.

Scene -> cuRobo world (SceneGeom)
    sg = SceneGeom.from_usd(task_or_scene_usd)          # every collision prim except the robot (/World/Robot)
    w  = sg.world(T_world_base, obj_T={name: 4x4}, exclude={"Cola"}, radius=1.8)
         -> {"cuboid": {...}, "mesh": {...}}  cuRobo WorldConfig dict, poses in the robot base frame
  collision prims (UsdPhysics.CollisionAPI, physics:collisionEnabled not false):
    Cube / Sphere / Cylinder / Capsule      oriented box (OBB of the shape)
    Mesh, convexHull or small (< SMALL_M)   oriented box of its points (product items, bins)
    Mesh, triangle / decomposition, large   triangle mesh (shelves, counters, tables: a box would fill the shelf)
  an object that carries bmkgen_colliders (s1b collider set, e.g. the cart's basket walls) uses only those.
  rigid objects under /World/Objects follow obj_T (ground truth at plan time); the rest is static.

URDF -> cuRobo robot (r1pro_robot_cfg)
    cfg = r1pro_robot_cfg(urdf)                          # {"robot_cfg": {"kinematics": ..}} for MotionGenConfig
  cspace: torso_joint1-3 + right_arm_joint1-7 (torso_joint4, the left arm and the steering / wheels locked);
  ee = right_arm_link7 (callers convert tool poses with their own tool offset); collision spheres from
  bmkgen/data/r1pro_curobo_spheres.json (cuRobo fit_spheres_to_mesh of the URDF collision meshes,
  tools/r1pro/curobo_spheres.py) + the Wuji Hand 2.2 on link7 (WUJI_SPHERES, hand frame of r1pro_hand: fingers -z,
  palm normal +y); "attached_object" link on link7 for a held object (object_spheres()).
"""
from __future__ import annotations

import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPHERES_JSON = ROOT / "bmkgen" / "data" / "r1pro_curobo_spheres.json"
SMALL_M = 0.6            # mesh collider with a bounding-box diagonal below this -> oriented box
MESH_MAX_TRIS = 60000    # larger meshes are decimated by face striding (cuRobo builds a warp BVH per mesh)

R1_TORSO = ["torso_joint1", "torso_joint2", "torso_joint3"]
R1_ARM = [f"right_arm_joint{k}" for k in range(1, 8)]
R1_CSPACE = R1_TORSO + R1_ARM
R1_LOCK_DEFAULT = {"torso_joint4": 0.0, **{f"left_arm_joint{k}": 0.0 for k in range(1, 8)}}
R1_COLLISION_LINKS = (["base_link", "torso_link1", "torso_link2", "torso_link3", "torso_link4", "zed_link"]
                      + [f"left_arm_link{k}" for k in range(1, 8)] + [f"right_arm_link{k}" for k in range(1, 8)]
                      + ["attached_object"])
# Wuji Hand 2.2 in the right_arm_link7 frame (r1pro_hand: mount (-0.0295, 0, -0.03), fingers along -z, palm normal +y,
# thumb on +x; power TCP (-0.03, 0.056, -0.13)): palm 2 x 3, open fingers 3 x 2, thumb. x, y, z, r
WUJI_SPHERES = ([[x, 0.0, z, 0.032] for x in (-0.05, -0.012) for z in (-0.06, -0.10, -0.14)]
                + [[x, 0.012, z, 0.02] for x in (-0.065, -0.035, -0.005) for z in (-0.18, -0.215)]
                + [[0.025, 0.03, -0.085, 0.022]])
ATTACH_N = 16            # pre-allocated spheres of the held object


# ---------------------------------------------------------------------------------------------------- robot
def _urdf_joints(urdf: str):
    r = ET.parse(urdf).getroot()
    out = {}
    for j in r.findall("joint"):
        lim = j.find("limit")
        out[j.get("name")] = {"type": j.get("type"), "parent": j.find("parent").get("link"),
                              "child": j.find("child").get("link"),
                              "lower": float(lim.get("lower", 0)) if lim is not None else 0.0,
                              "upper": float(lim.get("upper", 0)) if lim is not None else 0.0}
    return out


def limited_urdf(urdf: str, limits: Dict[str, tuple], out_dir: Optional[str] = None) -> str:
    """copy of the URDF with the given joints' limits replaced (written next to nothing else: kinematics only, the
    mesh paths stay relative to the original folder, which the cuRobo config passes as asset_root_path)"""
    import hashlib
    if not limits:
        return str(urdf)
    src = Path(urdf).read_bytes()
    h = hashlib.sha256(src + json.dumps(sorted((k, list(v)) for k, v in limits.items())).encode()).hexdigest()[:12]
    d = Path(out_dir or os.environ.get("TMPDIR", "/tmp")) / "bmkgen_curobo"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{Path(urdf).stem}_lim_{h}.urdf"
    if not out.exists():
        r = ET.fromstring(src)
        for j in r.findall("joint"):
            if j.get("name") in limits and j.find("limit") is not None:
                lo, hi = limits[j.get("name")]
                j.find("limit").set("lower", str(float(lo)))
                j.find("limit").set("upper", str(float(hi)))
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(ET.tostring(r))
        tmp.replace(out)
    return str(out)


def r1pro_torso_limits() -> Dict[str, tuple]:
    """the torso range the R1 Pro reference solution searches (tools/xrobot/robots/r1pro.json torso_search, OmniGibson
    postures): 12-08 GRS-3 L1/L3 cuRobo used torso_joint3 1.47 rad (search range ends at 1.2) for a low-shelf squat and
    the torso stalled 0.1 rad short against the shelf"""
    cfg = json.loads((ROOT / "tools/xrobot/robots/r1pro.json").read_text())
    return {k: tuple(v) for k, v in (cfg.get("torso_search") or {}).items()}


def load_spheres(path: Path = SPHERES_JSON) -> Dict[str, list]:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def r1pro_robot_cfg(urdf: str, spheres: Optional[Dict[str, list]] = None, lock: Optional[Dict[str, float]] = None,
                    cspace: Optional[List[str]] = None, retract: Optional[Dict[str, float]] = None,
                    hand: bool = True, sphere_buffer: float = 0.005, torso_limits: bool = False) -> dict:
    """cuRobo robot config dict of the R1 Pro (right arm + torso planning, everything else locked)"""
    cspace = list(cspace or R1_CSPACE)
    asset_root = str(Path(urdf).parent)
    if torso_limits:
        urdf = limited_urdf(urdf, r1pro_torso_limits())
    jinfo = _urdf_joints(urdf)
    lock = dict(R1_LOCK_DEFAULT, **(lock or {}))
    sph = dict(spheres if spheres is not None else load_spheres())
    sph = {k: v for k, v in sph.items() if k == "_ignore" or not k.startswith("_") and isinstance(v, list)}
    coll = [l for l in R1_COLLISION_LINKS if l in sph or l == "attached_object" or (l == "right_arm_link7" and hand)]
    cs = {l: [{"center": s[:3], "radius": s[3]} for s in sph.get(l, [])] for l in coll if l != "attached_object"}
    if hand:
        cs.setdefault("right_arm_link7", [])
        cs["right_arm_link7"] = cs["right_arm_link7"] + [{"center": s[:3], "radius": s[3]} for s in WUJI_SPHERES]
    cs = {k: v for k, v in cs.items() if v}
    coll = [l for l in coll if l in cs or l == "attached_object"]
    # self collision: links within two joints of each other never count (the sphere fits overlap at the joints)
    parent = {v["child"]: v["parent"] for v in jinfo.values()}

    def up(l, n):
        out = [l]
        for _ in range(n):
            l = parent.get(l)
            if l is None:
                break
            out.append(l)
        return out

    ignore = {}
    for a, v in (sph.get("_ignore") or {}).items():            # OmniGibson's pairs
        if a in coll:
            ignore[a] = set(x for x in v if x in coll)
    for a in coll:
        ig = set()
        for b in coll:
            if a == b:
                continue
            if b in up(a, 3) or a in up(b, 3):
                ig.add(b)
        if a in ("right_arm_link7", "attached_object"):
            ig |= {"right_arm_link6", "right_arm_link5", "attached_object", "right_arm_link7"} - {a}
        ignore[a] = ig | set(ignore.get(a, ()))
    ignore = {a: sorted(v) for a, v in ignore.items()}
    for t in ("torso_link3", "torso_link4", "zed_link"):          # the shoulders sit in the chest
        for s in ("left", "right"):
            ignore.setdefault(f"{s}_arm_link1", [])
            ignore[f"{s}_arm_link1"] = sorted(set(ignore[f"{s}_arm_link1"]) | {t})
            ignore.setdefault(f"{s}_arm_link2", [])
            ignore[f"{s}_arm_link2"] = sorted(set(ignore[f"{s}_arm_link2"]) | {t})
    names = cspace + [j for j in lock if j not in cspace]
    retract = retract or {}
    rc = [float(retract.get(j, lock.get(j, 0.0))) for j in names]
    w = [3.0 if j.startswith("torso") else 1.0 for j in names]
    kin = {
        "urdf_path": str(urdf),
        "asset_root_path": asset_root,
        "base_link": "base_link",
        "ee_link": "right_arm_link7",
        "link_names": ["right_arm_link7"],
        "collision_link_names": coll,
        "collision_spheres": cs,
        "collision_sphere_buffer": sphere_buffer,
        "extra_collision_spheres": {"attached_object": ATTACH_N},
        "extra_links": {"attached_object": {"parent_link_name": "right_arm_link7", "link_name": "attached_object",
                                            "fixed_transform": [0, 0, 0, 1, 0, 0, 0], "joint_type": "FIXED",
                                            "joint_name": "attach_joint"}},
        "self_collision_ignore": ignore,
        "self_collision_buffer": {l: 0.0 for l in coll},
        "use_global_cumul": True,
        "mesh_link_names": [],
        "lock_joints": {j: float(v) for j, v in lock.items()},
        "cspace": {"joint_names": names, "retract_config": rc, "null_space_weight": [1.0] * len(names),
                   "cspace_distance_weight": w, "max_jerk": 500.0, "max_acceleration": 15.0},
    }
    return {"robot_cfg": {"kinematics": kin}}


def object_spheres(size_m, T_link_obj: np.ndarray, n: int = ATTACH_N, shrink: float = 0.9) -> List[List[float]]:
    """spheres (x, y, z, r in the link frame) filling an object's box (size_m, centred at its origin) held at
    T_link_obj; padded to n with far-away zero spheres (cuRobo ignores r < 0)"""
    sx, sy, sz = [float(v) for v in size_m]
    r = 0.5 * min(sx, sy, sz) * shrink
    nx, ny, nz = [max(1, int(math.ceil(v / (2 * r)))) for v in (sx, sy, sz)]
    pts = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                p = np.array([(-sx / 2 + r) + (sx - 2 * r) * (i / max(1, nx - 1)) if nx > 1 else 0.0,
                              (-sy / 2 + r) + (sy - 2 * r) * (j / max(1, ny - 1)) if ny > 1 else 0.0,
                              (-sz / 2 + r) + (sz - 2 * r) * (k / max(1, nz - 1)) if nz > 1 else 0.0, 1.0])
                pts.append((T_link_obj @ p)[:3].tolist() + [r])
    if len(pts) > n:
        idx = np.linspace(0, len(pts) - 1, n).round().astype(int)
        pts = [pts[i] for i in idx]
    while len(pts) < n:
        pts.append([0.0, 0.0, 0.0, -10.0])
    return pts


# ---------------------------------------------------------------------------------------------------- scene
def _mat(gm) -> np.ndarray:
    """pxr Gf.Matrix4d (row vectors) -> 4x4 column-vector transform"""
    return np.array(gm, dtype=float).T


def _quat_wxyz(R: np.ndarray):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]


def pose7(T: np.ndarray) -> List[float]:
    return [float(v) for v in T[:3, 3]] + [float(v) for v in _quat_wxyz(T[:3, :3])]


def _split_scale(M: np.ndarray):
    """4x4 with scale -> (rigid 4x4, scale xyz)"""
    s = np.linalg.norm(M[:3, :3], axis=0)
    s = np.where(s < 1e-9, 1.0, s)
    R = M[:3, :3] / s
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
        s[2] *= -1
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, M[:3, 3]
    return T, np.abs(s)


class SceneGeom:
    """collision geometry of a scene, items in their object's frame (rigid objects) or the world (static)"""

    def __init__(self, items: list, obj_T0: Dict[str, np.ndarray]):
        self.items = items              # dict(name, obj, kind, T (4x4, obj or world frame), dims | verts/faces, lo, hi)
        self.obj_T0 = obj_T0            # USD world pose of each rigid object root

    @classmethod
    def from_usd(cls, usd: str, skip: Iterable[str] = ("/World/Robot",), objects_root: str = "/World/Objects",
                 time=None) -> "SceneGeom":
        from pxr import Usd, UsdGeom, UsdPhysics
        st = Usd.Stage.Open(str(usd))
        tc = Usd.TimeCode.Default()
        xc = UsdGeom.XformCache(tc)
        skip = tuple(skip)
        obj_T0, items = {}, []
        objs_prim = st.GetPrimAtPath(objects_root)
        obj_roots = {}
        if objs_prim:
            for ch in objs_prim.GetChildren():
                obj_roots[str(ch.GetPath())] = ch.GetName()
                obj_T0[ch.GetName()] = _split_scale(_mat(xc.GetLocalToWorldTransform(ch)))[0]
        with_colliders = {p for p in obj_roots if st.GetPrimAtPath(p + "/bmkgen_colliders")}
        for p in st.Traverse():
            path = str(p.GetPath())
            if path.startswith(skip) or not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            en = p.GetAttribute("physics:collisionEnabled")
            if en and en.Get() is False:
                continue
            root = next((r for r in obj_roots if path.startswith(r + "/")), None)
            if root in with_colliders and "/bmkgen_colliders/" not in path:
                continue
            obj = obj_roots.get(root) if root else None
            M = _mat(xc.GetLocalToWorldTransform(p))
            it = cls._item(p, M)
            if it is None:
                continue
            it["name"] = path.replace("/", "_").strip("_")[-120:]
            it["obj"] = obj
            if obj is not None:                         # into the object frame
                Ti = np.linalg.inv(obj_T0[obj])
                it["T"] = Ti @ it["T"]
                if "verts" in it:
                    it["verts"] = (Ti[:3, :3] @ it["verts"].T).T + Ti[:3, 3]
            items.append(it)
        return cls(items, obj_T0)

    @staticmethod
    def _item(p, M):
        from pxr import UsdGeom
        t = p.GetTypeName()
        T, s = _split_scale(M)
        if t == "Cube":
            size = float(p.GetAttribute("size").Get() or 2.0)
            dims = s * size
        elif t == "Sphere":
            dims = s * 2 * float(p.GetAttribute("radius").Get() or 1.0)
        elif t in ("Cylinder", "Capsule"):
            r = float(p.GetAttribute("radius").Get() or 1.0)
            h = float(p.GetAttribute("height").Get() or 1.0) + (2 * r if t == "Capsule" else 0.0)
            ax = str(p.GetAttribute("axis").Get() or "Z")
            d = np.array([2 * r, 2 * r, 2 * r])
            d["XYZ".index(ax)] = h
            dims = s * d
        elif t == "Mesh":
            pts = np.asarray(p.GetAttribute("points").Get() or [], float)
            if len(pts) == 0:
                return None
            pts = pts * s                                   # scaled, in the rigid frame T
            lo, hi = pts.min(0), pts.max(0)
            ap = p.GetAttribute("physics:approximation")
            ap = ap.Get() if ap else None
            if ap == "convexHull" or float(np.linalg.norm(hi - lo)) < SMALL_M:
                Tc = T.copy()
                Tc[:3, 3] = T[:3, :3] @ ((lo + hi) / 2) + T[:3, 3]
                return SceneGeom._box(Tc, hi - lo)
            cnt = np.asarray(p.GetAttribute("faceVertexCounts").Get() or [], int)
            idx = np.asarray(p.GetAttribute("faceVertexIndices").Get() or [], int)
            faces, k = [], 0
            for c in cnt:                                    # fan triangulation
                for j in range(1, c - 1):
                    faces.append((idx[k], idx[k + j], idx[k + j + 1]))
                k += c
            faces = np.asarray(faces, int)
            if len(faces) > MESH_MAX_TRIS:
                faces = faces[:: int(math.ceil(len(faces) / MESH_MAX_TRIS))]
            verts = (T[:3, :3] @ pts.T).T + T[:3, 3]         # world (or later object) frame
            wl, wh = verts.min(0), verts.max(0)
            return {"kind": "mesh", "T": np.eye(4), "verts": verts, "faces": faces, "lo": wl, "hi": wh}
        else:
            return None
        return SceneGeom._box(T, dims)

    @staticmethod
    def _box(T, dims):
        dims = np.maximum(np.abs(np.asarray(dims, float)), 0.005)
        c = np.array([[sx, sy, sz] for sx in (-.5, .5) for sy in (-.5, .5) for sz in (-.5, .5)]) * dims
        w = (T[:3, :3] @ c.T).T + T[:3, 3]
        return {"kind": "cuboid", "T": T, "dims": dims, "lo": w.min(0), "hi": w.max(0)}

    def world(self, T_world_base: np.ndarray, obj_T: Optional[Dict[str, np.ndarray]] = None,
              exclude: Iterable[str] = (), radius: float = 1.8, z_max: float = 2.4) -> dict:
        """cuRobo WorldConfig dict in the base frame: items within radius (xy) of the base, rigid objects at obj_T"""
        obj_T = obj_T or {}
        exclude = set(exclude)
        Tbw = np.linalg.inv(T_world_base)
        c = T_world_base[:2, 3]
        cub, mesh = {}, {}
        for it in self.items:
            if it["obj"] in exclude:
                continue
            if it["obj"] is not None:
                Tw = np.asarray(obj_T.get(it["obj"], self.obj_T0[it["obj"]]), float)
            else:
                Tw = np.eye(4)
            if it["obj"] is None:
                lo, hi = it["lo"], it["hi"]
            else:                                   # moved with its object: its USD box shifted by the object's move
                d = Tw[:3, 3] - self.obj_T0[it["obj"]][:3, 3]
                lo, hi = it["lo"] + d - 0.3, it["hi"] + d + 0.3
            # xy distance of the box to the base, floor-level items (z_hi < 0.02) dropped
            dx = max(lo[0] - c[0], 0.0, c[0] - hi[0])
            dy = max(lo[1] - c[1], 0.0, c[1] - hi[1])
            if math.hypot(dx, dy) > radius or hi[2] < 0.02 or lo[2] > z_max:
                continue
            if it["kind"] == "cuboid":
                cub[it["name"]] = {"dims": [float(v) for v in it["dims"]], "pose": pose7(Tbw @ Tw @ it["T"])}
            else:
                Tm = Tbw @ Tw
                v = (Tm[:3, :3] @ it["verts"].T).T + Tm[:3, 3]
                mesh[it["name"]] = {"vertices": v.tolist(), "faces": it["faces"].tolist(), "pose": [0, 0, 0, 1, 0, 0, 0]}
        return {"cuboid": cub, "mesh": mesh}

    def summary(self):
        k = {}
        for it in self.items:
            k[it["kind"]] = k.get(it["kind"], 0) + 1
        return {"items": len(self.items), **k, "objects": sorted(self.obj_T0)}


def default_curobo_python() -> Optional[str]:
    """the cuRobo venv: env CUROBO_PYTHON, the sim hosts' CPFS venv, the workstation venv"""
    for p in (os.environ.get("CUROBO_PYTHON"),
              "/mnt/training/robot_learning/users/yelin/sim/venvs/curobo_r1/bin/python",
              "/home/yelin/codes/venvs/curobo_bmk/bin/python"):
        if p and os.path.exists(p):
            return p
    return None
