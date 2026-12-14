"""Geometry helpers (trimesh + pxr): load any mesh / USD prim as a trimesh, normalize axes and units,
convex hull / box fitting for cavities, antipodal grasp sampling, stable poses, cavity detection,
orthographic point-splat renders (no OpenGL) for the LLM.

Conventions: matrices are 4x4 row-vector (USD / Gf style): p_world = [p, 1] @ M, translation in the last row.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh

MESH_EXTS = (".obj", ".glb", ".gltf", ".stl", ".ply", ".off", ".dae")
USD_EXTS = (".usd", ".usda", ".usdc", ".usdz")


# ----------------------------------------------------------------------------- files / stages
def main_file(path) -> Path:
    """an asset path may be a directory: pick its main USD (asset.json entrypoint > <dir>.usd* > asset/Aligned > largest)"""
    p = Path(path)
    if p.is_file():
        return p
    if not p.is_dir():
        raise FileNotFoundError(str(p))
    aj = p / "asset.json"
    if aj.exists():
        try:
            ep = json.loads(aj.read_text()).get("entrypoint")
            if ep and (p / ep).is_file():
                return p / ep
        except Exception:
            pass
    cands = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in USD_EXTS]
    for stem in (p.name, "asset", "Aligned"):
        for ext in (".usda", ".usd", ".usdc", ".usdz"):
            if (p / f"{stem}{ext}") in cands:
                return p / f"{stem}{ext}"
    if not cands:
        cands = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in MESH_EXTS]
    if not cands:
        raise FileNotFoundError(f"no USD / mesh file in {p}")
    return max(cands, key=lambda f: f.stat().st_size)


def open_stage(path):
    from pxr import Usd
    st = Usd.Stage.Open(str(path))
    if st is None:
        raise RuntimeError(f"cannot open USD {path}")
    return st


def stage_axes(stage) -> Tuple[str, float]:
    """(up axis, metres per unit) from stage metadata"""
    from pxr import UsdGeom
    return str(UsdGeom.GetStageUpAxis(stage)), float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)


def norm_matrix(up: str = "Z", mpu: float = 1.0) -> np.ndarray:
    """4x4 row-vector matrix mapping source coords to Z-up metres (Y-up: +90 deg about X, y->z, z->-y)"""
    R = np.eye(4)
    if str(up).upper() == "Y":
        R[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    S = np.diag([mpu, mpu, mpu, 1.0])
    return R @ S


def gf2np(m) -> np.ndarray:
    return np.array([[m[i][j] for j in range(4)] for i in range(4)], dtype=float)


def np2gf(a):
    from pxr import Gf
    return Gf.Matrix4d(*[float(x) for x in np.asarray(a, float).ravel()])


def xf(points, M) -> np.ndarray:
    P = np.asarray(points, float).reshape(-1, 3)
    return P @ M[:3, :3] + M[3, :3]


# ----------------------------------------------------------------------------- USD -> trimesh
def _fan(counts, idx) -> np.ndarray:
    counts = np.asarray(counts, int)
    idx = np.asarray(idx, int)
    ntri = np.clip(counts - 2, 0, None)
    if ntri.sum() == 0:
        return np.zeros((0, 3), int)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    f = np.repeat(starts, ntri)
    k = np.arange(ntri.sum()) - np.repeat(np.cumsum(ntri) - ntri, ntri)
    return np.stack([idx[f], idx[f + k + 1], idx[f + k + 2]], 1)


def _axis_rot(axis: str) -> np.ndarray:
    """rotation (row-vector 3x3) taking +Z to the given axis token"""
    if axis == "X":
        return np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float)
    if axis == "Y":
        return np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    return np.eye(3)


def _prim_local_mesh(p) -> Optional[trimesh.Trimesh]:
    from pxr import UsdGeom
    if p.IsA(UsdGeom.Mesh):
        g = UsdGeom.Mesh(p)
        pts, cnt, idx = g.GetPointsAttr().Get(), g.GetFaceVertexCountsAttr().Get(), g.GetFaceVertexIndicesAttr().Get()
        if not pts or not cnt or not idx:
            return None
        return trimesh.Trimesh(np.asarray(pts, float), _fan(cnt, idx), process=False)
    if p.IsA(UsdGeom.Cube):
        s = UsdGeom.Cube(p).GetSizeAttr().Get() or 2.0
        return trimesh.creation.box(extents=[s, s, s])
    if p.IsA(UsdGeom.Sphere):
        return trimesh.creation.icosphere(subdivisions=2, radius=UsdGeom.Sphere(p).GetRadiusAttr().Get() or 1.0)
    for T in (UsdGeom.Cylinder, UsdGeom.Capsule, UsdGeom.Cone):
        if p.IsA(T):
            g = T(p)
            r, h = g.GetRadiusAttr().Get() or 1.0, g.GetHeightAttr().Get() or 2.0
            m = (trimesh.creation.cylinder(radius=r, height=h, sections=24) if T is UsdGeom.Cylinder else
                 trimesh.creation.capsule(radius=r, height=h) if T is UsdGeom.Capsule else
                 trimesh.creation.cone(radius=r, height=h))
            ax = g.GetAxisAttr().Get() or "Z"
            m.vertices = m.vertices @ _axis_rot(ax)
            return m
    return None


def prim_mesh(stage, prim_path=None, purposes: Sequence[str] = ("default", "render"), include_invisible=False,
              rel_to=None, collision_only=False, extra=np.eye(4)) -> trimesh.Trimesh:
    """all geometry under a prim as one trimesh in world coords (or relative to prim `rel_to`), then @ extra.
    purposes: imageable purposes to keep (colliders are often 'guide'); collision_only keeps PhysicsCollisionAPI prims"""
    from pxr import Usd, UsdGeom, UsdPhysics
    root = stage.GetPrimAtPath(str(prim_path)) if prim_path else (stage.GetDefaultPrim() or stage.GetPseudoRoot())
    if not root or not root.IsValid():
        raise ValueError(f"no prim {prim_path}")
    xc = UsdGeom.XformCache()
    ref = np.eye(4)
    if rel_to is not None:
        ref = np.linalg.inv(gf2np(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(str(rel_to)))))
    parts = []
    it = iter(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    for p in it:
        img = UsdGeom.Imageable(p)
        if img:
            if not include_invisible and img.ComputeVisibility() == UsdGeom.Tokens.invisible:
                it.PruneChildren()
                continue
            if str(img.ComputePurpose()) not in purposes:
                it.PruneChildren()
                continue
        if collision_only and not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        m = _prim_local_mesh(p)
        if m is None or len(m.faces) == 0:
            continue
        M = gf2np(xc.GetLocalToWorldTransform(p)) @ ref @ extra
        parts.append(trimesh.Trimesh(xf(m.vertices, M), m.faces, process=False))
    if not parts:
        return trimesh.Trimesh()
    out = trimesh.util.concatenate(parts)
    out.merge_vertices()
    return out


def load_mesh_file(path) -> trimesh.Trimesh:
    """obj/glb/stl/ply/... as one trimesh in file units (scene graph transforms applied)"""
    m = trimesh.load(str(path), force="mesh", process=True)
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise ValueError(f"no triangles in {path}")
    return m


def guess_file_axes(path, mesh) -> Tuple[str, float, List[str]]:
    """(up, metres per unit, doubts) for a bare mesh file: glTF is Y-up metres by spec; others by extent heuristics"""
    ext = Path(path).suffix.lower()
    doubts = []
    up = "Y" if ext in (".glb", ".gltf", ".obj", ".dae") else "Z"
    if ext in (".obj", ".stl", ".ply", ".off"):
        doubts.append(f"up axis of {ext} guessed as {up}")
    e = float(mesh.extents.max())
    mpu = 1.0
    if ext not in (".glb", ".gltf"):
        if e > 50:
            mpu = 0.001
        elif e > 5:
            mpu = 0.01
        if mpu != 1.0 or e < 0.005:
            doubts.append(f"units guessed from extent {e:.3g} -> {mpu} m/unit")
    return up, mpu, doubts


# ----------------------------------------------------------------------------- shape analysis
def bbox(mesh) -> Tuple[np.ndarray, np.ndarray]:
    return np.asarray(mesh.bounds[0], float), np.asarray(mesh.bounds[1], float)


def convex_hull(mesh) -> trimesh.Trimesh:
    return mesh.convex_hull


def solid_volume(mesh) -> Tuple[float, str]:
    """(volume m^3, how): watertight mesh volume, else convex hull volume (an upper bound)"""
    try:
        if mesh.is_watertight and abs(mesh.volume) > 0:      # an inside-out shell has a negative volume
            return float(abs(mesh.volume)), "watertight"
    except Exception:
        pass
    return float(mesh.convex_hull.volume), "convex_hull"


def stable_poses(mesh, n: int = 5, min_prob: float = 0.02) -> List[Tuple[np.ndarray, float]]:
    """most probable resting poses (4x4 column-vector transforms from trimesh, origin on the plane z=0)"""
    try:
        T, P = trimesh.poses.compute_stable_poses(mesh.convex_hull, n_samples=1)
    except Exception:
        return []
    out = [(np.asarray(t), float(p)) for t, p in zip(T, P) if p >= min_prob]
    return out[:n]


def surface_points(mesh, n: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    pts, fi = trimesh.sample.sample_surface(mesh, int(n), seed=seed)
    return np.asarray(pts), np.asarray(mesh.face_normals[fi])


def height_map(mesh, cell: float = 0.01, n: Optional[int] = None):
    """top-down max height per xy cell (rays from above, approximated by dense surface sampling).
    returns H (nx, ny) with -inf where empty, and (x0, y0) of cell [0, 0]"""
    lo, hi = bbox(mesh)
    if n is None:
        n = int(np.clip(mesh.area / cell ** 2 * 12, 50_000, 1_500_000))
    pts, _ = surface_points(mesh, n)
    nx, ny = (np.ceil((hi[:2] - lo[:2]) / cell).astype(int) + 1)
    ij = np.clip(((pts[:, :2] - lo[:2]) / cell).astype(int), 0, [nx - 1, ny - 1])
    H = np.full((nx, ny), -np.inf)
    np.maximum.at(H, (ij[:, 0], ij[:, 1]), pts[:, 2])
    return H, (lo[0], lo[1])


def cavity_box(mesh, cell: float = 0.0, min_depth: float = 0.03, min_area_frac: float = 0.04) -> Optional[dict]:
    """open-top cavity (basket, cart, cup, box): the largest region of the top-down height map that is lower than
    its surroundings and not connected to the outside. returns {"lo","hi"} inner box in mesh coords (+ rim/floor)

    cell 0 (the default) picks the grid from the footprint. A fixed 1 cm grid cannot see the mouth of a small
    container: the sr33 FINE-2 battery holder is 4.6 cm across with a 2.2 cm mouth, which rasterises to about
    2x2 cells and never reaches the 4-cell minimum below, so it was annotated with no cavity at all and the task
    it is named after ("insert the battery") was judged on the bounding box instead (12-13)."""
    from scipy import ndimage
    lo, hi = bbox(mesh)
    if not cell:
        cell = min(0.01, max(0.002, float(min(hi[0] - lo[0], hi[1] - lo[1])) / 12.0))
    H, (x0, y0) = height_map(mesh, cell)
    zr = hi[2] - lo[2]
    if zr < min_depth:
        return None
    best = None
    for L in np.linspace(lo[2] + 0.1 * zr, hi[2] - 0.02 * zr, 40):
        low = ~(H >= L)                                      # empty cells count as low (outside)
        lab, k = ndimage.label(np.pad(low, 1, constant_values=True))
        lab = lab[1:-1, 1:-1]
        outside = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        for c in range(1, k + 1):
            if c in outside:
                continue
            m = lab == c
            if m.sum() < max(4, min_area_frac * H.size) or np.isinf(H[m]).mean() > 0.3:
                continue
            if best is None or m.sum() > best[1].sum():
                best = (L, m)
    if best is None:
        return None
    L, m = best
    hs = H[m][np.isfinite(H[m])]
    floor = float(np.percentile(hs, 60)) if len(hs) else float(lo[2])
    ring = ndimage.binary_dilation(m, iterations=2) & ~m & np.isfinite(H)
    rim = float(np.median(H[ring])) if ring.any() else float(L)
    if rim - floor < min_depth:
        return None
    ii, jj = np.nonzero(m)
    xlo, xhi = x0 + ii.min() * cell, x0 + (ii.max() + 1) * cell
    ylo, yhi = y0 + jj.min() * cell, y0 + (jj.max() + 1) * cell
    return {"lo": [float(xlo), float(ylo), floor], "hi": [float(xhi), float(yhi), rim],
            "area_m2": float(m.sum() * cell * cell), "depth_m": rim - floor}


CASTER_RADIUS_M = 0.03              # cavity_boxes: sphere casters under a tall undercarriage ...
CASTER_MIN_UNDERCARRIAGE_M = 0.12   # ... more than this from the cavity floor down to the lowest point (cart wheels)
CASTERS = __import__("os").environ.get("BMKGEN_CART_CASTERS", "1") != "0"   # 0: plain base box (sub-test D, 12-01)


def cavity_boxes(mesh, inner: dict, wall: float = 0.015, vox: float = 0.03, max_extra: int = 6) -> List[dict]:
    """box colliders for a cavity object: floor + 4 walls around the inner box, one box for everything below the
    floor (chassis / wheels; a tall undercarriage gets the box above four sphere casters instead) and one per
    connected cluster of the remaining geometry (handles).
    each box: {"name", "center": [x,y,z], "size": [sx,sy,sz]} in mesh coords (casters also "shape": "sphere",
    "radius")"""
    from scipy import ndimage
    ilo, ihi = np.array(inner["lo"], float), np.array(inner["hi"], float)
    flo = ilo[2] - wall
    boxes = []

    def add(name, lo, hi):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        if np.all(hi - lo > 1e-4):
            boxes.append({"name": name, "center": ((lo + hi) / 2).tolist(), "size": (hi - lo).tolist()})

    add("floor", [ilo[0] - wall, ilo[1] - wall, flo], [ihi[0] + wall, ihi[1] + wall, ilo[2]])
    add("wall_xn", [ilo[0] - wall, ilo[1] - wall, flo], [ilo[0], ihi[1] + wall, ihi[2]])
    add("wall_xp", [ihi[0], ilo[1] - wall, flo], [ihi[0] + wall, ihi[1] + wall, ihi[2]])
    add("wall_yn", [ilo[0], ilo[1] - wall, flo], [ihi[0], ilo[1], ihi[2]])
    add("wall_yp", [ilo[0], ihi[1], flo], [ihi[0], ihi[1] + wall, ihi[2]])
    pts, _ = surface_points(mesh, 200_000, seed=1)
    pad = wall + vox
    env = np.all((pts >= np.r_[ilo[:2] - pad, flo - vox]) & (pts <= np.r_[ihi[:2] + pad, ihi[2] + vox]), axis=1)
    rest = pts[~env]
    below = rest[rest[:, 2] < flo]
    if len(below) > 50:
        blo, bhi = below.min(0), np.r_[below[:, :2].max(0), flo]
        r = CASTER_RADIUS_M
        if CASTERS and flo - blo[2] > CASTER_MIN_UNDERCARRIAGE_M and np.all(bhi[:2] - blo[:2] > 4 * r):
            # tall undercarriage (cart): chassis box above four sphere casters at the footprint corners, sphere
            # bottoms at the wheel bottoms. A box reaching the floor slid flat on the scanned floor and its leading
            # edge caught on a bump (12-01 cap cart L1 s8: cart rose 8 mm and stopped, 300-440 N push, grips torn off)
            add("base", np.r_[blo[:2], blo[2] + 2 * r], bhi)
            for i, (cx, cy) in enumerate([(blo[0] + r, blo[1] + r), (blo[0] + r, bhi[1] - r),
                                          (bhi[0] - r, blo[1] + r), (bhi[0] - r, bhi[1] - r)]):
                boxes.append({"name": f"caster{i}", "shape": "sphere", "center": [float(cx), float(cy), float(blo[2] + r)],
                              "size": [2 * r, 2 * r, 2 * r], "radius": r})
        else:
            add("base", blo, bhi)
    other = rest[rest[:, 2] >= flo]
    if len(other) > 50:
        o0 = other.min(0)
        ijk = ((other - o0) / vox).astype(int)
        G = np.zeros(ijk.max(0) + 1, bool)
        G[tuple(ijk.T)] = True
        lab, k = ndimage.label(G, structure=np.ones((3, 3, 3)))
        pl = lab[tuple(ijk.T)]
        sizes = sorted(((np.sum(pl == c), c) for c in range(1, k + 1)), reverse=True)
        for i, (cnt, c) in enumerate(sizes[:max_extra]):
            if cnt < 50:
                break
            q = other[pl == c]
            add(f"part{i}", q.min(0), q.max(0))
    return boxes


def box_coverage(mesh, boxes: List[dict], tol: float = 0.01) -> float:
    """fraction of surface samples inside some box (+tol): how well the box colliders cover the shape"""
    pts, _ = surface_points(mesh, 20_000, seed=2)
    inside = np.zeros(len(pts), bool)
    for b in boxes:
        c, s = np.array(b["center"]), np.array(b["size"]) / 2 + tol
        inside |= np.all(np.abs(pts - c) <= s, axis=1)
    return float(inside.mean())


# ----------------------------------------------------------------------------- grasps
def _free_beyond(mesh, origins, dirs, own_tri, clear: float, parts=()) -> np.ndarray:
    """True where nothing but the point's own face lies along the direction within `clear` of each surface point.
    The ray starts 1 mm behind the point, so a coincident face of a touching part (cubelets) counts as blocking."""
    back = 1e-3
    dirs = np.asarray(dirs, float)
    o = np.asarray(origins, float) - dirs * back
    loc, ray, tri = mesh.ray.intersects_location(o, dirs, multiple_hits=True)
    free = np.ones(len(o), bool)
    if len(loc):
        dd = np.einsum("ij,ij->i", loc - o[ray], dirs[ray])
        near = (tri != np.asarray(own_tri)[ray]) & (dd > back - 2e-4) & (dd < back + clear)
        free[ray[near]] = False
    # a point just outside the face that lies inside another closed part (touching cubelets: the intersector merges
    # their coincident faces into one hit, so the ray test above cannot see them)
    probe = np.asarray(origins, float) + dirs * min(clear, 2e-3)
    for part in parts:
        idx = np.nonzero(free)[0]
        if len(idx) == 0:
            break
        lo, hi = part.bounds
        inb = np.all((probe[idx] > lo) & (probe[idx] < hi), axis=1)
        if inb.any():
            free[idx[inb][part.contains(probe[idx[inb]])]] = False
    return free


def _closed_parts(mesh, max_parts: int = 400) -> list:
    """the watertight connected parts of a multi-part mesh (empty for a single part / too many parts)"""
    try:
        parts = mesh.split(only_watertight=False)
    except Exception:  # noqa: BLE001
        return []
    return [p for p in parts if p.is_watertight] if 1 < len(parts) <= max_parts else []


def antipodal_grasps(mesh, max_width: float, margin: float = 0.01, n_samples: int = 1500, mu: float = 0.5,
                     n_keep: int = 24, min_width: float = 0.01, com=None, seed: int = 0,
                     clear: float = 0.015, support_z=None, support_clear: float = 0.003) -> List[dict]:
    """antipodal two-finger grasps: surface sample p, ray inward along -n to the exit point q; keep pairs whose
    exit normal is inside the friction cone and whose width fits the jaw. Each grasp gets approach directions
    perpendicular to the closing axis (top-down preferred when possible, else horizontal).
    support_z: the object rests on the plane z = support_z (mesh coords): a jaw needs room below its contact, its
    finger (clear thick along the closing axis) must stay support_clear above that plane, so a thin rim close to the
    table cannot be pinched with a near-vertical closing axis
    returns dicts {pos, approach, closing, width_m, kind, score} in mesh coords"""
    if len(mesh.faces) == 0:
        return []
    if mesh.is_watertight and mesh.volume < 0:          # inside-out shell (12-01: the paper-ball tissue, 0 grasps)
        mesh = mesh.copy()
        mesh.invert()
    pts, fi = trimesh.sample.sample_surface(mesh, int(n_samples), seed=seed)
    pts, fi = np.asarray(pts), np.asarray(fi)
    nrm = np.asarray(mesh.face_normals[fi])
    d = -nrm
    loc, ray, tri = mesh.ray.intersects_location(pts + d * 1e-4, d, multiple_hits=True)
    if len(loc) == 0:
        return []
    dist = np.einsum("ij,ij->i", loc - pts[ray], d[ray])
    ok = dist > min_width * 0.5
    loc, ray, tri, dist = loc[ok], ray[ok], tri[ok], dist[ok]
    if clear and len(loc):
        # a jaw contact must be reachable from outside: free space beyond p (along +n) and beyond q (along d).
        # Internal faces (a Rubik's cube's cubelets, inner shells) otherwise give grasps narrower than the object
        # (12-01: 5.7 cm cube -> 1.9 cm grasps)
        parts = _closed_parts(mesh)
        p_free = _free_beyond(mesh, pts, nrm, fi, clear, parts)
        q_free = _free_beyond(mesh, loc, d[ray], tri, clear, parts)
        ok = p_free[ray] & q_free
        loc, ray, tri, dist = loc[ok], ray[ok], tri[ok], dist[ok]
        if len(loc) == 0:
            return []
    order = np.lexsort((dist, ray))                       # first exit beyond min distance per ray
    loc, ray, tri, dist = loc[order], ray[order], tri[order], dist[order]
    first = np.r_[True, ray[1:] != ray[:-1]]
    loc, ray, tri, dist = loc[first], ray[first], tri[first], dist[first]
    cos_cone = math.cos(math.atan(mu))
    align = np.einsum("ij,ij->i", mesh.face_normals[tri], d[ray])
    keep = (align >= cos_cone) & (dist >= min_width) & (dist <= max_width - margin)
    if not keep.any():
        return []
    p, q, w, al, cl = pts[ray[keep]], loc[keep], dist[keep], align[keep], d[ray[keep]]
    if support_z is not None and len(p):
        un = cl / np.linalg.norm(cl, axis=1, keepdims=True)
        jaw = np.minimum(p[:, 2] - un[:, 2] * clear, q[:, 2] + un[:, 2] * clear)   # p's finger outside p (-d), q's beyond q (+d)
        ok = jaw >= float(support_z) + support_clear
        p, q, w, al, cl = p[ok], q[ok], w[ok], al[ok], cl[ok]
        if not len(p):
            return []
    c = (p + q) / 2
    lo, hi = bbox(mesh)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    com = np.asarray(com if com is not None else (lo + hi) / 2, float)
    z = np.array([0, 0, 1.0])
    cands = []
    for i in range(len(c)):
        closing = cl[i] / np.linalg.norm(cl[i])
        a_top = -z - closing * np.dot(-z, closing)
        approaches = []
        if np.linalg.norm(a_top) > 0.7:
            approaches.append((a_top / np.linalg.norm(a_top), "top"))
        side = np.cross(closing, z)
        if np.linalg.norm(side) > 0.5:
            side /= np.linalg.norm(side)
            h = -(c[i][:2] - com[:2])                    # approach from the side the grasp is on
            s = side if np.dot(side[:2], h) >= 0 else -side
            approaches.append((s, "pinch"))
        for a, kind in approaches:
            score = 0.4 * (al[i] - cos_cone) / (1 - cos_cone) + 0.4 * (1 - np.linalg.norm(c[i] - com) / diag) \
                + 0.2 * (1 - w[i] / max_width)
            cands.append(dict(pos=c[i].tolist(), approach=a.tolist(), closing=closing.tolist(), width_m=float(w[i]),
                              kind=kind, score=float(round(score, 4))))
    cands.sort(key=lambda g: -g["score"])
    out = []
    for g in cands:                                       # greedy diversity: position or approach must differ
        if all(np.linalg.norm(np.subtract(g["pos"], o["pos"])) > 0.01 or np.dot(g["approach"], o["approach"]) < 0.7
               for o in out):
            out.append(g)
        if len(out) >= n_keep:
            break
    return out


# ----------------------------------------------------------------------------- renders
VIEWS = {"front": (0, 2, 1, -1), "side": (1, 2, 0, 1), "top": (0, 1, 2, 1)}   # image x, image y, depth axis, camera side


def render_views(mesh, out_dir, stem: str, px: int = 384, views=("front", "side", "top")) -> List[Path]:
    """orthographic grey-shaded renders by point splatting with a z-buffer (no OpenGL). front looks along +Y
    (camera at -Y), side looks along -X (camera at +X), top looks down -Z. Same scale in all views."""
    from PIL import Image
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lo, hi = bbox(mesh)
    ext = float((hi - lo).max()) * 1.1 or 1.0
    ctr = (lo + hi) / 2
    pts, nrm = surface_points(mesh, int(min(2_000_000, px * px * 8)), seed=3)
    paths = []
    for v in views:
        ix, iy, iz, side = VIEWS[v]
        u = ((pts[:, ix] - ctr[ix]) / ext + 0.5) * (px - 1)
        w = ((pts[:, iy] - ctr[iy]) / ext + 0.5) * (px - 1)
        if v == "side":
            u = (px - 1) - u                               # camera at +X looking -X: +Y goes to the left
        depth = pts[:, iz] * side                          # larger = closer to the camera
        cam = np.zeros(3)
        cam[iz] = side
        shade = 0.25 + 0.75 * np.clip(nrm @ cam, 0, 1)
        img = np.full((px, px), 255.0)
        zb = np.full((px, px), -np.inf)
        order = np.argsort(depth)                         # paint far -> near, near wins
        for du in (0, 1):
            for dv in (0, 1):
                uu = np.clip(u.astype(int) + du, 0, px - 1)[order]
                vv = np.clip((px - 1) - (w.astype(int) + dv), 0, px - 1)[order]
                img[vv, uu] = 255 * shade[order] * 0.9
                zb[vv, uu] = depth[order]
        p = out_dir / f"{stem}_{v}.png"
        Image.fromarray(img.astype(np.uint8), "L").save(p)
        paths.append(p)
    return paths


def safe_name(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(s))
    return s if s and not s[0].isdigit() else "a_" + s
