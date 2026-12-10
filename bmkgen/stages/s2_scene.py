"""s2_scene: 场景元数据（台面/货架层板/可行走区域/家具）
Input : project.scene {usd, collision_usd, scene_meta?, objects_scope?}
Output: artifacts/s2_scene/scene_meta.json (SceneMeta), nav_grid.npz (occupancy at robot-body height), scene_top.png,
        scene_extra.json (free regions with holes, layer gaps, object bboxes, walkable components: for s5)
provided(): project.scene.scene_meta exists and validates -> stage skipped (copied into artifacts/s2_scene)
Code path (pure pxr + numpy/trimesh-style geometry on the host, no simulator):
  meshes      : every collision mesh of the scene stage with its pxr world transform (the collision layer is Y-up
                inside and placed by /World/Aligned; never assume axes), plus collision_usd when the scene does not
                reference it; scene objects (children of the Objects scope) separately: their collision meshes,
                else their visible meshes
  heightmap   : vertical rays on SURFACE_RAY_GRID_M, computed exactly by rasterizing every non-vertical triangle
                onto the ray grid (= ALL hits of every ray, not only the first; ceiling above floor+2.4 m ignored)
  surfaces    : horizontal static hits with >= 10 cm free space above, connected over neighbouring rays with
                |dz| < 8 mm, area >= 0.15 m^2 and >= 16 cm wide: counters / tables (0.3-2.2 m) and every shelf
                layer (several supports stacked in one column; layer clearance = gap to the hit above)
                outline = union of the ray cells; free_polygon = cells within SURFACE_FLAT_TOL_M of the fitted plane with
                nothing (scan clutter, scene objects) in the 30 cm above (largest part; holes in scene_extra.json)
  nav grid    : nav.build_grid: surface samples of all meshes between 0.05 m and the robot height 1.6 m -> occupancy at
                NAV_GRID_M; floor = horizontal hits at floor height; walkable = clearance >= nav radius; components
  furniture   : occupied nav cells whose obstacle top is below 2.3 m (walls / full-height structure removed),
                8-connected components, footprint + height
  objects     : prims under the Objects scope with world poses (4x4 row-major, column-vector convention: translation
                in elements 3, 7, 11), asset id from the referenced file, support = surface right below the bbox bottom
  names       : LLM names surfaces from a top-down render with ids overlaid (llm, structured output) -> review item for
                low confidence; else S01..Sn + one review item
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .. import nav, rules
from .. import provided as _provided_mod
from ..schema import *  # noqa: F401,F403

needs_isaac = False
USES_LLM = True
PROJECT_KEYS: list = ["scene"]
PROVIDED = (("scene", "scene_meta"),)   # bmkgen/provided.py
CODE_DEPS: list = ["nav.py", "sim_support.py"]

Z_TOP_ABOVE_FLOOR = 2.4          # rays start here (ceiling, lamps above are ignored)
SURF_Z_RANGE = (0.30, 2.20)      # support heights scanned
TASK_Z_RANGE = (0.55, 1.60)      # non-shelf surfaces kept (seats / benches below, cabinet tops above are not task surfaces)
REACH_FROM_FLOOR_M = 1.0         # a surface must have walkable floor (nav radius) within this distance of its outline
SURF_MIN_GAP = 0.10              # free space above a support face
SURF_DZ_TOL = 0.008              # neighbouring rays on the same surface
SURF_MIN_AREA = 0.15             # m^2
SURF_MIN_WIDTH = 0.16            # m (thin ledges / backrest tops are dropped)
FREE_CHECK_H = 0.30              # an object / clutter within this height above a cell makes it occupied
SHELF_GAP_MAX = 0.80             # a static face this close above a support = shelf layer
STRUCTURE_Z = 2.00               # obstacle tops above this = wall / full-height structure, not furniture
LOW_CONF = 0.7
SIDE_OUTPUTS = ("nav_grid.npz", "scene_extra.json", "sim_support.json", "scene_top.png")   # copied with a provided meta


# ----------------------------------------------------------------------------- stage api
def provided(ctx) -> bool:
    """the scene ships its parse result (sidecar / scene.provided.scene_meta / scene.scene_meta: path or dict) -> skip"""
    sm = _provided_mod.scene(ctx).get("scene_meta")
    try:
        if isinstance(sm, dict):
            meta = SceneMeta.from_dict(sm)
        elif sm and Path(ctx.local(sm)).exists():
            meta = SceneMeta.load(ctx.local(sm))
        else:
            return False
        ok = bool(meta.surfaces) and all(len(s.polygon) >= 3 for s in meta.surfaces)
    except Exception:
        return False
    if not ok:
        return False
    # s4 / s5 also read the s2 side outputs (nav grid, nav radius, simulator support probe). A scene_meta.json taken
    # from another project's artifacts/s2_scene brings them along; without a nav grid the stage runs (batch5 12-01:
    # provided scene_meta only -> s5 FileNotFoundError nav_grid.npz)
    side = Path(ctx.local(sm)).parent if not isinstance(sm, dict) else None
    if side is None:                        # inline dict: nothing next to it to copy (unchanged behaviour)
        pass
    elif not (side / "nav_grid.npz").exists():
        if not (ctx.art / "s2_scene" / "nav_grid.npz").exists():
            ctx.log("[s2] provided scene_meta has no nav_grid.npz next to it: running s2 for the nav grid")
            return False
    else:
        import shutil
        for name in SIDE_OUTPUTS:
            if (side / name).exists() and (side / name).resolve() != (ctx.art / "s2_scene" / name).resolve():
                ctx.path("s2_scene", name)
                shutil.copy2(side / name, ctx.art / "s2_scene" / name)
    meta.save(ctx.path("s2_scene", "scene_meta.json"))
    return True


def run(ctx) -> dict:
    t0 = time.time()
    for k in [k for k in ctx.review.items if k.startswith("s2.") and not ctx.review.decided(k)]:   # stale open items
        ctx.review.items.pop(k)
    sc = ctx.p.scene or {}
    out = ctx.art / "s2_scene"
    out.mkdir(parents=True, exist_ok=True)
    scene_usd = ctx.local(sc["usd"])
    col_usd = ctx.local(sc.get("collision_usd", "")) if sc.get("collision_usd") else ""
    asset_paths = {a["id"]: ctx.local(a["path"]) for a in (ctx.p.assets or []) if a.get("path")}
    geo = load_scene_geometry(scene_usd, col_usd, sc.get("objects_scope"), asset_paths)
    ctx.log(f"[s2] meshes: static {len(geo['static'])} tris, {len(geo['objects'])} objects "
            f"({sum(len(o['tris']) for o in geo['objects'])} tris) [{time.time() - t0:.1f}s]")
    n_off = geo.get("collision_disabled", 0)
    if n_off and not sc.get("enable_collisions"):
        ctx.review.add("s2.collision_disabled", "s2_scene", f"{n_off} scene meshes have physics:collisionEnabled = false: "
                       "s2 / s5 still plan on them, the simulator does not collide with them (objects fall through); set "
                       "scene.enable_collisions: true (s6 turns them on in the per-task scene wrapper)", source="code",
                       blocking=True, evidence={"count": n_off})
    # scene.min_walkable_m2 (12-09 sr33 8F meeting room: 0.71 m2 between table and chairs, enough to stand at the table)
    res = analyse(geo, ray_res=rules.SURFACE_RAY_GRID_M, nav_res=rules.NAV_GRID_M, log=ctx.log,
                  min_walk_m2=float(sc.get("min_walkable_m2", 1.0)))
    ctx.log(f"[s2] analysis done [{time.time() - t0:.1f}s]")

    # ---- names
    png = out / "scene_top.png"
    render_top(res, png)
    names, review = name_surfaces(ctx, res, png)
    for s, nm in zip(res["surfaces"], names):
        s["name"] = nm["name"]
        s["name_source"] = nm["source"]
        s["confidence"] = nm.get("confidence")
    render_top(res, png)                 # again with the final names

    # ---- assemble SceneMeta
    meta = SceneMeta(scene_id=Path(scene_usd).parent.name, scene_usd=sc["usd"], collision_usd=sc.get("collision_usd", ""),
                     floor_z=round(res["floor_z"], 4))
    for s in res["surfaces"]:
        meta.surfaces.append(Surface(s["name"], round(s["top_z"], 4), s["polygon"], s["free_polygon"], s["kind"], "code"))
    meta.walkable = res["walkable"]
    meta.furniture = [Furniture(f["name"], f["footprint"], round(f["height"], 3), "code") for f in res["furniture"]]
    sup = {s["id"]: s["name"] for s in res["surfaces"]}
    for o in res["objects"]:
        meta.objects.append(SceneObject(o["prim"], o["asset_id"], o["pose"], sup.get(o["support"], o["support"]), o["movable"]))
    meta.source = {"surfaces": "code", "names": "llm" if any(s["name_source"] == "llm" for s in res["surfaces"]) else "default",
                   "walkable": f"code (nav radius {nav.G2_NAV_RADIUS} m)", "furniture": "code", "objects": "provided",
                   "free_polygon": "code (largest free part, exterior only; holes in scene_extra.json)"}
    meta.save(out / "scene_meta.json")
    res["grid"].save(out / "nav_grid.npz")
    extra = {"nav_radius": nav.G2_NAV_RADIUS, "ray_res": rules.SURFACE_RAY_GRID_M,
             "surfaces": {s["name"]: {"id": s["id"], "top_z": s["top_z"], "plane": s["plane"], "kind": s["kind"],
                                      "layer_gap": s["layer_gap"], "area": s["area"], "free_area": s["free_area"],
                                      "free_geojson": s["free_geojson"], "free_static_geojson": s["free_static_geojson"],
                                      "confidence": s.get("confidence"), "name_source": s["name_source"]}
                          for s in res["surfaces"]},
             "objects": {o["prim"]: {"bbox_lo": o["bbox_lo"], "bbox_hi": o["bbox_hi"], "asset_id": o["asset_id"],
                                     "support": sup.get(o["support"], o["support"]), "ref": o["ref"]} for o in res["objects"]},
             "walkable_components": res["components"]}
    (out / "scene_extra.json").write_text(json.dumps(extra, indent=1))
    summary = {"ok": bool(res["surfaces"]) and bool(res["walkable"]), "floor_z": round(res["floor_z"], 4),
               "surfaces": {s["name"]: round(s["top_z"], 4) for s in res["surfaces"]},
               "walkable_m2": round(res["components"][0]["area"], 2) if res["components"] else 0.0,
               "furniture": len(res["furniture"]), "objects": len(res["objects"]), "review": review,
               "sec": round(time.time() - t0, 1)}
    ctx.log(f"[s2] {len(res['surfaces'])} surfaces, walkable {summary['walkable_m2']} m^2 "
            f"({len(res['components'])} components), {len(res['furniture'])} furniture, {len(res['objects'])} objects")
    if not res["components"] or len(res["components"]) > 1 and res["components"][1]["area"] > 2.0:
        ctx.review.add("s2.walkable_split", "s2_scene", "walkable floor splits into several large regions: check doors / nav radius",
                       proposed=[c["area"] for c in res["components"][:5]], source="code")
    # what the simulator's colliders support (bmkgen/sim_support.py): s4 / s5 cut the cells that cannot hold objects
    supf = out / "sim_support.json"
    if supf.exists():
        supf.unlink()
    if sc.get("sim_support", True) and (sc.get("genie_scene_dir") or sc.get("genie_scene_usd")) and meta.surfaces:
        from .. import sim_support
        try:
            sm = sim_support.run(ctx, meta)
            summary["sim_support"] = sm
            for k, v in sm.items():
                if v["cells"] and v["bad"] > 0.5 * v["cells"]:
                    ctx.review.add(f"s2.sim_support.{k}", "s2_scene", f"{k}: {v['bad']}/{v['cells']} cells not supported by the "
                                   f"simulator's colliders (median dz {v['median_dz_cm']} cm): layouts avoid them",
                                   source="code", evidence=v)
        except Exception as e:  # noqa: BLE001 - no Isaac / probe failure: s4 / s5 run without the check
            ctx.log(f"[s2] sim support probe failed ({type(e).__name__}: {e}); layouts are not checked against the colliders")
            ctx.review.add("s2.sim_support_failed", "s2_scene", f"sim support probe failed: {type(e).__name__}: {e}",
                           source="code")
    return summary


# ----------------------------------------------------------------------------- mesh loading
def _tris_of(prim, cache) -> Optional[np.ndarray]:
    from pxr import UsdGeom
    m = UsdGeom.Mesh(prim)
    pts = m.GetPointsAttr().Get()
    cnt = m.GetFaceVertexCountsAttr().Get()
    idx = m.GetFaceVertexIndicesAttr().Get()
    if not pts or not cnt or not idx:
        return None
    P = np.asarray(pts, dtype=np.float64)
    M = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)   # row-vector convention
    W = P @ M[:3, :3] + M[3, :3]
    cnt = np.asarray(cnt)
    idx = np.asarray(idx)
    starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    tris = []
    for k in range(3, int(cnt.max()) + 1):            # fan triangulation per polygon size
        sel = starts[cnt == k]
        if not len(sel):
            continue
        for t in range(1, k - 1):
            tris.append(np.stack([idx[sel], idx[sel + t], idx[sel + t + 1]], axis=1))
    if not tris:
        return None
    F = np.concatenate(tris)
    return W[F]


def _has_collision(prim) -> bool:
    from pxr import UsdPhysics
    p = prim
    while p and p.IsValid() and p.GetPath().pathString != "/":
        if p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.MeshCollisionAPI):
            return True
        p = p.GetParent()
    return False


def _collision_off(prim) -> bool:
    """the collider of this mesh (its own or an ancestor's CollisionAPI) has physics:collisionEnabled = false"""
    from pxr import UsdPhysics
    p = prim
    while p and p.IsValid() and p.GetPath().pathString != "/":
        if p.HasAPI(UsdPhysics.CollisionAPI):
            a = p.GetAttribute("physics:collisionEnabled")
            return bool(a and a.HasAuthoredValue() and a.Get() is False)
        p = p.GetParent()
    return False


def _refs(prim) -> List[str]:
    out = []
    for spec in prim.GetPrimStack():
        for lst in (spec.referenceList.prependedItems, spec.referenceList.explicitItems, spec.referenceList.addedItems):
            for r in lst:
                if r.assetPath:
                    out.append(str((Path(spec.layer.realPath).parent / r.assetPath).resolve()) if spec.layer.realPath else r.assetPath)
    return out


def load_scene_geometry(scene_usd: str, collision_usd: str = "", objects_scope: Optional[str] = None,
                        asset_paths: Optional[Dict[str, str]] = None) -> dict:
    """static collision triangles (n,3,3) + per-object triangles, all in world metres (Z up)"""
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(scene_usd)
    if UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError(f"{scene_usd}: up axis {UsdGeom.GetStageUpAxis(stage)}; s2 expects a Z-up scene stage")
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    cache = UsdGeom.XformCache()
    root = stage.GetDefaultPrim() or stage.GetPseudoRoot()
    scope = stage.GetPrimAtPath(objects_scope) if objects_scope else root.GetChild("Objects")
    scope_path = scope.GetPath().pathString + "/" if scope and scope.IsValid() else None
    static, referenced, n_off = [], False, 0
    for p in stage.Traverse():
        if not p.IsA(UsdGeom.Mesh):
            continue
        path = p.GetPath().pathString
        if scope_path and path.startswith(scope_path):
            continue
        if not _has_collision(p):
            continue
        n_off += _collision_off(p)
        t = _tris_of(p, cache)
        if t is not None:
            static.append(t)
    if collision_usd:
        cu = str(Path(collision_usd).resolve())
        for p in stage.Traverse():
            if any(str(Path(r).resolve()) == cu for r in _refs(p) if r):
                referenced = True
                break
        if not referenced:                           # collision layer delivered separately: load it as is
            cs = Usd.Stage.Open(collision_usd)
            cc = UsdGeom.XformCache()
            s = UsdGeom.GetStageMetersPerUnit(cs) / mpu
            for p in cs.Traverse():
                if p.IsA(UsdGeom.Mesh):
                    t = _tris_of(p, cc)
                    if t is not None:
                        if UsdGeom.GetStageUpAxis(cs) == "Y":
                            t = t[..., [0, 2, 1]] * [1, -1, 1]
                        static.append(t * s)
    S = np.concatenate(static) * mpu if static else np.zeros((0, 3, 3))
    objects, fixtures = [], []
    apaths = {k: str(Path(v).resolve()) for k, v in (asset_paths or {}).items()}
    if scope_path:
        for ch in scope.GetChildren():
            meshes = [p for p in Usd.PrimRange(ch) if p.IsA(UsdGeom.Mesh)]
            col = [p for p in meshes if _has_collision(p)]
            use = col or [p for p in meshes if UsdGeom.Imageable(p).ComputeVisibility() != "invisible"]
            tris = [t for t in (_tris_of(p, cache) for p in use) if t is not None]
            T = np.concatenate(tris) * mpu if tris else np.zeros((0, 3, 3))
            # movable = an ENABLED rigid body or an articulation (a fixture authored with physics:rigidBodyEnabled = false
            # is furniture: genie store "fixture_restock_counter" counted as movable, its table top was no surface)
            movable = any(p.HasAPI(UsdPhysics.ArticulationRootAPI) or (p.HasAPI(UsdPhysics.RigidBodyAPI) and
                          p.GetAttribute("physics:rigidBodyEnabled").Get() is not False) for p in Usd.PrimRange(ch))
            if not movable and len(T):              # static fixture under the objects scope: part of the furniture
                S = np.concatenate([S, T]) if len(S) else T
                fixtures.append(ch.GetPath().pathString)
                continue
            refs = _refs(ch)
            aid = None
            for r in refs:
                rr = str(Path(r).resolve())
                for k, v in apaths.items():
                    if rr == v or (Path(v).is_dir() and rr.startswith(v + "/")):
                        aid = k
            cd = ch.GetCustomData() or {}
            if aid is None:
                aid = cd.get("displayPrototype") or (Path(refs[0]).parent.name if refs else ch.GetName())
            M = np.asarray(cache.GetLocalToWorldTransform(ch), dtype=np.float64)
            pose = M.T.copy()
            pose[:3, 3] *= mpu
            objects.append({"prim": ch.GetPath().pathString, "asset_id": aid, "pose": pose.reshape(-1).round(6).tolist(),
                            "tris": T, "movable": bool(movable), "ref": refs[0] if refs else ""})
    return {"static": S, "objects": objects, "collision_disabled": n_off, "fixtures": fixtures}


# ----------------------------------------------------------------------------- ray grid
def raster_hits(T: np.ndarray, x0: float, y0: float, res: float, nx: int, ny: int, nz_min: float = 0.02,
                chunk: int = 8_000_000):
    """all hits of the vertical rays through the cell centres with the triangles T (n,3,3).
    Returns (cell flat index i*ny+j, z, |unit normal z|) for every ray-triangle intersection."""
    if not len(T):
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    n = np.cross(b - a, c - a)
    nn = np.linalg.norm(n, axis=1) + 1e-30
    nzu = np.abs(n[:, 2]) / nn
    keep = (nzu > nz_min) & (np.abs(n[:, 2]) > 1e-14)
    a, b, c, nzu, A2 = a[keep], b[keep], c[keep], nzu[keep], n[keep, 2]
    lo = np.minimum(np.minimum(a, b), c)
    hi = np.maximum(np.maximum(a, b), c)
    i0 = np.clip(np.ceil((lo[:, 0] - x0) / res - 0.5), 0, nx).astype(np.int64)
    i1 = np.clip(np.floor((hi[:, 0] - x0) / res - 0.5), -1, nx - 1).astype(np.int64)
    j0 = np.clip(np.ceil((lo[:, 1] - y0) / res - 0.5), 0, ny).astype(np.int64)
    j1 = np.clip(np.floor((hi[:, 1] - y0) / res - 0.5), -1, ny - 1).astype(np.int64)
    wi = np.maximum(i1 - i0 + 1, 0)
    wj = np.maximum(j1 - j0 + 1, 0)
    cnt = wi * wj
    sel = np.nonzero(cnt)[0]
    out_c, out_z, out_n = [], [], []
    order = sel[np.argsort(cnt[sel])]
    cum = np.cumsum(cnt[order])
    start = 0
    while start < len(order):
        base = cum[start - 1] if start else 0
        stop = int(np.searchsorted(cum, base + chunk, side="right"))
        stop = max(stop, start + 1)
        tt = order[start:stop]
        k = cnt[tt]
        ti = np.repeat(np.arange(len(tt)), k)
        off = np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k)
        w = wi[tt][ti]
        ii = i0[tt][ti] + off % w
        jj = j0[tt][ti] + off // w
        px = x0 + (ii + 0.5) * res
        py = y0 + (jj + 0.5) * res
        A, B, C = a[tt][ti], b[tt][ti], c[tt][ti]
        area = A2[tt][ti]
        e_a = (C[:, 0] - B[:, 0]) * (py - B[:, 1]) - (C[:, 1] - B[:, 1]) * (px - B[:, 0])   # weight of A
        e_b = (A[:, 0] - C[:, 0]) * (py - C[:, 1]) - (A[:, 1] - C[:, 1]) * (px - C[:, 0])   # weight of B
        e_c = (B[:, 0] - A[:, 0]) * (py - A[:, 1]) - (B[:, 1] - A[:, 1]) * (px - A[:, 0])   # weight of C
        la, lb, lc = e_a / area, e_b / area, e_c / area
        eps = -1e-9
        ins = (la >= eps) & (lb >= eps) & (lc >= eps)
        z = la * A[:, 2] + lb * B[:, 2] + lc * C[:, 2]
        out_c.append((ii * ny + jj)[ins])
        out_z.append(z[ins])
        out_n.append(nzu[tt][ti][ins])
        start = stop
    if not out_c:                                   # no triangle covers a ray-grid cell (12-09 laundry: a thin object)
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    c, z, n = np.concatenate(out_c), np.concatenate(out_z), np.concatenate(out_n)
    # a ray through a shared edge / vertex hits both triangles: drop the duplicate
    o = np.lexsort((z, c))
    c, z, n = c[o], z[o], n[o]
    keep = np.ones(len(c), bool)
    keep[1:] = (c[1:] != c[:-1]) | (np.abs(z[1:] - z[:-1]) > 1e-7)
    return c[keep], z[keep], n[keep]


def sample_surface(T: np.ndarray, spacing: float, zlo: float = -np.inf, zhi: float = np.inf,
                   max_pts: int = 6_000_000) -> np.ndarray:
    """deterministic barycentric lattice samples (spacing along the longest edge) of the triangles that reach
    into [zlo, zhi]; only samples inside the band are returned"""
    if not len(T):
        return np.zeros((0, 3))
    zmin, zmax = T[:, :, 2].min(1), T[:, :, 2].max(1)
    T = T[(zmax >= zlo) & (zmin <= zhi)]
    if not len(T):
        return np.zeros((0, 3))
    L = np.max(np.linalg.norm(T[:, [1, 2, 0]] - T, axis=2), axis=1)
    nsub = np.maximum(1, np.ceil(L / spacing)).astype(int)
    out = []
    for n in np.unique(nsub):
        tt = T[nsub == n]
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        m = (i + j) <= n
        u, v = (i[m] / n), (j[m] / n)
        per = len(u)
        step = max(1, max_pts // per)
        for s in range(0, len(tt), step):
            q = tt[s:s + step]
            P = q[:, None, 0] + u[None, :, None] * (q[:, None, 1] - q[:, None, 0]) + v[None, :, None] * (q[:, None, 2] - q[:, None, 0])
            P = P.reshape(-1, 3)
            out.append(P[(P[:, 2] >= zlo) & (P[:, 2] <= zhi)])
    return np.concatenate(out) if out else np.zeros((0, 3))


# ----------------------------------------------------------------------------- polygons
def mask_to_geom(mask: np.ndarray, x0: float, y0: float, res: float, simplify: float = 0.01):
    """union of the True cells as shapely geometry (row runs merged first, so this stays fast)"""
    from shapely.geometry import box
    from shapely.ops import unary_union
    boxes = []
    for i in np.nonzero(mask.any(axis=1))[0]:
        row = mask[i]
        d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            boxes.append(box(x0 + i * res, y0 + s * res, x0 + (i + 1) * res, y0 + e * res))
    if not boxes:
        return None
    g = unary_union(boxes)
    return g.simplify(simplify, preserve_topology=True) if simplify else g


def largest_exterior(g) -> List[Tuple[float, float]]:
    if g is None or g.is_empty:
        return []
    p = max(g.geoms, key=lambda q: q.area) if g.geom_type != "Polygon" else g
    return [(round(x, 4), round(y, 4)) for x, y in list(p.exterior.coords)[:-1]]


def _geojson(g):
    from shapely.geometry import mapping
    if g is None or g.is_empty:
        return None
    return json.loads(json.dumps(mapping(g)))


def mask_components(mask, conn8=False):
    from scipy import ndimage
    st = np.ones((3, 3)) if conn8 else None
    return ndimage.label(mask, structure=st)


# ----------------------------------------------------------------------------- analysis
def analyse(geo: dict, ray_res: float = 0.02, nav_res: float = 0.05, log=print, min_walk_m2: float = 1.0) -> dict:
    from scipy import ndimage, sparse
    from scipy.sparse.csgraph import connected_components
    S = geo["static"]
    objs = geo["objects"]
    # floor height: most common low horizontal height of the static mesh
    zall = S[:, :, 2].reshape(-1)
    t0 = time.time()
    # bounds: xy extent of the static geometry near the floor
    lowz = np.percentile(zall, 1)
    near = S[(S[:, :, 2].max(1) < lowz + 0.5)]
    lo = near[:, :, :2].reshape(-1, 2).min(0) - 0.1
    hi = near[:, :, :2].reshape(-1, 2).max(0) + 0.1
    x0, y0 = float(lo[0]), float(lo[1])
    nx, ny = int(math.ceil((hi[0] - x0) / ray_res)), int(math.ceil((hi[1] - y0) / ray_res))
    cS, zS, nS = raster_hits(S, x0, y0, ray_res, nx, ny)
    # floor = most common low horizontal face with >= 0.5 m free above (a slab's underside does not count)
    o0 = np.lexsort((zS, cS))
    c0, z0_ = cS[o0], zS[o0]
    nxt = np.where(np.concatenate([c0[1:] == c0[:-1], [False]]), np.concatenate([z0_[1:], [np.inf]]), np.inf)
    hz = z0_[(nS[o0] > 0.95) & (nxt - z0_ >= 0.5)]
    # the search window starts at the low end of these per-cell hits (area-weighted), not at the 1st percentile of the
    # mesh VERTEX heights: a scene of detailed products (genie market_2/3, store: 33 M triangles, the floor slab 16) put
    # that percentile at 0.165 m, above the real floor (-0.012 m); a shelf base was taken as the floor, walkable 0 m^2
    if len(hz):
        lowz = min(lowz, float(np.percentile(hz, 1)))
    hist, edges = np.histogram(hz[(hz > lowz - 0.1) & (hz < lowz + 1.0)], bins=np.arange(lowz - 0.1, lowz + 1.0, 0.005))
    floor_z = float(edges[np.argmax(hist)] + 0.0025)
    ztop = floor_z + Z_TOP_ABOVE_FLOOR
    m = zS < ztop
    cS, zS, nS = cS[m], zS[m], nS[m]
    log(f"[s2] ray grid {nx}x{ny} @ {ray_res} m: {len(zS)} static hits, floor z {floor_z:.3f} [{time.time() - t0:.1f}s]")
    # object hits (with an id per object)
    oc, oz, oid = [], [], []
    for k, o in enumerate(objs):
        c, z, _ = raster_hits(o["tris"], x0, y0, ray_res, nx, ny)
        oc.append(c)
        oz.append(z)
        oid.append(np.full(len(c), k))
    oc = np.concatenate(oc) if oc else np.zeros(0, np.int64)
    oz = np.concatenate(oz) if oz else np.zeros(0)

    # ---- support faces: horizontal static hits with free space above
    order = np.lexsort((zS, cS))
    c_s, z_s, n_s = cS[order], zS[order], nS[order]
    same = np.concatenate([c_s[1:] == c_s[:-1], [False]])
    z_next = np.where(same, np.concatenate([z_s[1:], [np.inf]]), np.inf)
    gap = z_next - z_s
    sup = (n_s > 0.95) & (gap >= SURF_MIN_GAP) & (z_s > floor_z + SURF_Z_RANGE[0]) & (z_s < floor_z + SURF_Z_RANGE[1])
    sc, sz, sg = c_s[sup], z_s[sup], gap[sup]
    # dedupe near-identical stacked faces (double-sided planes): keep the higher one per cell / 3 mm
    K = 4
    # layer index per cell, highest first
    o2 = np.lexsort((-sz, sc))
    sc, sz, sg = sc[o2], sz[o2], sg[o2]
    first = np.concatenate([[True], sc[1:] != sc[:-1]])
    grp_start = np.maximum.accumulate(np.where(first, np.arange(len(sc)), 0))
    layer = np.arange(len(sc)) - grp_start
    keepk = layer < K
    sc, sz, sg, layer = sc[keepk], sz[keepk], sg[keepk], layer[keepk]
    ncell = nx * ny
    Z = np.full((K, ncell), np.nan, np.float32)
    G = np.full((K, ncell), np.nan, np.float32)
    Z[layer, sc] = sz
    G[layer, sc] = sg
    Z = Z.reshape(K, nx, ny)
    G = G.reshape(K, nx, ny)
    rows, cols = [], []
    nid = np.arange(K * ncell).reshape(K, nx, ny)
    for di, dj in ((1, 0), (0, 1)):
        A = Z[:, : nx - di, : ny - dj]
        B = Z[:, di:, dj:]
        for k1 in range(K):
            for k2 in range(K):
                e = np.abs(A[k1] - B[k2]) < SURF_DZ_TOL
                if e.any():
                    ii, jj = np.nonzero(e)
                    rows.append(nid[k1, ii, jj])
                    cols.append(nid[k2, ii + di, jj + dj])
    valid = ~np.isnan(Z.reshape(-1))
    if rows:
        r = np.concatenate(rows)
        c = np.concatenate(cols)
    else:
        r = c = np.zeros(0, np.int64)
    N = K * ncell
    graph = sparse.coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(N, N)).tocsr()
    ncomp, lab = connected_components(graph, directed=False)
    lab = np.where(valid, lab, -1)
    labs, counts = np.unique(lab[lab >= 0], return_counts=True)
    min_cells = SURF_MIN_AREA / ray_res ** 2
    cand = labs[counts >= min_cells]
    log(f"[s2] {len(sc)} support rays, {len(cand)} candidate faces >= {SURF_MIN_AREA} m^2 [{time.time() - t0:.1f}s]")

    # occupancy above support: object hits and static hits per cell (sorted for interval queries)
    o_ord = np.lexsort((oz, oc))
    oc_s, oz_s = oc[o_ord], oz[o_ord]
    xs = x0 + (np.arange(nx) + 0.5) * ray_res
    ys = y0 + (np.arange(ny) + 0.5) * ray_res
    labK = lab.reshape(K, nx, ny)
    surfaces = []
    erode_it = int(round(SURF_MIN_WIDTH / 2 / ray_res))
    for L in cand:
        kk, ii, jj = np.nonzero(labK == L)
        mask = np.zeros((nx, ny), bool)
        mask[ii, jj] = True
        if erode_it and not ndimage.binary_erosion(mask, iterations=erode_it).any():
            continue
        zc = Z[kk, ii, jj].astype(np.float64)
        gc = G[kk, ii, jj].astype(np.float64)
        # plane fit z = a x + b y + c (robust: two passes)
        X = np.stack([xs[ii], ys[jj], np.ones(len(ii))], 1)
        coef, *_ = np.linalg.lstsq(X, zc, rcond=None)
        resid = zc - X @ coef
        good = np.abs(resid) < 3 * max(np.std(resid), 1e-3)
        coef, *_ = np.linalg.lstsq(X[good], zc[good], rcond=None)
        resid = zc - X @ coef
        top_z = float(np.median(np.round(zc, 4)))
        cell = ii * ny + jj
        lim = np.minimum(gc, FREE_CHECK_H)
        occ_obj = _any_in_interval(oc_s, oz_s, cell, zc + 0.003, zc + lim)
        occ_sta = _any_in_interval(c_s, z_s, cell, zc + 0.003, zc + lim)
        flat = np.abs(resid) <= rules.SURFACE_FLAT_TOL_M
        free_static = flat & ~occ_sta
        free = free_static & ~occ_obj
        fm = np.zeros((nx, ny), bool)
        fm[ii[free], jj[free]] = True
        fsm = np.zeros((nx, ny), bool)
        fsm[ii[free_static], jj[free_static]] = True
        outline = mask_to_geom(ndimage.binary_closing(mask, iterations=1) | mask, x0, y0, ray_res)
        fg = mask_to_geom(fm, x0, y0, ray_res)
        fsg = mask_to_geom(fsm, x0, y0, ray_res)
        shelf_frac = float(np.mean(gc < SHELF_GAP_MAX))
        kind = "shelf" if shelf_frac > 0.5 else ("table" if top_z - floor_z < 0.80 else "counter")
        surfaces.append({"top_z": top_z, "plane": [float(v) for v in coef], "kind": kind,
                         "layer_gap": float(np.median(gc[np.isfinite(gc)])) if np.isfinite(gc).any() else None,
                         "area": float(mask.sum() * ray_res ** 2), "free_area": float(fm.sum() * ray_res ** 2),
                         "polygon": largest_exterior(outline), "free_polygon": largest_exterior(fg),
                         "free_geojson": _geojson(fg), "free_static_geojson": _geojson(fsg),
                         "centroid": (float(xs[ii].mean()), float(ys[jj].mean())), "mask_bbox": (int(ii.min()), int(ii.max()), int(jj.min()), int(jj.max()))})
    # ---- nav grid
    spacing = 0.01
    pts = [sample_surface(S, spacing, floor_z + nav.NAV_BAND_LO, floor_z + nav.ROBOT_HEIGHT_M)]
    for o in objs:
        pts.append(sample_surface(o["tris"], spacing, floor_z + nav.NAV_BAND_LO, floor_z + nav.ROBOT_HEIGHT_M))
    P = np.concatenate(pts)
    floor_hits = (nS > 0.95) & (np.abs(zS - floor_z) < 0.04)
    fl_cells = cS[floor_hits]

    def floor_fn(origin, res, shape):
        fi = fl_cells // ny
        fj = fl_cells % ny
        fx = x0 + (fi + 0.5) * ray_res
        fy = y0 + (fj + 0.5) * ray_res
        gi = np.floor((fx - origin[0]) / res).astype(int)
        gj = np.floor((fy - origin[1]) / res).astype(int)
        cntm = np.zeros(shape, np.int32)
        ok = (gi >= 0) & (gi < shape[0]) & (gj >= 0) & (gj < shape[1])
        np.add.at(cntm, (gi[ok], gj[ok]), 1)
        f = cntm > 0
        return ndimage.binary_closing(f, iterations=1) | f

    grid = nav.build_grid(P, floor_fn, ((x0, y0), (x0 + nx * ray_res, y0 + ny * ray_res)), nav_res, floor_z)
    log(f"[s2] nav grid {grid.shape} @ {nav_res} m from {len(P)} samples ({len(grid.obst_xy)} obstacle xy) [{time.time() - t0:.1f}s]")
    lab_w, nw = grid.components(nav.G2_NAV_RADIUS)
    comps = []
    for L in range(1, nw + 1):
        m_ = lab_w == L
        a = float(m_.sum() * nav_res ** 2)
        if a < 0.5:
            continue
        g = mask_to_geom(m_, grid.origin[0], grid.origin[1], nav_res, simplify=0.02)
        comps.append({"label": L, "area": a, "polygon": largest_exterior(g)})
    comps.sort(key=lambda c: -c["area"])
    walkable = [c["polygon"] for c in comps if c["area"] >= min_walk_m2]

    # ---- keep task surfaces: shelf layers anywhere in range, others within TASK_Z_RANGE; next to walkable floor
    from shapely.geometry import Polygon as _Poly
    wk = grid.walkable(nav.G2_NAV_RADIUS)
    if comps:
        wk = lab_w == comps[0]["label"]
    wi, wj = np.nonzero(wk)
    wxy = np.stack([grid.origin[0] + (wi + 0.5) * nav_res, grid.origin[1] + (wj + 0.5) * nav_res], 1)
    from scipy.spatial import cKDTree
    wtree = cKDTree(wxy) if len(wxy) else None
    kept = []
    for s in surfaces:
        h = s["top_z"] - floor_z
        if s["kind"] != "shelf" and not (TASK_Z_RANGE[0] <= h <= TASK_Z_RANGE[1]):
            continue
        if len(s["polygon"]) < 3 or wtree is None:
            continue
        ext = _Poly(s["polygon"]).exterior
        ring = np.array([ext.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, 200)])
        dmin = float(wtree.query(ring)[0].min())
        if dmin > REACH_FROM_FLOOR_M:
            continue
        s["floor_dist"] = dmin
        kept.append(s)
    log(f"[s2] {len(kept)} of {len(surfaces)} faces kept as task surfaces (height / next to walkable floor)")
    surfaces = kept
    surfaces.sort(key=lambda s: (round(s["top_z"], 2), s["centroid"][0], s["centroid"][1]))
    for k, s in enumerate(surfaces, 1):
        s["id"] = f"S{k:02d}"
        s["name"] = s["id"]
    log(f"[s2] {len(surfaces)} surfaces: " + ", ".join(f"{s['id']} {s['kind']} z={s['top_z']:.4f} {s['area']:.2f}m2" for s in surfaces)
        + f" [{time.time() - t0:.1f}s]")

    # ---- furniture: occupied nav cells whose obstacle top stays below STRUCTURE_Z
    top = np.full(nx * ny, -np.inf)
    np.maximum.at(top, cS, zS)
    if len(oc):
        np.maximum.at(top, oc, np.where(oz < ztop, oz, -np.inf))
    top = top.reshape(nx, ny)
    occ = grid.occ & grid.floor
    gx = grid.origin[0] + (np.arange(grid.shape[0]) + 0.5) * nav_res
    gy = grid.origin[1] + (np.arange(grid.shape[1]) + 0.5) * nav_res
    ri = np.clip(((gx - x0) / ray_res).astype(int), 0, nx - 1)
    rj = np.clip(((gy - y0) / ray_res).astype(int), 0, ny - 1)
    # obstacle top per nav cell = max over the ray cells it covers
    from scipy.ndimage import maximum_filter
    topf = maximum_filter(np.where(np.isfinite(top), top, -1.0), size=int(math.ceil(nav_res / ray_res)) + 1)
    tnav = topf[np.ix_(ri, rj)]
    furn_mask = occ & (tnav < floor_z + STRUCTURE_Z) & (tnav > floor_z + nav.NAV_BAND_LO)
    fl, nf = mask_components(furn_mask, conn8=True)
    furniture = []
    for L in range(1, nf + 1):
        m_ = fl == L
        a = float(m_.sum() * nav_res ** 2)
        if a < 0.04:
            continue
        g = mask_to_geom(ndimage.binary_closing(m_) | m_, grid.origin[0], grid.origin[1], nav_res, simplify=0.02)
        furniture.append({"footprint": largest_exterior(g), "height": float(tnav[m_].max() - floor_z), "area": a,
                          "centroid": (float(gx[np.nonzero(m_)[0]].mean()), float(gy[np.nonzero(m_)[1]].mean()))})
    furniture.sort(key=lambda f: -f["area"])
    for k, f in enumerate(furniture, 1):
        f["name"] = f"F{k:02d}"

    # ---- objects: bbox + support surface
    from shapely.geometry import Point, Polygon
    objects = []
    for o in objs:
        T = o["tris"]
        if len(T):
            lo3 = T.reshape(-1, 3).min(0)
            hi3 = T.reshape(-1, 3).max(0)
        else:
            p = np.array(o["pose"]).reshape(4, 4)[:3, 3]
            lo3 = hi3 = p
        cx, cy = (lo3[:2] + hi3[:2]) / 2
        support = ""
        best = 1e9
        for s in surfaces:
            if len(s["polygon"]) < 3:
                continue
            d = abs(lo3[2] - s["top_z"])
            if d < 0.03 and Polygon(s["polygon"]).buffer(0.03).contains(Point(cx, cy)) and d < best:
                support, best = s["id"], d
        if not support and lo3[2] < floor_z + 0.03:
            support = "floor"
        if not support:                              # stacked on another scene object
            for o2 in objs:
                if o2 is o or not len(o2["tris"]):
                    continue
                l2, h2 = o2["tris"].reshape(-1, 3).min(0), o2["tris"].reshape(-1, 3).max(0)
                if abs(lo3[2] - h2[2]) < 0.03 and l2[0] <= cx <= h2[0] and l2[1] <= cy <= h2[1]:
                    support = o2["prim"]
                    break
        objects.append({"prim": o["prim"], "asset_id": o["asset_id"], "pose": o["pose"], "movable": o["movable"],
                        "support": support, "bbox_lo": lo3.round(4).tolist(), "bbox_hi": hi3.round(4).tolist(), "ref": o["ref"]})
    return {"floor_z": floor_z, "surfaces": surfaces, "grid": grid, "components": comps, "walkable": walkable,
            "furniture": furniture, "objects": objects, "top": top, "ray": (x0, y0, ray_res, nx, ny)}


def _any_in_interval(c_sorted, z_sorted, cells, zlo, zhi):
    """for each query cell: is there a hit with zlo < z <= zhi (arrays sorted by (cell, z))"""
    if not len(c_sorted):
        return np.zeros(len(cells), bool)
    key = c_sorted.astype(np.float64) * 1e3 + z_sorted       # z < 1000 m; cells sorted, z sorted within a cell
    a = np.searchsorted(key, cells * 1e3 + zlo, side="right")
    b = np.searchsorted(key, cells * 1e3 + zhi, side="right")
    return b > a


# ----------------------------------------------------------------------------- render + names
def render_top(res: dict, path: Path, px_per_m: int = 40):
    from PIL import Image, ImageDraw, ImageFont
    x0, y0, rr, nx, ny = res["ray"]
    top = res["top"]
    fz = res["floor_z"]
    h = np.where(np.isfinite(top), np.clip((top - fz) / 2.4, 0, 1), 0)
    img = (60 + 180 * h).astype(np.uint8)
    img[~np.isfinite(top)] = 20
    W, H = nx, ny
    rgb = np.stack([img.T[::-1]] * 3, -1)            # image row 0 = max y
    im = Image.fromarray(rgb, "RGB")
    scale = px_per_m * rr
    im = im.resize((max(1, int(W * scale)), max(1, int(H * scale))), Image.NEAREST)
    d = ImageDraw.Draw(im, "RGBA")

    def P(x, y):
        return ((x - x0) * px_per_m, (y0 + ny * rr - y) * px_per_m)

    grid = res["grid"]
    if res["components"]:
        lab, _ = grid.components(nav.G2_NAV_RADIUS)
        m_ = lab == res["components"][0]["label"]
        ii, jj = np.nonzero(m_)
        for i, j in zip(ii[::1], jj[::1]):
            x, y = grid.to_world((i, j))
            a, b = P(x - grid.res / 2, y + grid.res / 2)
            d.rectangle([a, b, a + grid.res * px_per_m, b + grid.res * px_per_m], fill=(40, 160, 255, 60))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    colors = [(230, 60, 60), (60, 200, 80), (250, 170, 30), (180, 80, 220), (30, 200, 200), (240, 100, 180)]
    for k, s in enumerate(res["surfaces"]):
        col = colors[k % len(colors)]
        if len(s["polygon"]) >= 3:
            d.polygon([P(*q) for q in s["polygon"]], outline=col + (255,), fill=col + (70,))
        cx, cy = s["centroid"]
        label = s["id"] if s.get("name", s["id"]) == s["id"] else f"{s['id']} {s['name']}"
        d.text(P(cx, cy), f"{label}\n{s['top_z']:.3f}", fill=(255, 255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    for o in res["objects"]:
        a = P(o["bbox_lo"][0], o["bbox_hi"][1])
        b = P(o["bbox_hi"][0], o["bbox_lo"][1])
        d.rectangle([a, b], outline=(255, 255, 0, 255))
    # axes / scale
    for xm in range(int(math.ceil(x0)), int(x0 + nx * rr) + 1):
        a = P(xm, y0 + ny * rr)
        d.text((a[0] + 2, 2), f"x={xm}", fill=(255, 255, 0, 255), font=font if xm % 2 == 0 else None)
    for ym in range(int(math.ceil(y0)), int(y0 + ny * rr) + 1):
        a = P(x0, ym)
        d.text((2, a[1]), f"y={ym}", fill=(255, 255, 0, 255))
    im.save(path)
    return path


NAME_SCHEMA = {
    "type": "object", "required": ["surfaces"],
    "properties": {"surfaces": {"type": "array", "items": {
        "type": "object", "required": ["id", "name", "kind", "confidence"],
        "properties": {"id": {"type": "string"}, "name": {"type": "string", "description": "snake_case English name"},
                       "name_zh": {"type": "string"}, "kind": {"type": "string", "enum": ["counter", "table", "shelf", "floor", "other"]},
                       "confidence": {"type": "number"}}}}},
}


def name_surfaces(ctx, res, png) -> Tuple[List[dict], List[str]]:
    surfs = res["surfaces"]
    default = [{"name": s["id"], "source": "default"} for s in surfs]
    review = []
    if not surfs:
        return default, review
    lines = [f"{s['id']}: top z {s['top_z']:.3f} m, kind guess {s['kind']}, area {s['area']:.2f} m^2, "
             f"centre ({s['centroid'][0]:.2f}, {s['centroid'][1]:.2f}), layer gap {s['layer_gap'] if s['layer_gap'] is None else round(s['layer_gap'], 2)} m"
             for s in surfs]
    prompt = ("Top-down height render of an indoor scene (brighter = higher; blue tint = floor the robot can drive on; "
              "yellow boxes = objects already in the scene). Each coloured polygon is a horizontal support surface found by "
              "ray casting, labelled with its id and height in metres. Give every surface a short, unique snake_case English "
              "name a person would use in an instruction (e.g. wall_counter, island_counter, booth_table_1, shelf_layer_2), "
              "a Chinese name, the kind, and your confidence 0-1.\n\n" + "\n".join(lines))
    ans = ctx.llm.ask("You name furniture surfaces for a robot benchmark. Answer only with the requested JSON.", prompt,
                      schema=NAME_SCHEMA, images=[png], tag="s2_names")
    if not ans:
        ctx.review.add("s2.surface_names", "s2_scene", "surfaces have placeholder names S01..: name them (see scene_top.png)",
                       proposed={s["id"]: round(s["top_z"], 4) for s in surfs}, source="default",
                       evidence={"png": str(png)})
        review.append("s2.surface_names")
        return default, review
    by = {a.get("id"): a for a in ans.get("surfaces", []) if isinstance(a, dict)}
    out, used = [], set()
    for s in surfs:
        a = by.get(s["id"])
        nm = (a or {}).get("name", "").strip().replace(" ", "_").lower()
        if not a or not nm or nm in used:
            out.append({"name": s["id"], "source": "default"})
            continue
        used.add(nm)
        conf = float(a.get("confidence", 0))
        human = ctx.review.decided(f"s2.name.{s['id']}")
        if human and human.get("decision") == "value":
            out.append({"name": human["value"], "source": "human", "confidence": 1.0})
            continue
        out.append({"name": nm, "source": "llm", "confidence": conf, "name_zh": a.get("name_zh", "")})
        if conf < LOW_CONF:
            ctx.review.add(f"s2.name.{s['id']}", "s2_scene", f"low-confidence surface name for {s['id']} (z {s['top_z']:.3f})",
                           proposed=nm, source="llm", evidence={"confidence": conf, "png": str(png)})
            review.append(f"s2.name.{s['id']}")
    return out, review
