"""SimReady asset library (the internal asset browser, e.g. http://<host>:8796/) -> generative-sim-bmk inputs.

What the library delivers (one ZIP per entry, /api/download?name=<id>; index /api/assets):
  object  asset.usda (Z up, metres, default prim with Links/<body>/{Visuals,Collisions}, Joints/, PhysicsMaterials/)
          + asset.json {description: name_zh, name_en, category, aliases; geometry.dimensions_m; physics: mass_kg,
            static/dynamic_friction, restitution, center_of_mass_local_m; usd_structure: rigid bodies, joints, colliders}
  scene   scene.usda (World: Aligned/{Gaussian,Collision}, Objects/<inst>, PhysicsScene) + scene.json (names, background
          type, checks) + objects.json (instance prim -> asset id) + objects/<id>/{asset.usda, asset.json}

What bmkgen expects and how this module closes the gap (README "资产自带的信息", bmkgen/provided.py):
  * object facts      -> a bmk_provided.json sidecar next to the asset entry: annotation {category in bmkgen's set,
                         name_zh, aliases, mass / friction / restitution / com} and physics.params, so s1 does not ask the
                         LLM and s1b starts from the measured values. The library's categories are coarse
                         ("appliance", "beverage", "food"): category_of() maps them with the names, articulated kinds
                         (microwave / fridge / cabinet) first, "bottle" before the "cola" -> can name rule of s1.
  * floor height      -> real2sim scenes keep the capture frame (hotel guest room: floor at z = -1.32 m). The genie task,
                         robot spawn and judge hook assume the floor at z = 0, so bmk/scene.usda references the scene's
                         World with a z translation that puts the floor at 0 (floor_z(): the lowest large horizontal
                         collider area). Scenes already at z = 0 are sub-layered unchanged.
  * genie scene dir   -> bmk/genie_g2/background.usda: sub-layers bmk/scene.usda and pre-applies the PhysX contact
                         report to every rigid body under /World/Objects (the judge hook applying it at episode start
                         rebuilds articulations, see kosmo_appliances/genie_g2).
  * scene objects     -> bmk/simready_import.json: instance prim -> library asset id / names / category (objects.json
                         points at the library entries, the scene references copies under scene_data/).
Run:
  python -m bmkgen.simready fetch --server http://192.168.30.56:8796 --dest <dir> <id> [<id> ...]   # download + unpack
  python -m bmkgen.simready unpack --dest <dir> --id <id> <zip>                                      # ZIP fetched elsewhere
  python -m bmkgen.simready import <entry dir> [...]                                                 # sidecars + scene wrappers
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

SIDECAR = "bmk_provided.json"
IMPORT_DIR = "bmk"
FLOOR_EPS_M = 0.005            # |floor z| below this: scene used as is (sub-layer)
FLOOR_BIN_M = 0.01
FLOOR_MIN_SHARE = 0.25         # floor = lowest height bin holding >= this share of the largest bin's horizontal area
FLOOR_SLAB_M = 0.12            # ... then the top face of a slab: another such bin this close above wins
PATCH_MAX_THICK_M = 0.06       # support patch: a static collider mesh this thin (a scan's tilt included) ...
PATCH_MIN_H_M = 0.30           # ... between these heights above the floor (table / counter range)
PATCH_MAX_H_M = 1.50
PATCH_DZ_M = 0.05              # patches of one piece of furniture: tops within this height ...
PATCH_LINK_M = 0.80            # ... and this close to each other (single linkage)
PATCH_PROXY_GAP_M = 0.002      # proxy top this far below the lowest patch bottom: objects still rest on the patches

# bmkgen categories (s1_annotate.CATEGORIES + the articulated kinds the templates bind) from library names.
# Ordered: the first rule whose pattern matches name_en / aliases / name_zh / library category wins.
CATEGORY_RULES = [
    ("microwave", r"microwave|微波炉"),
    ("fridge", r"fridge|refrigerator|冰箱|冰柜"),
    ("cabinet", r"cabinet|cupboard|drawer|wardrobe|柜"),
    ("kettle", r"kettle|teapot|thermos|水壶|热水壶|保温"),
    ("bottle", r"bottle|瓶"),
    ("can", r"\bcan\b|tin can|易拉罐|罐装"),
    ("cup", r"\bcup\b|\bmug\b|glass|杯"),
    ("bowl", r"\bbowl\b|碗"),
    ("plate", r"plate|tray|dish|盘"),
    ("basket", r"basket|篮|筐"),
    ("box", r"\bbox\b|carton|case|盒|箱"),
    ("fruit", r"apple|orange|banana|lemon|pear|peach|fruit|苹果|橙|香蕉|柠檬|梨|桃|水果"),
    ("cart", r"\bcart\b|trolley|购物车|推车"),
]
LIBRARY_CATEGORY = {"beverage": "bottle", "fruit": "fruit", "kitchenware": "cup", "appliance": "appliance",
                    "appliances": "appliance", "cabinet": "cabinet"}


# ----------------------------------------------------------------------------- library metadata -> bmkgen facts
def category_of(desc: dict) -> str:
    """bmkgen category for a library description {name_en, name_zh, aliases, category}"""
    texts = [str(desc.get("name_en") or ""), " ".join(map(str, desc.get("aliases") or [])), str(desc.get("name_zh") or "")]
    for cat, pat in CATEGORY_RULES:
        if any(re.search(pat, t, re.I) for t in texts if t):
            return cat
    return LIBRARY_CATEGORY.get(str(desc.get("category") or "").lower(), "other")


def aliases_of(desc: dict) -> List[str]:
    """English names first (instructions use aliases[0]), lower case, no duplicates; Chinese aliases dropped
    (name_zh carries the Chinese name)"""
    out: List[str] = []
    for a in [desc.get("name_en")] + list(desc.get("aliases") or []):
        if not a or re.search(r"[一-鿿]", str(a)):
            continue
        a = re.sub(r"\s+", " ", str(a)).strip().lower()
        if a and a not in out:
            out.append(a)
    return out


def provided_of(asset_json: dict) -> dict:
    """bmk_provided.json sections for one library object (bmkgen/provided.py)"""
    desc = asset_json.get("description") or {}
    phys = asset_json.get("physics") or {}
    ann = {"category": category_of(desc)}
    if desc.get("name_zh"):
        ann["name_zh"] = str(desc["name_zh"])
    al = aliases_of(desc)
    if al:
        ann["aliases"] = al
    params = {}
    for k in ("mass_kg", "static_friction", "dynamic_friction", "restitution"):
        v = phys.get(k)
        if isinstance(v, (int, float)) and math.isfinite(v) and v > 0 or (k == "restitution" and v == 0):
            ann[k] = round(float(v), 6)
            params[k] = round(float(v), 6)
    com = phys.get("center_of_mass_local_m")
    if isinstance(com, (list, tuple)) and len(com) == 3:
        ann["com"] = [round(float(c), 6) for c in com]
    out = {"annotation": ann, "simready": {"asset_id": asset_json.get("asset_id"), "category": desc.get("category"),
                                           "name_en": desc.get("name_en"), "checks": (asset_json.get("checks") or {}).get("status"),
                                           "parameter_source": phys.get("parameter_source")}}
    if params:
        out["physics"] = {"params": params}
    return out


def write_object_sidecar(entry_dir: Path, overwrite: bool = True) -> Optional[Path]:
    """<entry_dir>/bmk_provided.json from <entry_dir>/asset.json; None when there is no asset.json. A sidecar the user
    edited (no "simready" section) is kept."""
    aj = entry_dir / "asset.json"
    if not aj.is_file():
        aj = entry_dir / "metadata.json"       # library format since 12-11: metadata.json + asset.usdz
    if not aj.is_file():
        return None
    out = entry_dir / SIDECAR
    if out.exists():
        try:
            old = json.loads(out.read_text())
        except Exception:  # noqa: BLE001 - unreadable: rewritten
            old = {"simready": {}}
        if "simready" not in old or not overwrite:
            return out
    out.write_text(json.dumps(provided_of(json.loads(aj.read_text())), ensure_ascii=False, indent=1) + "\n")
    return out


# ----------------------------------------------------------------------------- scene geometry
def _static_collision_tris(stage, objects_scope: str = "/World/Objects"):
    """world triangles of every collision mesh outside the objects scope (numpy Nx3x3)"""
    import numpy as np
    from pxr import Usd, UsdGeom
    from .stages.s2_scene import _has_collision, _tris_of
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    out = []
    for prim in stage.Traverse():
        if prim.GetPath().pathString.startswith(objects_scope + "/"):
            continue
        if prim.IsA(UsdGeom.Cube) and _has_collision(prim):      # mesh-built rooms (nvidia / robowild): Cube floor + walls
            out.append(_box_tris(_cube_corners(prim, cache), faces=BOX_FACES[1:]))   # no bottom face: a floor slab is its top
            continue
        if not prim.IsA(UsdGeom.Mesh) or not _has_collision(prim):
            continue
        t = _tris_of(prim, cache)
        if t is not None:
            out.append(t)
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


BOX_FACES = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]


def _cube_corners(prim, cache):
    """world corners of a UsdGeom.Cube (bottom face 0-3, top face 4-7, same order as BOX_FACES)"""
    from pxr import Gf, UsdGeom
    h = 0.5 * float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0)
    M = cache.GetLocalToWorldTransform(prim)
    loc = [(-h, -h, -h), (h, -h, -h), (h, h, -h), (-h, h, -h), (-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h)]
    return [tuple(M.Transform(Gf.Vec3d(*c))) for c in loc]


def _box_tris(corners, faces=None):
    import numpy as np
    c = np.asarray(corners, dtype=float)
    t = []
    for f in faces or BOX_FACES:
        t.append([c[f[0]], c[f[1]], c[f[2]]])
        t.append([c[f[0]], c[f[2]], c[f[3]]])
    return np.asarray(t)


def cube_colliders(stage, objects_scope: str = "/World/Objects") -> List[dict]:
    """static collision Cubes outside the objects scope (floor / walls of mesh-built rooms): s2, the nav grid and the
    scene cloud read collision MESHES only, so the import adds an invisible box Mesh at each (cube_proxy_usda)"""
    from pxr import Usd, UsdGeom, UsdPhysics
    from .stages.s2_scene import _has_collision
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    out = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Cube) or prim.GetPath().pathString.startswith(objects_scope + "/") or not _has_collision(prim):
            continue
        q, dyn = prim, False
        while q and q.GetPath().pathString != "/":
            if q.HasAPI(UsdPhysics.RigidBodyAPI):     # a kinematic / disabled body is static geometry (robowild rooms:
                rb = UsdPhysics.RigidBodyAPI(q)       # /World/background is a kinematic body holding the floor Cube)
                dyn = rb.GetRigidBodyEnabledAttr().Get() is not False and not rb.GetKinematicEnabledAttr().Get()
                break
            q = q.GetParent()
        if not dyn:
            out.append({"prim": prim.GetPath().pathString, "corners": _cube_corners(prim, cache)})
    return out


def cube_proxy_usda(cubes: List[dict], world_inv=None) -> str:
    """prims under /World/BmkCubeProxy: invisible static box Meshes at the scene's collision Cubes (corners given in
    world = the source scene's frame; world_inv maps them into /World's local frame when /World itself is transformed)"""
    if not cubes:
        return ""
    s = ['    def Xform "BmkCubeProxy" (\n        doc = "bmkgen simready import: box Meshes at the scene collision '
         'Cubes (s2 / nav / scene cloud read meshes only; bmkgen/simready.py cube_colliders)"\n    )\n    {\n']
    idx = ", ".join(str(i) for f in BOX_FACES for i in f)
    for k, c in enumerate(cubes):
        pts = c["corners"]
        if world_inv is not None:
            from pxr import Gf
            pts = [tuple(world_inv.Transform(Gf.Vec3d(*p))) for p in pts]
        ptxt = ", ".join(f"({x:.5f}, {y:.5f}, {z:.5f})" for x, y, z in pts)
        s.append(f'        def Mesh "Cube_{k:02d}" (\n            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]\n        )\n'
                 f'        {{\n            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]\n'
                 f'            int[] faceVertexIndices = [{idx}]\n'
                 f'            point3f[] points = [{ptxt}]\n'
                 f'            uniform token physics:approximation = "convexHull"\n'
                 f'            token visibility = "invisible"\n'
                 f'            custom string bmk:cube = "{c["prim"]}"\n        }}\n')
    s.append("    }\n")
    return "".join(s)


def floor_z(tris) -> Optional[float]:
    """height of the floor: area-weighted histogram of upward-facing collider triangles; the lowest bin with at least
    FLOOR_MIN_SHARE of the largest bin's area (a scan's floor is the largest horizontal area or close to it; stray
    triangles below it are small)"""
    import numpy as np
    if not len(tris):
        return None
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    a2 = np.linalg.norm(n, axis=1)
    ok = a2 > 1e-12
    nz = np.zeros(len(tris))
    nz[ok] = np.abs(n[ok, 2]) / a2[ok]
    h = ok & (nz > 0.97)
    if not h.any():
        return None
    z = tris[h, :, 2].mean(axis=1)
    w = a2[h] / 2
    lo = math.floor(z.min() / FLOOR_BIN_M)
    idx = np.floor(z / FLOOR_BIN_M).astype(int) - lo
    hist = np.bincount(idx, weights=w)
    cand = [int(c) for c in np.nonzero(hist >= FLOOR_MIN_SHARE * hist.max())[0]]
    runs: List[List[int]] = []                       # contiguous candidate bins = one surface (scan noise spreads it)
    for c in cand:
        if runs and c == runs[-1][-1] + 1:
            runs[-1].append(c)
        else:
            runs.append([c])
    r = 0
    # a floor slab (box collider) has its bottom face as large as its top: climb to the top face of the stack
    slab = int(round(FLOOR_SLAB_M / FLOOR_BIN_M))
    while r + 1 < len(runs) and runs[r + 1][0] - runs[r][-1] <= slab:
        r += 1
    sel = np.isin(idx, runs[r])
    return float(np.average(z[sel], weights=w[sel]))


def support_patches(stage, fz: float, objects_scope: str = "/World/Objects") -> List[dict]:
    """thin horizontal static colliders floating above the floor: a 3DGS scene whose furniture has no collider gets a
    small support patch under each delivered object (office hallway: 8 *WorktopSupport meshes on the counter)"""
    import numpy as np
    from pxr import Usd, UsdGeom
    from .stages.s2_scene import _has_collision
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    out = []
    for prim in stage.Traverse():
        p = prim.GetPath().pathString
        if not prim.IsA(UsdGeom.Mesh) or p.startswith(objects_scope + "/") or not _has_collision(prim):
            continue
        pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if not pts or len(pts) > 5000:             # scan meshes are large; patches are a few hundred points at most
            continue
        P = np.asarray(pts, dtype=np.float64)
        M = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        W = P @ M[:3, :3] + M[3, :3]
        lo, hi = W.min(0), W.max(0)
        if hi[2] - lo[2] > PATCH_MAX_THICK_M or lo[2] - fz < PATCH_MIN_H_M or hi[2] - fz > PATCH_MAX_H_M:
            continue
        if min(hi[0] - lo[0], hi[1] - lo[1]) < 0.03:      # a wall strip, not a support
            continue
        top = W[W[:, 2] >= (lo[2] + hi[2]) / 2]              # the patch's top face vertices
        out.append({"prim": p, "xy": W[:, :2], "z_lo": float(lo[2]), "z_hi": float(hi[2]), "top": top})
    return out


def _min_rect(xy):
    """minimum-area rectangle of 2-D points: (centre, angle rad, half sizes)"""
    import numpy as np
    best = None
    for ang in np.radians(np.arange(0.0, 180.0, 0.25)):
        c, s = math.cos(ang), math.sin(ang)
        q = xy @ np.array([[c, -s], [s, c]])          # coordinates along (c, s) and (-s, c)
        lo, hi = q.min(0), q.max(0)
        a = float(np.prod(hi - lo))
        if best is None or a < best[0]:
            mid = (lo + hi) / 2
            best = (a, ang, np.array([mid[0] * c - mid[1] * s, mid[0] * s + mid[1] * c]), (hi - lo) / 2)
    return best[2], best[1], best[3]


def support_proxies(patches: List[dict], fz: float) -> List[dict]:
    """furniture boxes under groups of support patches (single linkage: similar height and close): min-area rectangle
    of the patch outlines, from the floor up to just below the lowest patch top, so the patches stay the support and the
    nav grid / s2 / the simulator see the furniture body. Single patches farther than PATCH_LINK_M from others get no
    proxy (one patch says nothing about the furniture's extent)."""
    import numpy as np
    n = len(patches)
    grp = list(range(n))

    def root(i):
        while grp[i] != i:
            grp[i] = grp[grp[i]]
            i = grp[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            a, b = patches[i], patches[j]
            if abs(a["z_hi"] - b["z_hi"]) > PATCH_DZ_M:
                continue
            d = np.min(np.linalg.norm(a["xy"][:, None, :] - b["xy"][None, :, :], axis=2))
            if d <= PATCH_LINK_M:
                grp[root(i)] = root(j)
    groups: Dict[int, List[dict]] = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(patches[i])
    out = []
    for g in groups.values():
        if len(g) < 2:
            continue
        xy = np.concatenate([p["xy"] for p in g])
        c, ang, half = _min_rect(xy)
        top = min(p["z_lo"] for p in g) - PATCH_PROXY_GAP_M
        # a scanned counter is not level (office hallway: patch tops 0.80-0.84 m): the proxy top follows the least-squares
        # plane of the patch tops, PATCH_PROXY_GAP_M below it, so it is one support surface for s2 (neighbouring rays
        # within 8 mm) and objects off the patches rest at the counter's height; a flat top at the lowest patch split the
        # counter into 4 surfaces at 0.79 / 0.82 / 0.83 m
        T = np.concatenate([p["top"] if len(p.get("top", [])) else np.c_[p["xy"], np.full(len(p["xy"]), p["z_hi"])] for p in g])
        plane = None
        if len(T) >= 3:
            A = np.c_[T[:, 0], T[:, 1], np.ones(len(T))]
            sol, *_ = np.linalg.lstsq(A, T[:, 2], rcond=None)
            if math.hypot(sol[0], sol[1]) < 0.05:          # tilt < ~3 deg; else a flat top
                plane = [float(v) for v in sol]
        out.append({"center": [float(c[0]), float(c[1])], "yaw_deg": math.degrees(ang), "half": [float(half[0]), float(half[1])],
                    "plane": plane, "gap": PATCH_PROXY_GAP_M,
                    "z_lo": float(fz), "z_hi": float(top), "patches": [p["prim"] for p in g]})
    return out


def _proxy_usda(proxies: List[dict]) -> str:
    """prims under /World/BmkSupportProxy: invisible static box colliders (written in the source scene's frame)"""
    if not proxies:
        return ""
    s = ['    def Xform "BmkSupportProxy" (\n        doc = "bmkgen simready import: furniture boxes under '
         'the scene\'s floating support patches (bmkgen/simready.py support_proxies)"\n    )\n    {\n']
    for k, p in enumerate(proxies):
        hx, hy = p["half"]
        c, sn = math.cos(math.radians(p["yaw_deg"])), math.sin(math.radians(p["yaw_deg"]))
        cx, cy = p["center"]
        # a box Mesh, not a Cube: s2 / nav / the scene cloud read collision meshes only
        xy = [(cx + a * hx * c - b * hy * sn, cy + a * hx * sn + b * hy * c) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        pl = p.get("plane")
        zt = [(pl[0] * x + pl[1] * y + pl[2] - p.get("gap", PATCH_PROXY_GAP_M)) if pl else p["z_hi"] for x, y in xy]
        pts = [(x, y, p["z_lo"]) for x, y in xy] + [(x, y, z) for (x, y), z in zip(xy, zt)]
        ptxt = ", ".join(f"({x:.5f}, {y:.5f}, {z:.5f})" for x, y, z in pts)
        s.append(f'        def Mesh "Furniture_{k:02d}" (\n            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]\n        )\n'
                 f'        {{\n            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]\n'
                 f'            int[] faceVertexIndices = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]\n'
                 f'            point3f[] points = [{ptxt}]\n'
                 f'            uniform token physics:approximation = "convexHull"\n'
                 f'            token visibility = "invisible"\n'
                 f'            custom string bmk:patches = "{" ".join(p["patches"])}"\n        }}\n')
    s.append("    }\n")
    return "".join(s)


SCREEN_DARK_LUM = 0.08         # screen splats: mean SH-DC colour below this ...
SCREEN_OPACITY = 0.5           # ... and at least this opaque
SCREEN_VOXEL_M = 0.05          # connected components of dark splats on this grid
SCREEN_MIN_SPLATS = 500
SCREEN_MAX_THICK_M = 0.03      # flat (smallest principal spread)
SCREEN_MAX_TILT = 0.2          # vertical: |normal z| below this
SCREEN_WIDTH_M = (0.5, 3.0)    # TV / monitor sizes
SCREEN_ASPECT = (1.3, 2.3)     # 16:9 = 1.78, 16:10 = 1.6, 21:9 = 2.33
SCREEN_INSET_M = 0.03          # in-plane dark share measured this far inside the screen's outline
SCREEN_COVER_INSET_M = 0.01    # the black cover panel stays this far inside the outline (the bezel stays visible)
SCREEN_COVER_OFFSET_M = 0.006  # ... and this far in front of the screen plane, on the room side
SCREEN_COVER_COLOR = (0.012, 0.012, 0.014)
SCREEN_DARK_SHARE = 0.6        # in-plane opaque splats inside the rectangle: at least this share dark (a framed picture is not)


def _screens(P, lum, op, log=print) -> List[dict]:
    """flat dark rectangles of opaque splats (TVs, monitors): [{centre, normal, u, v, half_u, half_v, n}]"""
    import numpy as np
    from scipy import ndimage
    dk = (lum < SCREEN_DARK_LUM) & (op >= SCREEN_OPACITY)
    Q = P[dk]
    if len(Q) < SCREEN_MIN_SPLATS:
        return []
    ij = np.floor((Q - Q.min(0)) / SCREEN_VOXEL_M).astype(np.int64)
    if np.prod(ij.max(0) + 1) > 4e8:            # a far-away environment shell: keep the grid to the 20 m around the median
        keep = np.all(np.abs(Q - np.median(Q, 0)) < 20, axis=1)
        Q, ij = Q[keep], None
        ij = np.floor((Q - Q.min(0)) / SCREEN_VOXEL_M).astype(np.int64)
    G = np.zeros(ij.max(0) + 1, bool)
    G[tuple(ij.T)] = True
    lab, _ = ndimage.label(G, structure=np.ones((3, 3, 3)))
    L = lab[tuple(ij.T)]
    out = []
    for k in np.nonzero(np.bincount(L) >= SCREEN_MIN_SPLATS)[0]:
        if k == 0:
            continue
        X = Q[L == k]
        c = X.mean(0)
        w, V = np.linalg.eigh(np.cov((X - c).T))
        nrm, v, u = V[:, 0], V[:, 1], V[:, 2]
        if math.sqrt(max(w[0], 0)) > SCREEN_MAX_THICK_M or abs(nrm[2]) > SCREEN_MAX_TILT:
            continue
        a, b = (X - c) @ u, (X - c) @ v
        a0, a1 = np.percentile(a, [2, 98])
        b0, b1 = np.percentile(b, [2, 98])
        wd, ht = a1 - a0, b1 - b0
        if not (SCREEN_WIDTH_M[0] <= wd <= SCREEN_WIDTH_M[1] and ht > 0 and SCREEN_ASPECT[0] <= wd / ht <= SCREEN_ASPECT[1]):
            continue
        c = c + u * (a0 + a1) / 2 + v * (b0 + b1) / 2
        d = P - c
        inr = (np.abs(d @ u) < wd / 2 - SCREEN_INSET_M) & (np.abs(d @ v) < ht / 2 - SCREEN_INSET_M) & (np.abs(d @ nrm) < 0.02) & (op >= SCREEN_OPACITY)
        share = float(np.mean(lum[inr] < SCREEN_DARK_LUM * 2)) if inr.any() else 0.0
        if share < SCREEN_DARK_SHARE:
            log(f"[simready] not a screen ({share:.0%} dark in plane): {len(X)} dark splats at {np.round(c, 2).tolist()}")
            continue
        out.append({"centre": c, "normal": nrm, "u": u, "v": v, "half_u": wd / 2, "half_v": ht / 2, "n": int(len(X)),
                    "dark_share": round(share, 3)})
        log(f"[simready] screen: {len(X)} dark splats ({share:.0%} of the plane), centre {np.round(c, 2).tolist()}, {wd:.2f} x {ht:.2f} m")
    return out


def splat_prune(stage, fz: float, objects_scope: str = "/World/Objects", log=print) -> Optional[dict]:
    """reflective screens in 3D Gaussian splat backgrounds get an opaque black cover panel. A glossy black TV
    reconstructs as a thin, partly transparent layer of dark splats with the room's reflection spread on and behind it
    (hotel guest room 12-09: a white patch and coloured blobs in the robot's head camera, the collision mesh has a 65 cm
    deep recess there too). Hiding splats did not work: removing the grey in-plane ones let the mirror room deeper behind
    show through, and a visibility test from interior viewpoints could not separate them. A visual-only black quad just
    in front of each detected screen (_screens) is depth-composited with the splats like any mesh and covers all of it.
    Returns {screens: [{centre, normal, u, v, size_m, side, ...}]} (world coordinates of the given stage) or None."""
    import numpy as np
    from pxr import UsdGeom
    out = []
    for g in [p for p in stage.Traverse() if p.GetTypeName() == "ParticleField3DGaussianSplat"]:
        M = np.asarray(UsdGeom.Xformable(g).ComputeLocalToWorldTransform(0), float)
        P = np.asarray(g.GetAttribute("positions").Get(), float) @ M[:3, :3] + M[3, :3]
        op = np.asarray(g.GetAttribute("opacities").Get(), float)
        shc = g.GetAttribute("radiance:sphericalHarmonicsCoefficients").Get()
        if shc is None or len(shc) < len(P):
            continue
        deg = g.GetAttribute("radiance:sphericalHarmonicsDegree").Get() or 0
        sh = np.asarray(shc, float).reshape(len(P), -1, 3)[:, 0] if deg else np.asarray(shc, float)[: len(P)]
        lum = (0.5 + 0.2820948 * sh).mean(1)
        for sc in _screens(P, lum, op, log):
            d = P - sc["centre"]
            a, b, z = d @ sc["u"], d @ sc["v"], d @ sc["normal"]
            near = (np.abs(a) < sc["half_u"]) & (np.abs(b) < sc["half_v"])
            # room side: more splats on that side in a 3 m band around the screen, the screen rectangle left out (the
            # reflection behind the screen can outnumber the room inside it; behind the wall next to it is unscanned)
            band = (np.abs(a) < 3.0) & (np.abs(b) < 3.0) & ~near
            sc["side"] = 1.0 if np.sum(band & (z > 0.05) & (z < 3.0)) >= np.sum(band & (z < -0.05) & (z > -3.0)) else -1.0
            out.append(sc)
    if not out:
        return None
    log(f"[simready] screen covers: {len(out)} black panel(s)")
    return {"screens": [{"centre": np.round(x["centre"], 4).tolist(), "normal": np.round(x["normal"] * x["side"], 4).tolist(),
                         "u": np.round(x["u"], 5).tolist(), "v": np.round(x["v"], 5).tolist(),
                         "size_m": [round(2 * x["half_u"], 3), round(2 * x["half_v"], 3)], "dark_splats": x["n"],
                         "dark_share": x["dark_share"]} for x in out]}


def _write_prune_layer(path: Path, res: dict, world_inv=None) -> None:
    """visual-only black quads (no collider) under /World/BmkScreenCovers; world_inv = inverse local-to-world of /World
    (row-vector 4x4: the wrapper's floor shift), so the panels land on the screens"""
    import numpy as np
    from pxr import Gf, Sdf, UsdShade, Vt
    lay = Sdf.Layer.CreateNew(str(path))
    lay.documentation = (f"bmkgen simready import: {len(res['screens'])} black cover panel(s) on reflective screens of the 3D "
                         f"Gaussian splat background (bmkgen/simready.py splat_prune)")
    root = Sdf.CreatePrimInLayer(lay, "/World/BmkScreenCovers")
    root.specifier, root.typeName = Sdf.SpecifierDef, "Xform"
    lay.GetPrimAtPath("/World").specifier = Sdf.SpecifierOver
    mat = Sdf.CreatePrimInLayer(lay, "/World/BmkScreenCovers/Black")
    mat.specifier, mat.typeName = Sdf.SpecifierDef, "Material"
    sh = Sdf.CreatePrimInLayer(lay, "/World/BmkScreenCovers/Black/Shader")
    sh.specifier, sh.typeName = Sdf.SpecifierDef, "Shader"
    Sdf.AttributeSpec(sh, "info:id", Sdf.ValueTypeNames.Token, variability=Sdf.VariabilityUniform).default = "UsdPreviewSurface"
    Sdf.AttributeSpec(sh, "inputs:diffuseColor", Sdf.ValueTypeNames.Color3f).default = Gf.Vec3f(*SCREEN_COVER_COLOR)
    Sdf.AttributeSpec(sh, "inputs:roughness", Sdf.ValueTypeNames.Float).default = 0.35
    Sdf.AttributeSpec(sh, "outputs:surface", Sdf.ValueTypeNames.Token)
    out = Sdf.AttributeSpec(mat, "outputs:surface", Sdf.ValueTypeNames.Token)
    out.connectionPathList.explicitItems = [Sdf.Path("/World/BmkScreenCovers/Black/Shader.outputs:surface")]
    Wi = np.asarray(world_inv, float) if world_inv is not None else np.eye(4)
    for k, sc in enumerate(res["screens"]):
        c, n, u, v = (np.asarray(sc[x], float) for x in ("centre", "normal", "u", "v"))
        hu, hv = sc["size_m"][0] / 2 - SCREEN_COVER_INSET_M, sc["size_m"][1] / 2 - SCREEN_COVER_INSET_M
        c = c + n * SCREEN_COVER_OFFSET_M
        q = np.array([c - hu * u - hv * v, c + hu * u - hv * v, c + hu * u + hv * v, c - hu * u + hv * v])
        q = q @ Wi[:3, :3] + Wi[3, :3]
        if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), n @ Wi[:3, :3]) < 0:     # face the room
            q = q[::-1]
        ms = Sdf.CreatePrimInLayer(lay, f"/World/BmkScreenCovers/Screen_{k:02d}")
        ms.specifier, ms.typeName = Sdf.SpecifierDef, "Mesh"
        ms.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["MaterialBindingAPI"]))
        Sdf.AttributeSpec(ms, "points", Sdf.ValueTypeNames.Point3fArray).default = Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in q])
        Sdf.AttributeSpec(ms, "faceVertexCounts", Sdf.ValueTypeNames.IntArray).default = Vt.IntArray([4])
        Sdf.AttributeSpec(ms, "faceVertexIndices", Sdf.ValueTypeNames.IntArray).default = Vt.IntArray([0, 1, 2, 3])
        Sdf.AttributeSpec(ms, "doubleSided", Sdf.ValueTypeNames.Bool, variability=Sdf.VariabilityUniform).default = True
        Sdf.AttributeSpec(ms, "primvars:displayColor", Sdf.ValueTypeNames.Color3fArray).default = Vt.Vec3fArray([Gf.Vec3f(*SCREEN_COVER_COLOR)])
        rel = Sdf.RelationshipSpec(ms, "material:binding")
        rel.targetPathList.explicitItems = [Sdf.Path("/World/BmkScreenCovers/Black")]
        cd = dict(sc)
        ms.customData = {"bmk_screen": json.dumps(cd)}
    lay.Save()


def _rigid_bodies(stage, scope: str = "/World/Objects") -> List[str]:
    from pxr import UsdPhysics
    root = stage.GetPrimAtPath(scope)
    if not root:
        return []
    return [p.GetPath().pathString for p in __import__("pxr").Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]


def _write_wrapper(scene_usd: Path, out: Path, dz: float, children: str = "", over_layers: List[str] = ()) -> None:
    """children: prim specs (4-space indented) put under World; over_layers: layer files (relative to out) sub-layered
    above the scene (local opinions: stronger than the scene's own and its references)"""
    rel = Path(__import__("os").path.relpath(scene_usd, out.parent)).as_posix()
    ov = "".join(f"        @{x}@,\n" for x in over_layers)
    if abs(dz) < FLOOR_EPS_M:
        body = f'    subLayers = [\n{ov}        @{rel}@\n    ]\n    upAxis = "Z"\n)\n'
        out.write_text(f'#usda 1.0\n(\n    defaultPrim = "World"\n    doc = "bmkgen simready import: scene used as is '
                       f'(floor at z = 0)"\n    kilogramsPerUnit = 1\n    metersPerUnit = 1\n{body}'
                       + (f'\nover "World"\n{{\n{children}}}\n' if children else ""))
        return
    out.write_text(
        '#usda 1.0\n(\n    defaultPrim = "World"\n'
        f'    doc = """bmkgen simready import: the scene\'s World moved by dz = {dz:+.4f} m so the floor is at z = 0\n'
        '    (genie robot spawn, judge hook and nav grid assume a floor at 0)"""\n'
        '    kilogramsPerUnit = 1\n    metersPerUnit = 1\n    upAxis = "Z"\n'
        + (f'    subLayers = [\n{ov.rstrip(chr(10)).rstrip(",")}\n    ]\n' if ov else '') + ')\n\n'
        f'def Xform "World" (\n    prepend references = @{rel}@\n)\n{{\n'
        f'    double3 xformOp:translate = (0, 0, {dz:.6f})\n    uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        f'{children}}}\n')


def _write_genie_bg(scene_wrapper: Path, out: Path, bodies: List[str]) -> None:
    """genie scene layer: sub-layers the wrapper, an over with the PhysX contact report on every rigid body (Sdf API:
    one prim spec per path; a text block per body repeated `over "World"` = invalid layer, Isaac's parser rejects it)"""
    import os
    from pxr import Sdf
    rel = Path(os.path.relpath(scene_wrapper, out.parent)).as_posix()
    lay = Sdf.Layer.CreateAnonymous(".usda")
    lay.documentation = ("genie_sim (G2) scene for bmkgen (bmkgen/simready.py): the imported scene plus the PhysX contact report on "
                         "every rigid body under /World/Objects (the judge hook applying it at episode start rebuilds articulations: "
                         "'Failed to get DOF positions', kosmo 11-24)")
    lay.subLayerPaths.append(rel)
    lay.defaultPrim = "World"
    lay.pseudoRoot.SetInfo("metersPerUnit", 1.0)
    lay.pseudoRoot.SetInfo("kilogramsPerUnit", 1.0)
    lay.pseudoRoot.SetInfo("upAxis", "Z")
    for b in bodies:
        spec = Sdf.CreatePrimInLayer(lay, Sdf.Path(b))
        p = spec
        while p and p.path != Sdf.Path.absoluteRootPath:
            p.specifier = Sdf.SpecifierOver
            p = p.nameParent
        spec.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysxContactReportAPI"]))
        a = Sdf.AttributeSpec(spec, "physxContactReport:threshold", Sdf.ValueTypeNames.Float)
        a.default = 0.0
    out.write_text(lay.ExportToString())

def import_scene(entry: Path, objects_scope: str = "/World/Objects", proxy: bool = True, splats: bool = True,
                 bodies_scope: Optional[str] = None) -> dict:
    """bmk/scene.usda (floor at 0), bmk/genie_g2/background.usda, bmk/simready_import.json, object sidecars

    bodies_scope: where the rigid bodies for the contact report live when it differs from objects_scope (robowild
    rooms put the props straight under /World next to /World/background: objects_scope=/World/_none keeps every
    collider as static geometry for the floor / support patches, bodies_scope=/World still lists the props)"""
    from pxr import Usd
    scene_json = json.loads((entry / "scene.json").read_text()) if (entry / "scene.json").exists() else {}
    src = entry / (scene_json.get("entrypoint") or "scene.usda")
    st = Usd.Stage.Open(str(src))
    fz = floor_z(_static_collision_tris(st, objects_scope))
    if fz is None:
        raise RuntimeError(f"{src}: no horizontal collider found (no floor)")
    dz = -fz if abs(fz) >= FLOOR_EPS_M else 0.0
    proxies = support_proxies(support_patches(st, fz, objects_scope), fz) if proxy else []
    from pxr import UsdGeom as _G
    _w = st.GetPrimAtPath("/World")
    _winv = _G.Xformable(_w).ComputeLocalToWorldTransform(0).GetInverse() if _w else None
    cubes = cube_colliders(st, objects_scope)
    children = _proxy_usda(proxies) + cube_proxy_usda(cubes, _winv)
    d = entry / IMPORT_DIR
    (d / "genie_g2").mkdir(parents=True, exist_ok=True)
    wrapper = d / "scene.usda"
    _write_wrapper(src, wrapper, dz, children)
    prune = None
    if splats:
        pl = d / "screen_covers.usda"
        if pl.exists():
            pl.unlink()
        stw = Usd.Stage.Open(str(wrapper))
        prune = splat_prune(stw, 0.0, objects_scope)    # wrapper frame: floor at 0
        if prune:
            from pxr import UsdGeom
            Mw = UsdGeom.Xformable(stw.GetPrimAtPath("/World")).ComputeLocalToWorldTransform(0).GetInverse()
            _write_prune_layer(pl, prune, [list(Mw.GetRow(r)) for r in range(4)])
            _write_wrapper(src, wrapper, dz, children, over_layers=[pl.name])
    st2 = Usd.Stage.Open(str(wrapper))
    bodies = _rigid_bodies(st2, bodies_scope or objects_scope)
    _write_genie_bg(wrapper, d / "genie_g2" / "background.usda", bodies)
    objs = []
    idx = json.loads((entry / "objects.json").read_text()) if (entry / "objects.json").exists() else {"objects": []}
    for o in idx.get("objects", []):
        aj = entry / (o.get("asset_json") or "")
        a = json.loads(aj.read_text()) if aj.is_file() else {}
        desc = a.get("description") or {}
        side = write_object_sidecar(aj.parent) if aj.is_file() else None
        for ip in o.get("instance_paths") or []:
            inst = "/".join(ip.split("/")[:4])          # /World/Objects/<name>: the child of the objects scope
            objs.append({"prim": inst, "instance_path": ip, "asset_id": o.get("asset_id"), "name_zh": o.get("name_zh") or desc.get("name_zh"),
                         "name_en": desc.get("name_en"), "category": category_of(desc) if desc else None,
                         "entry": str((entry / o["entrypoint"]).resolve()) if o.get("entrypoint") else None,
                         "sidecar": str(side) if side else None})
    info = {"scene_id": scene_json.get("scene_id") or entry.name, "name_zh": (scene_json.get("description") or {}).get("name_zh"),
            "name_en": (scene_json.get("description") or {}).get("name_en"), "source_usd": str(src.resolve()),
            "scene_usd": str(wrapper.resolve()), "genie_scene_usd": str((d / "genie_g2" / "background.usda").resolve()),
            "floor_z_source": round(fz, 4), "dz": round(dz, 4), "background": scene_json.get("background"),
            "checks": (scene_json.get("checks") or {}).get("status"), "rigid_bodies": bodies, "objects": objs,
            "support_proxies": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()} for p in proxies],
            "cube_proxies": [c["prim"] for c in cubes],
            "splat_prune": {k: v for k, v in (prune or {}).items() if k != "opacities"} or None}
    (d / "simready_import.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n")
    return info


def import_entry(entry: Path) -> dict:
    entry = Path(entry).resolve()
    if (entry / "scene.json").exists() or (entry / "objects.json").exists():
        return {"kind": "scene", **import_scene(entry)}
    side = write_object_sidecar(entry)
    if side is None:
        raise FileNotFoundError(f"{entry}: neither scene.json nor asset.json")
    usd = next((entry / n for n in ("asset.usda", "asset.usd", "asset.usdz") if (entry / n).is_file()), entry / "asset.usda")
    return {"kind": "object", "entry": str(usd), "sidecar": str(side), **json.loads(side.read_text())}


# ----------------------------------------------------------------------------- download
def entry_dir(dest: Path, asset_id: str) -> Path:
    """objects/real2sim/x/asset.usda -> <dest>/objects/real2sim/x (library layout kept)"""
    p = Path(asset_id)
    return Path(dest) / (p.parent if p.suffix in (".usd", ".usda", ".usdc", ".usdz") else p)


def unpack(zip_path: Path, dest: Path, asset_id: str) -> Path:
    out = entry_dir(dest, asset_id)
    tmp = out.with_name(out.name + ".part")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():                      # no absolute / parent paths out of the entry
            n = Path(m.filename)
            if n.is_absolute() or ".." in n.parts:
                raise ValueError(f"{zip_path}: unsafe member {m.filename}")
        z.extractall(tmp)
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return out


def fetch(server: str, ids: List[str], dest: Path) -> List[Path]:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for aid in ids:
        url = server.rstrip("/") + "/api/download?" + urllib.parse.urlencode({"name": aid})
        z = dest / (aid.replace("/", "__") + ".zip")
        with urllib.request.urlopen(url, timeout=1800) as r, open(z, "wb") as fh:
            shutil.copyfileobj(r, fh)
        out.append(unpack(z, dest, aid))
        z.unlink()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bmkgen.simready", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download library entries (ZIP) and unpack them under --dest")
    f.add_argument("--server", required=True)
    f.add_argument("--dest", required=True)
    f.add_argument("--no-import", action="store_true")
    f.add_argument("ids", nargs="+")
    u = sub.add_parser("unpack", help="unpack a library ZIP fetched elsewhere")
    u.add_argument("--dest", required=True)
    u.add_argument("--id", required=True, help="library id, e.g. scenes/qiyu/8_office_hallway/scene.usda")
    u.add_argument("--no-import", action="store_true")
    u.add_argument("zip")
    i = sub.add_parser("import", help="sidecars + scene wrappers for unpacked entries")
    i.add_argument("entries", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        dirs = fetch(a.server, a.ids, Path(a.dest))
    elif a.cmd == "unpack":
        dirs = [unpack(Path(a.zip), Path(a.dest), a.id)]
    else:
        dirs = [Path(e) for e in a.entries]
    if a.cmd != "import" and a.no_import:
        print("\n".join(map(str, dirs)))
        return 0
    for d in dirs:
        info = import_entry(d)
        brief = {k: info.get(k) for k in ("kind", "scene_id", "name_zh", "scene_usd", "genie_scene_usd", "floor_z_source", "dz",
                                         "entry", "sidecar", "annotation")}
        if info["kind"] == "scene":
            brief["objects"] = [(o["prim"], o["name_zh"], o["category"]) for o in info["objects"]]
            brief["rigid_bodies"] = len(info["rigid_bodies"])
            brief["splat_prune"] = info.get("splat_prune")
            brief["support_proxies"] = [{k: p[k] for k in ("center", "yaw_deg", "half", "z_hi")} for p in info["support_proxies"]]
        print(json.dumps({k: v for k, v in brief.items() if v is not None}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
