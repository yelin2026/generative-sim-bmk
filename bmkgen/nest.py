"""Nesting geometry from the colliders (12-10, fine BMKs ST-1/ST-2: bowls / cups / pots nested in each other).

Analytic precheck instead of trial and error in the simulator: from the enabled collider meshes of two cavity assets
(object frame, z up, as s0 normalises them) the radial profiles give
  * outer(child)  : largest radius per height bin (what has to fit),
  * bore(parent)  : smallest radius of the wall points per height bin above the parent's floor (the free bore),
and rest_offset() slides the child down the parent's axis until a bin would collide: the child's bottom height in the
parent frame at rest, the depth it sinks below the rim and the radial clearance on the way. The oracle releases the
child just above that rest height (layout.params.targets[site][aid]) and the judge knows how deep a nested child sits.
Rotational symmetry is assumed (bowls, cups, pots); a polygonal collider wall (8 slabs) is read by its inscribed radius
(smallest radius per bin), which is the conservative side.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, Optional

import numpy as np

RIM_GRASP_DEPTH_M = 0.012   # rim pinch: how far below the rim the jaws straddle the wall
AXIS_BAND_SHARE = 0.15      # profile: the bottom band (share of the height) the upright axis is read from
BIN_M = 0.002             # height bin of the profiles
CLEAR_M = 0.0015          # radial clearance kept between the child's outside and the parent's bore
FLOOR_R_SHARE = 0.35      # parent floor = highest collider point within this share of the rim radius of the axis


SAMPLE_M = 0.003          # surface sample spacing (a slab's vertices alone leave the floor centre / bin gaps empty)


def _tri_samples(T: np.ndarray) -> np.ndarray:
    """points on triangles T (k x 3 x 3), about SAMPLE_M apart"""
    out = [T.reshape(-1, 3)]
    for t in T:
        e = max(np.linalg.norm(t[1] - t[0]), np.linalg.norm(t[2] - t[0]), np.linalg.norm(t[2] - t[1]))
        m = int(min(40, max(1, math.ceil(e / SAMPLE_M))))
        if m <= 1:
            continue
        a, b = np.meshgrid(np.arange(m + 1), np.arange(m + 1))
        k = (a + b) <= m
        u, w = a[k] / m, b[k] / m
        out.append(t[0] + np.outer(u, t[1] - t[0]) + np.outer(w, t[2] - t[0]))
    return np.concatenate(out)


def _hull_surface(v: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull
    try:
        h = ConvexHull(v)
    except Exception:  # noqa: BLE001 - flat / degenerate: the vertices themselves
        return v
    return _tri_samples(v[h.simplices])


def _surface(v, fc, fi) -> np.ndarray:
    tris, o = [], 0
    for c in fc:
        for j in range(1, c - 1):
            tris.append([fi[o], fi[o + j], fi[o + j + 1]])
        o += c
    return _tri_samples(v[np.asarray(tris)]) if tris else v


def collider_points(usd: str) -> np.ndarray:
    """vertices (object frame of a normalised asset) of the enabled collider meshes / cubes under the default prim"""
    from pxr import Usd, UsdGeom, UsdPhysics
    st = Usd.Stage.Open(str(usd))
    root = st.GetDefaultPrim()
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    pts = []
    for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False:
            continue
        M = np.asarray(cache.GetLocalToWorldTransform(p), dtype=float)
        if p.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(p)
            v = m.GetPointsAttr().Get()
            if not v:
                continue
            v = np.asarray(v, dtype=float)
            fc, fi = m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get()
            approx = p.GetAttribute("physics:approximation").Get() if p.GetAttribute("physics:approximation") else None
            if approx in ("convexHull", "convexDecomposition", None) and approx != "none":
                v = _hull_surface(v)                 # PhysX cooks a hull: sample the hull's faces, not the mesh's
            elif fc and fi:
                v = _surface(v, np.asarray(fc), np.asarray(fi))
        elif p.IsA(UsdGeom.Cube):
            h = float(UsdGeom.Cube(p).GetSizeAttr().Get()) / 2
            v = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)], dtype=float)
            v = _hull_surface(v)
        else:
            continue
        v = np.c_[v, np.ones(len(v))] @ M
        pts.append(v[:, :3])
    if not pts:
        raise ValueError(f"{usd}: no enabled collider")
    return np.concatenate(pts)


@lru_cache(maxsize=64)
def profile(usd: str) -> dict:
    """axis (xy centre of the bbox), bottom / rim z, outer radius and bore radius per height bin, floor z"""
    P = collider_points(usd)
    bb = (P[:, :2].min(0) + P[:, :2].max(0)) / 2
    z0, z1 = float(P[:, 2].min()), float(P[:, 2].max())
    low = P[P[:, 2] <= z0 + max(3 * BIN_M, AXIS_BAND_SHARE * (z1 - z0))]
    c = (low[:, :2].min(0) + low[:, :2].max(0)) / 2 if len(low) >= 8 else bb
    r = np.linalg.norm(P[:, :2] - c, axis=1)
    n = int(math.ceil((z1 - z0) / BIN_M)) + 1
    b = np.clip(((P[:, 2] - z0) / BIN_M).astype(int), 0, n - 1)
    outer = np.zeros(n)
    np.maximum.at(outer, b, r)
    for i in range(1, n):                         # bins between two vertex rows of a convex slab: carry the row below
        if outer[i] == 0:
            outer[i] = outer[i - 1]
    for i in range(n - 2, -1, -1):                # ... and the one above (the slab spans both)
        outer[i] = max(outer[i], min(outer[i + 1], outer[i]) if outer[i] else outer[i + 1])
    rim_r = float(r[P[:, 2] > z1 - 3 * BIN_M].max())
    near = r < FLOOR_R_SHARE * rim_r
    floor = float(P[near, 2].max()) if near.any() else z0
    bore = np.full(n, np.inf)
    wall = P[:, 2] > floor + 0.5 * BIN_M
    np.minimum.at(bore, b[wall], r[wall])
    idx = np.where(np.isfinite(bore))[0]
    if len(idx):
        bore = np.interp(np.arange(n), idx, bore[idx])
    bore[: max(0, int(math.ceil((floor - z0) / BIN_M)))] = 0.0      # at / below the floor: solid
    return {"c": [float(c[0]), float(c[1])], "bb": [float(bb[0]), float(bb[1])], "z0": z0, "z1": z1, "outer": outer, "bore": bore, "floor": floor,
            "rim_r": rim_r, "n": n}


def scaled(pr: Dict, s: float) -> Dict:
    """a profile of the same shape scaled by s, resampled onto the same bins"""
    if abs(s - 1.0) < 1e-9:
        return pr
    n = max(1, int(math.ceil((pr["z1"] - pr["z0"]) * s / BIN_M)) + 1)
    idx = np.clip((np.arange(n) / s).astype(int), 0, pr["n"] - 1)
    return {"c": [v * s for v in pr["c"]], "bb": [v * s for v in (pr.get("bb") or pr["c"])],
            "z0": pr["z0"] * s, "z1": pr["z1"] * s, "outer": pr["outer"][idx] * s, "bore": pr["bore"][idx] * s,
            "floor": pr["floor"] * s, "rim_r": pr["rim_r"] * s, "n": n}


def fit_scale(parent_usd: str, child_usd: str, want_gap: float, lo: float = 0.3) -> Optional[float]:
    """the largest scale <= 1 at which the child rests in the parent with want_gap of radial clearance"""
    if (rest_offset(parent_usd, child_usd) or {}).get("min_gap_m", -1) >= want_gap:
        return 1.0
    a, b = lo, 1.0
    if (rest_offset(parent_usd, child_usd, child_scale=a) or {}).get("min_gap_m", -1) < want_gap:
        return None
    for _ in range(14):
        m = (a + b) / 2
        r = rest_offset(parent_usd, child_usd, child_scale=m)
        a, b = (m, b) if r and r["min_gap_m"] >= want_gap else (a, m)
    return round(a, 3)


def rest_offset(parent_usd: str, child_usd: str, clear: float = CLEAR_M, child_scale: float = 1.0) -> Optional[Dict]:
    """child resting nested in parent (both upright, coaxial). bottom_dz: the child's bottom above the parent's bottom;
    sink_m: how far the child's bottom is below the parent's rim; min_gap_m: smallest radial gap at rest. None: the
    child does not enter the parent's bore at all (it would sit on the rim)."""
    pa, ch = profile(str(parent_usd)), scaled(profile(str(child_usd)), float(child_scale))
    lo_dz = pa["floor"] - pa["z0"]
    hi_dz = pa["z1"] - pa["z0"]
    k = np.arange(ch["n"])
    best = None
    dz = hi_dz
    while dz >= lo_dz - 1e-9:
        j = np.floor((dz + k * BIN_M) / BIN_M).astype(int)
        inside = j < pa["n"]
        if inside.any():
            gap = pa["bore"][j[inside]] - ch["outer"][inside]
            if (gap < clear).any():
                break
            best = (dz, float(gap.min()))
        dz -= BIN_M / 2
    if best is None:
        return None
    dz, g = best
    return {"bottom_dz": round(dz, 4), "sink_m": round(hi_dz - dz, 4), "min_gap_m": round(g, 4),
            "child_top_dz": round(dz + ch["z1"] - ch["z0"], 4), "on_floor": bool(dz <= lo_dz + BIN_M),
            "parent_rim_z": round(pa["z1"], 4), "parent_bottom_z": round(pa["z0"], 4), "child_bottom_z": round(ch["z0"], 4),
            "child_rim_r": round(ch["rim_r"], 4), "parent_rim_r": round(pa["rim_r"], 4)}


RIM_SECTOR_DEG = 12.0       # rim_grasps: half width of the angular sector a pinch reads its wall from
RIM_BAND_M = 0.004          # ... and the height band around the pinch height
RIM_DEV_M = 0.008           # sectors whose outer radius differs this much from the median: handle / spout, no pinch
RIM_MAX_W_M = 0.015         # wider than this is not a wall


MIN_PINCH_W_M = 0.005       # a wall thinner than this slips out of the jaws (12-11 ST-1 L3: a 4 mm rim sagged 23 mm)


def body_grasps(usd: str, n: int = 8, depth_m: float = RIM_GRASP_DEPTH_M, max_w: float = 0.07,
                kind: str = "top") -> list:
    """top-down grasps that take the whole item between the jaws, which is how a hand picks up a small bowl - and the
    answer when scaling an item down leaves a rim too thin to pinch (12-11: 2.8 cm radius, 4 mm wall, sag 23 mm as a
    rim pinch, 1 mm as a body grasp). Same approach as rim_grasps, so the arm posture carries over."""
    pr = profile(str(usd))
    z = pr["z1"] - depth_m
    cx, cy = pr["c"]
    P = collider_points(str(usd))
    P = P[P[:, 2] >= z - 1e-9]                     # the band the jaws close over: rim down to the grasp height
    if not len(P):
        return []
    d = P[:, :2] - [cx, cy]
    r, ang = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    out = []
    for k in range(n):
        a = math.pi * k / n                        # one jaw pair per axis: a and a+pi are the same grasp
        da = np.abs((ang - a + math.pi / 2) % math.pi - math.pi / 2)
        w = 2.0 * float(r[da <= math.radians(30)].max()) if (da <= math.radians(30)).any() else 2.0 * float(r.max())
        if w > max_w:
            continue
        out.append({"pos": [round(cx, 5), round(cy, 5), round(z, 5)], "approach": [0.0, 0.0, -1.0],
                    "closing": [round(math.cos(a), 6), round(math.sin(a), 6), 0.0], "width_m": round(w, 4),
                    "kind": kind, "score": round(0.8 - w, 3), "source": "code:nest.body_grasps"})
    out.sort(key=lambda g: g["width_m"])           # the narrowest span first: the deepest, steadiest hold
    return out


def rim_grasps(usd: str, n: int = 12, depth_m: float = RIM_GRASP_DEPTH_M, kind: str = "top") -> list:
    """top-down pinches of the rim wall (jaws straddle the wall depth_m below the rim, closing radially): s1's grasp
    search finds none on a thin-walled bowl (its width test runs on the hull). The wall is read per angular sector
    (12-10 ST-1 L2: the all-angle profile took a mixing bowl's handle as the outer radius -> a 27 mm 'wall', the pinch
    closed beside it and the bowl swung 25 deg); sectors with a handle / spout get no pinch."""
    pr = profile(str(usd))
    z = pr["z1"] - depth_m
    cx, cy = pr["c"]
    P = collider_points(str(usd))
    P = P[np.abs(P[:, 2] - z) <= RIM_BAND_M]
    d = P[:, :2] - [cx, cy]
    r, ang = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    rows = []
    for k in range(n):
        a = 2 * math.pi * k / n
        da = np.abs((ang - a + math.pi) % (2 * math.pi) - math.pi)
        rk = r[da <= math.radians(RIM_SECTOR_DEG)]
        if rk.size < 2:
            continue
        ro, ri = float(rk.max()), float(rk.min())
        if ri >= ro - 1e-4 or ri <= 0:      # one surface only: a 4 mm wall inside it
            ri = ro - 0.004
        rows.append((a, ro, ri))
    if not rows:                            # no points at that height: the all-angle profile (old behaviour)
        i = min(pr["n"] - 1, int((z - pr["z0"]) / BIN_M))
        ro, ri = float(pr["outer"][i]), float(pr["bore"][i])
        if not math.isfinite(ri) or ri >= ro or ri <= 0:
            ri = ro - 0.004
        rows = [(2 * math.pi * k / n, ro, ri) for k in range(n)]
    med = float(np.median([x[1] for x in rows]))
    out = []
    for a, ro, ri in rows:
        w = max(0.004, ro - ri)
        if abs(ro - med) > RIM_DEV_M or w > RIM_MAX_W_M:
            continue
        rm = (ro + ri) / 2
        ca, sa = math.cos(a), math.sin(a)
        out.append({"pos": [round(cx + rm * ca, 5), round(cy + rm * sa, 5), round(z, 5)], "approach": [0.0, 0.0, -1.0],
                    "closing": [round(ca, 6), round(sa, 6), 0.0], "width_m": round(w, 4), "kind": kind,
                    "score": round(0.8 - 10.0 * abs(ro - med), 3), "source": "code:nest.rim_grasps"})
    out.sort(key=lambda g: (-g["score"], g["width_m"]))   # s1b tests the first: regular rim, narrowest wall
    return out


def main(argv=None) -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="python -m bmkgen.nest", description="nesting check of cavity assets (outer first)")
    ap.add_argument("usd", nargs="+", help="normalised asset.usda files, biggest first")
    a = ap.parse_args(argv)
    for p, c in zip(a.usd, a.usd[1:]):
        print(json.dumps({"parent": p.split("/")[-2], "child": c.split("/")[-2], **(rest_offset(p, c) or {"nests": False})}))
    for u in a.usd:
        pr = profile(u)
        print(u.split("/")[-2], "rim_r", round(pr["rim_r"], 4), "h", round(pr["z1"] - pr["z0"], 4),
              "floor", round(pr["floor"] - pr["z0"], 4), "grasp", rim_grasps(u)[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
