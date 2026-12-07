"""A simulator scene from one ego episode: the supports the objects were taken from / put on, the clutter on them, the
floor, and the fused scan as a visual backdrop.

Frame: the sim world is the SLAM world shifted down by the floor height (floor at z = 0, Z up, metres, same x / y and
yaw), so every recorded pose maps by one translation (to_sim).

  support  : the plane of a support face (top_z from scene.analyse for the start support; for the end support the
             densest horizontal layer of scan points under the end poses / hooks) -> occupancy of plane points on a
             EGO_SCENE_RES_M grid around a seed, closed, the component under the seed -> its minimum rotated rectangle
             -> a box from the floor to top_z (counter / cabinet body)
  clutter  : scan points above a support's top within its rectangle (not near a tracked object's start / end pose:
             the scan is fused over the whole clip, so every object shows up where it rested), on a EGO_OBST_RES_M grid
             in the rectangle's frame -> 8-connected components -> one box each (95th percentile height)
  reach    : a support higher than max_top (the robot's highest working support, build --max-top) is lowered to it
             with its clutter and the scan over its footprint; object x / y / yaw stay as recorded
  goal     : per object a spot on the end support near its end pose (hung objects: right under / in front of the
             hook), inside the support by the object radius + PLACE margin, clear of the clutter boxes and of the other
             goals (carry-and-place version of a hang-on-hook clip)
  backdrop : scan points (voxel EGO_SCAN_VOXEL_M, tracked objects cut out) as a UsdGeom.Points prim - rendered, no
             collision; s2 reads meshes only
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import rules


@dataclass
class Box:
    name: str
    center: List[float]          # sim frame, box centre
    size: List[float]            # x / y / z extents in the box frame
    yaw_deg: float
    color: List[float]           # 0..1 rgb
    kind: str                    # support / clutter / floor

    @property
    def top_z(self) -> float:
        return self.center[2] + self.size[2] / 2

    def corners_xy(self) -> List[List[float]]:
        c, s = math.cos(math.radians(self.yaw_deg)), math.sin(math.radians(self.yaw_deg))
        hx, hy = self.size[0] / 2, self.size[1] / 2
        return [[self.center[0] + c * x - s * y, self.center[1] + s * x + c * y]
                for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]


@dataclass
class EgoScene:
    floor_z_slam: float
    boxes: List[Box] = field(default_factory=list)
    supports: Dict[str, dict] = field(default_factory=dict)    # role (start / end) -> {box, top_z, polygon}
    goals: Dict[str, List[float]] = field(default_factory=dict)   # object id -> [x, y] on the end support (sim)
    scan: Optional[np.ndarray] = None                         # (M, 6) xyz (sim) + rgb 0..1, visual backdrop
    notes: List[str] = field(default_factory=list)
    lowered: Dict[str, dict] = field(default_factory=dict)    # role -> {recorded_top_m, top_m} (build max_top)

    def to_dict(self) -> dict:
        return {"floor_z_slam": self.floor_z_slam, "boxes": [asdict(b) for b in self.boxes],
                "supports": self.supports, "goals": self.goals, "lowered": self.lowered,
                "scan_points": 0 if self.scan is None else int(len(self.scan)), "notes": self.notes}


def to_sim(p, floor_z: float) -> np.ndarray:
    p = np.array(p, float)
    p[..., 2] -= floor_z
    return p


# ---------------------------------------------------------------- supports
def end_support_height(P: np.ndarray, xy, z_below: float, floor_z: float, radius: float = 0.6) -> Optional[float]:
    """densest 5 mm layer of scan points within `radius` of xy, between floor + 0.4 m and z_below (SLAM z)"""
    d = np.linalg.norm(P[:, :2] - np.asarray(xy)[None], axis=1)
    z = P[(d < radius) & (P[:, 2] > floor_z + 0.4) & (P[:, 2] < z_below), 2]
    if len(z) < 50:
        return None
    h, e = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.005, 0.005))
    i = int(np.argmax(h))
    zz = z[(z >= e[i] - 0.005) & (z <= e[i + 1] + 0.005)]
    return float(np.median(zz))


def fit_support(P: np.ndarray, seed_xy, top_z: float, window: float = 2.5) -> Optional[dict]:
    """rectangle of the support face at top_z (SLAM z) containing / nearest to seed_xy"""
    from scipy import ndimage
    from shapely.geometry import MultiPoint
    res = rules.EGO_SCENE_RES_M
    sx, sy = seed_xy
    m = (np.abs(P[:, 2] - top_z) < rules.EGO_PLANE_TOL_M) & (np.abs(P[:, 0] - sx) < window) & (np.abs(P[:, 1] - sy) < window)
    q = P[m]
    if len(q) < 50:
        return None
    x0, y0 = sx - window, sy - window
    n = int(2 * window / res) + 1
    i = np.clip(((q[:, 0] - x0) / res).astype(int), 0, n - 1)
    j = np.clip(((q[:, 1] - y0) / res).astype(int), 0, n - 1)
    cnt = np.zeros((n, n), int)
    np.add.at(cnt, (i, j), 1)
    # closing bridges scan gaps (12-06: a 20 cm unseen strip split the end counter in two; the hooks sat at its edge)
    occ = ndimage.binary_closing(np.pad(cnt >= 2, rules.EGO_SUPPORT_CLOSE_CELLS), iterations=rules.EGO_SUPPORT_CLOSE_CELLS)
    occ = occ[rules.EGO_SUPPORT_CLOSE_CELLS:-rules.EGO_SUPPORT_CLOSE_CELLS, rules.EGO_SUPPORT_CLOSE_CELLS:-rules.EGO_SUPPORT_CLOSE_CELLS]
    occ = ndimage.binary_fill_holes(occ)
    lab, k = ndimage.label(occ)
    if k == 0:
        return None
    si, sj = int((sx - x0) / res), int((sy - y0) / res)
    lid = lab[si, sj] if 0 <= si < n and 0 <= sj < n else 0
    if lid == 0:                                    # seed off the face (object footprint, scan hole): nearest component
        ii, jj = np.nonzero(lab)
        kk = int(np.argmin((ii - si) ** 2 + (jj - sj) ** 2))
        lid = lab[ii[kk], jj[kk]]
    ii, jj = np.nonzero(lab == lid)
    pts = np.column_stack([x0 + (ii + 0.5) * res, y0 + (jj + 0.5) * res])
    rect = MultiPoint([tuple(p) for p in pts]).minimum_rotated_rectangle.buffer(res / 2, join_style=2)
    rect = rect.minimum_rotated_rectangle
    c = np.asarray(rect.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    L1, L2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    long_e = e1 if L1 >= L2 else e2
    yaw = math.degrees(math.atan2(long_e[1], long_e[0]))
    yaw = (yaw + 90.0) % 180.0 - 90.0                # (-90, 90]: a rectangle has no front / back
    sel = np.isin(lab[i, j], [lid])
    return {"center_xy": [float(c[:, 0].mean()), float(c[:, 1].mean())], "size_xy": [max(L1, L2), min(L1, L2)],
            "yaw_deg": yaw, "top_z": float(top_z), "cells": int(len(ii)),
            "color": None, "_plane_mask": (m, sel)}


def _local(xy, center, yaw_deg):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    d = np.asarray(xy, float) - np.asarray(center, float)
    return np.column_stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]])


def clutter(P: np.ndarray, sup: dict, exclude_xy: Sequence, name: str, rgb: Optional[np.ndarray] = None) -> List[dict]:
    """boxes for the scan points standing on a support (SLAM frame in, SLAM frame out)"""
    from scipy import ndimage
    res = rules.EGO_OBST_RES_M
    top = sup["top_z"]
    hx, hy = sup["size_xy"][0] / 2, sup["size_xy"][1] / 2
    m = (P[:, 2] > top + rules.EGO_OBST_MIN_H_M) & (P[:, 2] < top + rules.EGO_OBST_MAX_H_M)
    q = P[m]
    lq = _local(q[:, :2], sup["center_xy"], sup["yaw_deg"])
    inside = (np.abs(lq[:, 0]) < hx) & (np.abs(lq[:, 1]) < hy)
    for e in exclude_xy:
        inside &= np.linalg.norm(q[:, :2] - np.asarray(e)[None], axis=1) > rules.EGO_OBST_EXCLUDE_R_M
    q, lq = q[inside], lq[inside]
    qc = rgb[m][inside] if rgb is not None else None
    if not len(q):
        return []
    nx, ny = int(2 * hx / res) + 1, int(2 * hy / res) + 1
    i = np.clip(((lq[:, 0] + hx) / res).astype(int), 0, nx - 1)
    j = np.clip(((lq[:, 1] + hy) / res).astype(int), 0, ny - 1)
    cnt = np.zeros((nx, ny), int)
    np.add.at(cnt, (i, j), 1)
    lab, k = ndimage.label(cnt >= rules.EGO_OBST_MIN_PTS, structure=np.ones((3, 3)))
    out = []
    c, s = math.cos(math.radians(sup["yaw_deg"])), math.sin(math.radians(sup["yaw_deg"]))
    for lid in range(1, k + 1):
        ii, jj = np.nonzero(lab == lid)
        if len(ii) < rules.EGO_OBST_MIN_CELLS:
            continue
        sel = lab[i, j] == lid
        h = float(np.percentile(q[sel, 2], 95)) - top
        lx0, lx1 = -hx + ii.min() * res, -hx + (ii.max() + 1) * res
        ly0, ly1 = -hy + jj.min() * res, -hy + (jj.max() + 1) * res
        cx, cy = (lx0 + lx1) / 2, (ly0 + ly1) / 2
        wx = sup["center_xy"][0] + c * cx - s * cy
        wy = sup["center_xy"][1] + s * cx + c * cy
        col = (np.median(qc[sel], axis=0) / 255.0).tolist() if qc is not None else [0.5, 0.5, 0.5]
        out.append({"name": f"{name}_clutter_{len(out) + 1}", "center": [float(wx), float(wy), float(top + h / 2)],
                    "size": [float(lx1 - lx0), float(ly1 - ly0), float(max(h, 0.02))], "yaw_deg": sup["yaw_deg"], "color": col,
                    "points": int(sel.sum())})
    return out


def pick_goals(end_box: Box, clutter_boxes: List[Box], targets: Dict[str, Sequence[float]], radius: float) -> Dict[str, List[float]]:
    """per object: the free spot of the end support nearest to its end pose (sim xy), objects kept apart"""
    from shapely.geometry import Point, Polygon
    from shapely.ops import nearest_points
    free = Polygon(end_box.corners_xy()).buffer(-(radius + rules.PLACE_EDGE_MARGIN_M))
    for b in clutter_boxes:
        free = free.difference(Polygon(b.corners_xy()).buffer(radius + rules.EGO_GOAL_GAP_M))
    out: Dict[str, List[float]] = {}
    for oid, xy in targets.items():
        if free.is_empty:
            break
        p = Point(*xy[:2])
        q = p if free.contains(p) else nearest_points(free, p)[0]
        out[oid] = [round(q.x, 4), round(q.y, 4)]
        free = free.difference(q.buffer(2 * radius + max(rules.EGO_GOAL_GAP_M, rules.OBJECT_GAP_M + 0.01)))
    return out


def voxel(P: np.ndarray, C: np.ndarray, size: float):
    k = np.floor(P / size).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return P[idx], C[idx]


# ---------------------------------------------------------------- the whole scene
def build(ep, facts: dict, replay, radius: float, max_top: Optional[float] = None,
          clutter_roles: Sequence[str] = ("start", "end")) -> EgoScene:
    """ep: reader.EgoEpisode, facts: scene.analyse(...), replay: replay.Replay (scene points), radius: object radius
    used for the goal spots (m), max_top: highest support top the robot works on (m above the floor): a higher support
    is lowered to it together with its clutter and the scan points over its footprint (S.lowered records it)"""
    fz = float(facts["floor"]["z"])
    P = replay.scene_points.astype(float)
    RGB = replay.scene_rgb
    S = EgoScene(floor_z_slam=fz)
    objs = facts["objects"]
    starts = {k: v["start"]["pos"] for k, v in objs.items() if v.get("start")}
    ends = {k: v["end"]["pos"] for k, v in objs.items() if v.get("end")}
    excl = [p[:2] for p in list(starts.values()) + list(ends.values())]
    # start support: the plane scene.analyse found under the start poses
    ss = facts.get("start_support") or {}
    seed = np.mean([p[:2] for p in starts.values()], axis=0)
    top_s = ss.get("top_z")
    sup_s = fit_support(P, seed, top_s) if top_s is not None else None
    # end support: under the end poses (hooks: the counter under the rack)
    fx = facts.get("end_fixture") or {}
    if fx.get("hooks"):
        H = np.array([h["point"] for h in fx["hooks"]])
        seed_e, zb = H[:, :2].mean(axis=0), float(H[:, 2].min()) - 0.05
    else:
        E = np.array(list(ends.values()))
        seed_e, zb = E[:, :2].mean(axis=0), float(E[:, 2].min()) + 0.03
    top_e = end_support_height(P, seed_e, zb, fz)
    sup_e = fit_support(P, seed_e, top_e) if top_e is not None else None
    if sup_s is None or sup_e is None:
        raise ValueError(f"support not found in the scan: start={sup_s is not None} end={sup_e is not None}")
    shift = np.zeros(len(P))                          # per scan point: z shift of a lowered support under it
    for role, sup in (("start", sup_s), ("end", sup_e)):
        m, sel = sup.pop("_plane_mask")
        col = (np.median(RGB[m][sel], axis=0) / 255.0).tolist() if sel.any() else [0.7, 0.7, 0.7]
        h = sup["top_z"] - fz
        dz = 0.0
        if max_top is not None and h > max_top:       # out of the robot's reach: lower it (12-06 G2: 1.13 -> 1.00 m)
            dz = max_top - h
            S.lowered[role] = {"recorded_top_m": round(h, 4), "top_m": round(max_top, 4)}
            S.notes.append(f"{role} support lowered from {h:.3f} to {max_top:.3f} m above the floor (robot reach)")
            lp = _local(P[:, :2], sup["center_xy"], sup["yaw_deg"])
            foot = (np.abs(lp[:, 0]) < sup["size_xy"][0] / 2 + 0.05) & (np.abs(lp[:, 1]) < sup["size_xy"][1] / 2 + 0.05)
            shift[foot & (P[:, 2] > fz + 0.05)] = dz
            h = max_top
        b = Box(name=f"support_{role}", center=[sup["center_xy"][0], sup["center_xy"][1], h / 2],
                size=[sup["size_xy"][0], sup["size_xy"][1], h], yaw_deg=sup["yaw_deg"], color=col, kind="support")
        S.boxes.append(b)
        S.supports[role] = {"box": b.name, "top_z": round(h, 4), "polygon": [[round(x, 4), round(y, 4)] for x, y in b.corners_xy()],
                            "slam_top_z": round(sup["top_z"], 4), "cells": sup["cells"]}
        for cb in (clutter(P, sup, excl, role, RGB) if role in clutter_roles else []):   # debug: --no-clutter
            c = list(cb["center"])
            c[2] += dz - fz
            S.boxes.append(Box(name=cb["name"], center=c, size=cb["size"], yaw_deg=cb["yaw_deg"], color=cb["color"],
                               kind="clutter"))
    # floor slab under everything
    xy = np.array([c for b in S.boxes for c in b.corners_xy()] + [list(p[:2]) for p in ep.T_world_head[:, :3, 3]
                                                                   if np.isfinite(p).all()])
    lo, hi = xy.min(axis=0) - rules.EGO_FLOOR_MARGIN_M, xy.max(axis=0) + rules.EGO_FLOOR_MARGIN_M
    S.boxes.insert(0, Box(name="floor", center=[float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), -0.025],
                          size=[float(hi[0] - lo[0]), float(hi[1] - lo[1]), 0.05], yaw_deg=0.0, color=[0.55, 0.55, 0.55],
                          kind="floor"))
    # goals on the end support, near each end pose (hung: under / in front of the hook)
    end_box = next(b for b in S.boxes if b.name == "support_end")
    clut_e = [b for b in S.boxes if b.name.startswith("end_clutter")]
    tg = {}
    for k, v in objs.items():
        e = v.get("end") or {}
        tg[k] = e.get("handle_world") or e.get("pos")
    S.goals = pick_goals(end_box, clut_e, {k: list(v[:2]) for k, v in tg.items() if v is not None}, radius)
    if len(S.goals) < len(tg):
        S.notes.append(f"goal spots for {len(S.goals)} of {len(tg)} objects only")
    # backdrop: scan minus the tracked objects, voxel-thinned
    keep = np.ones(len(P), bool)
    for e in excl:
        keep &= np.linalg.norm(P[:, :2] - np.asarray(e)[None], axis=1) > rules.EGO_OBST_EXCLUDE_R_M
    Ps = P.copy()
    Ps[:, 2] += shift
    q, c = voxel(Ps[keep], RGB[keep], rules.EGO_SCAN_VOXEL_M)
    S.scan = np.column_stack([to_sim(q, fz), c / 255.0]).astype(np.float32)
    return S


# ---------------------------------------------------------------- USD
def _box_mesh(stage, path, b: Box):
    from pxr import Gf, UsdGeom, UsdPhysics, Vt
    hx, hy, hz = b.size[0] / 2, b.size[1] / 2, b.size[2] / 2
    V = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
         (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
    F = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6),
         (3, 0, 4), (3, 4, 7)]
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v) for v in V]))
    m.CreateFaceVertexCountsAttr([3] * len(F))
    m.CreateFaceVertexIndicesAttr([i for f in F for i in f])
    m.CreateSubdivisionSchemeAttr("none")
    # flat face normals (no normals -> RTX smoothed them across the box corners: one triangle per face rendered black,
    # 12-06 replay videos) and double-sided
    import numpy as _np
    Vn = _np.asarray(V, float)
    N = []
    for f in F:
        n = _np.cross(Vn[f[1]] - Vn[f[0]], Vn[f[2]] - Vn[f[0]])
        N += [Gf.Vec3f(*(n / _np.linalg.norm(n)))] * 3
    m.CreateNormalsAttr(Vt.Vec3fArray(N))
    m.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    m.CreateDoubleSidedAttr(True)
    m.CreateDisplayColorAttr([Gf.Vec3f(*map(float, srgb_to_linear(b.color)))])   # colours are sRGB (scan / picked)
    m.CreateExtentAttr([Gf.Vec3f(-hx, -hy, -hz), Gf.Vec3f(hx, hy, hz)])
    x = UsdGeom.Xformable(m)
    x.AddTranslateOp().Set(Gf.Vec3d(*b.center))
    x.AddRotateZOp().Set(float(b.yaw_deg))
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    # floor: the exact triangles (12-06: as a convex hull the 8.5 x 9.4 x 0.05 m slab never let the G2 base settle -
    # base yaw read +-10 deg between inferences, the base hold saturated, the hand landed 13 cm off the cup handle)
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("none" if b.kind == "floor" else "convexHull")
    return m


def srgb_to_linear(c):
    """camera / scan rgb (sRGB, 0..1) -> the linear values RTX expects in displayColor"""
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


COLOR_SPACE_KEY = "bmkgen_display_color"        # root layer customData: "linear" once the colours are converted
SCAN_PRUNED_KEY = "bmkgen_scan_pruned"            # root layer customData: True once the scan points on the boxes are dropped


def scan_off_boxes(P: np.ndarray, boxes, margin: float = None) -> np.ndarray:
    """mask of the backdrop points not within `margin` of a scene box ([(center, size, yaw_deg)], sim frame)"""
    margin = rules.EGO_SCAN_BOX_MARGIN_M if margin is None else margin
    keep = np.ones(len(P), bool)
    for center, size, yaw in boxes:
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        d = P[:, :3] - np.asarray(center, float)
        lx, ly = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        h = np.asarray(size, float) / 2 + margin
        keep &= ~((np.abs(lx) < h[0]) & (np.abs(ly) < h[1]) & (np.abs(d[:, 2]) < h[2]))
    return keep


def _stage_boxes(st) -> list:
    """(center, size, yaw_deg) of the /World/Scene box meshes written by _box_mesh"""
    from pxr import UsdGeom
    out = []
    for prim in st.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not str(prim.GetPath()).startswith("/World/Scene/"):
            continue
        ext = UsdGeom.Mesh(prim).GetExtentAttr().Get()
        X = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
        t = X.ExtractTranslation()
        r = X.ExtractRotationMatrix()
        out.append(([t[0], t[1], t[2]], [float(ext[1][i] - ext[0][i]) for i in range(3)],
                    math.degrees(math.atan2(r[0][1], r[0][0]))))
    return out


def fix_render(path: str) -> dict:
    """re-light an already written background.usda (12-07, written before the linear colours): displayColor sRGB ->
    linear, the EGO_*_LIGHT intensities, the backdrop points on the scene boxes dropped (scan_off_boxes); only the
    look changes (colliders and poses stay as they are, so the built BMK stays valid). Idempotent (layer customData)"""
    from pxr import Usd, UsdGeom, Vt
    st = Usd.Stage.Open(str(path))
    lay = st.GetRootLayer()
    cd = dict(lay.customLayerData)
    done = cd.get(COLOR_SPACE_KEY) == "linear"
    n = 0
    if not done:
        for prim in st.Traverse():
            pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayColor")
            if pv and pv.HasAuthoredValue():
                pv.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(srgb_to_linear(np.asarray(pv.Get())))))
                n += 1
        cd[COLOR_SPACE_KEY] = "linear"
        lay.customLayerData = cd
    pruned = 0
    sc = st.GetPrimAtPath("/World/Scan")
    if sc and sc.IsActive() and not rules.EGO_SCAN_BACKDROP:
        sc.SetActive(False)                          # backdrop off (kept in the file, re-activate to see it)
    if sc and not cd.get(SCAN_PRUNED_KEY):
        pts = UsdGeom.Points(sc)
        P = np.asarray(pts.GetPointsAttr().Get(), np.float32)
        pv = UsdGeom.PrimvarsAPI(sc).GetPrimvar("displayColor")
        k = scan_off_boxes(P, _stage_boxes(st))
        pts.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(P[k])))
        if pv and len(pv.Get()) == len(P):
            pv.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(np.asarray(pv.Get(), np.float32)[k])))
        pruned = int((~k).sum())
        cd[SCAN_PRUNED_KEY] = True
        lay.customLayerData = cd
    for lp, v in (("/World/Light/dome", rules.EGO_DOME_LIGHT), ("/World/Light/sun", rules.EGO_SUN_LIGHT)):
        a = st.GetPrimAtPath(lp).GetAttribute("inputs:intensity")
        if a:
            a.Set(float(v))
    lay.Save()
    return {"path": str(path), "converted_prims": n, "already_linear": done, "scan_pruned": pruned,
            "scan_shown": bool(sc and sc.IsActive())}


def write_usd(S: EgoScene, path: str, scan: bool = True) -> None:
    """background.usda: /World/Scene/<box> static colliders, /World/Scan backdrop points, /World/Light"""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, Vt
    st = Usd.Stage.CreateNew(str(path))
    st.GetRootLayer().customLayerData = {COLOR_SPACE_KEY: "linear", SCAN_PRUNED_KEY: True}
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    w = UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(w.GetPrim())
    UsdGeom.Scope.Define(st, "/World/Scene")
    for b in S.boxes:
        _box_mesh(st, f"/World/Scene/{b.name}", b)
    scan_pts = None
    if scan and rules.EGO_SCAN_BACKDROP and S.scan is not None and len(S.scan):
        scan_pts = S.scan[scan_off_boxes(S.scan, [(b.center, b.size, b.yaw_deg) for b in S.boxes])]
    if scan_pts is not None and len(scan_pts):
        p = UsdGeom.Points.Define(st, "/World/Scan")
        p.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(scan_pts[:, :3])))
        p.CreateWidthsAttr(Vt.FloatArray([rules.EGO_SCAN_VOXEL_M * 1.2]))
        p.GetWidthsAttr().SetMetadata("interpolation", UsdGeom.Tokens.constant)
        pv = UsdGeom.PrimvarsAPI(p).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(srgb_to_linear(scan_pts[:, 3:6]))))
        lo, hi = scan_pts[:, :3].min(axis=0), scan_pts[:, :3].max(axis=0)
        p.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
    UsdLux.DomeLight.Define(st, "/World/Light/dome").CreateIntensityAttr(rules.EGO_DOME_LIGHT)
    d = UsdLux.DistantLight.Define(st, "/World/Light/sun")
    d.CreateIntensityAttr(rules.EGO_SUN_LIGHT)
    UsdGeom.Xformable(d).AddRotateXYZOp().Set(Gf.Vec3f(35.0, 0.0, 30.0))
    st.GetRootLayer().Save()
