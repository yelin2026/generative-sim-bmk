"""Floor navigation for mobile tasks: occupancy grid, footprint clearance, A* paths, operating stances.

The grid is built by stage s2 from the scene collision mesh (everything between NAV_BAND_LO and the robot
height counts as an obstacle) and saved as artifacts/s2_scene/nav_grid.npz. Stage s5 loads it to
  * test whether a base pose is collision free (`rect_clearance`: exact distance from the oriented footprint
    rectangle to the projected obstacle points, not just grid cells),
  * plan start -> stance paths (`astar`, cells must keep `radius` clearance, cost grows near obstacles),
  * propose operating stances in front of a support surface (`stance_candidates`).

Conventions: world metres, Z up; grid index [i, j] = (x, y) with cell centre origin + (i + 0.5, j + 0.5) * res;
yaw in radians in this module (stages convert to degrees for Layout).
"""
from __future__ import annotations

import dataclasses as dc
import heapq
import math
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import rules

NAV_BAND_LO = 0.05            # obstacles start this high above the floor (thresholds, cables, rugs ignored)
ROBOT_HEIGHT_M = 1.6          # ... and end at the robot height


# ----------------------------------------------------------------------------- footprints
@dc.dataclass
class Footprint:
    """oriented rectangle in the base frame (x forward, y left): [-back, front] x [-half_width, half_width]"""
    name: str
    front: float
    back: float
    half_width: float

    @property
    def radius(self) -> float:
        """radius for corridor erosion: the robot drives along aisles, so its half width (not the diagonal) matters"""
        return self.half_width

    @property
    def circumradius(self) -> float:
        return math.hypot(max(self.front, self.back), self.half_width)

    def corners(self, xy, yaw) -> np.ndarray:
        c, s = math.cos(yaw), math.sin(yaw)
        loc = np.array([[self.front, self.half_width], [-self.back, self.half_width],
                        [-self.back, -self.half_width], [self.front, -self.half_width]])
        return loc @ np.array([[c, s], [-s, c]]) + np.asarray(xy, float)[:2]


# Agibot G2 wheeled base: 0.76 m long (x, forward) x 0.64 m wide (spec sheet 760 x 640 mm; robot USD /genie/base_link
# x -0.375..0.382, y +-0.318 = rules.G2_BASE_BOX_M). Until 12-01 this was front / back 0.32, half width 0.375 (length and
# width swapped): the base reached 6 cm further than s5 knew, the cart spawned "5 cm" ahead of it (push_then_load /
# bim_cart_push) overlapped it by 1.2 cm -> the robot shot off spinning (740 deg/s) at t=0 and sent the cart rolling
# 1.57 m (cap_teahouse bim_cart_push L0 s7). Arms in the start posture stay inside the width.
G2 = Footprint("g2", front=rules.G2_BASE_BOX_M[1][0], back=-rules.G2_BASE_BOX_M[0][0], half_width=rules.G2_BASE_BOX_M[1][1])
G2_NAV_RADIUS = 0.37          # aisle erosion radius: the 0.81 m aisle (rules.AISLE_MIN_M) must stay passable


def cart_push_footprint(robot: Footprint = G2, cart_len: float = 0.95, cart_half_w: float = 0.28,
                        gap: float = 0.05) -> Footprint:
    """robot + shopping cart held in front of it (push_then_load)"""
    return Footprint(robot.name + "+cart", front=robot.front + gap + cart_len, back=robot.back,
                     half_width=max(robot.half_width, cart_half_w))


def footprint_from_card(card) -> Footprint:
    """G2 dimensions unless the robot card carries a measured footprint (spec_sheet.footprint_m = [deep, wide] or [front, back, wide]);
    a robot that is not a G2 (card root prim other than genie's /genie) without one: a square of its
    footprint_radius_m (s3: base links' bounding radius, or robot.footprint_radius_m)"""
    try:
        fp = (card.spec_sheet or {}).get("footprint_m") if card else None
        if fp and len(fp) == 2:
            d, w = float(fp[0]), float(fp[1])
            return Footprint(card.robot_id, d / 2, d / 2, w / 2)
        if fp and len(fp) == 3:                     # [front, back, wide]: base origin off the chassis centre (R1 Pro)
            return Footprint(card.robot_id, float(fp[0]), float(fp[1]), float(fp[2]) / 2)
        if card is not None and card.root_prim != "/genie" and card.footprint_radius_m:
            r = float(card.footprint_radius_m)
            return Footprint(card.robot_id, r, r, r)
    except Exception:
        pass
    return G2


# ----------------------------------------------------------------------------- grid
@dc.dataclass
class NavGrid:
    origin: Tuple[float, float]
    res: float
    occ: np.ndarray               # bool [nx, ny]: obstacle between NAV_BAND_LO and ROBOT_HEIGHT_M
    floor: np.ndarray             # bool [nx, ny]: floor present (inside the building)
    obst_xy: np.ndarray           # float32 [n, 2]: obstacle points projected to the floor (1 cm dedup) for exact clearance
    floor_z: float = 0.0
    _clear: Optional[np.ndarray] = None
    _tree: object = None

    # ------------------------------------------------------------------ io
    def save(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, origin=np.array(self.origin), res=self.res, occ=self.occ, floor=self.floor,
                            obst_xy=self.obst_xy.astype(np.float32), floor_z=self.floor_z, clear=self.clear)
        return p

    @classmethod
    def load(cls, path) -> "NavGrid":
        d = np.load(path)
        g = cls(tuple(d["origin"].tolist()), float(d["res"]), d["occ"].astype(bool), d["floor"].astype(bool),
                d["obst_xy"].astype(np.float64), float(d["floor_z"]))
        if "clear" in d:
            g._clear = d["clear"]
        return g

    # ------------------------------------------------------------------ geometry
    @property
    def shape(self):
        return self.occ.shape

    @property
    def free(self) -> np.ndarray:
        return self.floor & ~self.occ

    def to_cell(self, xy) -> Tuple[int, int]:
        return (int(math.floor((xy[0] - self.origin[0]) / self.res)), int(math.floor((xy[1] - self.origin[1]) / self.res)))

    def to_world(self, ij) -> Tuple[float, float]:
        return (self.origin[0] + (ij[0] + 0.5) * self.res, self.origin[1] + (ij[1] + 0.5) * self.res)

    def inside(self, ij) -> bool:
        return 0 <= ij[0] < self.shape[0] and 0 <= ij[1] < self.shape[1]

    @property
    def clear(self) -> np.ndarray:
        """metres from each cell centre to the nearest obstacle point (exact, from obst_xy) or floor edge
        (cells without floor, conservative by half a cell); 0 on blocked cells"""
        if self._clear is None:
            from scipy import ndimage
            d_floor = ndimage.distance_transform_edt(self.floor) * self.res - 0.5 * self.res
            d = np.maximum(d_floor, 0.0)
            ii, jj = np.nonzero(self.floor)
            if len(ii) and len(self.obst_xy):
                c = np.stack([self.origin[0] + (ii + 0.5) * self.res, self.origin[1] + (jj + 0.5) * self.res], 1)
                dk, _ = self._kd().query(c, distance_upper_bound=3.0)
                d[ii, jj] = np.minimum(d[ii, jj], np.minimum(dk, 3.0))
            self._clear = np.where(self.free, d, 0.0).astype(np.float32)
        return self._clear

    def clearance_at(self, xy) -> float:
        ij = self.to_cell(xy)
        return float(self.clear[ij]) if self.inside(ij) else 0.0

    def walkable(self, radius: float) -> np.ndarray:
        return self.clear >= radius

    def components(self, radius: float):
        from scipy import ndimage
        lab, n = ndimage.label(self.walkable(radius))
        return lab, n

    def with_obstacles(self, rects: Iterable[np.ndarray] = (), step: float = 0.02) -> "NavGrid":
        """copy with extra floor obstacles (e.g. a parked cart), each given by its 4 xy corners"""
        occ = self.occ.copy()
        pts = [self.obst_xy]
        for c in rects:
            c = np.asarray(c, float)
            P = _fill_quad(c, step)
            pts.append(P)
            for p in P:
                ij = self.to_cell(p)
                if self.inside(ij):
                    occ[ij] = True
        return NavGrid(self.origin, self.res, occ, self.floor, np.concatenate(pts), self.floor_z)

    def tucked(self, poly_xy, inset: float, step: float = 0.02, lip: float = 0.04) -> "NavGrid":
        """copy in which the base may go under a table top: every obstacle inside the top's outline `poly_xy` is
        replaced by the outline shrunk by `inset`. The grid is one band (NAV_BAND_LO .. robot height), so a high top
        on a slim pedestal blocks its whole outline, although the chassis (G2: below 0.35 m) fits under it; only the
        torso has to stay off the edge. inset = how far the chassis front sticks out past the torso at the top's
        height (G2: 0.38 - 0.23 = 0.15 m), so the usual start clearance keeps the torso that far off the real edge.
        The shrunk outline still covers the pedestal; check that it does (12-16 room_tidy, round table S04).
        lip: the scanned top sticks out past s2's surface outline (S04: by 1-4 cm), so obstacles that far outside it
        are the top too and go with it (without this the tuck moved the base 0 cm)."""
        from shapely.geometry import Point, Polygon
        core = Polygon(poly_xy).buffer(-float(inset))
        poly = Polygon(poly_xy).buffer(float(lip))
        keep = np.array([not poly.contains(Point(p)) for p in self.obst_xy], bool) if len(self.obst_xy) else np.zeros(0, bool)
        occ = self.occ.copy()
        x0, y0, x1, y1 = poly.bounds
        i0, j0 = self.to_cell((x0, y0))
        i1, j1 = self.to_cell((x1, y1))
        add = []
        for i in range(max(0, i0), min(self.shape[0], i1 + 1)):
            for j in range(max(0, j0), min(self.shape[1], j1 + 1)):
                c = Point(self.to_world((i, j)))
                if poly.contains(c):
                    occ[i, j] = False
                if not core.is_empty and core.contains(c):
                    occ[i, j] = True
        if not core.is_empty:
            cx0, cy0, cx1, cy1 = core.bounds
            xs, ys = np.meshgrid(np.arange(cx0, cx1 + step, step), np.arange(cy0, cy1 + step, step), indexing="ij")
            add = [p for p in np.stack([xs.ravel(), ys.ravel()], 1) if core.buffer(1e-6).contains(Point(p))]
            add += [tuple(p) for p in np.asarray(core.exterior.coords)]
        pts = np.concatenate([self.obst_xy[keep], np.asarray(add, float).reshape(-1, 2)]) if add else self.obst_xy[keep]
        return NavGrid(self.origin, self.res, occ, self.floor, pts, self.floor_z)

    # ------------------------------------------------------------------ exact clearance
    def _kd(self):
        if self._tree is None:
            from scipy.spatial import cKDTree
            self._tree = cKDTree(self.obst_xy)
        return self._tree

    def rect_clearance(self, xy, yaw: float, fp: Footprint, search: float = 1.0) -> float:
        """signed xy distance from the footprint rectangle at (xy, yaw) to the nearest obstacle point
        (negative = an obstacle is inside the footprint; also negative when part of it is off the floor)"""
        xy = np.asarray(xy, float)[:2]
        r = fp.circumradius + search
        idx = self._kd().query_ball_point(xy, r)
        d_obs = search
        if idx:
            P = self.obst_xy[idx] - xy
            c, s = math.cos(yaw), math.sin(yaw)
            lx = P[:, 0] * c + P[:, 1] * s
            ly = -P[:, 0] * s + P[:, 1] * c
            cx = (fp.front - fp.back) / 2
            hx = (fp.front + fp.back) / 2
            qx = np.abs(lx - cx) - hx
            qy = np.abs(ly) - fp.half_width
            outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
            inside = np.minimum(np.maximum(qx, qy), 0)
            d_obs = float(np.min(outside + inside))
        # floor coverage: every cell under the footprint must have floor
        for p in _fill_quad(fp.corners(xy, yaw), self.res):
            ij = self.to_cell(p)
            if not self.inside(ij) or not self.floor[ij]:
                return min(d_obs, -0.01)
        return d_obs


def _fill_quad(c: np.ndarray, step: float) -> np.ndarray:
    """points covering a convex quad (corners in order) at `step` spacing"""
    a, b, d = c[0], c[1], c[3]
    nu = max(2, int(math.ceil(np.linalg.norm(b - a) / step)) + 1)
    nv = max(2, int(math.ceil(np.linalg.norm(d - a) / step)) + 1)
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    return a + u.reshape(-1, 1) * (b - a) + v.reshape(-1, 1) * (d - a)


# ----------------------------------------------------------------------------- building (stage s2)
def build_grid(obstacle_pts: np.ndarray, floor_mask_fn, bounds, res: float = rules.NAV_GRID_M,
               floor_z: float = 0.0) -> NavGrid:
    """obstacle_pts: (n, 3) surface samples of the scene; floor_mask_fn(origin, res, shape) -> bool floor mask"""
    (x0, y0), (x1, y1) = bounds
    nx, ny = int(math.ceil((x1 - x0) / res)), int(math.ceil((y1 - y0) / res))
    z = obstacle_pts[:, 2]
    band = obstacle_pts[(z > floor_z + NAV_BAND_LO) & (z < floor_z + ROBOT_HEIGHT_M)]
    occ = np.zeros((nx, ny), bool)
    ij = np.floor((band[:, :2] - [x0, y0]) / res).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny)
    occ[ij[ok, 0], ij[ok, 1]] = True
    floor = floor_mask_fn((x0, y0), res, (nx, ny))
    q = np.unique(np.round(band[:, :2] / 0.01).astype(np.int64), axis=0) * 0.01
    return NavGrid((x0, y0), res, occ, floor, q.astype(np.float32), floor_z)


# ----------------------------------------------------------------------------- A*
def astar(grid: NavGrid, start, goal, radius: float, w_clear: float = 2.0, clear_pref: float = 0.6,
          snap_m: float = 0.40) -> Tuple[Optional[List[Tuple[float, float]]], float]:
    """8-connected A* on cells with clearance >= radius; step cost = length * (1 + w_clear * deficit), where
    deficit = max(0, clear_pref - clearance) / clear_pref keeps paths in the aisle middle.
    Start / goal off the walkable set (a stance close to a counter) are snapped to the nearest walkable cell
    within snap_m; the straight connecting segment is added to the path. Returns (path xy list, length) or (None, inf)."""
    ok = grid.walkable(radius)
    clear = grid.clear
    s = _snap(grid, ok, start, snap_m)
    g = _snap(grid, ok, goal, snap_m)
    if s is None or g is None:
        return None, math.inf
    nx, ny = ok.shape
    gx, gy = g
    INF = math.inf
    best = np.full(ok.shape, INF)
    prev = -np.ones(ok.shape + (2,), dtype=np.int32)
    best[s] = 0.0
    pq = [(0.0, 0.0, s)]
    nbrs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]
    found = False
    while pq:
        f, d, (i, j) = heapq.heappop(pq)
        if (i, j) == g:
            found = True
            break
        if d > best[i, j]:
            continue
        for di, dj, L in nbrs:
            a, b = i + di, j + dj
            if not (0 <= a < nx and 0 <= b < ny) or not ok[a, b]:
                continue
            if di and dj and not (ok[i + di, j] and ok[i, j + dj]):
                continue
            pen = 1.0 + w_clear * max(0.0, clear_pref - float(clear[a, b])) / clear_pref
            nd = d + L * pen
            if nd < best[a, b]:
                best[a, b] = nd
                prev[a, b] = (i, j)
                h = math.hypot(a - gx, b - gy)
                heapq.heappush(pq, (nd + h, nd, (a, b)))
    if not found:
        return None, math.inf
    cells = [g]
    while cells[-1] != s:
        cells.append(tuple(prev[cells[-1]]))
    cells.reverse()
    path = [tuple(map(float, start[:2]))] + [grid.to_world(c) for c in cells] + [tuple(map(float, goal[:2]))]
    path = _dedup(path)
    return path, path_length(path)


def _snap(grid, ok, xy, snap_m):
    ij = grid.to_cell(xy)
    if grid.inside(ij) and ok[ij]:
        return ij
    r = int(math.ceil(snap_m / grid.res))
    best, bd = None, math.inf
    for a in range(ij[0] - r, ij[0] + r + 1):
        for b in range(ij[1] - r, ij[1] + r + 1):
            if 0 <= a < ok.shape[0] and 0 <= b < ok.shape[1] and ok[a, b]:
                d = math.hypot(a - ij[0], b - ij[1])
                if d < bd:
                    best, bd = (a, b), d
    return best if bd * grid.res <= snap_m else None


def _dedup(path):
    out = [path[0]]
    for p in path[1:]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 1e-6:
            out.append(p)
    return out


def path_length(path: Sequence[Sequence[float]]) -> float:
    if not path or len(path) < 2:
        return 0.0
    P = np.asarray(path, float)
    return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))


# ----------------------------------------------------------------------------- stances
def stance_candidates(surface, robot_radius: float = G2.front, dist_range=rules.STANCE_TO_EDGE_M,
                      grid: Optional[NavGrid] = None, step: float = 0.10, n_dist: int = 3,
                      fp: Optional[Footprint] = None, min_clear: float = rules.ROBOT_START_CLEARANCE_M,
                      targets: Optional[np.ndarray] = None, max_target_dist: float = 1.0) -> List[dict]:
    """base poses facing a support surface: walk the outline every `step`, step out along the outward normal by
    d in dist_range (base centre to edge; d >= robot_radius + min_clear), yaw facing the edge.
    With a grid, keep poses whose footprint rectangle clears obstacles by min_clear. With targets (xy), keep
    poses within max_target_dist of at least one target. Returns [{"xy", "yaw", "edge_xy", "dist", "clear"}]."""
    from shapely.geometry import Polygon
    poly = surface.polygon if hasattr(surface, "polygon") else surface
    P = Polygon(poly)
    if not P.is_valid:
        P = P.buffer(0)
    ring = P.exterior if P.geom_type == "Polygon" else max(P.geoms, key=lambda g: g.area).exterior
    if ring.is_ccw is False:
        ring = type(ring)(list(ring.coords)[::-1])
    L = ring.length
    lo = max(dist_range[0], robot_radius + min_clear)
    hi = max(dist_range[1], lo)
    ds = np.linspace(lo, hi, n_dist) if n_dist > 1 else [lo]
    out = []
    for s in np.arange(0.0, L, step):
        p = np.array(ring.interpolate(s).coords[0])
        q = np.array(ring.interpolate(min(s + 0.02, L)).coords[0])
        o = np.array(ring.interpolate(max(s - 0.02, 0)).coords[0])
        t = q - o
        if np.linalg.norm(t) < 1e-9:
            continue
        t /= np.linalg.norm(t)
        n = np.array([t[1], -t[0]])            # outward normal of a CCW ring
        if targets is not None and len(targets):
            if np.min(np.linalg.norm(np.asarray(targets)[:, :2] - p, axis=1)) > max_target_dist:
                continue
        for d in ds:
            xy = p + n * d
            yaw = math.atan2(-n[1], -n[0])
            if P.distance(_pt(xy)) < d - 0.02:     # stepped into a concave notch / other side of the surface
                continue
            c = None
            if grid is not None:
                c = grid.rect_clearance(xy, yaw, fp or G2)
                if c < min_clear:
                    continue
            out.append({"xy": (float(xy[0]), float(xy[1])), "yaw": yaw, "edge_xy": (float(p[0]), float(p[1])),
                        "dist": float(d), "clear": c})
    return out


def _pt(xy):
    from shapely.geometry import Point
    return Point(float(xy[0]), float(xy[1]))


def distance_field(grid: NavGrid, goal, radius: float, snap_m: float = 0.40) -> np.ndarray:
    """geodesic distance (m, 8-connected Dijkstra) from `goal` over cells with clearance >= radius; inf elsewhere"""
    ok = grid.walkable(radius)
    D = np.full(ok.shape, np.inf)
    g = _snap(grid, ok, goal, snap_m)
    if g is None:
        return D
    D[g] = 0.0
    pq = [(0.0, g)]
    s2 = math.sqrt(2)
    nb = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, s2), (1, -1, s2), (-1, 1, s2), (-1, -1, s2)]
    nx, ny = ok.shape
    while pq:
        d, (i, j) = heapq.heappop(pq)
        if d > D[i, j]:
            continue
        for di, dj, L in nb:
            a, b = i + di, j + dj
            if 0 <= a < nx and 0 <= b < ny and ok[a, b]:
                if di and dj and not (ok[i + di, j] and ok[i, j + dj]):
                    continue
                nd = d + L * grid.res
                if nd < D[a, b]:
                    D[a, b] = nd
                    heapq.heappush(pq, (nd, (a, b)))
    return D
