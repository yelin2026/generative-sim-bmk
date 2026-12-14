"""Planar pushing (NPH 非抓握): quasi-static pusher-slider model + stroke planner for the push BMKs (12-11).

Where it is used
  s5 / primitives  plan the strokes of a `push_pose` step offline (IK and reach are checked per stroke)
  oracle_server    re-plans the next stroke from the measured object pose after every stroke (closed loop): the model
                   only has to be right enough to pick the next contact, not to predict the whole run

Model (ellipsoidal limit surface, isotropic pressure, sticking contact). The pusher (closed fingertips, or the
leading edge of a held tool) presses on a face of the object's footprint and travels L along the unit direction d.
With the contact point r taken from the centre of friction (the footprint centroid) the signed moment arm is

    a = r x d = rx*dy - ry*dx

and the limit surface gives, per unit of pusher travel,

    ds = c^2 / (c^2 + a^2)      (centre, along d)
    dth = a   / (c^2 + a^2)     (yaw, + = counterclockwise)

c is the characteristic length of the pressure distribution: c^2 = 0.72 * I/A for the footprint (0.6*R for a disc,
Lynch & Mason). a = 0 pushes straight, |a| ~ c turns fastest per travelled metre. The centre path curves while the
object turns, so `apply` integrates the stroke in small steps with the contact fixed in the object frame.

What the model leaves out: the pusher sliding along the face (we only push within the friction cone of the face
normal), the object pivoting off the finger at large yaw (strokes are capped at MAX_TURN_DEG), and walls (PSH-3
pushes into a corner: the walls only help, and the closed loop sees the result).

Planner: beam search over strokes. Candidates = sample points along each edge of the footprint hull, directions =
the inward edge normal tilted by +-TILT_DEG, lengths = STROKE_M. Each is scored by the pose error it leaves,
`plan` returns the strokes of the best sequence (only the first is trusted; the oracle re-plans after each).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MU_FACE = 0.35               # pusher-object friction: push directions stay within atan(mu) of the face normal
TILT_DEG = (0.0, 12.0, -12.0)    # ... tried at these tilts off the normal (atan(0.35) = 19 deg)
STROKE_M = (0.015, 0.03, 0.045, 0.06, 0.10, 0.16)
MAX_TURN_DEG = 35.0          # per stroke: past this the object pivots off the flat fingertips (model + reality)
EDGE_SAMPLES = 7             # contact points per hull edge (both the middle and the ends: the ends turn it)
EDGE_MARGIN_M = 0.012        # ... kept this far from the edge's corners (the fingertip needs face to press on)
MIN_EDGE_M = 0.03            # edges shorter than this are not pressed on (fingertip width)
POS_W, YAW_W = 1.0, 0.35     # error score: metres + YAW_W * radians
SUB = 12                     # integration steps per stroke


# ----------------------------------------------------------------------------- footprint
def hull_xy(pts: Sequence[Sequence[float]]) -> List[List[float]]:
    """convex hull (counterclockwise) of 2D points — monotone chain, no scipy (the oracle container has numpy only)"""
    p = sorted({(round(float(x), 5), round(float(y), 5)) for x, y in pts})
    if len(p) < 3:
        return [list(q) for q in p]

    def half(ps):
        out: List[tuple] = []
        for q in ps:
            while len(out) >= 2 and (out[-1][0] - out[-2][0]) * (q[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0]) <= 0:
                out.pop()
            out.append(q)
        return out
    lower, upper = half(p), half(p[::-1])
    return [list(q) for q in lower[:-1] + upper[:-1]]


def polygon_props(poly: Sequence[Sequence[float]]) -> Dict[str, float]:
    """area, centroid and c^2 (characteristic length squared) of a simple polygon"""
    P = np.asarray(poly, float)
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    A = float(cr.sum()) / 2.0
    if abs(A) < 1e-9:
        raise ValueError("degenerate footprint")
    cx = float((((x + x1) * cr).sum()) / (6 * A))
    cy = float((((y + y1) * cr).sum()) / (6 * A))
    # second polar moment about the centroid (polygon formula), c^2 = 0.72 * I / A (= (0.6 R)^2 for a disc)
    xs, ys = x - cx, y - cy
    xs1, ys1 = np.roll(xs, -1), np.roll(ys, -1)
    cr2 = xs * ys1 - xs1 * ys
    I = float((cr2 * (xs ** 2 + xs * xs1 + xs1 ** 2 + ys ** 2 + ys * ys1 + ys1 ** 2)).sum()) / 12.0
    return {"area": abs(A), "centroid": [cx, cy], "c2": 0.72 * abs(I / A)}


def footprint(usd_path: str, scale=1.0, z_lo: Optional[float] = None, z_hi: Optional[float] = None,
              max_pts: int = 20000) -> Dict:
    """footprint of a USD asset in its own frame: convex hull of the mesh points between z_lo and z_hi (default: the
    lowest 60% of the body, so a handle / lid does not widen the pushed face), plus centroid and c^2"""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(usd_path)
    xc = UsdGeom.XformCache()
    pts: List[np.ndarray] = []
    tris: List[np.ndarray] = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if "/collision" in str(prim.GetPath()).lower() and len(pts):
            continue
        mesh = UsdGeom.Mesh(prim)
        p = mesh.GetPointsAttr().Get()
        if not p:
            continue
        M = np.asarray(xc.GetLocalToWorldTransform(prim), float).T
        v = np.asarray(p, float)
        v = ((M[:3, :3] @ v.T).T + M[:3, 3]) * float(scale)     # the triangles get the same scale as the points
        pts.append(v)
        cnt, idx = mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
        if cnt and idx:
            idx, k = np.asarray(idx, int), 0
            for c in np.asarray(cnt, int):
                f = idx[k:k + c]
                k += c
                for j in range(1, c - 1):          # fan triangulation
                    tris.append(v[[f[0], f[j], f[j + 1]]])
    if not pts:
        raise ValueError(f"no mesh points in {usd_path}")
    V = np.concatenate(pts)
    if len(V) > max_pts:
        V = V[:: max(1, len(V) // max_pts)]
    lo, hi = float(V[:, 2].min()), float(V[:, 2].max())
    zl = lo if z_lo is None else float(z_lo)
    zh = (lo + 0.6 * (hi - lo)) if z_hi is None else float(z_hi)
    m = (V[:, 2] >= zl - 1e-6) & (V[:, 2] <= zh + 1e-6)
    sel = V[m] if m.sum() >= 3 else V
    hull = hull_xy(sel[:, :2])
    out = polygon_props(hull)
    out.update(hull=hull, z=[lo, hi])
    T = [t for t in tris if t[:, 2].min() <= zh + 1e-6]       # the real footprint, not its hull: a T block
    pr = area_props(T, hull) if T else None                   # turns far more than its hull would
    if pr:
        out.update(pr)
    poly = outline(T) if T else None
    out["poly"] = poly or hull                                # contacts belong on the real outline, not the hull
    return out


def outline(tris, simplify: float = 0.002) -> Optional[List[List[float]]]:
    """the real footprint outline of the projected triangles (shapely, host side only: the executor gets the
    finished polygon in the plan). A T block's hull bridges its notch, and a contact sampled there hits air."""
    try:
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
    except ImportError:
        return None
    ps = [Polygon([(float(p[0]), float(p[1])) for p in t[:, :2]]) for t in tris]
    ps = [p for p in ps if p.is_valid and p.area > 1e-9]
    if not ps:
        return None
    u = unary_union(ps).buffer(1e-6).buffer(-1e-6)
    if u.is_empty:
        return None
    g = max(u.geoms, key=lambda q: q.area) if hasattr(u, "geoms") else u
    from shapely.geometry.polygon import orient
    # counterclockwise like hull_xy: _edges takes the inward normal as the left of each edge, and GEOS hands back a
    # clockwise shell (measured 12-14), which turned every push direction outward
    ring = list(orient(g.simplify(simplify), 1.0).exterior.coords)[:-1]
    return [[float(x), float(y)] for x, y in ring] if len(ring) >= 3 else None


def area_props(tris, hull, step: float = 0.004) -> Dict:
    """centre of friction and c^2 of the REAL footprint: a grid over the hull's box, keeping the cells that fall
    inside any of the projected triangles. The hull of a T block has its centroid 2 cm off the T's own, and the
    model then under-predicts how far every push turns it (12-12 PSH-2)."""
    H = np.asarray(hull, float)
    lo, hi = H.min(0), H.max(0)
    nx = max(2, int((hi[0] - lo[0]) / step) + 1)
    ny = max(2, int((hi[1] - lo[1]) / step) + 1)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], nx), np.linspace(lo[1], hi[1], ny))
    P = np.column_stack([gx.ravel(), gy.ravel()])
    inside = np.zeros(len(P), bool)
    for t in tris:
        a, b, c = t[0, :2], t[1, :2], t[2, :2]
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        w0 = ((b[1] - c[1]) * (P[:, 0] - c[0]) + (c[0] - b[0]) * (P[:, 1] - c[1])) / d
        w1 = ((c[1] - a[1]) * (P[:, 0] - c[0]) + (a[0] - c[0]) * (P[:, 1] - c[1])) / d
        inside |= (w0 >= -1e-9) & (w1 >= -1e-9) & (w0 + w1 <= 1 + 1e-9)
    if inside.sum() < 4:
        return {}
    Q = P[inside]
    c = Q.mean(0)
    r2 = float(((Q - c) ** 2).sum(1).mean())
    return {"centroid": [float(c[0]), float(c[1])], "c2": 0.72 * r2, "area": float(inside.sum()) * step * step}


# ----------------------------------------------------------------------------- model
def _rot(th: float) -> np.ndarray:
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


def apply(pose: Sequence[float], contact_obj: Sequence[float], d: Sequence[float], length: float,
          c2: float, centroid=(0.0, 0.0), sub: int = SUB) -> List[float]:
    """pose (x, y, yaw) after the pusher travels `length` along d, pressing at contact_obj (object frame).
    Integrated in `sub` steps: the contact stays put in the object frame (sticking) while the object turns."""
    x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
    d = np.asarray(d, float)[:2]
    d = d / max(1e-12, float(np.linalg.norm(d)))
    r0 = np.asarray(contact_obj, float)[:2] - np.asarray(centroid, float)[:2]
    step = float(length) / max(1, sub)
    for _ in range(max(1, sub)):
        r = _rot(th) @ r0
        a = float(r[0] * d[1] - r[1] * d[0])
        den = float(c2) + a * a
        ds, dth = step * c2 / den, step * a / den
        # the centre moves along d while the body turns about the centre of friction
        x += ds * d[0]
        y += ds * d[1]
        th += dth
    return [x, y, (th + math.pi) % (2 * math.pi) - math.pi]


def err(pose: Sequence[float], goal: Sequence[float], sym_deg: float = 360.0) -> Tuple[float, float]:
    """(position error m, yaw error rad) of a pose against the goal; sym_deg = yaw symmetry of the object"""
    dp = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
    s = math.radians(float(sym_deg))
    dth = (goal[2] - pose[2]) % s
    dth = min(dth, s - dth)
    return dp, abs(dth)


def score(pose, goal, sym_deg=360.0) -> float:
    dp, dth = err(pose, goal, sym_deg)
    return POS_W * dp + YAW_W * dth


# ----------------------------------------------------------------------------- strokes
def _edges(hull: Sequence[Sequence[float]]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """(corner A, inward unit normal, unit edge direction, length) per hull edge; counterclockwise hull, so the
    inward normal is to the left of the edge direction"""
    H = np.asarray(hull, float)
    out = []
    for i in range(len(H)):
        p, q = H[i], H[(i + 1) % len(H)]
        e = q - p
        L = float(np.linalg.norm(e))
        if L < 1e-6:
            continue
        t = e / L
        out.append((p, np.array([-t[1], t[0]]), t, L))
    return out


def candidates(hull, centroid=(0.0, 0.0), tilts=TILT_DEG, lengths=STROKE_M,
               edge_samples: int = EDGE_SAMPLES) -> List[Dict]:
    """contact point (object frame) + push direction (object frame, into the face) + stroke length"""
    out: List[Dict] = []
    for p, n, t, L in _edges(hull):
        if L < MIN_EDGE_M:
            continue
        lo, hi = EDGE_MARGIN_M, L - EDGE_MARGIN_M
        if hi <= lo:
            lo = hi = L / 2
        for k in range(edge_samples):
            f = lo + (hi - lo) * (k / max(1, edge_samples - 1))
            q = p + t * f
            for tilt in tilts:
                if abs(math.radians(tilt)) > math.atan(MU_FACE):
                    continue
                d = _rot(math.radians(tilt)) @ n
                for ln in lengths:
                    out.append({"contact": [float(q[0]), float(q[1])], "dir": [float(d[0]), float(d[1])], "len": float(ln)})
    return out


def _world(stroke: Dict, pose: Sequence[float]) -> Dict:
    """contact point and direction of a stroke (object frame) in the planning frame at `pose`"""
    R = _rot(float(pose[2]))
    q = R @ np.asarray(stroke["contact"], float) + np.asarray(pose[:2], float)
    d = R @ np.asarray(stroke["dir"], float)
    return {"contact": [float(q[0]), float(q[1])], "dir": [float(d[0]), float(d[1])], "len": float(stroke["len"])}


def step_result(pose, stroke: Dict, c2: float, centroid=(0.0, 0.0)) -> Optional[List[float]]:
    """pose after one stroke, or None if it would turn the object too far for a flat fingertip to stay on the face"""
    nxt = apply(pose, stroke["contact"], _rot(float(pose[2])) @ np.asarray(stroke["dir"], float), stroke["len"], c2, centroid)
    turn = abs((nxt[2] - pose[2] + math.pi) % (2 * math.pi) - math.pi)
    if turn > math.radians(MAX_TURN_DEG):
        return None
    return nxt


def plan(pose: Sequence[float], goal: Sequence[float], hull, c2: float, centroid=(0.0, 0.0), *,
         sym_deg: float = 360.0, tol_m: float = 0.02, tol_deg: float = 8.0, max_strokes: int = 6,
         depth: int = 2, beam: int = 8, ok=None, cands: Optional[List[Dict]] = None) -> List[Dict]:
    """strokes (planning frame, see `_world`) that take the object from `pose` to `goal` (x, y, yaw rad).

    Beam search of depth `depth` over the candidate strokes, the first stroke of the best sequence is taken, then
    the search runs again from the predicted pose (the oracle does the same from the measured pose). `ok(pose)`
    may reject a predicted pose (off the table, out of reach)."""
    cands = cands if cands is not None else candidates(hull, centroid)
    ok = _ok_here(ok, pose)
    cur = [float(pose[0]), float(pose[1]), float(pose[2])]
    out: List[Dict] = []
    for _ in range(int(max_strokes)):
        dp, dth = err(cur, goal, sym_deg)
        if dp <= tol_m and dth <= math.radians(tol_deg):
            break
        best = _beam(cur, goal, cands, c2, centroid, sym_deg, depth, beam, ok)
        if best is None:
            break
        st, nxt = best
        w = _world(st, cur)
        w["pose_before"] = list(cur)
        w["pose_after"] = list(nxt)
        out.append(w)
        cur = nxt
    return out


def max_useful_len(pose, goal, c2, sym_deg=360.0) -> float:
    """longest stroke worth trying from here: the pusher travels at least as far as the object moves, and a turn
    of dth needs about 2*c*dth of travel. Longer strokes only overshoot (12-12 PSH-2: the block ran past the goal
    and the fingertips could not get behind it again)."""
    dp, dth = err(pose, goal, sym_deg)
    return float(max(0.03, min(max(STROKE_M), dp + 2.0 * math.sqrt(max(c2, 1e-9)) * dth)))


def best_strokes(pose, goal, hull, c2, centroid=(0.0, 0.0), *, sym_deg: float = 360.0, depth: int = 2,
                 beam: int = 8, n: int = 12, ok=None, cands: Optional[List[Dict]] = None,
                 max_len: Optional[float] = None) -> List[Dict]:
    """the n most promising next strokes (planning frame, best first), each with the pose it is predicted to leave.

    The IK of a stroke is not this module's business, so the caller walks the list and takes the first stroke its
    arm can actually run (a contact point behind the object may be out of reach while the one beside it is not)."""
    cands = cands if cands is not None else candidates(hull, centroid)
    lim = max_useful_len(pose, goal, c2, sym_deg) if max_len is None else float(max_len)
    cands = [c for c in cands if c["len"] <= lim + 1e-9] or cands
    ok = _ok_here(ok, pose)
    out: List[Dict] = []
    seen = set()
    ranked = _ranked(pose, goal, cands, c2, centroid, sym_deg, depth, beam, ok)
    if not ranked:          # nothing improves the weighted error: close the distance and let the yaw follow
        ranked = _ranked(pose, goal, cands, c2, centroid, sym_deg, 1, beam, ok, pos_only=True)
    for st, nxt, sc in ranked:
        key = (round(st["contact"][0], 4), round(st["contact"][1], 4), round(st["dir"][0], 3), round(st["dir"][1], 3),
               round(st["len"], 4))
        if key in seen:
            continue
        seen.add(key)
        w = _world(st, pose)
        w.update(pose_before=list(pose), pose_after=list(nxt), score=float(sc))
        out.append(w)
        if len(out) >= int(n):
            break
    return out


def _beam(pose, goal, cands, c2, centroid, sym_deg, depth, beam, ok):
    """(first stroke, pose after it) of the best sequence of at most `depth` strokes, None if nothing helps"""
    base = score(pose, goal, sym_deg)
    paths: List[Tuple[float, Dict, List[float]]] = []     # (score now, first stroke, pose now)
    for st in cands:
        nxt = step_result(pose, st, c2, centroid)
        if nxt is None or (ok is not None and not ok(nxt)):
            continue
        paths.append((score(nxt, goal, sym_deg), st, nxt))
    if not paths:
        return None
    paths.sort(key=lambda t: t[0])
    paths = paths[:beam]
    for _ in range(max(0, int(depth) - 1)):
        nxt_paths: List[Tuple[float, Dict, List[float]]] = []
        for sc, first, p in paths:
            nxt_paths.append((sc, first, p))        # stopping here is always an option (without it a sequence that
            for st in cands:                        # already stands on the goal was replaced by a worse one and the
                n2 = step_result(p, st, c2, centroid)   # planner oscillated around it)
                if n2 is None or (ok is not None and not ok(n2)):
                    continue
                nxt_paths.append((score(n2, goal, sym_deg), first, n2))
        nxt_paths.sort(key=lambda t: t[0])
        paths = nxt_paths[:beam]
    sc, first, _ = paths[0]
    if sc >= base - 1e-4:            # no sequence gets closer: give up (the caller stops)
        return None
    # the pose after the chosen first stroke (recomputed: paths carry the pose at the end of the sequence)
    nxt = step_result(pose, first, c2, centroid)
    return (first, nxt) if nxt is not None else None


def _ok_here(ok, pose):
    """the region test is there to keep the object on the table; once it is already outside (the real object
    drifts off the model's prediction) it would reject every candidate and strand the push, so drop it"""
    if ok is None or ok(pose):
        return ok
    return None


def _ranked(pose, goal, cands, c2, centroid, sym_deg, depth, beam, ok, pos_only: bool = False):
    """(stroke, pose after it, score of its best sequence) for every first stroke that gets closer, best first"""
    sc_of = (lambda p: err(p, goal, sym_deg)[0]) if pos_only else (lambda p: score(p, goal, sym_deg))
    base = sc_of(pose)
    first_pose: Dict[int, List[float]] = {}
    paths: List[Tuple[float, int, List[float]]] = []
    for i, st in enumerate(cands):
        nxt = step_result(pose, st, c2, centroid)
        if nxt is None or (ok is not None and not ok(nxt)):
            continue
        first_pose[i] = nxt
        paths.append((sc_of(nxt), i, nxt))
    if not paths:
        return []
    paths.sort(key=lambda t: t[0])
    head = paths[:max(int(beam), 1)]
    for _ in range(max(0, int(depth) - 1)):
        nxt_paths = list(head)
        for sc, i, p in head:
            for st in cands:
                n2 = step_result(p, st, c2, centroid)
                if n2 is None or (ok is not None and not ok(n2)):
                    continue
                nxt_paths.append((sc_of(n2), i, n2))
        nxt_paths.sort(key=lambda t: t[0])
        head = nxt_paths[:max(int(beam), 1)]
    best: Dict[int, float] = {}
    for sc, i, _ in head:
        best[i] = min(best.get(i, 1e9), sc)
    for sc, i, _ in paths:                      # strokes outside the beam keep their own one-step score
        best.setdefault(i, sc)
    rank = sorted(best.items(), key=lambda kv: kv[1])
    return [(cands[i], first_pose[i], sc) for i, sc in rank if sc < base - 1e-4]
