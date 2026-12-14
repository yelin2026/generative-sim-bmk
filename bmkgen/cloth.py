"""FEM cloth (towels) in bmkgen tasks: assets, judge signals, the runtime patch (2026-12-04, nine_dfm).

genie_sim already simulates PhysX surface deformables (Isaac 6 OmniPhysicsDeformableBodyAPI + PhysxSurfaceDeformableBodyAPI)
when the task yaml sets app.enable_deformable, and its ClothPinController (geniesim_benchmark/app/controllers/cloth_pin.py)
is the grasp model for any policy: a gripper whose outer finger joint closes past -0.75 with >= 5 cloth nodes inside its
jaw pocket (gripper_*_base_link + 0.2025 m, half extents 1.4 x 1.6 x 4 cm) pins those nodes (+ nearest, >= 60) to the
gripper by a velocity servo; opening releases them. The gripper colliders are switched off in cloth tasks. bmkgen adds:

  assets     write_cloth_usd: a flat rectangular towel, regular triangle grid (rules: 1 cm, ~1100 nodes), Isaac 6 surface
             deformable on the mesh itself (rest shape = authored points), physics material + a textured look.
             towel_texture: the look is a procedural terry-cloth texture (loops, hem bands) made for the towel's own
             0..1 uv; ensure_asset() (s0, s6) (re)builds cloth.usda + proxy.usda + texture when missing or older than
             ASSET_VERSION. (12-06: the hand-made towel_blue used another model's uv atlas as its texture: scattered
             islands on a transparent sheet, rendered as torn black / white rags.)
             write_proxy_usd: a thin rigid box with the towel's footprint: what s0 / s1 / s5 see (size, placement);
             s6 swaps it for the cloth asset in the genie scene (genie_task, project asset key `cloth`).
  signals    judge inputs in WorldState.coverage (the bmk spec's coverage_le / residue predicates read them; a missing
             key reads 1.0, so a signal that is not there never passes):
               cloth.out        share of nodes outside the container's inner box (mode in;  goal <= 0.2)
               cloth.corner_d   larger of the two corner distances across the fold line, m (mode fold; goal <= 0.05)
               cloth.area       occupied 2 cm cells now / at the start (mode fold; goal <= 0.6)
               cloth.diag       convex-hull diagonal of the XY projection now / at the start (mode fold; <= 0.85)
               cloth.rough      share of faces more than 45 deg off flat (mode fold; goal <= 0.5) - area and
                                diagonal shrink for a neat fold AND for a ball, so this is what tells them apart
               cloth.uncover    share of the target disc (container opening) with no cloth above it (mode cover; <= 0.3)
               cloth.pinned     grippers holding cloth nodes now (0 = released)
               cloth.lift       highest node above its start height, m (diagnostic: grasped and lifted)
  recording  ClothRecorder: every node's world position at BMK_CLOTH_REC_HZ (10) into the judge hook's episode dir
             (cloth_nodes.json / .bin, the fluid recording's layout), so bmkgen/render_replay.py can put the towel's
             shape back per frame (a state-only replay restores rigid poses only: the towel stayed flat, 12-06)
  runtime    install() (sim_launch, BMK_CLOTH set by the layout's hook_env): StateReader.read appends the signals;
             ClothPinController uses the device the PhysX tensors live on (genie hard-codes cuda:0; on a multi-GPU host
             with physics on GPU k the pin crashed mixing cuda:0 and cuda:k tensors).

BMK_CLOTH = {"mode": "in"|"fold"|"cover", "container": <contract object id>, "box_lo"/"box_hi": container-local
inner box, "center": [x, y], "yaw_deg": cloth yaw, "half": [hx, hy] cloth half size, "fold_axis": "x"|"y" (cloth-local axis
the fold halves), "disc": {"r": m, "local": [x, y]} (cover: container-local opening centre)}
"""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

# towel defaults (12-04 sub-test T1: 60 Hz, 1 cm grid, settles flat in < 1 s, 60 pinned nodes lift it with 1-2 cm lag)
DEFAULTS = {"shape": "rect", "legs": {}, "size": [0.32, 0.24], "res": 0.01, "density": 200.0, "thickness": 0.002, "stretch": 1000.0, "shear": 10.0,
            "bend": 0.002, "static_friction": 0.8, "dynamic_friction": 0.6, "youngs": 5.0e5, "poisson": 0.45, "iters": 16,
            "rest_offset": 0.002, "contact_offset": 0.006, "color": [0.75, 0.82, 0.9], "proxy_thick": 0.004}
OUT_MAX = 0.2          # cloth in a container: at most this share of the nodes outside (>= 80 % inside)
CORNER_MAX_M = 0.05    # fold: corresponding corners closer than this
AREA_MAX = 0.6         # fold: projected area at most this share of the flat area ("about half")
# fold, ported from BEHAVIOR-1K (OmniGibson object_states/folded.py, FoldedLevel): it judges a fold on three
# signals, not one - projected area (FOLDED_AREA_THRESHOLD 0.75), the projection's diagonal
# (FOLDED_DIAGONAL_THRESHOLD 0.85) and smoothness (NORMAL_Z_PERCENTAGE 0.5 of faces within NORMAL_Z_ANGLE_DIFF
# 45 deg of flat). Our AREA_MAX is already stricter than theirs; what we had no signal for is smoothness, and a
# towel crumpled into a ball passes an area-and-corners test. Kept as cloth.rough (1 - smoothness) so every
# cloth signal stays a "goal <=" one, which is what makes a missing key fail safe.
DIAG_MAX = 0.85        # fold: hull diagonal at most this share of the flat one
ROUGH_MAX = 0.5        # fold: at most this share of the faces more than SMOOTH_ANGLE_DEG off flat
SMOOTH_ANGLE_DEG = 45.0
UNCOVER_MAX = 0.3      # cover: at least 70 % of the opening under cloth
CELL_M = 0.02          # area cells
COVER_STEP_M = 0.01    # cover: disc sample spacing
COVER_NEAR_M = 0.015   # ... a sample is covered when a node lies within this horizontal distance


def spec(d: Optional[dict]) -> dict:
    out = dict(DEFAULTS)
    out.update(d or {})
    return out


# ----------------------------------------------------------------------------- geometry (pure python / numpy)
def grid(sx: float, sy: float, res: float):
    """flat rectangle centred at the origin: points (z = 0), triangles (alternating diagonals), uv"""
    nx, ny = int(round(sx / res)) + 1, int(round(sy / res)) + 1
    xs = [-sx / 2 + sx * i / (nx - 1) for i in range(nx)]
    ys = [-sy / 2 + sy * j / (ny - 1) for j in range(ny)]
    pts = [(x, y, 0.0) for y in ys for x in xs]
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i
            tris += [(a, b, c), (a, c, d)] if (i + j) % 2 else [(a, b, d), (b, c, d)]
    uv = [((x + sx / 2) / sx, (y + sy / 2) / sy) for (x, y, _) in pts]
    return pts, tris, uv, nx, ny


def _pants_grid_long_y(sx: float, sy: float, res: float, crotch: float, gap: float):
    """flat trousers: the rectangle minus a centred notch rising from the bottom edge, so two legs hang off a waist.

    Folding one leg onto the other is a mirror across the cloth-local y axis, and the silhouette is symmetric about
    it, and corner_pairs takes the extreme node along each diagonal, which here is a cuff corner rather than a bbox
    corner (it is an argmax over the nodes, not a corner of the bounds). The fold judging is NOT free, though, and
    an earlier version of this docstring said it was. Measured 12-13 on the recorded nodes, both ways:
      - cloth.area does not halve. A folded towel reads 0.398; folded trousers read 0.611, against AREA_MAX 0.60.
        The notch means the silhouette cannot reach half, so the towel's ceiling rejects a correct fold.
      - corner_d does not close. tools/cloth_fold_check.py --axis y, ideal carry, 8 trials over two sizes: one pair
        reaches ~0.05 m and the other sits at 0.11-0.14 m, flat in the overshoot. It is a geometric residue.
    Treat a tapered, notched garment as its own mechanism, not as a towel with a hole in it.

    crotch: notch height as a share of the length; gap: notch width as a share of the width.
    """
    nx, ny = int(round(sx / res)) + 1, int(round(sy / res)) + 1
    xs = [-sx / 2 + sx * i / (nx - 1) for i in range(nx)]
    ys = [-sy / 2 + sy * j / (ny - 1) for j in range(ny)]
    x_in, y_up = gap * sx / 2, -sy / 2 + crotch * sy
    eps = 1e-9

    def cut(x, y):                      # strict, so the nodes ON the notch edge stay and the legs keep inner edges
        return abs(x) < x_in - eps and y < y_up - eps

    keep, idx, pts, uv = [], {}, [], []
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            if cut(x, y):
                continue
            idx[(i, j)] = len(pts)
            keep.append((i, j))
            pts.append((x, y, 0.0))
            uv.append(((x + sx / 2) / sx, (y + sy / 2) / sy))
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            if any(c not in idx for c in q):          # a cell touching the notch is dropped whole
                continue
            a, b, c, d = (idx[c] for c in q)
            tris += [(a, b, c), (a, c, d)] if (i + j) % 2 else [(a, b, d), (b, c, d)]
    return pts, tris, uv, nx, ny


def pants_grid(sx: float, sy: float, res: float, crotch: float = 0.58, gap: float = 0.16):
    """flat trousers with the legs along cloth-local -x, so the fold across y brings one leg onto the other.

    sx is the length (waist at +x, cuffs at -x), sy the hip width. The orientation is not cosmetic: cap_tasks
    hard-codes fold_axis "y" and lays the cloth out with local y pointing at the robot, so y is both the folded
    dimension and the depth the arm has to cover. Pants built with the length along y asked for 0.38 m of depth
    and s5 rejected all 1500 draws with "sample: no spot" (12-12, first dt_pants run).
    """
    pts, tris, uv, nx, ny = _pants_grid_long_y(sy, sx, res, crotch, gap)
    pts = [(y, x, 0.0) for (x, y, _z) in pts]
    uv = [(v, u) for (u, v) in uv]
    tris = [(a, c, b) for (a, b, c) in tris]     # the swap mirrors the sheet; put the winding back
    return pts, tris, uv, ny, nx


def _rot(yaw_deg):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return c, s


def to_local(P, center, yaw_deg):
    """world (N, 3) -> frame at center [x, y(, z)] turned by yaw_deg (xy only, z kept)"""
    import numpy as np
    P = np.asarray(P, float)
    c, s = _rot(yaw_deg)
    dx, dy = P[:, 0] - center[0], P[:, 1] - center[1]
    return np.column_stack([c * dx + s * dy, -s * dx + c * dy, P[:, 2]])


def quat_yaw_deg(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def quat_mat(q):
    import numpy as np
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def frac_in_box(P, pos, quat, lo, hi) -> float:
    """share of the points inside the box lo..hi of a frame at pos / quat (w, x, y, z)"""
    import numpy as np
    P = np.asarray(P, float)
    L = (P - np.asarray(pos, float)) @ quat_mat(quat)
    ins = np.all((L >= np.asarray(lo, float)) & (L <= np.asarray(hi, float)), axis=1)
    return float(ins.mean()) if len(P) else 0.0


def corner_pairs(P0, center, yaw_deg, axis: str = "x"):
    """node indices of the four corners (cloth-local frame) paired across the fold line: folding along cloth-local
    `axis` brings the +axis corners onto the -axis ones -> [[i(+,+), i(-,+)], [i(+,-), i(-,-)]] (for axis y: x <-> y)"""
    import numpy as np
    L = to_local(P0, center, yaw_deg)
    k = 0 if axis == "x" else 1
    o = 1 - k

    def corner(sk, so):
        score = sk * L[:, k] + so * L[:, o]
        return int(np.argmax(score))
    return [[corner(1, 1), corner(-1, 1)], [corner(1, -1), corner(-1, -1)]]


def grid_dims(n: int, half) -> Optional[tuple]:
    """(nx, ny) of the node grid from the node count and the cloth's aspect. grid() lays the nodes out row by row,
    so the faces can be read back without the mesh topology. None when the count does not factor that way (a cloth
    that did not come from grid()) - the caller then leaves the face signal out."""
    sx, sy = 2.0 * float(half[0]), 2.0 * float(half[1])
    if n < 4 or sx <= 0 or sy <= 0:
        return None
    ny0 = int(round(math.sqrt(n * sy / sx)))
    for ny in (ny0, ny0 - 1, ny0 + 1):
        if ny > 1 and n % ny == 0 and n // ny > 1:
            return n // ny, ny
    return None


def rough_frac(P, nx: int, ny: int, angle_deg: float = SMOOTH_ANGLE_DEG) -> float:
    """share of the cloth's faces whose normal is MORE than angle_deg off vertical (1 - OmniGibson's smoothness)"""
    import numpy as np
    G = np.asarray(P, float).reshape(ny, nx, 3)
    nrm = np.cross(G[1:, 1:] - G[:-1, :-1], G[1:, :-1] - G[:-1, 1:])     # quad normal from its diagonals
    ln = np.linalg.norm(nrm, axis=-1)
    ok = ln > 1e-12
    if not ok.any():
        return 1.0
    cosz = np.abs(nrm[..., 2][ok]) / ln[ok]
    return float((cosz <= math.cos(math.radians(angle_deg))).mean())


def hull_diag(P) -> float:
    """longest distance across the convex hull of the XY projection (OmniGibson folded.py's diagonal)"""
    import numpy as np
    Q = np.asarray(P, float)[:, :2]
    if len(Q) < 2:
        return 0.0
    try:
        from scipy.spatial import ConvexHull
        Q = Q[ConvexHull(Q).vertices]
    except Exception:  # noqa: BLE001 - no scipy, or every point on a line: the pairwise max below still holds
        if len(Q) > 1500:
            Q = Q[:: max(1, len(Q) // 1500)]
    return float(np.linalg.norm(Q[:, None, :] - Q[None, :, :], axis=-1).max())


def cells(P, cell=CELL_M) -> int:
    import numpy as np
    P = np.asarray(P, float)
    if not len(P):
        return 0
    return len({(int(a), int(b)) for a, b in np.floor(P[:, :2] / cell)})


def disc_points(center, r, step=COVER_STEP_M):
    import numpy as np
    n = int(math.ceil(r / step))
    g = [(center[0] + i * step, center[1] + j * step) for i in range(-n, n + 1) for j in range(-n, n + 1)
         if (i * step) ** 2 + (j * step) ** 2 <= r * r]
    return np.asarray(g, float)


def cover_frac(P, center, r, near=COVER_NEAR_M) -> float:
    """share of the disc (centre, radius r) samples with a node within `near` horizontally"""
    import numpy as np
    D = disc_points(center, r)
    P = np.asarray(P, float)
    if not len(P) or not len(D):
        return 0.0
    from scipy.spatial import cKDTree
    d, _ = cKDTree(P[:, :2]).query(D, k=1)
    return float((d <= near).mean())


class Signals:
    """judge signals from cloth node positions (world, (N, 3)) and the container pose; the first call fixes the
    reference (start) values"""

    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        self.P0 = None
        self.pairs = None
        self.area0 = None
        self.diag0 = None
        self.dims = None

    def compute(self, P, objects: Dict[str, object], pinned: int = 0) -> Dict[str, float]:
        import numpy as np
        P = np.asarray(P, float)
        c = self.cfg
        if self.P0 is None:
            self.P0 = P.copy()
            self.area0 = max(1, cells(P))
            self.diag0 = hull_diag(P) or None
            self.dims = grid_dims(len(P), c.get("half") or [0.0, 0.0])
            if c.get("mode") == "fold":
                self.pairs = corner_pairs(P, c["center"], float(c.get("yaw_deg", 0.0)), c.get("fold_axis", "x"))
        out = {"cloth.n": float(len(P)), "cloth.pinned": float(pinned),
               "cloth.lift": float(max(0.0, (P[:, 2] - self.P0[:, 2]).max()))}
        cont = objects.get(c.get("container")) if c.get("container") else None
        mode = c.get("mode")
        if mode == "in" and cont is not None:
            out["cloth.out"] = 1.0 - frac_in_box(P, cont.pos, cont.quat, c["box_lo"], c["box_hi"])
        elif mode == "fold":
            ds = [float(np.linalg.norm(P[a] - P[b])) for a, b in self.pairs]
            out["cloth.corner_d"] = max(ds)
            out["cloth.corner_d0"], out["cloth.corner_d1"] = ds[0], ds[1]
            out["cloth.area"] = cells(P) / self.area0
            if self.diag0:
                out["cloth.diag"] = hull_diag(P) / self.diag0
            if self.dims:
                out["cloth.rough"] = rough_frac(P, *self.dims)
        elif mode == "cover" and cont is not None:
            R = quat_mat(cont.quat)
            loc = c["disc"]["local"]
            ctr = np.asarray(cont.pos, float) + R @ np.array([loc[0], loc[1], 0.0])
            out["cloth.uncover"] = 1.0 - cover_frac(P, ctr[:2], float(c["disc"]["r"]))
        return out


REC_HZ = float(os.environ.get("BMK_CLOTH_REC_HZ", "10"))      # 0 = off
REC_STEM = "cloth_nodes"
REC_FORMAT = "bmk-cloth-rec/1"


class ClothRecorder:
    """cloth node positions (world, all nodes) every 1 / REC_HZ s, appended to the episode dir while it runs (a killed
    episode keeps what it had): cloth_nodes.json (header: deformable prim, node count, origin = mean of the first
    record, rate) + cloth_nodes.bin (records: float32 t + n * 3 float16 position - origin, m; read by
    fluid.read_recording(dir, "cloth_nodes"))"""

    def __init__(self, out_dir, prim: Optional[str], rate_hz: float = None):
        self.dir, self.prim = Path(out_dir), prim
        self.rate = REC_HZ if rate_hz is None else float(rate_hz)
        self.f = self.n = self.origin = self.last = None

    def add(self, t: float, P) -> None:
        import numpy as np
        P = np.asarray(P, np.float32)
        if self.rate <= 0 or (self.last is not None and t - self.last < 1.0 / self.rate - 1e-6):
            return
        if self.f is None:
            self.n = len(P)
            self.origin = P.mean(0)
            (self.dir / f"{REC_STEM}.json").write_text(json.dumps({
                "format": REC_FORMAT, "prim": self.prim, "count": int(self.n), "n": int(self.n), "stride": 1,
                "origin": [float(x) for x in self.origin], "rate_hz": self.rate,
                "record": "float32 t + n*3 float16 (position - origin, m)"}))
            self.f = open(self.dir / f"{REC_STEM}.bin", "ab")
        if len(P) != self.n:
            return
        self.f.write(np.float32(t).tobytes() + (P - self.origin).astype(np.float16).tobytes())
        self.f.flush()
        self.last = t

    def close(self) -> None:
        if self.f:
            self.f.close()
            self.f = None


_REC: Dict[str, object] = {}       # judge hook episode dir -> recorder (install(): start_callback sets "out")


# ----------------------------------------------------------------------------- assets (pxr)
ASSET_VERSION = 2               # bump when the towel asset changes: ensure_asset rebuilds older ones
ASSET_STAMP = "bmkgen_cloth_asset.json"


STRIPE_COLORS = ((0.20, 0.33, 0.45), (0.55, 0.45, 0.25), (0.30, 0.42, 0.30), (0.62, 0.30, 0.25), (0.22, 0.22, 0.25))


def towel_texture(path: str, color, size: int = 512, seed: int = 0, pattern: str = "terry", stripe_rgb=None) -> Path:
    """terry-cloth look for the towel's 0..1 uv (u along x): the towel colour with fine loop noise and a weave,
    a woven band near each short edge and a narrow hem all round. pattern (spec "pattern", 12-10 dfm_table asset styles):
    terry (default) | stripes (hand towel: a band of coloured stripes across each end, as BEHAVIOR hand_towel klevhj) |
    plain (dinner napkin: smooth fine weave, a stitched hem, as BEHAVIOR dinner_napkin etxjzg) |
    dishtowel (stripes of stripe_rgb (spec "stripe_rgb") across the whole cloth, as BEHAVIOR dishtowel dtfspn / ltydgg)"""
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(seed)
    n = int(size)
    base = np.asarray(color, float)[:3]
    loops = rng.normal(0.0, 1.0, (n, n))
    k = np.array([1, 4, 6, 4, 1], float)
    k /= k.sum()
    for ax in (0, 1):                              # soften: ~2 px loops
        loops = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), ax, loops)
    loops /= max(1e-6, loops.std())
    v, u = np.mgrid[0:n, 0:n] / float(n)
    weave = 0.5 + 0.5 * np.sin(2 * np.pi * u * n / 6) * np.sin(2 * np.pi * v * n / 6)
    shade = 0.88 + 0.06 * loops + 0.05 * weave
    band = ((u > 0.07) & (u < 0.13)) | ((u > 0.87) & (u < 0.93))
    stripe = band & (np.sin(2 * np.pi * u * 160) > 0.2)
    hem = (u < 0.015) | (u > 0.985) | (v < 0.02) | (v > 0.98)
    shade = np.where(band, 0.80 + 0.03 * loops, shade)
    shade = np.where(stripe, 0.68, shade)
    shade = np.where(hem, 0.78 + 0.02 * loops, shade)
    if pattern in ("plain", "dishtowel"):
        fine = 0.5 + 0.5 * np.sin(2 * np.pi * u * n / 3) * np.sin(2 * np.pi * v * n / 3)
        shade = 0.94 + 0.015 * loops + 0.03 * fine
        hem2 = (u < 0.03) | (u > 0.97) | (v < 0.05) | (v > 0.95)
        stitch = hem2 & ~((u < 0.022) | (u > 0.978) | (v < 0.04) | (v > 0.96)) & (np.sin(2 * np.pi * (u + v) * 90) > 0.6)
        shade = np.where(hem2, 0.90 + 0.01 * loops, shade)
        shade = np.where(stitch, 0.80, shade)
    rgb = np.clip(base[None, None, :] * shade[..., None], 0, 1)
    if pattern == "dishtowel":
        col = np.asarray(stripe_rgb or (0.75, 0.15, 0.15), float)
        band_ = (np.floor(u * 9) % 2 == 1) & (np.abs(((u * 9) % 1) - 0.5) < 0.32)
        thin = np.abs(((v * 3) % 1) - 0.5) > 0.47
        rgb[band_] = col * (0.92 + 0.04 * loops[band_])[:, None]
        rgb[thin & ~band_] = col * 0.95
    if pattern == "stripes":
        for lo_, hi_ in ((0.10, 0.24), (0.76, 0.90)):
            m = (u > lo_) & (u < hi_)
            k_ = np.clip(((u - lo_) / (hi_ - lo_) * 11).astype(int), 0, 10)
            for j in range(11):
                sel = m & (k_ == j)
                if j % 2 == 0:
                    c_ = stripe_rgb if stripe_rgb else STRIPE_COLORS[(j // 2) % len(STRIPE_COLORS)]
                    rgb[sel] = np.asarray(c_) * (0.9 + 0.05 * loops[sel])[:, None]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rgb[::-1] * 255).astype(np.uint8), "RGB").save(out)     # row 0 = v 1 (image top)
    return out


def asset_current(cloth_usd: str, d: Optional[dict] = None) -> bool:
    """the built asset is still what the project asks for: same ASSET_VERSION and, when d is given, same spec.

    The spec has to be part of this. It was not until 12-12, and editing a project's cloth size then changed nothing:
    s0 reported the OLD size from the stale stamp, s5 drew against the old proxy, and the only clue was that the
    rejection counts did not move (dt_pants, two runs lost to it)."""
    try:
        q = json.loads((Path(cloth_usd).parent / ASSET_STAMP).read_text())
    except (OSError, ValueError):
        return False
    if int(q.get("version", 0)) < ASSET_VERSION:
        return False
    return d is None or q.get("spec") == spec(d)


def ensure_asset(cloth_usd: str, proxy_usd: Optional[str] = None, d: Optional[dict] = None) -> bool:
    """build the towel asset (cloth.usda, proxy.usda, towel_diffuse.png) when missing or older than ASSET_VERSION.
    Returns True when it (re)built. The physics (grid, rest shape, material) only depends on the spec."""
    cu = Path(cloth_usd)
    if cu.exists() and asset_current(str(cu), d) and (proxy_usd is None or Path(proxy_usd).exists()):
        return False
    s = spec(d)
    cu.parent.mkdir(parents=True, exist_ok=True)
    tex = None
    try:
        tex = towel_texture(str(cu.parent / "towel_diffuse.png"), s["color"], pattern=s.get("pattern", "terry"),
                           stripe_rgb=s.get("stripe_rgb"))
    except Exception as e:  # noqa: BLE001 - no PIL: the towel colour without texture
        print(f"[bmkgen] towel texture not made: {type(e).__name__}: {e}", flush=True)
    write_cloth_usd(str(cu), s, texture=str(tex) if tex else None)
    if proxy_usd:
        write_proxy_usd(str(proxy_usd), s)
    (cu.parent / ASSET_STAMP).write_text(json.dumps({"version": ASSET_VERSION, "spec": s,
                                                     "by": "bmkgen/cloth.py ensure_asset"}, indent=1))
    return True


def write_cloth_usd(path: str, d: Optional[dict] = None, texture: Optional[str] = None) -> Path:
    """flat towel as an Isaac 6 surface deformable (attribute names / types as deformableUtils authors them)"""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
    s = spec(d)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sx, sy = (float(v) for v in s["size"])
    lg = s.get("legs") or {}
    pts, tris, uv, nx, ny = (pants_grid(sx, sy, float(s["res"]), float(lg.get("crotch", 0.58)), float(lg.get("gap", 0.16)))
                             if s.get("shape") == "pants" else grid(sx, sy, float(s["res"])))
    if out.exists():
        out.unlink()
    st = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/cloth")
    st.SetDefaultPrim(root.GetPrim())
    m = UsdGeom.Mesh.Define(st, "/cloth/mesh")
    P = Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts])
    m.CreatePointsAttr(P)
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(tris)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray([i for t in tris for i in t]))
    m.CreateDoubleSidedAttr(True)
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-sx / 2, -sy / 2, 0), Gf.Vec3f(sx / 2, sy / 2, 0)]))
    m.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*s["color"])]))
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray([Gf.Vec2f(*u) for u in uv]))
    p = m.GetPrim()
    for api in ("OmniPhysicsDeformableBodyAPI", "OmniPhysicsSurfaceDeformableSimAPI", "PhysicsCollisionAPI",
                "PhysxSurfaceDeformableBodyAPI", "PhysxCollisionAPI", "MaterialBindingAPI"):
        p.AddAppliedSchema(api)
    p.CreateAttribute("omniphysics:restShapePoints", Sdf.ValueTypeNames.Point3fArray).Set(P)
    p.CreateAttribute("omniphysics:restTriVtxIndices", Sdf.ValueTypeNames.Int3Array).Set(Vt.Vec3iArray([Gf.Vec3i(*t) for t in tris]))
    p.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(float(s["contact_offset"]))
    p.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(float(s["rest_offset"]))
    p.CreateAttribute("physxDeformableBody:enableSpeculativeCCD", Sdf.ValueTypeNames.Bool).Set(True)
    p.CreateAttribute("physxDeformableBody:selfCollision", Sdf.ValueTypeNames.Bool).Set(True)
    p.CreateAttribute("physxDeformableBody:solverPositionIterationCount", Sdf.ValueTypeNames.UInt).Set(int(s["iters"]))
    # physics material
    mp = UsdShade.Material.Define(st, "/cloth/physics_material").GetPrim()
    for api in ("OmniPhysicsDeformableMaterialAPI", "OmniPhysicsSurfaceDeformableMaterialAPI"):
        mp.AddAppliedSchema(api)
    for k, v in (("density", s["density"]), ("dynamicFriction", s["dynamic_friction"]), ("staticFriction", s["static_friction"]),
                 ("poissonsRatio", s["poisson"]), ("youngsModulus", s["youngs"]), ("surfaceThickness", s["thickness"]),
                 ("surfaceStretchStiffness", s["stretch"]), ("surfaceShearStiffness", s["shear"]),
                 ("surfaceBendStiffness", s["bend"])):
        mp.CreateAttribute(f"omniphysics:{k}", Sdf.ValueTypeNames.Float).Set(float(v))
    rel = p.CreateRelationship("material:binding:physics")
    rel.SetTargets([mp.GetPath()])
    rel.SetMetadata("bindMaterialAs", "weakerThanDescendants")
    # look: UsdPreviewSurface, the towel texture when given (copied next to the asset)
    look = UsdShade.Material.Define(st, "/cloth/look")
    sh = UsdShade.Shader.Define(st, "/cloth/look/shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    if texture and Path(texture).exists():
        tex_name = "towel_diffuse" + Path(texture).suffix
        if Path(texture).resolve() != (out.parent / tex_name).resolve():
            shutil.copyfile(texture, out.parent / tex_name)
        rd = UsdShade.Shader.Define(st, "/cloth/look/uv")
        rd.CreateIdAttr("UsdPrimvarReader_float2")
        rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tx = UsdShade.Shader.Define(st, "/cloth/look/tex")
        tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{tex_name}")
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*s["color"]))
    look.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(p).Bind(look)
    root.GetPrim().SetCustomDataByKey("bmkgen_cloth", json.dumps({k: s[k] for k in s}))
    st.GetRootLayer().Save()
    return out


def write_proxy_usd(path: str, d: Optional[dict] = None) -> Path:
    """rigid stand-in with the towel's footprint (s0 normalizes it like any asset; s6 puts the cloth in its place)"""
    from pxr import Gf, Usd, UsdGeom, Vt
    s = spec(d)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    sx, sy = (float(v) for v in s["size"])
    h = float(s["proxy_thick"])
    st = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/towel")
    st.SetDefaultPrim(root.GetPrim())
    m = UsdGeom.Mesh.Define(st, "/towel/body")
    v = [(-sx / 2, -sy / 2, -h / 2), (sx / 2, -sy / 2, -h / 2), (sx / 2, sy / 2, -h / 2), (-sx / 2, sy / 2, -h / 2),
         (-sx / 2, -sy / 2, h / 2), (sx / 2, -sy / 2, h / 2), (sx / 2, sy / 2, h / 2), (-sx / 2, sy / 2, h / 2)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in v]))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([4] * 6))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray([i for q in f for i in q]))
    m.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*s["color"])]))
    st.GetRootLayer().Save()
    return out


# ----------------------------------------------------------------------------- runtime (inside genie, physics thread)
def _pin_device_fix():
    """ClothPinController builds its own tensors on cuda:0; PhysX hands out tensors on the physics GPU"""
    from geniesim_benchmark.app.controllers import cloth_pin as CP
    C = CP.ClothPinController
    if getattr(C, "_bmkgen_dev", False):
        return
    ev0 = C._ensure_view

    def _ensure_view(self):
        had = self._cloth_view is not None
        if not had and self._sim_view is None:
            # genie calls create_simulation_view("torch") without the stage id: in these runs PhysX then reports "Failed
            # to get a valid attached USD stage id", the call raises and is retried on every physics step, ~1 s each
            # (12-05 nine_dfm2 L0: physics at 0.9 Hz, the episode died on a 120 s render deadline). With the stage id it
            # works at the first try (tools/cloth_scene_probe.py). Failures are retried every 60 steps only.
            n = getattr(self, "_bmkgen_view_try", 0)
            self._bmkgen_view_try = n + 1
            if n % 60:
                return False
            try:
                import omni.usd
                from omni.physics.tensors import create_simulation_view
                self._sim_view = create_simulation_view("torch", omni.usd.get_context().get_stage_id())
                self._sim_view.set_subspace_roots("/")
            except Exception as e:  # noqa: BLE001
                self._sim_view = None
                if n < 600:
                    print(f"[bmkgen] cloth simulation view not ready (try {n}): {type(e).__name__}: {e}", flush=True)
                return False
        ok = ev0(self)
        if ok and not had:
            try:
                dev = str(self._cloth_view.get_simulation_nodal_positions().device)
                if dev != self._device:
                    self._device = dev
                    self._body_idx = self._torch.tensor([0], dtype=self._torch.int32, device=dev)
                    self._rest_positions = self._rest_positions.to(dev)
                    print(f"[bmkgen] cloth pin tensors on {dev}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[bmkgen] cloth pin device fix failed: {type(e).__name__}: {e}", flush=True)
        return ok

    C._ensure_view = _ensure_view
    C._bmkgen_dev = True


def _welded_chassis_noop():
    """cloth tasks weld the base (genie_task: free_base false). genie still runs its chassis servo for wheel commands; on
    the cuda World (deformable mode) its numpy writes into the torch articulation API fail ('numpy.ndarray has no
    attribute to', 'Physics-thread chassis servo failed', 12-05). With a welded base the wheels cannot move the robot
    anyway: chassis targets are dropped."""
    from geniesim_benchmark.benchmark.envs import pi_env
    P = pi_env.PiEnv
    if getattr(P, "_bmkgen_welded", False):
        return
    s0 = P._submit_chassis_target

    def _submit_chassis_target(self, delta, chunk_start):
        if not getattr(self, "_free_base", True):
            return None
        return s0(self, delta, chunk_start)

    P._submit_chassis_target = _submit_chassis_target
    P._bmkgen_welded = True


def install(cfg_json: Optional[str] = None) -> None:
    """StateReader.read appends the cloth signals (WorldState.coverage); pin device fix; welded-base chassis no-op"""
    cfg = json.loads(cfg_json or os.environ.get("BMK_CLOTH") or "{}")
    for fix in (_pin_device_fix, _welded_chassis_noop):
        try:
            fix()
        except Exception as e:  # noqa: BLE001
            print(f"[bmkgen] cloth runtime patch {fix.__name__} not installed: {type(e).__name__}: {e}", flush=True)
    from bmk.adapters import geniesim_hook as gh
    R = gh.StateReader
    if getattr(R, "_bmkgen_cloth", False):
        return
    read0 = R.read

    def read(self, t, physics_dt):
        s = read0(self, t, physics_dt)
        c = os.environ.get("BMK_CLOTH")
        if not c:
            return s
        try:
            sig = getattr(self, "_cloth_sig", None)
            if sig is None or sig[0] != c:
                sig = (c, Signals(json.loads(c)))
                self._cloth_sig = sig
            cp = getattr(self.api, "cloth_pin", None)
            pos = cp._get_cloth_nodal_positions() if cp is not None else None
            if pos is None:
                return s
            P = pos.detach().cpu().numpy()
            pinned = sum(1 for a in ("left", "right") if cp._arm_state[a]["idx"] is not None)
            s.coverage.update(sig[1].compute(P, s.objects, pinned))
            out = _REC.get("out")
            if out is not None and REC_HZ > 0:
                rec = _REC.get("rec")
                if rec is None or rec.dir != Path(out):
                    if rec is not None:
                        rec.close()
                    rec = _REC["rec"] = ClothRecorder(out, getattr(cp, "_cloth_path", None))
                rec.add(float(t), P)
            dump = os.environ.get("BMKGEN_CLOTH_DUMP")      # diagnostics: node positions every 2 sim s
            if dump and t + 1e-6 >= getattr(self, "_cloth_dump_t", 0.0):
                import numpy as np
                os.makedirs(dump, exist_ok=True)
                np.save(os.path.join(dump, f"nodes_{t:07.2f}.npy"), P)
                self._cloth_dump_t = t + 2.0
        except Exception as e:  # noqa: BLE001 - never break the judge; the signal is then missing (reads as failing)
            n = getattr(self, "_cloth_err", 0)
            if n < 5:
                print(f"[bmkgen] cloth signals t={t:.2f}: {type(e).__name__}: {e}", flush=True)
            self._cloth_err = n + 1
        return s

    R.read = read
    R._bmkgen_cloth = True
    try:                    # the judge hook's episode dir: the node recording goes there (ClothRecorder, replay videos)
        H = gh.BmkJudgeHook
        st0 = H.start_callback

        def start_callback(self, *a, **k):
            r = st0(self, *a, **k)
            od = getattr(self, "out_dir", None)
            if od is not None:
                _REC["out"] = str(od)
            return r
        H.start_callback = start_callback
    except Exception as e:  # noqa: BLE001 - recording is optional
        print(f"[bmkgen] cloth recording off: {type(e).__name__}: {e}", flush=True)
    print(f"[bmkgen] cloth signals installed ({cfg.get('mode')})", flush=True)
