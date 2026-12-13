"""Can this asset play this part? Measured over the whole library, cached, before a project exists.

The expensive mistake of the fine-manipulation batch was never a hard one. It was always the same shape: a plan
page named three assets by their bounding box, the pipeline built a BMK around one, and four minutes and a GPU
later the oracle failed for a reason that was sitting in the collider mesh the whole time. ST-2 cost nine rounds
that way, ST-3 cost six, and in both the answer took about a second to read.

preflight.py closes that loop for a project that already exists. This closes it one step earlier: you do not have
a project yet, you have a part to cast - "a bar that lies level across two piers", "a ring that drops over a post"
- and the question is which of the library's ~1600 assets can play it. Measuring one costs about a second;
measuring all of them costs a minute on 32 cores and is then cached by (path, mtime, scale), so every later
question is a dictionary lookup.

    python -m bmkgen.cli scout ring                     # every asset that can play `ring`
    python -m bmkgen.cli scout post --max-r 0.035
    python -m bmkgen.cli scout --pair ring:post         # ... and the pairs that actually fit together
    python -m bmkgen.cli scout --rebuild                # re-measure (after a schema change)

What it answers is geometry: does the hole clear the shaft, does the underside offer a contact strip, does any
opposed pair of faces fit the jaws with a finger's room beside it. What it does not answer is whether a pinch
holds or whether the scene has room - s1b and s5 decide those, and a pre-check that is easier to pass than the
pipeline is worse than none, so every threshold here is the pipeline's own constant.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

SCHEMA = 2          # bump to invalidate every cached record
CACHE = Path(os.environ.get("BMKGEN_SCOUT_CACHE", os.path.expanduser("~/.cache/bmkgen/scout")))
ASSETS = Path(os.environ.get("BMKGEN_ASSETS_ROOT", os.path.expanduser("~/codes/genie_sim_assets")))

# the shapes an asset can be found under in this library (s0 reads the same files)
PATTERNS = ("objects/*/*/*/Aligned.usd*", "objects/*/*/*/usd/*.usd", "objects/*/*/*/*/Aligned.usd*",
            "objects/*/*/*/*/*/Aligned.usd*",
            # the SimReady pool is small and lives under its own root; the fine plan page named a dozen SimReady
            # assets (teal_ribbed_rubber_105mm, ribbed_mounting_base, ...) that are not in this library at all,
            # which is half of why picking assets off a plan page costs pipeline rounds (12-13).
            "simready/objects/*/*/*/model.usd*", "simready/objects/*/*/*/*/model.usd*",
            "simready/objects/*/*/*/*/model_simready.usd*", "simready/objects/*/*/*/model_simready.usd*")

MAX_OPEN_M = 0.07           # preflight.MAX_OPEN_M: the jaws
RING_CLEAR_M = 0.008        # least radial room between a ring's bore and the shaft it drops over.
                            # ST-1 taught that a nested pair needs 1.0 cm; a ring is guided by the shaft on all
                            # sides instead of landing blind in a bowl, so it gets away with less - but under
                            # 0.8 cm the release jitter of `place` (+-3 mm) starts to hang it on the rim.
RING_MIN_HOLE_M = 0.020     # a hole the hand cannot aim at
RING_MAX_OUTER_M = 0.22     # wider than the reach band allows to carry over a post
POST_MIN_H_M = 0.06         # shorter and a ring "dropped over" it is just a ring put down next to it
FACE_MAX = 200_000          # robodojo/clutter holds photogrammetry props of 1-3 M faces: one of them costs 5-7
                            # CPU-minutes to sample and profile, and no fine-manipulation role will ever cast a
                            # scanned garage or Chinese pavilion. Over this the record carries its size and says
                            # so; it is not a silent pass (12-13).
POST_SEAT_FRAC = 0.6        # the ring must come to rest below this share of the post's height, or it is perched
                            # on a taper near the tip rather than threaded on


# --------------------------------------------------------------------------- measuring
def _rec_key(path: Path, scale: float) -> str:
    st = path.stat()
    return hashlib.sha1(f"{SCHEMA}|{path}|{st.st_mtime_ns}|{st.st_size}|{scale:.6f}".encode()).hexdigest()


BIN_M = 0.002               # height bin of the radial profiles (nest.BIN_M)


def _radial(pts, bins_from=None) -> dict:
    """outer and bore radius per 2 mm of height, from a dense point set in Z-up metres.

    Same construction as nest.profile, but on points this module sampled rather than on the collider prims of an
    s0-normalised asset - the library's raw files are not normalised (half of BEHAVIOR's benchmark objects are
    Y-up), and reading them in the authored frame is how a bottle comes back "lying down".
    """
    import numpy as np
    z0, z1 = float(pts[:, 2].min()), float(pts[:, 2].max())
    band = pts[pts[:, 2] <= z0 + max(3 * BIN_M, 0.15 * (z1 - z0))]
    c = (band[:, :2].min(0) + band[:, :2].max(0)) / 2 if len(band) >= 8 else (pts[:, :2].min(0) + pts[:, :2].max(0)) / 2
    r = np.linalg.norm(pts[:, :2] - c, axis=1)
    n = int(math.ceil((z1 - z0) / BIN_M)) + 1
    b = np.clip(((pts[:, 2] - z0) / BIN_M).astype(int), 0, n - 1)
    outer = np.zeros(n)
    np.maximum.at(outer, b, r)
    for i in range(1, n):
        if outer[i] == 0:
            outer[i] = outer[i - 1]
    bore = np.full(n, np.inf)
    np.minimum.at(bore, b, r)
    idx = np.where(np.isfinite(bore))[0]
    if len(idx):
        bore = np.interp(np.arange(n), idx, bore[idx])
    else:
        bore = np.zeros(n)
    return {"z0": z0, "z1": z1, "h": z1 - z0, "n": n, "bin_m": BIN_M, "c": [float(c[0]), float(c[1])],
            "outer": outer, "bore": bore}


def _pack(pr: dict) -> dict:
    import numpy as np
    outer, bore = np.asarray(pr["outer"], float), np.asarray(pr["bore"], float)
    return {"z0": round(pr["z0"], 5), "z1": round(pr["z1"], 5), "h": round(pr["h"], 5), "bin_m": BIN_M,
            "outer_max": round(float(outer.max()), 5), "outer": [round(float(v), 5) for v in outer],
            "hole_r": round(float(bore.min()), 5),            # a through hole is the narrowest bore over the body
            "base_r": round(float(outer[: max(1, len(outer) // 7)].max()), 5)}


def _collider_points(path, N, scale: float):
    """the collider geometry in the same Z-up metric frame, or None when the file carries no collider.

    A ring is only a ring to physics if its COLLIDER has the hole. A convex hull over an annulus is a solid disc,
    and nothing threads onto anything; the render mesh says otherwise and looks right in every screenshot.
    """
    import numpy as np
    from . import geom, nest
    try:
        P = nest.collider_points(str(path))
    except Exception:  # noqa: BLE001
        return None
    if P is None or not len(P):
        return None
    return geom.xf(np.asarray(P, float), N) * float(scale)


def measure(path, scale: float = 1.0) -> dict:
    """every number a role check can ask of one asset. Never raises: a record that could not be measured says so
    in `error` and fails every role, which is the honest answer for an asset nothing can load."""
    import numpy as np
    import trimesh
    from . import geom, rules
    p = Path(path)
    rec: Dict = {"path": str(p), "scale": float(scale), "name": p.parent.name if p.name.startswith("Aligned")
                 else p.stem, "error": None}
    try:
        st = geom.open_stage(str(p))
        up, mpu = geom.stage_axes(st)
        N = geom.norm_matrix(up, mpu)                 # the frame s0_ingest puts the asset in: Z-up, metres
        rec["up_axis"], rec["mpu"] = str(up), float(mpu)
        m = geom.prim_mesh(st)
        if m is None or not len(m.faces):
            rec["error"] = "no render mesh"
            return rec
        m = m.copy()
        m.vertices = geom.xf(m.vertices, N)
        if abs(scale - 1.0) > 1e-9:
            m.apply_scale(float(scale))
        lo, hi = geom.bbox(m)
        rec["lo"], rec["hi"] = [round(float(v), 5) for v in lo], [round(float(v), 5) for v in hi]
        rec["size"] = [round(float(b - a), 5) for a, b in zip(lo, hi)]
        try:
            rec["vol_cm3"] = round(float(geom.convex_hull(m).volume) * 1e6, 1)
        except Exception:  # noqa: BLE001
            rec["vol_cm3"] = None
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"mesh: {type(e).__name__}: {e}"
        return rec

    if len(m.faces) > FACE_MAX:
        rec["error"] = f"too heavy to measure: {len(m.faces)} faces (over {FACE_MAX})"
        rec["heavy"] = True
        return rec

    # the jaws, with the pipeline's own clearances (preflight.pickable; a looser test is worse than none)
    try:
        gs = geom.antipodal_grasps(m, max_width=MAX_OPEN_M, margin=rules.GRASP_MARGIN_M, n_samples=1000,
                                   clear=rules.GRASP_FINGER_CLEAR_M, support_z=float(lo[2]),
                                   support_clear=rules.GRASP_SUPPORT_CLEAR_M)
        tops = [g for g in gs if float(np.asarray(g["approach"])[2]) < -0.7]
        rec["grasp_n"] = len(tops)
        rec["grasp_w_mm"] = round(max([g["width_m"] for g in tops]) * 1000, 1) if tops else 0.0
    except Exception as e:  # noqa: BLE001
        rec["grasp_n"], rec["grasp_w_mm"], rec["grasp_err"] = None, None, f"{type(e).__name__}: {e}"

    # trimesh's stable_poses wants a watertight solid. On these shells it calls a 35 cm candlestick unstable
    # and a standing bottle 0.035, and it is the slowest probe in the record, so it is not measured.
    rec["stand_prob"] = None

    # the radial profile: what a ring's bore offers and what a shaft presents to it, per 2 mm of height.
    # Twice: the render mesh (what it looks like) and the collider (what it IS to physics).
    try:
        # enough samples to fill 2 mm bins without paying for a 500k-face scan mesh: a 48-way pool on these
        # files put the workstation into swap at 40k every time (12-13)
        ns = int(min(24000, max(4000, 3 * len(m.faces))))
        pts = np.vstack([m.vertices, trimesh.sample.sample_surface(m, ns)[0]])
        rec["prof"] = _pack(_radial(pts))
        cp = _collider_points(p, N, scale)
        rec["prof_col"] = _pack(_radial(cp)) if cp is not None and len(cp) > 32 else None
        pv = rec["prof_col"] or rec["prof"]
        rec["through"] = bool(pv["hole_r"] > 0.005 and pv["h"] > 0.005)
        rec["hull_collider"] = bool(rec["prof_col"] and rec["prof"]["hole_r"] > 0.005
                                    and rec["prof_col"]["hole_r"] <= 0.005)
    except Exception as e:  # noqa: BLE001
        rec["prof"], rec["prof_col"], rec["through"] = None, None, None
        rec["prof_err"] = f"{type(e).__name__}: {e}"
    return rec


def phys(r: dict) -> Optional[dict]:
    """the profile that decides what happens: the collider's when there is one, else the render mesh's"""
    return (r.get("prof_col") or r.get("prof")) if r else None


def get(path, scale: float = 1.0, rebuild: bool = False) -> dict:
    p = Path(path)
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{_rec_key(p, scale)}.json"
    if f.exists() and not rebuild:
        try:
            return json.loads(f.read_text())
        except Exception:  # noqa: BLE001
            pass
    rec = measure(p, scale)
    try:
        f.write_text(json.dumps(rec))
    except Exception:  # noqa: BLE001
        pass
    return rec


def library(root=None, patterns=PATTERNS) -> List[Path]:
    root = Path(root or ASSETS)
    seen, out = set(), []
    for pat in patterns:
        for f in sorted(root.glob(pat)):
            k = str(f.parent)
            if k in seen:            # one record per asset directory, not per variant file
                continue
            seen.add(k)
            out.append(f)
    return out


def _one(args):
    path, scale, rebuild = args
    try:
        return get(path, scale, rebuild)
    except Exception as e:  # noqa: BLE001
        return {"path": str(path), "scale": scale, "error": f"{type(e).__name__}: {e}"}


def scan(paths=None, scale: float = 1.0, jobs: int = 0, rebuild: bool = False, log=None) -> List[dict]:
    """measure (or read from cache) every asset. The first run over the library costs about a minute on 32 cores;
    every run after it costs a directory listing."""
    import multiprocessing as mp
    paths = list(paths if paths is not None else library())
    # these are whole USD stages, not meshes: 48 workers filled 123 GB and put the box into swap (12-13)
    jobs = int(jobs or min(10, (os.cpu_count() or 8)))
    todo = [(p, scale, rebuild) for p in paths]
    out: List[dict] = []
    if jobs <= 1:
        for i, t in enumerate(todo):
            out.append(_one(t))
            if log and i % 100 == 0:
                log(f"[scout] {i}/{len(todo)}")
        return out
    with mp.Pool(jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, todo, chunksize=8)):
            out.append(r)
            if log and i % 200 == 0:
                log(f"[scout] {i}/{len(todo)}")
    return out


# --------------------------------------------------------------------------- the parts
def role_ring(r: dict, min_hole: float = RING_MIN_HOLE_M, max_outer: float = RING_MAX_OUTER_M) -> List[str]:
    """a ring / collar / roll the hand can take and drop over something"""
    if r.get("error"):
        return [r["error"]]
    p = phys(r)
    if not p:
        return ["no radial profile"]
    bad = []
    if r.get("hull_collider"):
        bad.append(f"the hole is only in the render mesh - the collider is a hull "
                   f"({r['prof']['hole_r']*200:.1f} cm hole becomes solid)")
    elif not r.get("through"):
        bad.append(f"no hole through it (narrowest bore {p['hole_r']*100:.1f} cm)")
    elif p["hole_r"] < min_hole:
        bad.append(f"hole {p['hole_r']*200:.1f} cm across, under {min_hole*200:.0f}")
    if (r.get("grasp_n") or 0) < 1:
        bad.append("no top-down grasp fits the jaws")
    if max(r["size"][0], r["size"][1]) > max_outer:
        bad.append(f"{max(r['size'][0], r['size'][1])*100:.0f} cm across - too wide to carry over a post")
    return bad


def role_post(r: dict, min_h: float = POST_MIN_H_M, max_h: float = 0.40) -> List[str]:
    """an upright shaft a ring can be threaded onto"""
    if r.get("error"):
        return [r["error"]]
    p = phys(r)
    if not p:
        return ["no radial profile"]
    bad = []
    if p["h"] < min_h:
        bad.append(f"{p['h']*100:.1f} cm tall, under {min_h*100:.0f}")
    if p["h"] > max_h:
        bad.append(f"{p['h']*100:.1f} cm tall, over {max_h*100:.0f}")
    if r.get("through"):
        bad.append("it is a ring, not a shaft (hole straight through)")
    if p["h"] and p["base_r"] * 2 < 0.25 * p["h"]:
        bad.append(f"base {p['base_r']*200:.1f} cm across under a {p['h']*100:.0f} cm shaft - it topples")
    return bad


ROLES = {"ring": role_ring, "post": role_post}


def seat_profiles(ring: dict, post: dict, clear: float = RING_CLEAR_M, floor_dz: float = 0.0) -> Optional[dict]:
    """How far down the post does this ring come to rest, if it goes on at all?

    Walk the post's radial profile from the top down and find the lowest height at which every bin ABOVE it still
    clears the bore. That is where the ring stops, and it handles the shapes a bounding box cannot: a base plate
    (the ring rests on it), a taper (it wedges partway), a flange above a narrow neck (it never goes on).

    floor_dz raises the floor - the second ring lands on the first, not on the table.
    Both arguments are packed profiles (scout.phys / nest.profile shape): outer per bin, hole_r, h.
    """
    import numpy as np
    if not ring or not post:
        return None
    hole = float(ring["hole_r"])
    if hole <= 0.005:
        return None
    outer = np.asarray(post["outer"], float)
    b = float(post.get("bin_m") or BIN_M)
    k = len(outer) - 1
    while k >= 0 and outer[k] + clear <= hole:
        k -= 1
    if k == len(outer) - 1:
        return None                                  # the very top is already too fat: it never starts
    z_rest = max((k + 1) * b, float(floor_dz))
    kk = int(z_rest / b)
    if kk >= len(outer):
        return None
    h_post, h_ring = float(post["h"]), float(ring["h"])
    above = outer[kk:]
    return {"z_rest_m": round(z_rest, 4), "frac": round(z_rest / h_post, 3) if h_post else 0.0,
            "gap_m": round(hole - float(above.max() if len(above) else 0.0), 4),
            "ring_top_m": round(z_rest + h_ring, 4), "post_h_m": round(h_post, 4),
            "covered_m": round(max(0.0, min(z_rest + h_ring, h_post) - z_rest), 4)}


def seat(ring: dict, post: dict, clear: float = RING_CLEAR_M) -> Optional[dict]:
    """seat_profiles for two whole records (the physics profile of each)"""
    if not ring.get("through"):
        return None
    return seat_profiles(phys(ring), phys(post), clear)


def pair_ring_post(ring: dict, post: dict, clear: float = RING_CLEAR_M,
                   seat_frac: float = POST_SEAT_FRAC) -> List[str]:
    """[] when this ring threads onto this post and ends up genuinely on it"""
    bad = role_ring(ring) + [f"post: {b}" for b in role_post(post)]
    if bad:
        return bad
    s = seat(ring, post, clear)
    if s is None:
        return [f"the ring's {phys(ring)['hole_r']*200:.1f} cm hole never clears the "
                f"{phys(post)['outer_max']*200:.1f} cm shaft (needs {clear*200:.1f} cm of play)"]
    if s["frac"] is not None and s["frac"] > seat_frac:
        return [f"the ring stops {s['z_rest_m']*100:.1f} cm up a {s['post_h_m']*100:.1f} cm post "
                f"({s['frac']*100:.0f} % of the way) - perched on the taper, not threaded on"]
    if s["covered_m"] < 0.005:
        return [f"the post only reaches {s['covered_m']*100:.1f} cm into the ring - it is not held"]
    return []


# --------------------------------------------------------------------------- CLI
def _fmt(r: dict) -> str:
    p = phys(r) or {}
    return (f"{r.get('name','?'):42.42s} {r['size'][0]*100:5.1f}x{r['size'][1]*100:5.1f}x{r['size'][2]*100:5.1f} cm"
            f"  hole {p.get('hole_r', 0)*200:5.1f}  outer_max {p.get('outer_max', 0)*200:5.1f}"
            f"  grasp {str(r.get('grasp_n')):>4s}@{r.get('grasp_w_mm') or 0:.0f}mm  stand {r.get('stand_prob')}")



# ---------------------------------------------------------------- hanging
# A mug hangs by a hole that is nowhere near its own axis, so the radial profile above never sees it, and
# the arm it hangs on is a spur off a stand rather than the stand's silhouette. Both are voxel work on the
# collider, far dearer than measure(), and only a handful of assets are ever asked - so they cache apart.
HANG_SCHEMA = 1
HANG_PITCH_M = 0.0025         # the shadow's cell; a 5 mm arm must still read as material
HANG_YAWS = 12                # horizontal tunnel directions tried, over 180 deg
HANG_MIN_HOLE_R_M = 0.005
ARM_PITCH_M = 0.0018
ARM_MIN_PAST_M = 0.012        # how far a spur must stand out past the trunk to count as an arm
ARM_MAX_D_M = 0.040


def _shadow(pts, u, v, pitch):
    """the material's silhouette along one direction, as a binary image, plus the image's origin.

    The points are a surface, so at this cell size the silhouette is speckled and a hole leaks out to the
    border through a one-cell gap - it then no longer looks enclosed. Closing seals those gaps; a real hole
    is many cells across and survives it.
    """
    import numpy as np
    from scipy import ndimage
    a = np.column_stack([pts @ u, pts @ v])
    lo = a.min(0) - pitch
    idx = np.floor((a - lo) / pitch).astype(int)
    h = idx.max(0) + 2
    img = np.zeros((h[0] + 1, h[1] + 1), bool)
    img[idx[:, 0], idx[:, 1]] = True
    return ndimage.binary_closing(img, np.ones((3, 3), bool)), lo


def _enclosed(img):
    from scipy import ndimage
    lab, n = ndimage.label(~img)
    if not n:
        return []
    edge = set(lab[0].tolist()) | set(lab[-1].tolist()) | set(lab[:, 0].tolist()) | set(lab[:, -1].tolist())
    return [lab == i for i in range(1, n + 1) if i not in edge]


def through_holes(pts, pitch=HANG_PITCH_M, yaws=HANG_YAWS, min_r=HANG_MIN_HOLE_R_M):
    """Through-holes of a shape, biggest first: a mug's handle, a tool's eye, anything a rod can pass.

    For each horizontal direction, a hole is an empty region of the silhouette that material encloses; the
    biggest circle that fits in it is the thickest rod that can pass. Same question role_ring asks, asked of
    the whole collider instead of a radial profile - which only ever sees a hole on the object's own axis.
    """
    import numpy as np
    from scipy import ndimage
    pts = np.asarray(pts, float)
    if len(pts) < 256:
        return []
    found = []
    for k in range(yaws):
        th = np.pi * k / yaws
        d = np.array([np.cos(th), np.sin(th), 0.0])
        u = np.array([-np.sin(th), np.cos(th), 0.0])
        v = np.array([0.0, 0.0, 1.0])
        img, lo = _shadow(pts, u, v, pitch)
        pu, pv, pd = pts @ u, pts @ v, pts @ d
        for m in _enclosed(img):
            dt = ndimage.distance_transform_edt(m)
            i, j = np.unravel_index(dt.argmax(), dt.shape)
            r = float(dt[i, j]) * pitch
            if r < min_r:
                continue
            cu, cv = lo[0] + (i + 0.5) * pitch, lo[1] + (j + 0.5) * pitch
            # the tunnel's midpoint along d: the material that rings the hole
            near = (np.abs(pu - cu) < r * 2.5) & (np.abs(pv - cv) < r * 2.5)
            cd = float(pd[near].mean()) if near.sum() >= 8 else 0.0
            c = u * cu + v * cv + d * cd
            found.append({"r": round(r, 4), "yaw_deg": round(float(np.degrees(th)), 1),
                          "c": [round(float(x), 4) for x in c], "z": round(float(cv), 4),
                          "area_cm2": round(float(m.sum()) * pitch * pitch * 1e4, 2)})
    found.sort(key=lambda h: -h["r"])
    keep = []                                  # one physical hole is seen from several yaws
    for h in found:
        if all(abs(h["z"] - k["z"]) > 0.02 or
               float(np.hypot(h["c"][0] - k["c"][0], h["c"][1] - k["c"][1])) > 0.03 for k in keep):
            keep.append(h)
    return keep


def arms(pts, pitch=ARM_PITCH_M, min_past=ARM_MIN_PAST_M, max_d=ARM_MAX_D_M):
    """Spurs a hole could be hung on: for each, the tip, which way the spur runs, and how thick it is there.

    Thickness comes off the collider's own points, not the voxels: a voxel grid of a thin rod has no interior,
    so its distance transform reads one cell whatever the rod really is (12-13: every arm in the library came
    back at exactly 2 x pitch until this was measured properly).
    """
    import numpy as np
    p = np.asarray(pts, float)
    if len(p) < 256:
        return []
    z = p[:, 2]
    bot, top = float(z.min()), float(z.max())
    base = p[z < bot + 0.02]
    cx, cy = (float(base[:, 0].mean()), float(base[:, 1].mean())) if len(base) else (0.0, 0.0)
    rad = np.hypot(p[:, 0] - cx, p[:, 1] - cy)
    trunk = float(np.percentile(rad, 35))
    out = []
    for zz in np.arange(bot, top, 0.015):
        m = (z >= zz) & (z < zz + 0.015)
        if m.sum() < 20:
            continue
        rm, pm = rad[m], p[m]
        i = int(np.argmax(rm))
        if rm[i] - trunk < min_past:
            continue
        tip = pm[i]
        near = p[np.linalg.norm(p - tip, axis=1) < 0.018]
        if len(near) < 12:
            continue
        c = near.mean(0)
        _, _, vt = np.linalg.svd(near - c, full_matrices=False)
        ax = vt[0]
        perp = (near - c) - np.outer((near - c) @ ax, ax)
        d = 2 * float(np.percentile(np.linalg.norm(perp, axis=1), 90))
        if d > max_d:
            continue
        out.append({"tip": [round(float(x), 4) for x in tip], "z": round(float(zz), 4),
                    "axis": [round(float(x), 4) for x in ax], "d": round(d, 4),
                    "reach": round(float(rm[i]), 4), "past": round(float(rm[i] - trunk), 4),
                    "horizontal": bool(abs(ax[2]) < 0.5)})
    out.sort(key=lambda a: -a["z"])
    return out


def hang_measure(path, scale=1.0):
    """the holes and the arms of one asset, in the frame s0_ingest puts it in"""
    p = Path(path)
    from . import geom
    rec = {"path": str(p), "scale": float(scale), "schema": HANG_SCHEMA, "error": None,
           "holes": [], "arms": [], "z0": None, "z1": None, "source": None}
    try:
        st = geom.open_stage(str(p))
        up, mpu = geom.stage_axes(st)
        N = geom.norm_matrix(up, mpu)
        cp = _collider_points(p, N, scale)
        if cp is None or len(cp) < 256:
            import trimesh
            m = geom.prim_mesh(st).copy()
            m.vertices = geom.xf(m.vertices, N)
            if abs(scale - 1.0) > 1e-9:
                m.apply_scale(float(scale))
            if len(m.faces) > FACE_MAX:
                rec["error"] = f"too heavy to measure: {len(m.faces)} faces"
                return rec
            cp = np.vstack([m.vertices, trimesh.sample.sample_surface(m, 200000)[0]])
            rec["source"] = "render"
        else:
            rec["source"] = "collider"
        rec["holes"] = through_holes(cp)
        rec["arms"] = arms(cp)
        rec["z0"] = round(float(cp[:, 2].min()), 4)
        rec["z1"] = round(float(cp[:, 2].max()), 4)
    except Exception as ex:  # noqa: BLE001
        rec["error"] = f"{type(ex).__name__}: {ex}"
    return rec


def get_hang(path, scale=1.0, rebuild=False):
    p = Path(path)
    f = CACHE / f"{_rec_key(p, scale)}.hang{HANG_SCHEMA}.json"
    if f.exists() and not rebuild:
        try:
            return json.loads(f.read_text())
        except Exception:  # noqa: BLE001
            pass
    rec = hang_measure(p, scale)
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rec))
    return rec


def hang_fit(mug_rec, stand_rec, clear=0.004):
    """Can this mug hang on this stand: the widest hole against the thinnest arm that still stands out.

    Returns the pairing (hole, arm, play) or a one-line reason it cannot.
    """
    for who, r in (("mug", mug_rec), ("stand", stand_rec)):
        if r.get("error"):
            return None, f"{who}: {r['error']}"
    hs = list(mug_rec.get("holes") or [])
    ar = [a for a in (stand_rec.get("arms") or []) if a["past"] >= ARM_MIN_PAST_M]
    if not hs:
        return None, "the mug has no through-hole the physics can see (the handle may be render-only)"
    if not ar:
        return None, "the stand has no arm standing out from its trunk"
    best = None
    for h in hs:
        for a in ar:
            play = h["r"] * 2 - a["d"]
            if play < 2 * clear:
                continue
            if best is None or a["z"] > best[1]["z"]:
                best = (h, a, play)
    if best is None:
        wh, na = max(h["r"] * 2 for h in hs), min(a["d"] for a in ar)
        return None, (f"the widest hole is {wh*100:.1f} cm and the thinnest arm {na*100:.1f} cm: "
                      f"under the {clear*200:.1f} cm of play it needs to go on")
    return {"hole": best[0], "arm": best[1], "play_m": round(best[2], 4)}, None

def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="bmkgen.cli scout", description=__doc__.split("\n")[0])
    ap.add_argument("roles", nargs="*", help=f"one or more of {', '.join(ROLES)}")
    ap.add_argument("--pair", help="ring:post - list the pairs that fit, not just the parts")
    ap.add_argument("--root", default=None)
    ap.add_argument("--glob", action="append", default=None, help="restrict to paths matching (repeatable)")
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--clear", type=float, default=RING_CLEAR_M)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--json", dest="as_json", action="store_true")
    a = ap.parse_args(argv)

    paths = library(a.root, tuple(a.glob) if a.glob else PATTERNS)
    print(f"[scout] {len(paths)} assets under {a.root or ASSETS}", file=sys.stderr)
    recs = scan(paths, jobs=a.jobs, rebuild=a.rebuild, log=lambda s: print(s, file=sys.stderr))
    ok = [r for r in recs if not r.get("error")]
    print(f"[scout] measured {len(ok)}, unreadable {len(recs) - len(ok)}", file=sys.stderr)

    if a.pair:
        ra, rb = a.pair.split(":", 1)
        A = [r for r in ok if not ROLES[ra](r)]
        B = [r for r in ok if not ROLES[rb](r)]
        print(f"[scout] {len(A)} {ra}(s), {len(B)} {rb}(s) -> pairing", file=sys.stderr)
        rows = []
        for x in A:
            for y in B:
                if not pair_ring_post(x, y, a.clear):
                    s = seat(x, y, a.clear)
                    rows.append((s["gap_m"] * 100, x, y, s))
        rows.sort(key=lambda t: -t[0])
        if a.as_json:
            print(json.dumps([{"ring": x["path"], "post": y["path"], **s} for _, x, y, s in rows], indent=1))
            return 0
        for gap, x, y, s in rows[: a.limit]:
            print(f"gap {gap:4.2f} cm  seat {s['frac']*100:3.0f}%  {x['name'][:34]:34.34s} -> {y['name'][:34]}")
        print(f"[scout] {len(rows)} pairs", file=sys.stderr)
        return 0

    for role in a.roles or list(ROLES):
        hits = [r for r in ok if not ROLES[role](r)]
        print(f"\n=== {role}: {len(hits)}")
        if a.as_json:
            print(json.dumps(hits, indent=1))
            continue
        for r in hits[: a.limit]:
            print(_fmt(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
