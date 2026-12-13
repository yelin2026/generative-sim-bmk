"""Every reason an asset cannot do its job in a nesting BMK, read off the geometry, before any stage runs.

12-12 ST-2 cost nine pipeline rounds to learn five things, one per round, each round four minutes and a devbox GPU:
the mirror had never seen the asset; the middle cup's 5.2 mm rim could not be pinched; the same cup was 7.6 cm wide,
so the jaws could not take it whole either; the third cup came out 3 cm across and 12 g; the pot was so light that
closing the jaws shoved it 17 mm. Four of the five are in the collider meshes and the project file, and reading them
takes about a second each.

    python -m bmkgen.cli preflight projects/fine/fine_st2_l1.yaml [more.yaml ...]

Cloth BMKs (dfm_cloth_in / _fold / _cover) are checked the same way, and the reach band is the expensive one:
sr33's DFM-2 drew 1500 layouts and kept none because the far corners of a fold on a tall table are out of
top-down reach, which tools/cloth_reachmap.py prints in a second and nobody ran. It is computed here now.

What it cannot answer, and does not pretend to: whether a pinch holds. Rim walls of 4.0, 7.4 and 11.4 mm have
slipped while 5.7 and 8.0 mm held, so a rim pinch is always reported as a risk with its measured numbers, never as a
verdict. s1b decides that, and since 12-12 it tries several sectors rather than the one that happened to score best.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List

import yaml

from . import rules

MAX_OPEN_M = 0.07
GRASP_MARGIN_M = 0.01
MIN_DIM_M = 0.025          # ST-1 L3's small bowl is 5.5 x 3.2 cm and is picked up and nested every run, so 3.5
                           # cm was my guess, not a limit. Calibrated against the four layouts that pass.
MIN_MASS_KG = 0.02         # lighter and the jaws push it away instead of closing on it
PUSH_RISK_KG = 0.15        # under this a rim pinch tends to shove the object past PHYS_GRASP_PUSH_MM (10 mm)


CLOTH_MODE = {"dfm_cloth_in": "in", "dfm_cloth_fold": "fold", "dfm_cloth_cover": "cover"}
CLOTH_RES_MAX = 0.02       # genie pins the nodes inside a 3 cm sphere; coarser and a corner grasp holds a node or two
CLOTH_NODES_WARN = 4000    # FEM surface cost: 825 nodes is the accepted towel, and it is not the slow part
COVER_RATIO = 1.3          # cover: towel short side over the opening. The two accepted BMKs sit at 1.50 and 1.57,
                           # and the judge wants 70 % of the disc under cloth after the drape pulls the edges in.
IN_SHORT_RATIO = 0.5       # in: opening over the towel's short side. DFM-1 is 17.0 cm over 24 cm = 0.71.
IN_LONG_RATIO = 0.4        # ... and over the long side: 17.0 over 32 = 0.53. Under these the towel drapes over
                           # the rim instead of going in, and the judge counts nodes.
BRIDGE_OVERHANG_M = 0.03   # cap_tasks.BRIDGE_OVERHANG_M: the plank must stick out past each pier by this much
BRIDGE_PERP_DEG = 20.0     # ... and start square to the span, because the hand cannot turn what it carries
BRIDGE_PIER_DZ_M = 0.005   # the two pier tops must match this closely or the plank cannot end level

FOLD_FWD = (0.48, 0.70)    # cap_tasks._s_cloth_flat draws the towel centre here (m ahead of the stance)


def reach_band(body, z: float, lat: float = 0.0, ik_cfg: str = "G2_crsB_90d", side: str = "right"):
    """how far ahead the arm reaches top-down at table height z, from bmkgen/data/reach_topdown.json.

    The table is swept by tools/mkreach.py on a host that has the geniesim IK sdk (the workstation has no
    ik_solver), so nothing here runs IK and the check costs a lookup. Returns (near, far) in metres, or None.
    """
    import json
    f = os.path.join(os.path.dirname(__file__), "data", "reach_topdown.json")
    if not os.path.exists(f) or not body:
        return None
    rows = [r for r in json.load(open(f))["rows"]
            if r["ik_cfg"] == ik_cfg and r["side"] == side and abs(float(r["body"][2]) - float(body[2])) < 0.03]
    if not rows:
        return None
    key = f"{lat:+.2f}"
    pts = sorted((r["z"], r["lat"].get(key)) for r in rows)
    lo = max([q for q in pts if q[0] <= z] or [pts[0]])
    hi = min([q for q in pts if q[0] >= z] or [pts[-1]])
    if lo[1] is None or hi[1] is None:
        return None
    if hi[0] == lo[0]:
        return tuple(lo[1])
    w = (z - lo[0]) / (hi[0] - lo[0])
    return tuple(a + w * (b - a) for a, b in zip(lo[1], hi[1]))


def _surface_z(p: dict, name: str):
    import json
    root = os.path.expanduser("~/codes/genie_sim_assets")
    sm = (((p.get("scene") or {}).get("provided") or {}).get("scene_meta") or "").replace("{assets_root}", root)
    if not sm or not os.path.exists(sm):
        # a project with its own s2_scene (the SimReady ones): the surfaces are in its out dir after one run
        own = os.path.join(str(p.get("out") or "").replace("{assets_root}", root),
                           "artifacts", "s2_scene", "scene_meta.json")
        sm = own if os.path.exists(own) else ""
    if not sm:
        return None
    try:
        for s in json.load(open(sm)).get("surfaces") or []:
            if s.get("name") == name:
                return float(s["top_z"])
    except Exception:  # noqa: BLE001
        return None
    return None


def _cloth_check(p: dict, A: dict, t: dict, mode: str) -> List[str]:
    """a dfm_cloth_* task: the towel's own numbers, the container opening, and the reach band at this table"""
    from . import cloth as C
    out: List[str] = []
    b = t.get("bind") or {}
    ta = (A.get(b.get("obj")) or {}).get("cfg") or {}
    spec = C.spec(((ta.get("cloth") or {}).get("spec")))
    sx, sy = (float(v) for v in spec["size"])
    res = float(spec["res"])
    short, long_ = min(sx, sy), max(sx, sy)
    nodes = (int(sx / res) + 1) * (int(sy / res) + 1)
    if res > CLOTH_RES_MAX:
        out.append(f"towel: {res*100:.1f} cm between nodes - over {CLOTH_RES_MAX*100:.0f} cm, the 3 cm pin sphere "
                   f"catches too few nodes to hold a corner")
    if nodes > CLOTH_NODES_WARN:
        out.append(f"NOTE towel: {nodes} nodes ({sx*100:.0f} x {sy*100:.0f} cm at {res*100:.1f} cm) - the accepted "
                   f"towel has 825, so expect the FEM step to cost more")

    cid = b.get("container")
    if mode in ("in", "cover") and cid and cid in A:
        from . import nest
        try:
            pr = nest.profile(A[cid]["path"])
        except Exception as ex:  # noqa: BLE001
            return out + [f"{cid}: cannot read the colliders ({type(ex).__name__}: {ex})"]
        s = A[cid]["scale"]
        bore = pr.get("bore")
        bore = [float(x) * s for x in (bore if bore is not None else []) if float(x) > 0 and float(x) < 1e3]
        opening = 2 * max(bore) if bore else 2 * pr["rim_r"] * s
        depth = (pr["z1"] - pr["z0"]) * s
        if mode == "cover":
            r = opening / max(short, 1e-9)
            if short < COVER_RATIO * opening:
                out.append(f"{cid}: {opening*100:.1f} cm across and the towel is {short*100:.0f} cm on its short "
                           f"side - under {COVER_RATIO:.1f}x, the drape will not keep 70 % of the opening covered")
            else:
                out.append(f"NOTE towel covers {cid}: {short*100:.0f} cm over {opening*100:.1f} cm "
                           f"({short/max(opening,1e-9):.2f}x, accepted BMKs sit at 1.50 and 1.57)")
        else:
            bad = []
            if opening < IN_SHORT_RATIO * short:
                bad.append(f"{IN_SHORT_RATIO:.1f}x its short side ({short*100:.0f} cm)")
            if opening < IN_LONG_RATIO * long_:
                bad.append(f"{IN_LONG_RATIO:.1f}x its long side ({long_*100:.0f} cm)")
            if bad:
                out.append(f"{cid}: the opening is {opening*100:.1f} cm across, under " + " and under ".join(bad) +
                           " - the towel will drape over the rim rather than go in")
            else:
                out.append(f"NOTE towel into {cid}: opening {opening*100:.1f} cm, {depth*100:.1f} cm deep, towel "
                           f"{sx*100:.0f} x {sy*100:.0f} cm")

    z = _surface_z(p, t.get("src") or "")
    if z is None:
        out.append(f"NOTE no scene_meta on this machine, so the reach band at {t.get('src')} was not checked")
        return out
    body = ((p.get("robot") or {}).get("init_state") or {}).get("body_state")
    if not body:
        return out
    band = reach_band(body, z)
    if band is None:
        out.append(f"NOTE no reach row for waist {float(body[2]):+.2f} in bmkgen/data/reach_topdown.json; "
                   f"add it with tools/mkreach.py on a host that has the IK sdk")
        return out
    fmax = band[1]
    if mode == "fold":
        # the towel lies with its long side across, so the far pinches sit half its short side beyond the centre
        need = FOLD_FWD[1] + sy / 2
        cap = float((p.get("layout") or {}).get("cloth_fwd_max") or 0.0)
        if fmax < need:
            room = int((fmax - sy / 2) * 100) / 100.0      # whole centimetres: a cap of 0.66 should pass a 0.6599 band
            if room < FOLD_FWD[0]:
                out.append(f"fold on {t.get('src')} ({z:.2f} m): the arm reaches {fmax:.2f} m ahead top-down and the "
                           f"far pinches need {need:.2f} m - no towel centre in {FOLD_FWD[0]:.2f}-{FOLD_FWD[1]:.2f} m "
                           f"works, this table is too tall for a fold")
            elif not cap or cap > room + 0.005:
                out.append(f"fold on {t.get('src')} ({z:.2f} m): the arm reaches {fmax:.2f} m ahead top-down, so the "
                           f"towel centre has to stay under {room:.2f} m - set layout.cloth_fwd_max: {room:.2f} "
                           f"(now {cap or FOLD_FWD[1]:.2f}) or s5 will draw layouts it cannot plan")
            else:
                out.append(f"NOTE fold reach: arm to {fmax:.2f} m, far pinch needs centre under {room:.2f} m, "
                           f"cloth_fwd_max is {cap:.2f}")
        else:
            out.append(f"NOTE fold reach: arm to {fmax:.2f} m ahead at {z:.2f} m, far pinch needs {need:.2f} m")
    else:
        out.append(f"NOTE reach: arm to {fmax:.2f} m ahead top-down at {z:.2f} m ({t.get('src')})")
    return out


def pickable(path: str, scale: float = 1.0, max_w: float = MAX_OPEN_M):
    """(n top-down antipodal grasps, widest of them in mm) for a mesh the jaws must take off a table.

    The radial rim logic (nest.profile / nest.rim_grasps) only speaks for bowls and cups. For a flat or boxy
    thing - a tray, a board, a plank - the question is whether ANY pair of opposed faces fits the jaws with
    room for a finger beside it, and geom.antipodal_grasps answers it in about a second with no sim.
    12-12 ST-3: three wooden tea trays, a lab tray, an aluminium tray and a wire tray all came back 0 - thin
    shells with no second face, or a rim lying flat on the table. The plan had built a whole BMK around them.

    It calls the sampler with the SAME rules constants s1_annotate uses, and that is the point of it: a
    pre-check that is easier to pass than the pipeline is worse than none. Called without the clearances it
    passed robodojo_stack_base_00000, which s1 then wrote off as `non_graspable`; the run reached the oracle
    with no grasp test and no grasp hints and failed there, an hour later, looking like a slip (12-12 ST-3 L2).
    The asset is a 1 cm plate with a 7 mm spine: every opposed pair sits 3-7 mm off the table, under
    GRASP_SUPPORT_CLEAR_M, so no finger fits beside it.
    """
    from . import geom
    import numpy as np
    m = geom.prim_mesh(geom.open_stage(path))
    if m is None or not len(m.faces):
        return 0, 0.0
    if scale and abs(scale - 1.0) > 1e-9:
        m = m.copy()
        m.apply_scale(float(scale))
    lo, _ = geom.bbox(m)
    gs = geom.antipodal_grasps(m, max_width=max_w, margin=rules.GRASP_MARGIN_M, n_samples=1000,
                               clear=rules.GRASP_FINGER_CLEAR_M, support_z=float(lo[2]),
                               support_clear=rules.GRASP_SUPPORT_CLEAR_M)
    tops = [g for g in gs if float(np.asarray(g["approach"])[2]) < -0.7]
    return len(tops), (max([g["width_m"] for g in tops]) * 1000 if tops else 0.0)


BRIDGE_MIN_FLAT_MM = 8.0      # L1 rests on a 46 mm flat strip and ends at 0.0 deg; the tissue bar touched on a
                              # line (0.0-0.7 mm) and settled 7.6 deg over, failing the 5 deg card (12-12 ST-3 L2)


def underside_flat(path: str, scale: float, span_m: float):
    """(flat contact strip in mm, crown in mm) under the two pier lines of a bar laid across a span.

    Whether a laid bar ends level is decided by what its underside offers the piers, and an AABB cannot see it:
    both ST-3 L2 candidates looked like bars by their bounding box. Cast rays up at the two pier lines, take the
    profile across the width, and measure how wide the strip within 0.5 mm of the lowest point is. A crowned
    underside gives a line contact, and a line contact rocks.
    """
    from . import geom
    import numpy as np
    m = geom.prim_mesh(geom.open_stage(path))
    if m is None or not len(m.faces):
        return None
    if scale and abs(scale - 1.0) > 1e-9:
        m = m.copy()
        m.apply_scale(float(scale))
    v = np.asarray(m.vertices)
    lo, hi = v.min(0), v.max(0)
    ax = int(np.argmax(hi - lo))
    wide = [i for i in range(3) if i not in (ax, 2)][0]
    mid = (lo[ax] + hi[ax]) / 2
    flat, crown = [], []
    for sgn in (-0.5, 0.5):
        ys = np.linspace(lo[wide] + 0.001, hi[wide] - 0.001, 41)
        orig = np.zeros((len(ys), 3))
        orig[:, ax], orig[:, wide], orig[:, 2] = mid + sgn * span_m, ys, lo[2] - 0.05
        d = np.zeros_like(orig)
        d[:, 2] = 1.0
        loc, _, _ = m.ray.intersects_location(orig, d, multiple_hits=False)
        if len(loc) < 3:
            continue                      # ribbed or hollow right there; the other line still speaks
        o = np.argsort(loc[:, wide])
        y, z = loc[o, wide], loc[o, 2]
        near = y[z < z.min() + 0.0005]
        flat.append(float(np.ptp(near)) if len(near) > 1 else 0.0)
        crown.append(float((np.interp(y, [y[0], y[-1]], [z[0], z[-1]]) - z).max()))
    if not flat:
        return None
    return min(flat) * 1000, max(crown) * 1000


def _bridge_check(p: dict, A: dict, t: dict) -> List[str]:
    """phy_bridge: can the jaws take the plank at all, does it span the piers, is it square to them"""
    import math
    out: List[str] = []
    b = t.get("bind") or {}
    plank = b.get("plank")
    piers = list(b.get("piers") or [])
    if not plank or len(piers) != 2:
        return [f"{t.get('id')}: phy_bridge needs bind.plank and two bind.piers"]
    at = ((b.get("fixed") or {}).get("at") or {})
    for aid in [plank] + piers:
        if aid not in A:
            return [f"{t.get('id')}: no asset {aid}"]
        if aid not in at:
            out.append(f"{t.get('id')}: bind.fixed.at has no pose for {aid}")
    for aid in (plank,):              # the bar is the only thing picked up
        a = A[aid]
        if not os.path.exists(a["path"]):
            continue
        try:
            n, w = pickable(a["path"], a["scale"])
        except Exception as ex:       # noqa: BLE001
            out.append(f"{aid}: cannot test the grasp ({type(ex).__name__}: {ex})")
            continue
        if not n:
            out.append(f"{aid}: no top-down grasp fits the jaws anywhere on it (geom.antipodal_grasps, "
                       f"{MAX_OPEN_M*100:.0f} cm open, resting on the table) - the robot cannot pick it up")
        elif w < 6.0:
            out.append(f"NOTE {aid}: {n} top-down grasps, the widest only {w:.1f} mm - a thin pinch, s1b decides")
    if out and any(not o.startswith("NOTE") for o in out):
        return out
    from . import geom
    import numpy as np
    sz, zt = {}, {}
    for aid in [plank] + piers:
        m = geom.prim_mesh(geom.open_stage(A[aid]["path"]))
        lo, hi = geom.bbox(m)
        sz[aid] = (np.asarray(hi) - np.asarray(lo)) * A[aid]["scale"]
        zt[aid] = float(hi[2] - lo[2]) * A[aid]["scale"]
    try:
        span_now = float(np.hypot(at[piers[0]][0] - at[piers[1]][0], at[piers[0]][1] - at[piers[1]][1]))
        fc = underside_flat(A[plank]["path"], A[plank]["scale"], span_now)
    except Exception:  # noqa: BLE001
        fc = None
    if fc is not None:
        flat_mm, crown_mm = fc
        if flat_mm < BRIDGE_MIN_FLAT_MM:
            out.append(f"{plank}: under the pier lines it touches on a {flat_mm:.1f} mm strip (crown {crown_mm:.1f} mm) "
                       f"- a line contact rocks; a bar that ends level needs >= {BRIDGE_MIN_FLAT_MM:.0f} mm of flat")
        else:
            out.append(f"NOTE {plank}: {flat_mm:.0f} mm flat under each pier line, crown {crown_mm:.2f} mm")
    if abs(zt[piers[0]] - zt[piers[1]]) > BRIDGE_PIER_DZ_M:
        out.append(f"the piers are {zt[piers[0]]*100:.1f} and {zt[piers[1]]*100:.1f} cm tall: the plank cannot "
                   f"end level on tops that differ by more than {BRIDGE_PIER_DZ_M*100:.1f} cm")
    a0, a1 = at[piers[0]], at[piers[1]]
    span = math.hypot(a0[0] - a1[0], a0[1] - a1[1])
    L, W = float(max(sz[plank][0], sz[plank][1])), float(min(sz[plank][0], sz[plank][1]))
    need = span + 2 * BRIDGE_OVERHANG_M
    if L < need:
        out.append(f"{plank} is {L*100:.1f} cm long and the piers are {span*100:.1f} cm apart: it needs "
                   f"{need*100:.1f} cm to overhang both by {BRIDGE_OVERHANG_M*100:.0f} cm")
    if span <= W:
        out.append(f"the piers are {span*100:.1f} cm apart and {plank} is {W*100:.1f} cm wide: it would sit on "
                   f"both piers without spanning a gap")
    # the plank cannot be turned in the hand: its long axis must already be square to the line between the piers
    long_x = float(sz[plank][0]) >= float(sz[plank][1])
    yaw = math.radians(float(at[plank][2]) if len(at[plank]) > 2 else 0.0)
    lv = np.asarray([math.cos(yaw), math.sin(yaw)]) if long_x else np.asarray([-math.sin(yaw), math.cos(yaw)])
    sv = np.asarray([a1[0] - a0[0], a1[1] - a0[1]]) / max(span, 1e-9)
    off = math.degrees(math.acos(min(1.0, abs(float(np.dot(lv, sv))))))
    if off > BRIDGE_PERP_DEG:
        out.append(f"{plank} starts {off:.0f} deg off the line between the piers; the hand cannot turn what it "
                   f"carries, so bind.fixed.at must start it square to the span (within {BRIDGE_PERP_DEG:.0f} deg)")
    else:
        out.append(f"NOTE {plank} spans {span*100:.1f} cm with {(L-span)/2*100:.1f} cm over each pier, "
                   f"{off:.0f} deg off square")
    return out


HANG_MIN_AIR_M = 0.025      # a hung mug's bottom must clear the table by this much


def _hang_check(p: dict, A: dict, t: dict):
    """a fine_hang_on task: does the arm go through the handle, and does the mug then hang clear of the table.

    Both numbers come off the collider, never the render mesh: a mug's handle hole is render-only about as
    often as a ring's is (12-13: the plan page's own mug, ppdqbj, is one of those - its collider is a hull).
    """
    from . import scout
    out = []
    b = t.get("bind") or {}
    hook, mugs = b.get("hook"), list(b.get("objs") or [])
    if not hook or len(mugs) != 1:
        return ["fine_hang_on: bind needs hook and exactly one objs"]
    mug = mugs[0]
    try:
        M = scout.get_hang(A[mug]["path"], A[mug]["scale"])
        H = scout.get_hang(A[hook]["path"], A[hook]["scale"])
    except Exception as ex:  # noqa: BLE001
        return [f"{type(ex).__name__}: {ex}"]
    clear = float(b.get("clear_m") or 0.004)
    fit, why = scout.hang_fit(M, H, clear)
    if fit is None:
        return [f"{mug} on {hook}: {why}"]
    hole, arm = fit["hole"], fit["arm"]
    out.append(f"NOTE {hook}: arm {arm['d']*100:.1f} cm thick, {arm['z']*100:.1f} cm up, standing "
               f"{arm['past']*100:.1f} cm out from the trunk")
    out.append(f"NOTE {mug}: handle hole {hole['r']*200:.1f} cm across, {hole['r']*200 - arm['d']*100:.2f} cm "
               f"of play on the arm")
    hole_above = float(hole["z"]) - float(M["z0"])
    mug_h = float(M["z1"]) - float(M["z0"])
    air = float(arm["z"]) - float(H["z0"]) - hole_above
    if air < HANG_MIN_AIR_M:
        out.append(f"{mug}: hung on that arm it would still be {air*100:.1f} cm off the table "
                   f"(needs {HANG_MIN_AIR_M*100:.0f}) - its handle sits {hole_above*100:.1f} cm up a "
                   f"{mug_h*100:.1f} cm mug and the arm is only {(float(arm['z'])-float(H['z0']))*100:.1f} cm "
                   f"up the stand. Use a taller stand or a shorter mug")
    else:
        out.append(f"NOTE {mug}: hangs with {air*100:.1f} cm of air under it")
    if arm["past"] < hole["r"] + 0.008:
        out.append(f"{hook}: the arm stands {arm['past']*100:.1f} cm out, under the {hole['r']*100:.1f} cm "
                   f"radius of the handle - the mug fouls the trunk before it is on")
    # the ST-4 rule, same physics: a load arriving on a slender stand tips it over
    sh = float(H["z1"]) - float(H["z0"])
    out.append(f"NOTE {hook}: {sh*100:.1f} cm tall")
    return out


RING_MAX_DROP_M = 0.030     # measured 12-13; see _ring_check
RING_MIN_BASE_FRAC = 0.50   # base diameter / post height


def _ring_check(p: dict, A: dict, t: dict):
    """a fine_ring_on task: does each ring thread onto the post, and how far down does it stop.

    The same scout measurements the library search used, now on the project's own assets at their own scales -
    so a BMK cannot be written around a pair the search would have rejected. Costs about a second; the records
    are cached by (path, mtime, scale) and the library scan has usually measured them already.
    """
    from . import scout
    out = []
    b = t.get("bind") or {}
    post, rings = b.get("post"), list(b.get("objs") or [])
    if not post or not rings:
        return ["fine_ring_on: bind needs post and objs"]
    clear = float(b.get("clear_m") or scout.RING_CLEAR_M)
    try:
        P = scout.get(A[post]["path"], A[post]["scale"])
    except Exception as ex:  # noqa: BLE001
        return [f"{post}: {type(ex).__name__}: {ex}"]
    pp = scout.phys(P)
    for why in scout.role_post(P):
        out.append(f"{post}: {why}")
    if pp is None:
        return out + [f"{post}: no radial profile"]
    out.append(f"NOTE {post}: {pp['h']*100:.1f} cm tall, base {pp['base_r']*200:.1f} cm, "
               f"widest {pp['outer_max']*200:.1f} cm")
    floor = 0.0
    for aid in rings:
        try:
            R = scout.get(A[aid]["path"], A[aid]["scale"])
        except Exception as ex:  # noqa: BLE001
            out.append(f"{aid}: {type(ex).__name__}: {ex}")
            continue
        for why in scout.role_ring(R):
            out.append(f"{aid}: {why}")
        pr = scout.phys(R)
        if pr is None:
            continue
        st = scout.seat_profiles(pr, pp, clear, floor_dz=floor)
        if st is None:
            out.append(f"{aid}: its {pr['hole_r']*200:.1f} cm hole never clears the {post}'s "
                       f"{pp['outer_max']*200:.1f} cm shaft (it needs {clear*200:.1f} cm of play all the way down)")
            continue
        top = st["z_rest_m"] + pr["h"]
        if top > pp["h"]:
            out.append(f"{aid}: it would come to rest {st['z_rest_m']*100:.1f} cm up and stand "
                       f"{top*100:.1f} cm, over the {pp['h']*100:.1f} cm post - the stack is taller than the shaft")
        elif st["frac"] > scout.POST_SEAT_FRAC:
            out.append(f"{aid}: stops {st['z_rest_m']*100:.1f} cm up a {pp['h']*100:.1f} cm post "
                       f"({st['frac']*100:.0f} %) - perched on the taper, not threaded on")
        else:
            out.append(f"NOTE {aid}: hole {pr['hole_r']*200:.1f} cm, seats at {st['z_rest_m']*100:.1f} cm with "
                       f"{st['gap_m']*100:.2f} cm of play, {st['covered_m']*100:.1f} cm of shaft through it")
            # how far the hand has to come down past the top of the post to let go. The ring is held in a
            # top-down grasp, so the hand sits right above it, 6-7 cm from the axis: a long descent drags the
            # hand along the shaft. Measured 12-13 on the same ring: a 17.8 cm candle holder (descent 12.4 cm)
            # gave grasp ok, lift ok, then dropped_in_transit + post_knocked; an 11.8 cm bell (3.5 cm) dropped
            # the ring in transit; the 8.5 cm paper-towel holder (2.3 cm) passed first try.
            drop = pp["h"] - top
            if drop > RING_MAX_DROP_M:
                out.append(f"{aid}: the hand must come {drop*100:.1f} cm below the top of {post} to release it "
                           f"(over {RING_MAX_DROP_M*100:.0f} cm). A top-down grasp holds the hand 6-7 cm from the "
                           f"axis, so it scrapes the shaft on the way down: at 12.4 cm the ring was dropped and "
                           f"the post knocked over, at 2.3 cm it passed. Use a shorter post, or one whose base "
                           f"stops the ring higher")
        floor = top
    # a landing ring is a sideways knock. Measured 12-13: a shampoo bottle, base 4.5 cm under an 11.0 cm body
    # (0.41), was tipped over; the paper-towel holder, 8.0 cm under 8.5 cm (0.94), was not.
    slender = pp["base_r"] * 2 / max(pp["h"], 1e-6)
    if slender < RING_MIN_BASE_FRAC:
        out.append(f"NOTE {post}: base {pp['base_r']*200:.1f} cm under {pp['h']*100:.1f} cm of post "
                   f"(ratio {slender:.2f}, under {RING_MIN_BASE_FRAC}) - a ring landing on it may tip it over; "
                   f"0.41 was knocked down, 0.94 was not")
    return out


def _assets(p: dict) -> dict:
    out = {}
    root = os.path.expanduser("~/codes/genie_sim_assets")
    for a in p.get("assets") or []:
        path = str(a.get("path") or "").replace("{assets_root}", root)
        out[a["id"]] = {"path": path, "scale": float(a.get("scale") or 1.0),
                        "rim": a.get("rim_grasps"), "cfg": a,
                        "mass": ((a.get("provided") or {}).get("annotation") or {}).get("mass_kg")}
    return out


def check(path: str) -> List[str]:
    from . import nest
    p = yaml.safe_load(open(path))
    A = _assets(p)
    out: List[str] = []
    lim = MAX_OPEN_M - GRASP_MARGIN_M
    prof = {}
    for aid, a in A.items():
        if (a["cfg"] or {}).get("cloth"):
            continue
        if not os.path.exists(a["path"]):
            out.append(f"{aid}: {a['path']} is not on this machine")
            continue
        try:
            pr = nest.profile(a["path"])
        except Exception as ex:  # noqa: BLE001
            out.append(f"{aid}: cannot read the colliders ({type(ex).__name__}: {ex})")
            continue
        prof[aid] = (pr, a)

    for t in ((p.get("tasks") or {}).get("capability") or []):
        mode = CLOTH_MODE.get(t.get("template"))
        if mode:
            out += _cloth_check(p, A, t, mode)
            continue
        if t.get("template") == "phy_bridge":
            out += _bridge_check(p, A, t)
            continue
        if t.get("template") == "fine_hang_on":
            out += _hang_check(p, A, t)
            continue
        if t.get("template") == "fine_ring_on":
            out += _ring_check(p, A, t)
            continue
        if t.get("template") != "nest_in":
            continue
        b = t.get("bind") or {}
        chain = [b.get("container")] + list(b.get("objs") or [])
        floor = float(b.get("min_gap_m") or 0.01)
        for aid in chain:
            if aid not in prof:
                continue
            pr, a = prof[aid]
            s = a["scale"]
            dia, h = 2 * pr["rim_r"] * s, (pr["z1"] - pr["z0"]) * s
            held = aid != chain[0]          # the container is never picked up
            if held and min(dia, h) < MIN_DIM_M:
                out.append(f"{aid}: {dia*100:.1f} x {h*100:.1f} cm at scale {s} - under {MIN_DIM_M*100:.0f} cm, "
                           f"too small for the jaws to take off a table")
            if held and a["mass"] is not None and float(a["mass"]) < MIN_MASS_KG:
                out.append(f"{aid}: {float(a['mass'])*1000:.0f} g - under {MIN_MASS_KG*1000:.0f} g, the jaws will "
                           f"push it rather than close on it")
            if not held:
                continue
            wants_body = bool((a["rim"] or {}).get("body")) if isinstance(a["rim"], dict) else False
            body_ok = dia <= lim
            wall = 0.0
            try:
                rg = nest.rim_grasps(a["path"], n=12)
                wall = max([g["width_m"] for g in rg] or [0.0]) * s
            except Exception:  # noqa: BLE001
                pass
            if wants_body and not body_ok:
                # worth saying, not a verdict: ST-1 L3's small bowl asks for a body grasp at 7.2 cm, falls back to a
                # 6.6 mm rim pinch, and passes. What kills a layout is the pair below: too wide AND too thin.
                out.append(f"NOTE {aid}: asks for a body grasp but is {dia*100:.1f} cm across; the jaws take "
                           f"{lim*100:.1f} cm, so s1_annotate will fall back to a {wall*1000:.1f} mm rim pinch")
            if not body_ok and wall < nest.MIN_PINCH_W_M * s:
                out.append(f"{aid}: {dia*100:.1f} cm across (too wide to take whole) and its rim is "
                           f"{wall*1000:.1f} mm (too thin to pinch) - nothing can pick it up")
            elif not body_ok:
                m = a["mass"]
                risk = f", and at {float(m)*1000:.0f} g closing on the rim tends to shove it" if m and float(m) < PUSH_RISK_KG else ""
                out.append(f"NOTE {aid}: rim pinch only ({dia*100:.1f} cm across, wall {wall*1000:.1f} mm){risk}; "
                           f"s1b decides whether it holds")
        for par, ch in zip(chain, chain[1:]):
            if par not in prof or ch not in prof:
                continue
            try:
                r = nest.rest_offset(prof[par][0] and A[par]["path"], A[ch]["path"],
                                     child_scale=A[ch]["scale"] / max(A[par]["scale"], 1e-9))
            except Exception as ex:  # noqa: BLE001
                out.append(f"{ch} in {par}: {type(ex).__name__}: {ex}")
                continue
            if r is None:
                out.append(f"{ch} does not enter {par} at all")
            elif r["min_gap_m"] < floor:
                out.append(f"{ch} clears {par} by {r['min_gap_m']*100:.2f} cm, under the {floor*100:.1f} cm asked for")
            else:
                out.append(f"NOTE {ch} clears {par} by {r['min_gap_m']*100:.2f} cm")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("bmkgen preflight")
    ap.add_argument("projects", nargs="+")
    a = ap.parse_args(argv)
    bad = 0
    for path in a.projects:
        print(f"== {os.path.basename(path)}")
        lines = check(path)
        for ln in lines:
            print("   " + ln)
            bad += not ln.startswith("NOTE")
        if not lines:
            print("   nothing to check (no nest_in, phy_bridge, fine_ring_on, fine_hang_on or dfm_cloth task)")
    print(f"\n{bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
