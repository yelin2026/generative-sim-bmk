"""s5 samplers for the Unitree G1 (robot.preset g1) of the store pick / place capability templates.

The G2 samplers (cap_tasks._s_pick_cart / _s_cart_place / _s_place_on) pick stances from the G2 inverse reachability
map (IRM), which the G1 has not. The G1 reference solution (bmkgen/oracle_server_g1.py, after the K03 drink pick of
evaluate_sim_bmk tools/g1/cart_push_policy.py) grasps an item with a level palm (side grasp) or fingers down (top
grasp) when the item is ~0.30-0.40 m ahead of the pelvis and 0.06-0.18 m to the right (right arm), squatting
(runner action base_height) when the item is low. So these samplers place the item relative to a stance that
s5_layout.Sampler.stance gives for the surface (G1 reach zone): item at pelvis (ITEM_X, ITEM_Y); the place spot the
same way relative to the place stance; a cart parked beside the grasp stance and a second stance facing the basket.
s5's G1 plan check (robots/g1_reach.check, the oracle's own IK) then accepts or rejects the layout.

Templates: place_on (GRS-1), place_slot (PLC-2), shelf_to_cart (GRS-2 / GRS-3), cart_to_surface (PLC-1 / PLC-3).

The Galaxea R1 Pro (robot.preset r1pro) uses the same samplers with its own stance geometry (GEOM["r1pro"]: wider
chassis, base origin 0.25 m behind the chassis front, longer arm + torso lean; s5's plan check robots/r1pro_reach).
"""
from __future__ import annotations

import math

ITEM_X = (0.33, 0.42)          # item ahead of the pelvis (K03 DRINK_AHEAD 0.40)
EDGE_MIN_M = 0.27              # pelvis to the surface edge: the feet / the carried item stopped the robot 0.14 m short
                               # of a stance 0.21 m from a counter (12-07 GRS-1 L0), K03 COUNTER_MIN 0.32 to the drink
ITEM_Y = (-0.18, -0.06)        # item right of the pelvis (K03 RIGHT_SHIFT 0.12: right shoulder in front of it)
DROP_ABOVE_RIM_M = 0.20        # into the cart: held item origin this far above the basket rim (K03 drops from ~15 cm)
CART_ITEM_X = (0.33, 0.42)     # basket drop point ahead of the pelvis at the cart stance
BASKET_X = (0.24, 0.32)        # cart_to_surface: item in the basket ahead of the pelvis (top grasp, squatting)
TRIES = 40

# stance geometry per robot kind (robot.kind): the module constants above are the G1 values
GEOM = {
    "g1": {"ITEM_X": ITEM_X, "EDGE_MIN_M": EDGE_MIN_M, "EDGE_MAX_M": None, "ITEM_Y": ITEM_Y,
           "DROP_ABOVE_RIM_M": DROP_ABOVE_RIM_M, "CART_ITEM_X": CART_ITEM_X, "CART_SIDE_GAP_M": 0.07, "CART_WALL_M": 0.012},
    # R1 Pro: chassis front 0.25 m ahead of base_link, right shoulder at (-0.08, -0.17) with the torso upright; the
    # torso leans / lowers the shoulder ~0.3 m forward. Base 0.30-0.45 m from the edge, item 0.42-0.66 m ahead of
    # base_link (0.1-0.3 m into the surface), 0.05-0.30 m right; r1pro_reach.check decides
    "r1pro": {"ITEM_X": (0.42, 0.66), "EDGE_MIN_M": 0.29, "EDGE_MAX_M": 0.46, "ITEM_Y": (-0.30, -0.05),
              "DROP_ABOVE_RIM_M": 0.15, "CART_ITEM_X": (0.42, 0.66), "CART_SIDE_GAP_M": 0.10, "CART_WALL_M": 0.012},
}


def geom(S) -> dict:
    return GEOM.get((S.w.ctx.p.robot or {}).get("kind") or "g1", GEOM["g1"])


def _kind(S) -> str:
    return (S.w.ctx.p.robot or {}).get("kind") or "g1"


def _S5():
    from ..stages import s5_layout as S5
    return S5


def _np():
    import numpy as np
    return np


def _ahead(st, x, y):
    c, s = math.cos(st[2]), math.sin(st[2])
    return (st[0] + c * x - s * y, st[1] + s * x + c * y)


def item_at_stance(S, surf, aid, removed, xr=None, yr=None, taken=()):
    """(stance, xy) with the item at pelvis (x, y) in xr x yr, on the free part of surf"""
    S5 = _S5()
    w = S.w
    G = geom(S)
    xr, yr = xr or G["ITEM_X"], yr or G["ITEM_Y"]
    a = w.asset(aid)
    reg = w.free_region(surf, removed).buffer(-(a.radius + S5.rules.PLACE_EDGE_MARGIN_M))
    for q, rq in taken:
        reg = reg.difference(S5._pt(q).buffer(a.radius + rq + S5.rules.OBJECT_GAP_M))
    for _ in range(TRIES):
        st = S.stance(surf, need_area=0.002, removed=removed, radius=a.radius)
        from shapely.geometry import Polygon
        de = S5._pt(st[:2]).distance(Polygon(surf.polygon))
        if de < G["EDGE_MIN_M"] or (G["EDGE_MAX_M"] is not None and de > G["EDGE_MAX_M"]):
            continue
        for _ in range(12):
            p = _ahead(st, float(S.rng.uniform(*xr)), float(S.rng.uniform(*yr)))
            if reg.contains(S5._pt(p)):
                return st, p
    raise S5.SampleError(f"no stance on {surf.name} with a free spot for {aid} in front of the right arm")


def _item(S, surf, aid, p):
    S5 = _S5()
    a = S.w.asset(aid)
    z = S.w.plane_z(surf, p) - a.lo[2] + 0.002
    return S5.Placement(S.uprim(aid), aid, (round(p[0], 4), round(p[1], 4), round(z, 4)),
                        round(float(S.rng.uniform(-180, 180)), 2), surf.name)


def _grasp_tg(S, pl):
    from .. import cap_tasks as C
    return C._grasp_tg(S, pl)


def s_place_on(S, tp):
    """item on src in front of the grasp stance; goal spot on dst in front of the place stance; start on an aisle
    point before the grasp stance"""
    S5 = _S5()
    w, b = S.w, S.b
    src, dst = S.surf("src"), S.surf("dst")
    aid = b["obj"]
    a = w.asset(aid)
    removed = w.scene_prims_of(aid)
    st1, p = item_at_stance(S, src, aid, removed)
    pl = _item(S, src, aid, p)
    taken = [(p, a.radius)] if dst.name == src.name else []
    for _ in range(TRIES):
        st2, g = item_at_stance(S, dst, aid, removed, taken=taken)
        if dst.name != src.name or math.hypot(g[0] - p[0], g[1] - p[1]) > 0.30:
            break
    else:
        raise S5.SampleError("no goal spot away from the item")
    gz = w.plane_z(dst, g)
    sites = [{"stance": S5._st(st1), "targets": [_grasp_tg(S, pl)]},
             {"stance": S5._st(st2), "targets": [{"kind": "place", "obj": None, "xyz": [g[0], g[1], gz - a.lo[2] + 0.01],
                                                  "approach": "top"}]}]
    geo = {"goal_polygon": dst.polygon, "goal_top_z": dst.top_z, "goal_xy": [round(g[0], 4), round(g[1], 4)],
           "furniture": [src.polygon] + ([dst.polygon] if dst.name != src.name else [])}
    L = S._layout(S.start_for(st1[:2]), [pl], sites, geo, removed=removed, primary=pl.xyz[:2])
    L.params["card_objs"] = {"obj": pl.prim}
    L.params["stance_source"] = _kind(S)
    return L


def s_place_slot(S, tp):
    """place_on + bind.neighbors on both sides of the goal spot along the place stance's lateral axis"""
    from .. import cap_tasks as C
    S5 = _S5()
    np = _np()
    w, b = S.w, S.b
    L = s_place_on(S, tp)
    dst = S.surf("dst")
    g = np.asarray(L.params["geo"]["goal_xy"], float)
    yaw = math.radians(L.params["sites"][-1]["stance"][2])
    lat = np.array([-math.sin(yaw), math.cos(yaw)])
    ra = w.asset(b["obj"]).radius
    reg = w.free_region(dst, L.params.get("moved_scene_objects") or [])
    out = []
    for k, (nid, side) in enumerate(zip(b["neighbors"], (1.0, -1.0))):
        a = w.asset(nid)
        q = g + side * (ra + C.SLOT_GAP_M + a.radius) * lat
        if not reg.buffer(-(a.radius + 0.01)).contains(S5._pt(q)):
            raise S5.SampleError(f"no room for neighbour {nid} beside the slot on {dst.name}")
        z = w.plane_z(dst, q) - a.lo[2] + 0.002
        out.append(S5.Placement(S.uprim(nid), nid, (round(float(q[0]), 4), round(float(q[1]), 4), round(float(z), 4)),
                                round(float(S.rng.uniform(-180, 180)), 2), dst.name))
    L.placements = list(L.placements) + out
    L.params["card_objs"].update({f"n{k}": p.prim for k, p in enumerate(out, 1)})
    return L


def _cart_stance(S, fl, cid, q_local, grid, near_xy):
    """a stance facing the basket point q_local (cart frame) with it at pelvis (CART_ITEM_X, ITEM_Y), clear of the
    scene and the cart, closest to near_xy; None if none"""
    S5 = _S5()
    np = _np()
    w = S.w
    yaw_c = math.radians(fl["yaw_deg"])
    wq = np.asarray(fl["xy"], float) + S5._rot(yaw_c) @ np.asarray(q_local[:2], float)
    best = None
    G = geom(S)
    for _ in range(60):
        th = float(S.rng.uniform(-math.pi, math.pi))
        x, y = float(S.rng.uniform(*G["CART_ITEM_X"])), float(S.rng.uniform(*G["ITEM_Y"]))
        c, s = math.cos(th), math.sin(th)
        st = (wq[0] - (c * x - s * y), wq[1] - (s * x + c * y), th)
        if grid.rect_clearance(st[:2], th, w.fp) < S5.rules.ROBOT_START_CLEARANCE_M + 0.02 or not w.on_main(st[:2]):
            continue
        d = math.hypot(st[0] - near_xy[0], st[1] - near_xy[1])
        if best is None or d < best[0]:
            best = (d, st)
    return None if best is None else best[1]


def s_pick_cart(S, tp):
    """GRS shelf -> cart: item on the src layer in front of the grasp stance, the cart parked beside that stance, a
    second stance facing the basket (turn / step, <= CART_TURN_MAX_M away); the item is dropped from DROP_ABOVE_RIM_M
    above the rim (K03)"""
    from .. import cap_tasks as C
    S5 = _S5()
    np = _np()
    w, b = S.w, S.b
    src = S.surf("src")
    aid = (b.get("objs") or [b.get("obj")])[0]
    cid = b["container"]
    ca = w.asset(cid)
    removed = sum((w.scene_prims_of(x) for x in set([aid, cid])), [])
    err = None
    for _ in range(TRIES):
        try:
            st, p = item_at_stance(S, src, aid, removed)
            pl = _item(S, src, aid, p)
            fl, cz = C._park_cart(S, st, cid, side_any=True)
            grid = C._cart_grid(S, fl)
            q, wq, lo, hi = C._cart_spot(S, ca, fl, None, w.asset(aid).radius)
            st2 = _cart_stance(S, fl, cid, q, grid, st[:2])
            if st2 is None or math.hypot(st2[0] - st[0], st2[1] - st[1]) > C.CART_TURN_MAX_M:
                raise S5.SampleError("no stance facing the basket near the grasp stance")
            break
        except S5.SampleError as e:
            err = e
    else:
        raise err
    cprim = S.uprim(cid)
    drop = {"kind": "drop", "obj": cprim, "local": [float(q[0]), float(q[1]), float(hi[2]) + geom(S)["DROP_ABOVE_RIM_M"]],
            "approach": "top"}
    geo = C._common_geo(S, src, st, cprim, ca)
    sites = [{"stance": S5._st(st), "targets": [_grasp_tg(S, pl)]}, {"stance": S5._st(st2), "targets": [drop]}]
    L = S._layout(S.start_for(st[:2], grid=grid), [pl], sites, geo, floor={cprim: fl}, removed=removed, primary=pl.xyz[:2])
    L.params["targets"] = {"container": [round(float(wq[0]), 4), round(float(wq[1]), 4), round(float(cz + hi[2]), 4)]}
    L.params["card_objs"] = {"container": cprim, "d1": pl.prim}
    L.params["stance_source"] = _kind(S)
    L.params["diverse_xy"] = list(fl["xy"])
    geo["n_inside_end"] = 1
    return L


CART_SIDE_GAP_M = 0.07         # robot footprint to the cart side it faces
CART_WALL_M = 0.012            # item to the basket wall next to the robot


def s_cart_place(S, tp):
    """PLC cart -> surface: goal spot on dst in front of the place stance, the cart parked beside it; the grasp stance
    faces a long side of the cart CART_SIDE_GAP_M from it, the item stands in the basket against that wall (pelvis
    ~0.30 m to the item: top grasp, squatting, the arm over the rim). bind.lie is not supported on the G1 (no in-hand
    turn): the item stands"""
    from .. import cap_tasks as C
    S5 = _S5()
    np = _np()
    w, b = S.w, S.b
    dst = S.surf("dst")
    aid, cid = b["obj"], b["container"]
    a, ca = w.asset(aid), w.asset(cid)
    removed = sum((w.scene_prims_of(x) for x in set([aid, cid])), [])
    inner = ca.container_inner or {"lo": list(ca.lo), "hi": list(ca.hi)}
    ilo, ihi = np.asarray(inner["lo"], float), np.asarray(inner["hi"], float)
    half_out = max(abs(float(ca.lo[1])), abs(float(ca.hi[1])))
    G = geom(S)
    err = None
    for _ in range(TRIES):
        try:
            st2, g = item_at_stance(S, dst, aid, removed)
            fl, cz = C._park_cart(S, st2, cid, side_any=True)
            grid = C._cart_grid(S, fl)
            yaw_c = math.radians(fl["yaw_deg"])
            R = S5._rot(yaw_c)
            cxy = np.asarray(fl["xy"], float)
            st1 = q = None
            why = {"cart": 0, "scene": 0, "off_main": 0, "far": 0}       # rejection reasons (s5 report)
            for _ in range(60):
                side = 1.0 if S.rng.random() < 0.5 else -1.0                    # which long side the robot faces
                qx = float(S.rng.uniform(ilo[0] + a.radius + 0.03, ihi[0] - a.radius - 0.03))
                qy = side * (min(abs(ilo[1]), abs(ihi[1])) - a.radius - G["CART_WALL_M"])
                wq = cxy + R @ [qx, qy]
                th = yaw_c + (-math.pi / 2 if side > 0 else math.pi / 2)        # facing the cart across its width
                yb = float(S.rng.uniform(*G["ITEM_Y"]))                         # item right of the pelvis
                dist_out = half_out + w.fp.front + G["CART_SIDE_GAP_M"]          # pelvis to the cart centre line
                pel_c = np.array([qx, side * dist_out]) - (R.T @ S5._rot(th) @ [0.0, yb])[:2] * 0
                c_, s_ = math.cos(th), math.sin(th)
                # pelvis: on the line side*dist_out (cart frame), shifted along the cart so the item is yb to its side
                lat_world = np.array([-s_, c_])                                  # pelvis left axis (world)
                base = cxy + R @ [qx, side * dist_out]
                pel = base - yb * lat_world
                cand = (float(pel[0]), float(pel[1]), th)
                clr = grid.rect_clearance(cand[:2], th, w.fp)
                if clr < S5.rules.ROBOT_START_CLEARANCE_M or not w.on_main(cand[:2]):
                    if clr >= S5.rules.ROBOT_START_CLEARANCE_M:
                        why["off_main"] += 1
                    else:                   # nearest obstacle the cart (only in the cart grid) or the scene
                        why["cart" if clr < w.grid.rect_clearance(cand[:2], th, w.fp) - 1e-6 else "scene"] += 1
                    continue
                if math.hypot(cand[0] - st2[0], cand[1] - st2[1]) > C.CART_TURN_MAX_M:
                    why["far"] += 1
                    continue
                st1, q = cand, (qx, qy, wq)
                break
            if st1 is None:
                raise S5.SampleError("no grasp stance facing the cart side near the place stance "
                                     f"({max(why, key=why.get)})")
            break
        except S5.SampleError as e:
            err = e
    else:
        raise err
    qx, qy, wq = q
    cprim = S.uprim(cid)
    zi = float(fl["z"]) + float(ilo[2]) - float(a.lo[2]) + 0.005
    item = S5.Placement(S.uprim(aid), aid, (round(float(wq[0]), 4), round(float(wq[1]), 4), round(zi, 4)),
                        round(float(S.rng.uniform(-180, 180)), 2), cprim)
    gz = w.plane_z(dst, g)
    tg_g = {"kind": "grasp", "obj": item.prim, "local": [0, 0, 0], "approach": "top"}
    tg_p = {"kind": "place", "obj": None, "xyz": [float(g[0]), float(g[1]), float(gz - a.lo[2] + 0.01)], "approach": "top"}
    geo = {"goal_polygon": dst.polygon, "goal_top_z": dst.top_z, "goal_xy": [round(float(g[0]), 4), round(float(g[1]), 4)],
           "furniture": [dst.polygon]}
    sites = [{"stance": S5._st(st1), "targets": [tg_g]}, {"stance": S5._st(st2), "targets": [tg_p]}]
    L = S._layout(S.start_for(st1[:2], grid=grid), [item], sites, geo, floor={cprim: fl}, removed=removed, primary=item.xyz[:2])
    L.params["stance_source"] = _kind(S)
    L.params["card_objs"] = {"obj": item.prim}
    L.params["diverse_xy"] = list(fl["xy"])
    return L


SAMPLERS = {"place_on": s_place_on, "place_slot": s_place_slot, "pick_cart": s_pick_cart, "cart_place": s_cart_place}
