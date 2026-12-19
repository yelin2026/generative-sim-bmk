"""Emit genie_sim (G2 mobile, free_base) task artifacts for one Layout of a TaskSpec.

Generalizes evaluate_sim_bmk tools/kosmo/g2m/build_*.py. Per layout i of task T (name N = bmkgen_<project>_<T>_l<i>):
  GS/config/N.yaml                                     app.physics_step, benchmark{task_name N, platform, sub_task_name N}
  GS/benchmark/config/eval_tasks/N.json                robot{arm, free_base, robot_cfg, robot_init_pose}, scene{scene_usd,
                                                       scene_info_dir}, stages, generalization.init_base, recording_setting
  GS/benchmark/config/llm_task/N/0/scene.usda          foreground objects /World/Objects/<Name> (payload + pose, PhysX contact
                                                       report pre-applied, physics overrides CopySpec'd in when the project
                                                       names an overrides layer: scene.physics_overrides)
                                   scene_info.json, problems.json (ActionSetWaitAny genie checkers + final StepOut = t_max*hz),
                                   instructions.json
  GS/benchmark/config/robot_init_states.py             one block `# >>> bmkgen <project>` .. `# <<< bmkgen <project>` (replaced)
  <out>/manifest_g2m.json                              per layout {task, spec, platform, bindings, robot, route, plan, ...}
  <out>/contract.yaml                                  bmk asset contract: <Name> -> /Workspace/Objects/<Name>
  <out>/genie_files.json                               every genie_sim file written (host paths; frozen by s11)
GS = <external.genie_sim>/source/geniesim_benchmark/src/geniesim_benchmark. Only bmkgen_* files + the marked block are written.

Layout.params keys consumed here and by primitives.build_plan (written by s5):
  stances : {site: [x, y, yaw_deg]}   operating base pose per binding key (src, dst, shelf, art, cart, container)
  paths   : {site: [[x, y, yaw], ...]} base waypoints from the previous stance to this site's stance (ends at it)
  targets : {site: [x, y, z]}          place point for place/place_in (object origin xy; z = support top)
  bindings: {...}                      per-layout override of TaskSpec.bindings (e.g. a different goal surface)
Pieces missing from a layout fall back to: first stance = Layout.stance_xy/yaw or the start pose, straight paths,
target = centroid of the goal surface's free polygon.
"""
from __future__ import annotations

import ast
import builtins
import json
import os
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import rules
from .schema import AssetMeta, Layout, Placement, RobotCard, SceneMeta, TaskSpec

# G2 crsB 90d defaults (used when neither the project robot section nor the robot card says otherwise)
G2_DEFAULTS = {
    "platform": "g2_crsb_90d", "robot_cfg": "G2_crsB_90d_wbc.json", "robot_key": "G2_crsB_90d", "ik_cfg": "G2_crsB_90d",
    "robot_id": "G2", "arm": "right", "control_hz": 30.0, "physics_step": 60,
    "camera_list": ["/genie/head_link3/head_front_Camera", "/genie/gripper_l_camera_link/Left_Camera",
                    "/genie/gripper_r_camera_link/Right_Camera"],
    # waist / head = OPEN_THE_DOOR_G2_90D_STATES, arms tucked (KOSMO_G2M_ORANGE_STATES): base for every G2m task so far.
    # Left (idle) arm tucked closer (2026-11-26): the orange posture [2.328, -1.647, -2.401, -2.299, -0.222, -0.801,
    # 0.001] held its wrist / gripper 0.42-0.46 m out to the left (outside the 0.318 m base half width; cola L1 hit a
    # bar counter); now the right arm's posture in the y = +0.22 plane (elbow 0.222 > ELBOW_ABS_Y_MIN 0.17, gripper
    # 0.37 m ahead, fingers forward-up), found by FK search. The right (planning) arm keeps the hand-made posture.
    "init_state": {"body_state": [-0.6981123166979405, 1.3523379066598955, -0.6, 0, 0],
                   "head_state": [0, 0, 0.34921301919614245],
                   "init_arm": [2.326, -1.633, -1.51, -2.298, -0.147, -0.802, -0.16,
                                -2.328, -1.447, 1.601, -2.299, 0.222, -0.801, -0.001],
                   "init_hand": [0.0, 0.0]},
}
SITE_KEYS = ("src", "shelf", "art", "cart", "container", "dst")


# ----------------------------------------------------------------------------- names / paths
def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", s).strip("_")


def task_name(project: str, task_id: str, i: int) -> str:
    return f"bmkgen_{slug(project)}_{slug(task_id)}_l{i}"


def gs_root(project) -> Path:
    return Path(project.external["genie_sim"]) / "source/geniesim_benchmark/src/geniesim_benchmark"


def robot_cfg(project, card: Optional[RobotCard]) -> dict:
    """G2 defaults <- robot card control section <- project robot section"""
    c = dict(G2_DEFAULTS)
    init = dict(G2_DEFAULTS["init_state"])
    for src in ((card.control or {}) if card is not None else {}, project.robot or {}):
        c.update({k: v for k, v in src.items() if k in G2_DEFAULTS and k != "init_state"})
    # start posture: the card's (genie's generic G2 state) leaves the wrist roll at its limit while carrying in most
    # real layouts (offline IK, 2026-11-26); the hand-made G2m posture (waist = open_the_door, arms tucked) solves them.
    # Only an explicit project robot.init_state overrides it.
    init.update({k: v for k, v in ((project.robot or {}).get("init_state") or {}).items() if k in init})
    c["init_state"] = init
    # POSTURE tasks: plan with init_state (e.g. crouched) but spawn the robot with this waist; the reference solution
    # first moves the waist to init_state.body_state (primitives.expand 'waist' step)
    sb = (project.robot or {}).get("spawn_body_state")
    if sb:
        c["spawn_body_state"] = [float(v) for v in sb]
    # human-like posture filter of the planner (bmkgen/posture.py): false = off, dict = threshold overrides
    if (project.robot or {}).get("posture") is not None:
        c["posture"] = (project.robot or {})["posture"]
    from . import dexhand                # end effector (gripper default | sharpa ...): plans carry it (primitives)
    h = dexhand.name_of(project.robot)
    if h != "gripper":
        c["hand"] = h
    return c


def obj_name(prim: str) -> str:
    return prim.rstrip("/").split("/")[-1]


def layout_index(layout: Layout) -> int:
    m = re.match(r"L(\d+)", layout.name)
    return int(m.group(1)) if m else 0


def yaw_quat(deg: float) -> List[float]:
    h = math.radians(deg) / 2
    return [round(math.cos(h), 6), 0.0, 0.0, round(math.sin(h), 6)]


# ----------------------------------------------------------------------------- geometry for bindings
def task_bindings(task: TaskSpec, layout: Layout) -> dict:
    b = {**task.bindings, **(layout.params.get("bindings") or {})}
    swap = (layout.params.get("asset_variant") or {}).get("swap") or {}
    if swap:                            # s5 asset_variant_layouts: the bound asset ids follow the swapped placements
        def _sw(v):
            if isinstance(v, str):
                return swap.get(v, v)
            if isinstance(v, list):
                return [_sw(x) for x in v]
            return v
        b = {k: _sw(v) for k, v in b.items()}
    return b


def surface(scene: SceneMeta, name: str):
    for s in scene.surfaces:
        if s.name == name:
            return s
    raise KeyError(f"surface {name!r} not in scene_meta")


def centroid(poly) -> List[float]:
    xs, ys = zip(*poly)
    return [sum(xs) / len(xs), sum(ys) / len(ys)]


def placement_for(layout: Layout, asset_id: str, k: int = 0):
    ps = [p for p in layout.placements if p.asset_id == asset_id]
    if len(ps) <= k:
        raise KeyError(f"layout {layout.name}: no placement #{k} of asset {asset_id}")
    return ps[k]


def site_target(layout: Layout, scene: SceneMeta, b: dict, site: str) -> List[float]:
    t = (layout.params.get("targets") or {}).get(site) or (layout.params.get("_nav") or {}).get("targets", {}).get(site)
    if t is not None:
        return [float(v) for v in t]
    s = surface(scene, b[site])
    return centroid(s.free_polygon or s.polygon) + [s.top_z]


def _rdp(pts, eps=0.05):
    """Ramer-Douglas-Peucker on xy points (s5 legs are 5 cm grid paths)"""
    if len(pts) < 3:
        return list(pts)
    (x0, y0), (x1, y1) = pts[0], pts[-1]
    L = math.hypot(x1 - x0, y1 - y0) or 1e-9
    d = [abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0)) / L for x, y in pts[1:-1]]
    i = max(range(len(d)), key=d.__getitem__)
    if d[i] <= eps:
        return [pts[0], pts[-1]]
    return _rdp(pts[:i + 2], eps)[:-1] + _rdp(pts[i + 1:], eps)


YAW_MODES = ("blend", "turn_first", "follow", "turn_last")
PUSH_WP_M, PUSH_LOOK_M = 0.3, 0.6          # _leg_path "push": waypoint spacing / heading look-ahead (= s5 _sweep look)


def push_heading(xy, look=PUSH_LOOK_M) -> Optional[float]:
    """heading (rad) from the first point of a path to the point `look` m along it (None for a path shorter than 5 cm)"""
    acc, prev = 0.0, xy[0]
    for p in xy[1:]:
        d = math.dist(prev, p)
        if acc + d >= look:
            f = (look - acc) / max(d, 1e-9)
            p = (prev[0] + (p[0] - prev[0]) * f, prev[1] + (p[1] - prev[1]) * f)
            break
        acc, prev = acc + d, p
    q = p if len(xy) > 1 else xy[0]
    if math.dist(xy[0], q) < 0.05:
        return None
    return math.atan2(q[1] - xy[0][1], q[0] - xy[0][0])


def _leg_path(xy, yaw0, stance, mode="blend"):
    """grid path -> [[x, y, yaw]] waypoints. Yaw profile (s5 picks the first one whose drive envelope clears the
    scene, nav leg "yaw_mode"):
      blend      yaw turns from yaw0 to the stance yaw along the path length (concurrent translation + rotation)
      turn_first turn in place to the stance yaw at the start, then translate
      follow     base axes aligned with each straight segment (the multiple of 90 deg nearest to the current yaw: the
                 swerve base drives sideways as well), turning in place at the corners and at the stance
      turn_last  translate at yaw0, turn in place at the stance
      push       cart push legs: waypoints every PUSH_WP_M, each facing the path point PUSH_LOOK_M ahead - the heading
                 s5's cart sweep (s5_layout._sweep) checked; 12-01 cap cart L1: the blend profile crabbed the cart ~50 deg
                 off that heading and its corner rode onto a booth edge the sweep had cleared"""
    pts = []
    for p in list(xy) + [stance[:2]]:
        if not pts or math.dist(pts[-1], p) > 1e-3:
            pts.append([float(p[0]), float(p[1])])
    pts = _rdp(pts)
    if len(pts) < 2:
        return [[float(stance[0]), float(stance[1]), float(stance[2])]]
    wrap = lambda a: (a + 180.0) % 360.0 - 180.0
    out = []
    if mode == "blend":
        seg = [math.dist(a, b) for a, b in zip(pts[:-1], pts[1:])]
        tot = sum(seg) or 1.0
        dy = wrap(stance[2] - yaw0)
        acc = 0.0
        for k, p in enumerate(pts[1:]):
            acc += seg[k]
            out.append([round(p[0], 4), round(p[1], 4), round(yaw0 + dy * acc / tot, 2)])
    elif mode in ("turn_first", "turn_last"):
        y = yaw0 + wrap(stance[2] - yaw0) if mode == "turn_first" else yaw0
        if mode == "turn_first":
            out.append([round(pts[0][0], 4), round(pts[0][1], 4), round(y, 2)])
        out += [[round(p[0], 4), round(p[1], 4), round(y, 2)] for p in pts[1:]]
    elif mode == "push":
        P = [tuple(p) for p in pts]
        cum = [0.0]
        for a, b in zip(P[:-1], P[1:]):
            cum.append(cum[-1] + math.dist(a, b))
        tot = cum[-1]

        def at(sv):
            sv = min(max(sv, 0.0), tot)
            k = max(i for i in range(len(cum)) if cum[i] <= sv) if sv < tot else len(cum) - 2
            k = min(k, len(P) - 2)
            f = (sv - cum[k]) / max(cum[k + 1] - cum[k], 1e-9)
            return (P[k][0] + (P[k + 1][0] - P[k][0]) * f, P[k][1] + (P[k + 1][1] - P[k][1]) * f)
        y = yaw0
        sv = PUSH_WP_M
        while sv < tot - 1e-6:
            p, q = at(sv), at(sv + PUSH_LOOK_M)
            if math.dist(p, q) > 0.05:
                y = y + wrap(math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])) - y)
            out.append([round(p[0], 4), round(p[1], 4), round(y, 2)])
            sv += PUSH_WP_M
    elif mode == "follow":
        y = yaw0
        for a, b in zip(pts[:-1], pts[1:]):
            h = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
            y = y + min((wrap(h + o - y) for o in (0.0, 90.0, 180.0, 270.0)), key=abs)
            out += [[round(a[0], 4), round(a[1], 4), round(y, 2)], [round(b[0], 4), round(b[1], 4), round(y, 2)]]
    else:
        raise ValueError(f"unknown yaw mode {mode!r}")
    fin = [float(stance[0]), float(stance[1]), float(stance[2])]
    if mode == "blend":
        out[-1] = fin                                 # as before: the last grid point is the stance
        return out
    ded = []                                          # drop no-op waypoints (keeps the turns in place)
    for w in out + [fin]:
        if ded and math.dist(ded[-1][:2], w[:2]) < 1e-3 and abs(wrap(ded[-1][2] - w[2])) < 0.5:
            ded[-1] = w
            continue
        ded.append(w)
    return ded


def layout_nav(task: TaskSpec, layout: Layout) -> dict:
    """stances / paths / targets / handle per site key, from either the explicit keys (fixture) or s5's
    params.sites + checks.nav.detail.legs (site i is reached by leg i, leg 0 starts at the robot start)"""
    from .primitives import expand_skills
    P = layout.params or {}
    if "stances" in P or "sites" not in P:
        return {"stances": P.get("stances") or {}, "paths": P.get("paths") or {}, "targets": P.get("targets") or {},
                "handle": P.get("handle") or {}}
    b = task_bindings(task, layout)
    sites = P["sites"]
    legs = ((layout.checks.get("nav") or {}).get("detail") or {}).get("legs") or []
    keys = [a[0] for p, a in expand_skills(task.skills, b) if p in ("navigate", "push_to")]
    start = [layout.robot_xy[0], layout.robot_xy[1], layout.robot_yaw_deg]
    nav = {"stances": {}, "paths": {}, "targets": {}, "handle": {}, "site_keys": []}
    if task.template in ("push_then_load", "bim_cart_push"):   # navigate(cart) = the start pose (behind the cart handle)
        nav["stances"][keys[0]] = start
        keys = keys[1:] + ["load"]
    prev = start
    for i, site in enumerate(sites):
        key = keys[i] if i < len(keys) else f"site{i}"
        st = [float(v) for v in site["stance"]]
        leg = next((g for g in legs if g.get("to") == i + 1), None)
        nav["stances"][key] = st
        mode = "push" if site.get("push") else (leg or {}).get("yaw_mode", "blend")    # cart: the swept heading
        nav["paths"][key] = _leg_path((leg or {}).get("path") or [prev[:2]], prev[2], st, mode)
        nav["site_keys"].append(key)
        for t in site.get("targets") or []:
            if t["kind"] in ("place", "drop") and t.get("xyz"):
                top = (P.get("geo") or {}).get("goal_top_z")
                nav["targets"][key] = [t["xyz"][0], t["xyz"][1], top if (top is not None and t["kind"] == "place") else t["xyz"][2]]
                nav["targets"].setdefault("dst" if t["kind"] == "place" else "container", nav["targets"][key])
            elif t["kind"] == "handle":
                nav["handle"] = dict(t, stance=st)
        prev = st
    for k in keys[len(sites):]:                       # one stance serves several sites
        nav["stances"][k] = prev
        nav["paths"][k] = [prev]
    return nav


def geo_for(task: TaskSpec, layout: Layout, scene: SceneMeta, assets: Dict[str, AssetMeta]) -> dict:
    """the $geo.* values the card needs (TaskSpec.bindings["geo_keys"]), computed from scene + layout"""
    b = task_bindings(task, layout)
    keys = b.get("geo_keys") or []
    if keys == "all":                                 # capability templates: s5 computed every key the card uses
        keys = list((layout.params.get("geo") or {}).keys()) + (["fluid"] if b.get("fluid") else [])
    g: Dict[str, Any] = {"layout": layout.name}
    names = {n for n in (b.get("src"), b.get("dst"), b.get("shelf")) if isinstance(n, str)}
    furn = [[list(p) for p in surface(scene, n).polygon] for n in names if any(s.name == n for s in scene.surfaces)]
    furn += [[list(p) for p in f.footprint] for f in scene.furniture]
    pre = layout.params.get("geo") or {}
    for k in keys:
        if k in pre:                                  # s5 already computed it (same scene / layout data)
            g[k] = pre[k]
        elif k == "goal_polygon":
            g[k] = [list(p) for p in surface(scene, b["dst"]).polygon]
        elif k == "goal_top_z":
            g[k] = surface(scene, b["dst"]).top_z
        elif k == "goal_xy":
            g[k] = site_target(layout, scene, b, "dst")[:2]
        elif k == "furniture":
            g[k] = furn
        elif k == "counter_polygon":
            g[k] = [list(p) for p in surface(scene, b["src"]).polygon]
        elif k == "items_xy":
            pts = [placement_for(layout, o).xyz for o in b.get("objs", [])]
            g[k] = [sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)] if pts else [0.0, 0.0]
        elif k in ("basket_lo", "basket_hi"):
            hid = b.get("cart") or b.get("container")
            inner = (assets[hid].container_inner or {}) if hid in assets else {}
            g[k] = inner.get("lo" if k.endswith("lo") else "hi", [0, 0, 0])
        elif k in ("cart_lo", "cart_hi"):
            a = assets.get(b.get("cart"))
            sz = a.size_m if a else (0.8, 0.5, 0.9)
            sgn = -1 if k.endswith("lo") else 1
            g[k] = [sgn * sz[0] / 2, sgn * sz[1] / 2, sgn * sz[2] / 2]
        elif k == "src_polygon":
            g[k] = [list(p) for p in surface(scene, b["src"]).polygon]
        elif k == "src_top_z":
            g[k] = surface(scene, b["src"]).top_z
        elif k == "fluid":
            g[k] = fluid_geo(b, layout, assets)
        elif k == "front":
            st = (layout.params.get("stances") or {}).get("art")
            g[k] = list(st[:2]) if st else list(layout.stance_xy or layout.robot_xy)
        else:
            g[k] = None
    return g


_FLUID: Dict[str, Any] = {}


def fluid_template(fc: dict) -> dict:
    from . import fluid
    key = f"{fc['template']}|{fc.get('source_prim')}|{fc.get('liquid_prim')}"
    if key not in _FLUID:
        _FLUID[key] = fluid.load_template(fc["template"], fc.get("source_prim") or fluid.SOURCE_PRIM,
                                          fc.get("liquid_prim") or fluid.LIQUID_PRIM)
    return _FLUID[key]


def fluid_cavity(usd: str) -> dict:
    from . import fluid
    if usd not in _FLUID:
        _FLUID[usd] = fluid.cavity(usd)
    return _FLUID[usd]


def fluid_geo(b: dict, layout: Layout, assets: Dict[str, AssetMeta]) -> dict:
    """$geo.fluid of a pour layout (bmkgen/fluid.py geo_fluid): particle prim, source / receiver ids and regions"""
    from . import fluid
    fc = b.get("fluid") or {}
    tpl = fluid_template(fc)
    sid, did = b["obj"], b.get("container")         # no container: carry a filled source (cap template liq_carry)
    return fluid.geo_fluid(fc, obj_name(placement_for(layout, sid).prim),
                           obj_name(placement_for(layout, did).prim) if did else None,
                           fluid_cavity(assets[sid].usd), fluid_cavity(assets[did].usd) if did else None, tpl["count"])


def card_bindings(task: TaskSpec, layout: Layout, scene: SceneMeta, assets: Dict[str, AssetMeta]) -> dict:
    """card params -> values: object params (obj/art/cart/container/d1..dn) = contract ids (= foreground prim names)"""
    b = task_bindings(task, layout)
    out: Dict[str, Any] = {}
    for k in ("obj", "art", "cart", "container"):
        if isinstance(b.get(k), str) and any(p.asset_id == b[k] for p in layout.placements):
            out[k] = obj_name(placement_for(layout, b[k]).prim)
    seen: Dict[str, int] = {}
    for i, oid in enumerate(b.get("objs") or [], 1):
        out[f"d{i}"] = obj_name(placement_for(layout, oid, seen.get(oid, 0)).prim)
        seen[oid] = seen.get(oid, 0) + 1
    for k, prim in (layout.params.get("card_objs") or {}).items():     # capability templates: explicit roles
        out[k] = obj_name(prim)
    out["geo"] = geo_for(task, layout, scene, assets)
    return out


# ----------------------------------------------------------------------------- genie checkers (platform side)
def _box(center, size) -> str:
    return f"{center[0]:.3f},{center[1]:.3f},{center[2]:.3f}|{size[0]:.3f},{size[1]:.3f},{size[2]:.3f}"


def genie_acts(task: TaskSpec, layout: Layout, scene: SceneMeta, arm: str, en: str) -> List[tuple]:
    """(checker, step_out, instruction) chain. With BMK_CARD_END the card decides; these only feed genie's progress"""
    b = task_bindings(task, layout)
    g = f"{arm}_gripper"
    out = []
    if task.template == "pour":           # genie checkers only feed progress; the card judges the particles
        v = "/Workspace/Objects/" + obj_name(placement_for(layout, b["obj"]).prim)
        out = [({"Follow": f"{v}|[0.3,0.3,0.3]|{g}"}, 900, f"Reach the {en}."),
               ({"PickUpOnGripper": f"{v}|{g}"}, 900, f"Pick up the {en}.")]
    elif task.template in ("pick_place", "fetch_from_shelf", "open_then_pick"):
        v = "/Workspace/Objects/" + obj_name(placement_for(layout, b["obj"]).prim)
        s = surface(scene, b["dst"])
        xs, ys = zip(*s.polygon)
        gb = _box(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, s.top_z + 0.03), (max(xs) - min(xs), max(ys) - min(ys), 0.06))
        out = [({"Follow": f"{v}|[0.3,0.3,0.3]|{g}"}, 900, f"Go to the {en}."),
               ({"PickUpOnGripper": f"{v}|{g}"}, 900, f"Pick up the {en}."),
               ({"InBBox": f"{v}|{gb}"}, 3600, f"Put the {en} on the {b['dst']}.")]
    elif task.template in ("put_in_container", "push_then_load"):
        for oid in b.get("objs") or []:
            v = "/Workspace/Objects/" + obj_name(placement_for(layout, oid).prim)
            out += [({"Follow": f"{v}|[0.2,0.2,0.2]|{g}"}, 600, f"Reach the {oid}."),
                    ({"PickUpOnGripper": f"{v}|{g}"}, 600, f"Pick up the {oid}.")]
    elif (layout.params.get("card_objs") or {}):     # capability templates: card only; genie follows the first role object
        prim = next(iter(layout.params["card_objs"].values()))
        out = [({"Follow": f"/Workspace/Objects/{obj_name(prim)}|[0.4,0.4,0.4]|{g}"}, 900, f"Go to the {en}.")]
    else:   # open_articulated: genie has no generic joint checker we rely on -> card only
        v = "/Workspace/Objects/" + obj_name(placement_for(layout, b["art"]).prim) if b.get("art") else "/Workspace/Objects"
        out = [({"Follow": f"{v}|[0.4,0.4,0.4]|{g}"}, 900, "Go to the door handle.")]
    return out


# ----------------------------------------------------------------------------- writers
def _copy_physics(src, dst, name: str):
    """CopySpec /World/Objects/<name> of an overrides layer into the foreground layer; physics materials referenced under
    /World/PhysicsMaterials are copied below the object (the foreground is mounted at /Workspace, see build_cart_drinks)"""
    from pxr import Sdf
    sp = Sdf.Path(f"/World/Objects/{name}")
    if src is None or not src.GetPrimAtPath(sp):
        return False
    Sdf.CopySpec(src, sp, dst, sp)
    mats = {}

    def walk(path):
        spec = dst.GetPrimAtPath(path)
        for rel in spec.relationships:
            if rel.name == "material:binding:physics":
                tg = list(rel.targetPathList.prependedItems) + list(rel.targetPathList.explicitItems)
                new = []
                for t in tg:
                    if str(t).startswith("/World/PhysicsMaterials/"):
                        mats[t.name] = t
                        new.append(sp.AppendChild("PhysicsMaterials").AppendChild(t.name))
                    else:
                        new.append(t)
                rel.targetPathList.ClearEditsAndMakeExplicit()
                rel.targetPathList.explicitItems = new
        for c in spec.nameChildren:
            walk(c.path)
    walk(sp)
    if mats:
        m = Sdf.CreatePrimInLayer(dst, sp.AppendChild("PhysicsMaterials"))
        m.specifier, m.typeName = Sdf.SpecifierDef, "Scope"
        for n, t in mats.items():
            Sdf.CopySpec(src, t, dst, sp.AppendChild("PhysicsMaterials").AppendChild(n))
    return True


def write_scene(d: Path, objs: List[dict], overrides: Optional[str], note: str, scene_id: str,
                fluid: Optional[dict] = None) -> List[Path]:
    """objs: [{name, usd (container path), xyz, yaw, physics?}] -> scene.usda + scene_info.json in d.
    physics (s10 variants: values drawn inside the s1b ranges): mass / friction opinions on the object
    (phys_ranges.sdf_override; the solver settings come with the s1b physics.usda the payload points to)
    fluid (pour): {tpl: fluid.load_template(...), xyz, yaw} = the baked particles moved with the source container to
    its layout pose, under fluid.FLUID_ROOT (bmkgen/fluid.py)"""
    from pxr import Gf, Sdf
    d.mkdir(parents=True, exist_ok=True)
    out = d / "scene.usda"
    if out.exists():
        out.unlink()
    src = Sdf.Layer.FindOrOpen(overrides) if overrides and Path(overrides).exists() else None
    layer = Sdf.Layer.CreateNew(str(out))
    layer.defaultPrim = "World"
    layer.documentation = note
    w = Sdf.CreatePrimInLayer(layer, "/World"); w.specifier = Sdf.SpecifierDef
    o = Sdf.CreatePrimInLayer(layer, "/World/Objects"); o.specifier = Sdf.SpecifierDef
    for ob in objs:
        cloth = bool(ob.get("cloth_usd"))     # FEM towel (bmkgen/cloth.py): the deformable asset, no rigid-body extras
        if not cloth:
            _copy_physics(src, layer, ob["name"])
        spec = Sdf.CreatePrimInLayer(layer, f"/World/Objects/{ob['name']}")
        spec.specifier, spec.typeName = Sdf.SpecifierDef, "Xform"
        spec.payloadList.Prepend(Sdf.Payload(ob["cloth_usd"] if cloth else ob["usd"]))
        if not cloth:
            # contact report pre-applied: applying it when the hook starts invalidates the physics view (2026-11-24)
            spec.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysxContactReportAPI"]))
            Sdf.AttributeSpec(spec, "physxContactReport:threshold", Sdf.ValueTypeNames.Float).default = 0.0
        h = math.radians(ob["yaw"]) / 2
        r = math.radians(float(ob.get("roll") or 0.0)) / 2     # lying items (upright template): Rz(yaw) * Rx(roll)
        Sdf.AttributeSpec(spec, "xformOp:translate", Sdf.ValueTypeNames.Double3).default = Gf.Vec3d(*ob["xyz"])
        Sdf.AttributeSpec(spec, "xformOp:orient", Sdf.ValueTypeNames.Quatf).default = Gf.Quatf(
            math.cos(h) * math.cos(r), math.cos(h) * math.sin(r), math.sin(h) * math.sin(r), math.sin(h) * math.cos(r))
        Sdf.AttributeSpec(spec, "xformOp:scale", Sdf.ValueTypeNames.Float3).default = Gf.Vec3f(1, 1, 1)
        Sdf.AttributeSpec(spec, "xformOpOrder", Sdf.ValueTypeNames.TokenArray, variability=Sdf.VariabilityUniform).default = \
            ["xformOp:translate", "xformOp:orient", "xformOp:scale"]
        if ob.get("physics") and not cloth:
            from . import phys_ranges
            phys_ranges.sdf_override(layer, f"/World/Objects/{ob['name']}", ob["physics"])
        if ob.get("rigid_links"):
            _contact_reports(layer, f"/World/Objects/{ob['name']}", ob["rigid_links"])
        if ob.get("fixed_link"):
            _weld(layer, f"/World/Objects/{ob['name']}", ob)
    if fluid:
        from . import fluid as F
        F.write_fluid(layer, fluid["tpl"], f"{F.FLUID_ROOT}/liquid", F.pose_matrix(fluid["xyz"], fluid["yaw"]))
    layer.Save()
    info = {"layout": {ob["name"]: {"description": {"semantic_name": [ob["name"]]}, "keywords": [], "tags": [],
                                    "usd": ob["usd"].rstrip("/").split("/")[-2], "xyz": list(ob["xyz"]),
                                    "xyzw": [0.0, 0.0, math.sin(math.radians(ob["yaw"]) / 2), math.cos(math.radians(ob["yaw"]) / 2)]}
                       for ob in objs},
            "relations": {"graph": {"directed": True, "graph": {"rankdir": "LR"}, "links": [], "multigraph": False,
                                    "nodes": [{"id": "root_scene"}]}},
            "scene_id": scene_id, "seed": 1}
    (d / "scene_info.json").write_text(json.dumps(info, indent=2))
    return [out, d / "scene_info.json"]


FIXED_ART_ROOT_KG = 120.0     # root link of a fixed floor-standing articulated object (fridge body)
PINNED_ART_ROOT_KG = 1200.0    # root link of a pinned tabletop appliance (layout.params.fixed_prims): bolted down.
                              # Every hinged container is pinned: a door cannot be worked at all if operating it
                              # pushes the body away (12-10 microwave shoved 0.21 m by the door push, 12-12 the
                              # same microwave shoved 0.15 m while the door was being shut at 200 kg).
                              # bind.fix_kg raises it further. The oak cupboard that went NaN did so unpinned too,
                              # so that was the asset, not the mass ratio.
                              # 120 kg was not enough - the position-controlled fingertip door push still slid the
                              # microwave 8-12 cm (12-11 BMK-1); a push drives through whatever it contacts.


def root_link(usd: str) -> Optional[dict]:
    """the articulation's root rigid body (body0 of its first revolute / prismatic joint) of an asset USD: its path
    below the default prim and its pose in the asset frame; None without joints"""
    from pxr import Usd, UsdGeom, UsdPhysics
    p = Path(usd)
    if p.is_dir():
        p = sorted(x for x in p.iterdir() if x.suffix in (".usd", ".usda", ".usdc"))[0]
    st = Usd.Stage.Open(str(p))
    root = st.GetDefaultPrim()
    jt = next((q for q in st.Traverse() if q.IsA(UsdPhysics.RevoluteJoint) or q.IsA(UsdPhysics.PrismaticJoint)), None)
    if not root:
        return None
    kinematic = jt is None
    if jt is not None:
        body = st.GetPrimAtPath(UsdPhysics.Joint(jt).GetBody0Rel().GetTargets()[0])
    else:                      # no joints (the person): its first rigid body, made kinematic (a weld let it drift 5-58 cm)
        body = next((q for q in Usd.PrimRange(root) if q.HasAPI(UsdPhysics.RigidBodyAPI)), None)
        if body is None:
            return None
    M = UsdGeom.XformCache().GetLocalToWorldTransform(body) * UsdGeom.XformCache().GetLocalToWorldTransform(root).GetInverse()
    mpu = UsdGeom.GetStageMetersPerUnit(st)
    t, q = M.ExtractTranslation(), M.ExtractRotationQuat()
    return {"path": str(body.GetPath().MakeRelativePath(root.GetPath())), "pos": [float(v) * mpu for v in t],
            "quat_wxyz": [float(q.GetReal())] + [float(v) for v in q.GetImaginary()], "kinematic": kinematic}


def rigid_links(usd: str) -> List[str]:
    """paths (below the default prim) of every rigid body of an asset USD below its default prim (articulation links)"""
    from pxr import Usd, UsdPhysics
    p = Path(usd)
    if p.is_dir():
        p = sorted(x for x in p.iterdir() if x.suffix in (".usd", ".usda", ".usdc"))[0]
    st = Usd.Stage.Open(str(p))
    root = st.GetDefaultPrim()
    if not root:
        return []
    return [str(q.GetPath().MakeRelativePath(root.GetPath())) for q in Usd.PrimRange(root)
            if q.HasAPI(UsdPhysics.RigidBodyAPI) and q != root]


def _contact_reports(layer, obj_path: str, links: List[str]):
    """PhysxContactReportAPI (threshold 0) authored on every rigid link: the judge hook applies it at start where it is
    missing, which recomposes the subtree; for an articulated object Genie Sim has wrapped in an articulation view that
    invalidates the physics view (BEHAVIOR fridge 12-01: collision prim 'deleted while used by a tensor view', robot
    DOF reads failed; kosmo microwave 11-24 same, its asset ships the API)"""
    from pxr import Sdf
    for rel in links:
        sp = Sdf.CreatePrimInLayer(layer, f"{obj_path}/{rel}")
        if sp.specifier != Sdf.SpecifierDef:
            sp.specifier = Sdf.SpecifierOver
        sp.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysxContactReportAPI"]))
        Sdf.AttributeSpec(sp, "physxContactReport:threshold", Sdf.ValueTypeNames.Float).default = 0.0


def _weld(layer, obj_path: str, ob: dict):
    """PhysicsFixedJoint world -> the object's root link (inside the articulation: a fixed-base articulation), the
    world frame at the link's start pose (object translate / yaw x the link pose in the asset)"""
    from pxr import Gf, Sdf
    fl = ob["fixed_link"]
    if fl.get("kinematic"):                     # plain rigid body: kinematic in place, no joint
        sp = Sdf.CreatePrimInLayer(layer, obj_path if fl["path"] in (".", "") else f"{obj_path}/{fl['path']}")
        if sp.specifier != Sdf.SpecifierDef:
            sp.specifier = Sdf.SpecifierOver
        Sdf.AttributeSpec(sp, "physics:kinematicEnabled", Sdf.ValueTypeNames.Bool).default = True
        return
    # articulated: the root link gets FIXED_ART_ROOT_KG instead of a weld. Sub-test T6 (12-01, BEHAVIOR fridge dszchb): with
    # a PhysicsFixedJoint world -> base_link the door read 120 deg (its upper limit) from t = 0 while standing still, nulls
    # succeeded; without it the door started at 0 deg but the 2-4 kg fridge (BEHAVIOR placeholder mass) tipped over at t0
    sp = Sdf.CreatePrimInLayer(layer, obj_path if fl["path"] in (".", "") else f"{obj_path}/{fl['path']}")
    if sp.specifier != Sdf.SpecifierDef:
        sp.specifier = Sdf.SpecifierOver
    Sdf.AttributeSpec(sp, "physics:mass", Sdf.ValueTypeNames.Float).default = float(ob.get("fixed_kg") or FIXED_ART_ROOT_KG)
    # no self-collision between the links of the fixed articulated object: BEHAVIOR-1K drawers (nightstand kanola, 12-04)
    # have convex collision parts overlapping the carcass, PhysX pushed the drawer out 13 cm before the first frame
    # (joint 0.13 m at t = 0, half the card's checkpoints true for every policy); OmniGibson filters these pairs too
    items = list(sp.GetInfo("apiSchemas").prependedItems) if sp.HasInfo("apiSchemas") else []
    if "PhysxArticulationAPI" not in items:
        items.append("PhysxArticulationAPI")
    sp.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=items))
    Sdf.AttributeSpec(sp, "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).default = False
    return
    h = math.radians(ob["yaw"]) / 2
    qo = Gf.Quatd(math.cos(h), 0, 0, math.sin(h))
    ql = Gf.Quatd(fl["quat_wxyz"][0], *fl["quat_wxyz"][1:])
    pos = Gf.Vec3d(*ob["xyz"]) + Gf.Rotation(qo).TransformDir(Gf.Vec3d(*fl["pos"]))
    q = qo * ql
    j = Sdf.CreatePrimInLayer(layer, f"{obj_path}/bmk_world_weld")
    j.specifier, j.typeName = Sdf.SpecifierDef, "PhysicsFixedJoint"
    r = Sdf.RelationshipSpec(j, "physics:body1")
    body = obj_path if fl["path"] in (".", "") else f"{obj_path}/{fl['path']}"   # ".": the asset root is the body
    r.targetPathList.Prepend(Sdf.Path(body))
    Sdf.AttributeSpec(j, "physics:localPos0", Sdf.ValueTypeNames.Point3f).default = Gf.Vec3f(*pos)
    Sdf.AttributeSpec(j, "physics:localRot0", Sdf.ValueTypeNames.Quatf).default = Gf.Quatf(q.GetReal(), *q.GetImaginary())
    Sdf.AttributeSpec(j, "physics:localPos1", Sdf.ValueTypeNames.Point3f).default = Gf.Vec3f(0, 0, 0)
    Sdf.AttributeSpec(j, "physics:localRot1", Sdf.ValueTypeNames.Quatf).default = Gf.Quatf(1, 0, 0, 0)


_FLOOR_MESH: Dict[str, Any] = {}
G2_WHEEL_XY = [(dx, dy) for dx in (-0.23, 0.23) for dy in (-0.218, 0.218)]   # wheel contact points, base frame (USD)
ROBOT_SPAWN_CLEAR_M = 0.005


def floor_heights(usd: str, xy, z0: float = 0.3, margin: float = 0.5) -> List[Optional[float]]:
    """z (m) of the first static collider surface below z0 at each (x, y) of the scene usd (downward rays; None where
    nothing is hit). Meshes with an enabled collision API outside moving bodies (as primitives.SceneCloud), loaded
    once per usd; only the triangles within `margin` of the queries go into the ray mesh."""
    import numpy as np
    import trimesh
    from pxr import Usd, UsdGeom, UsdPhysics
    from .primitives import _moves
    if usd not in _FLOOR_MESH:
        st = Usd.Stage.Open(usd)
        V, F, n = [], [], 0
        it = iter(Usd.PrimRange(st.GetPseudoRoot()))
        for prim in it:
            if _moves(prim):
                it.PruneChildren()
                continue
            if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            en = prim.GetAttribute("physics:collisionEnabled")
            if en and en.HasAuthoredValue() and en.Get() is False:
                continue
            m = UsdGeom.Mesh(prim)
            pts = np.array(m.GetPointsAttr().Get() or [], float)
            if not len(pts):
                continue
            M = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0), float)
            cnt = np.array(m.GetFaceVertexCountsAttr().Get()); idx = np.array(m.GetFaceVertexIndicesAttr().Get())
            tris, o = [], 0
            for c in cnt:
                tris += [[idx[o], idx[o + k], idx[o + k + 1]] for k in range(1, c - 1)]
                o += c
            V.append(pts @ M[:3, :3] + M[3, :3]); F.append(np.array(tris, int) + n); n += len(pts)
        _FLOOR_MESH[usd] = (np.concatenate(V), np.concatenate(F)) if V else (np.zeros((0, 3)), np.zeros((0, 3), int))
    V, F = _FLOOR_MESH[usd]
    q = np.asarray(xy, float).reshape(-1, 2)
    if not len(F):
        return [None] * len(q)
    T3 = V[F]
    lo, hi = T3[:, :, :2].min(1), T3[:, :, :2].max(1)
    keep = np.all(lo <= q.max(0) + margin, 1) & np.all(hi >= q.min(0) - margin, 1) & (T3[:, :, 2].min(1) < z0)
    if not keep.any():
        return [None] * len(q)
    used = np.unique(F[keep])
    remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
    mesh = trimesh.Trimesh(V[used], remap[F[keep]], process=False)
    O = np.column_stack([q, np.full(len(q), z0)])
    loc, ri, _ = mesh.ray.intersects_location(O, np.tile([0.0, 0.0, -1.0], (len(q), 1)), multiple_hits=False)
    out: List[Optional[float]] = [None] * len(q)
    for k, r in enumerate(ri):
        out[int(r)] = float(loc[k, 2])
    return out


FIXED_FLOOR_CLEAR_M = 0.002


def settle_fixed_floor(ctx, layout) -> None:
    """fixed floor objects (fridge, nightstand): spawn z from the scanned floor under the footprint (highest of the
    corners and the centre + FIXED_FLOOR_CLEAR_M) instead of the flat floor_z of s5, in layout.params in place so the
    oracle plan (handle points) and the genie scene agree. 12-04 Kosmo tea room: the floor scan is -1.4..+3 cm; the
    nightstand settled 2.5 cm above its planned height and the closing fingers passed under the 3.6 cm drawer knob"""
    su = (ctx.p.raw.get("scene") or {}).get("usd")
    fl = layout.params.get("floor_objects") or {}
    if not su or not any(f.get("fixed") for f in fl.values()):
        return
    for prim, f in fl.items():
        if not f.get("fixed") or f.get("lo") is None:
            continue
        lo, hi = f["lo"], f["hi"]
        c, s = math.cos(math.radians(f["yaw_deg"])), math.sin(math.radians(f["yaw_deg"]))
        loc = [(x, y) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])] + [((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)]
        pts = [(f["xy"][0] + c * x - s * y, f["xy"][1] + s * x + c * y) for x, y in loc]
        try:
            h = [z for z in floor_heights(ctx.local(su), pts) if z is not None]
        except Exception:  # noqa: BLE001 - keep s5's height
            continue
        if h:
            z = round(max(h) - float(lo[2]) + FIXED_FLOOR_CLEAR_M, 4)
            if abs(z - float(f["z"])) > 1e-4:
                f.setdefault("z_s5", f["z"])
                f["z"] = z
    # one stance (open a fixed fridge / drawer in place): the floor height under the wheels there shifts the robot's
    # base frame (primitives.obj_step subtracts it from the targets)
    sites = layout.params.get("sites") or []
    st = {tuple(round(float(v), 3) for v in x["stance"][:2]) for x in sites}
    if len(st) == 1 and not layout.params.get("requires_mobile"):
        x, y, yaw = sites[0]["stance"][:3]
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        try:
            h = [z for z in floor_heights(ctx.local(su), [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in G2_WHEEL_XY])
                 if z is not None]
        except Exception:  # noqa: BLE001
            h = []
        if h:
            layout.params["base_floor_dz"] = round(max(h), 4)


def robot_spawn_z(usd: Optional[str], start) -> float:
    """robot init z: ROBOT_SPAWN_CLEAR_M above the highest floor point under the wheels, never below 0 (genie's
    default). 12-01 Kosmo scan (floor -1.4 .. +3 cm): starts on floor above z 0 spawned the wheels inside it - the robot
    was kicked at t=0 (flew off at +2.8 cm, turned into the cart at +1.3 cm, wandered / fell at +0.2..0.5 cm); starts
    on lower floor never did"""
    if not usd:
        return 0.0
    try:
        c, s = math.cos(math.radians(start[2])), math.sin(math.radians(start[2]))
        pts = [(start[0] + c * dx - s * dy, start[1] + s * dx + c * dy) for dx, dy in G2_WHEEL_XY]
        h = [z for z in floor_heights(usd, pts) if z is not None]
    except Exception:  # noqa: BLE001 - genie's default spawn height rather than no task
        return 0.0
    return round(max(0.0, max(h) + ROBOT_SPAWN_CLEAR_M), 4) if h else 0.0


def scene_owner(scene_usd: str) -> str:
    """the out dir (relative to the assets root) a bmkgen task scene belongs to: bmkgen_out/.../<project>/scenes/x.usda
    -> bmkgen_out/.../<project>; '' for scenes that are not bmkgen task scenes"""
    s = str(scene_usd or "").replace("/geniesim_assets/", "", 1).lstrip("/")
    return s.rsplit("/scenes/", 1)[0] if s.startswith("bmkgen_out/") and "/scenes/" in s else ""


def check_owner(task_json: Path, scene_usd: str):
    """genie task files are named after the project (bmkgen_<name>_*), not its out dir: a copy of a project with the same
    name and another out (12-05 fastpath_test/nine_frg_g2m) overwrote the files of bmkgen_out/20261204/nine_frg_g2m, so
    its videos and its re-exported package pointed at the copy (fridge missing). Refuse unless
    BMKGEN_GENIE_TAKEOVER=1 (then the other project's genie files are this project's from now on)."""
    if not task_json.exists() or os.environ.get("BMKGEN_GENIE_TAKEOVER") == "1":
        return
    try:
        old = scene_owner(json.loads(task_json.read_text())["scene"]["scene_usd"])
    except (ValueError, KeyError, TypeError):
        return
    new = scene_owner(scene_usd)
    if old and new and old != new:
        raise RuntimeError(f"genie task {task_json.stem} belongs to {old}, this project writes {new}: two projects with "
                           f"the same name would overwrite each other's genie files. Rename this project (name:) or set "
                           f"BMKGEN_GENIE_TAKEOVER=1 to take the task over")


def write_task_files(gs: Path, name: str, rc: dict, start, scene_usd: str, scene_dir: str, objs: List[dict],
                     acts: List[tuple], instruction: str, t_max_steps: int, start_z: float = 0.0,
                     app: Optional[dict] = None) -> List[Path]:
    """app: extra / overriding genie app keys (pour: physics_step, enable_gpu_dynamics)"""
    pose = {"position": [float(start[0]), float(start[1]), float(start_z)], "quaternion": yaw_quat(start[2])}
    first = objs[0] if objs else {"name": "", "xyz": [0, 0, 0]}
    ev = {
        "generalization": {"init_base": {"enable": True, "num": 0, "poses_by_instance": {"0": pose}, "x_thresh": 0.0, "y_thresh": 0.0},
                           "init_joint": {"enable": True, "num": 0, "thresh": 0.1},
                           "lights": {"enable": False, "intensity": [8000, 12000, 16000], "num": 0, "temperature": [3000, 6000, 9000]},
                           "material": {"enable": False, "num": 0}},
        "objects": {"constraints": None, "extra_objects": [], "fix_objects": [], "task_related_objects": []},
        "problem_instance": 0,
        "recording_setting": {"camera_list": rc["camera_list"], "fps": 30, "num_of_episode": 1},
        # FEM cloth: the base stays welded (free_base false). In genie's deformable mode (GPU dynamics) the first
        # physics step after releasing the robot's world anchor never returns (12-05 tools/cloth_scene_probe.py --toggle:
        # > 100 s; CPU mode 0.01 s), so the episode died on its 120 s render deadline. Cloth layouts start at the stance.
        "robot": {"arm": rc["arm"], "free_base": not any(o.get("cloth_usd") for o in objs), "robot_cfg": rc["robot_cfg"],
                  "robot_id": rc["robot_id"],
                  "robot_init_pose": {"workspace_00": pose}},
        "scene": {"function_space_objects": {"workspace_00": {"material_obj_prim": {}, "position": list(first["xyz"]),
                                                              "quaternion": [1.0, 0.0, 0.0, 0.0], "size": [0, 0, 0]}},
                  "scene_id": "workspace_00", "scene_info_dir": scene_dir, "scene_usd": scene_usd},
        "stages": [{"action": "pick", "active": {"object_id": "gripper", "primitive": None},
                    "extra_params": {"pick_up_direction": "z", "pick_up_distance": 0.12},
                    "passive": {"object_id": first["name"], "primitive": None}}],
        "task": name,
    }
    files = []
    p = gs / f"benchmark/config/eval_tasks/{name}.json"
    check_owner(p, scene_usd)
    p.write_text(json.dumps(ev, indent=2)); files.append(p)
    p = gs / f"config/{name}.yaml"
    ak = {"physics_step": int(rc["physics_step"]), "enable_rate_limit": True, "enable_ros": False, **(app or {})}
    # FEM cloth: genie's deformable mode (GPU dynamics / broadphase, cuda World, per-step cloth pin; bmkgen/cloth.py)
    if any(o.get("cloth_usd") for o in objs):
        ak["enable_deformable"] = True
    p.write_text("app:\n" + "".join(f"  {k}: {json.dumps(v)}\n" for k, v in ak.items()) + "benchmark:\n"
                 "  task_name: %s\n  platform: %s\n  sub_task_name: %s\n  seed: 1\n  model_arc: corobot\n"
                 "  num_episode: 1\n  record: false\n" % (name, rc["platform"], name))
    files.append(p)
    d = gs / "benchmark/config/llm_task" / name / "0"
    d.mkdir(parents=True, exist_ok=True)
    al = [{"ActionSetWaitAny": [chk, {"StepOut": so}]} for chk, so, _ in acts]
    al.append({"StepOut": int(t_max_steps)})     # ActionSetWaitAny chains need a final StepOut = t_max * hz (card ends it)
    (d / "problems.json").write_text(json.dumps({"problem1": {"Acts": [{"ActionList": al}], "Init": [], "Objects": [],
                                                              "Problem": name}}, indent=2))
    (d / "instructions.json").write_text(json.dumps({"instructions": [{"instruction": instruction}],
                                                     "subtask_steps": [{"checker": c, "instruction": i, "step_out": s} for c, s, i in acts],
                                                     "task_id": name}, indent=2))
    files += [d / "problems.json", d / "instructions.json"]
    return files


def unbound_bare_names(src: str) -> List[Tuple[int, str]]:
    """module-level statements that are nothing but a name the module never binds.

    A line that is just `_base_s1` parses, writes nothing and reads nothing - until genie imports the
    file, when it raises NameError and takes every task in it down. The cost lands ten seconds into
    Isaac, in sim.log, far from whatever left it there, which is why three such lines sat in the
    workstation's robot_init_states.py until 12-14 breaking every run on that host.
    """
    tree = ast.parse(src)
    bound = set(dir(builtins))
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                bound.add((a.asname or a.name).split(".")[0])
    return [(n.lineno, n.value.id) for n in tree.body
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Name) and n.value.id not in bound]


def update_init_states(gs: Path, project: str, subs: List[str], rc: dict) -> Path:
    """replace the marked block of this project in robot_init_states.py (idempotent; other lines untouched)"""
    import fcntl
    import os
    p = gs / "benchmark/config/robot_init_states.py"
    # the file is shared by every project (and every session) using this genie_sim checkout: read-modify-write under an
    # exclusive lock, atomic replace (12-10: two projects at s6 in the same second, the later write dropped the other
    # project's block; its batch then failed at the sim sync with "no marked block")
    with open(str(p) + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            return _update_init_states_locked(p, project, subs, rc, os)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _update_init_states_locked(p: Path, project: str, subs: List[str], rc: dict, os) -> Path:
    s = p.read_text()
    begin, end = f"# >>> bmkgen {project}", f"# <<< bmkgen {project}"
    # whole lines, as export_eval.py matches them: unanchored, `# >>> bmkgen sr33` also matches the start of
    # `# >>> bmkgen sr33_wh_cap`, and the non-greedy end then lands in a third project's marker, so the
    # replacement eats the span between two strangers and leaves the halves of their blocks behind.
    s = re.sub(rf"\n?^{re.escape(begin)}(?=[ \t]|$).*?^{re.escape(end)}$\n?", "\n", s, flags=re.S | re.M).rstrip() + "\n"
    var = f"BMKGEN_{slug(project).upper()}_STATES"
    block = [begin + " (generated by generative-sim-bmk bmkgen/genie_task.py; do not edit)",
             f"{var} = {json.dumps(dict(rc['init_state'], **({'body_state': rc['spawn_body_state']} if rc.get('spawn_body_state') else {})))}",
             "TASK_INFO_DICT.update({"] + [f'    "{x}": {{"{rc["robot_key"]}": {var}}},' for x in subs] + ["})", end]
    txt = s + "\n" + "\n".join(block) + "\n"
    bad = unbound_bare_names(txt)
    if bad:
        raise RuntimeError(
            f"{p}: {len(bad)} line(s) are a bare undefined name, so genie's import of this file raises NameError "
            "and every task in it fails to start: "
            + ", ".join(f"line {ln}: {nm}" for ln, nm in bad[:5])
            + ". An earlier splice cut across a block boundary; delete the stray lines (they bind nothing).")
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(txt)
    os.replace(tmp, p)
    return p


def write_contract(path: Path, objs: List[dict], assets: Dict[str, AssetMeta]):
    import yaml
    cats: Dict[str, list] = {}
    seen = set()
    for ob in objs:
        if ob["name"] in seen:
            continue
        seen.add(ob["name"])
        a = assets.get(ob["asset_id"])
        inst = {"id": ob["name"], "name_zh": (a.name_zh if a and a.name_zh else ob["name"]), "prim": f"/Workspace/Objects/{ob['name']}",
                "attrs": {"asset_id": ob["asset_id"]}}
        movable = [j for j in (a.joints if a else []) if getattr(j, "kind", getattr(j, "type", "revolute")) in ("revolute", "prismatic")] \
            if a and a.articulated else []
        if movable:              # the judge's $art.door (cards: joint_ge) = the first movable joint (articulation DOF 0)
            j0 = movable[0]
            inst["parts"] = {"door": {"joint_index": 0, **({"unit": "m"} if getattr(j0, "kind", getattr(j0, "type", "")) == "prismatic" else {})}}
            for ji, jj in enumerate(movable[1:], 1):     # FRC jar: j1 = lid lift (prismatic, metres); DOF order = USD order
                inst["parts"][f"j{ji}"] = {"joint_index": ji, **({"unit": "m"} if getattr(jj, "kind", getattr(jj, "type", "")) == "prismatic" else {})}
        cats.setdefault(a.category if a else "object", []).append(inst)
    data = {"version": "bmkgen-0.1", "source": "generative-sim-bmk bmkgen/genie_task.py (foreground objects of the bmkgen tasks)",
            "floor_z": 0.0, "grip_nominal_n": 28, "grip_delta": rules.JUDGE_GRIP_DELTA,
            "robot_radius_m": 0.35, "control_hz": G2_DEFAULTS["control_hz"],
            "categories": {c: {"instances": v} for c, v in sorted(cats.items())}}
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    return path


def normalize(task: TaskSpec, layout: Layout) -> Layout:
    """in memory: s5 floor objects (the cart) become placements; params._nav = layout_nav (idempotent)"""
    if not layout.params.get("_normalized"):
        for prim, f in (layout.params.get("floor_objects") or {}).items():
            layout.placements.append(Placement(prim, f["asset_id"], (f["xy"][0], f["xy"][1], f["z"]), f.get("yaw_deg", 0.0), "floor"))
        layout.params["_nav"] = layout_nav(task, layout)
        layout.params["_normalized"] = True
    return layout


_PROPS: Dict[str, List[str]] = {}


def scene_props(ctx, scene_usd: str) -> List[str]:
    """dynamic rigid bodies the genie background itself ships (clutter props: laboratory_2 has 70), i.e. RigidBodyAPI
    without physics:rigidBodyEnabled = false and not inside an articulation; scene_usd relative to the assets root"""
    if scene_usd not in _PROPS:
        from pxr import Usd, UsdPhysics
        host_root = next((h for h, c in ctx.p.path_map if c == "/geniesim_assets"), None)
        st = Usd.Stage.Open(str(Path(host_root) / scene_usd) if host_root else scene_usd)
        out = []
        # articulations whose root API sits on a link (SimReady / usdcraft: <Model>/Links/<base>): the whole <Model> is
        # the articulation, its other links are not props (kinematic links inside an articulation)
        arts = set()
        for prim in st.Traverse():
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI) and prim.GetParent() and prim.GetParent().GetName() == "Links":
                arts.add(str(prim.GetParent().GetParent().GetPath()))
        it = iter(Usd.PrimRange(st.GetPseudoRoot()))
        for prim in it:
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI) or str(prim.GetPath()) in arts:
                it.PruneChildren()
                continue
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                en = prim.GetAttribute("physics:rigidBodyEnabled")
                if not (en and en.HasAuthoredValue() and en.Get() is False):
                    out.append(str(prim.GetPath()))
                it.PruneChildren()
        _PROPS[scene_usd] = out
    return _PROPS[scene_usd]


_ARTS: Dict[str, dict] = {}


def scene_prop_arts(ctx, scene_usd: str) -> dict:
    """the articulations the genie background itself ships (an office chair: casters + swivel, a mini fridge door):
    {"roots": [...], "joints": [...], "links": [...]}. scene.freeze_props turns each into static furniture (root API
    removed, joints disabled, links kinematic); scene_props skips articulations. SimReady hotel guest room 12-08: the
    chair's 12 free joints turned up to 10 deg in the s7 hold episode, every layout failed s7 on a prop nobody touched;
    locking the joints at 0 pulled the mini fridge door (starts 5 deg open), joint friction 1000 made it spin."""
    if scene_usd not in _ARTS:
        from pxr import Usd, UsdPhysics
        host_root = next((h for h, c in ctx.p.path_map if c == "/geniesim_assets"), None)
        st = Usd.Stage.Open(str(Path(host_root) / scene_usd) if host_root else scene_usd)
        out = {"roots": [], "joints": [], "links": []}
        for prim in st.Traverse():
            if not prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                continue
            # the articulation's scope: the root prim itself, or <Model> when the root API sits on Links/<base>
            scope = prim.GetParent().GetParent() if prim.GetParent() and prim.GetParent().GetName() == "Links" else prim
            out["roots"].append(str(prim.GetPath()))
            for q in Usd.PrimRange(scope):
                if q.IsA(UsdPhysics.Joint):
                    out["joints"].append(str(q.GetPath()))
                elif q.HasAPI(UsdPhysics.RigidBodyAPI):
                    out["links"].append(str(q.GetPath()))
        _ARTS[scene_usd] = out
    return _ARTS[scene_usd]


def flat_plates(ctx, scene: SceneMeta, moved: List[str]) -> List[dict]:
    """scene.flat_supports: a flat plate collider on every table / counter of s2, at its fitted plane +
    rules.FLAT_SUPPORT_OFFSET_M, outline inset, minus the footprints of the scene objects standing on it (they keep
    their own contact). A scanned table's collision mesh is a few large tilted triangles (hotel round table: 3 facets
    under a bottle, up to 5.5 deg): a 6 cm bottle base rocked 2-5 deg and crept 8 mm before the gripper reached it."""
    from shapely.geometry import Polygon, box
    f = ctx.art / "s2_scene" / "scene_extra.json"
    extra = json.loads(f.read_text()) if f.exists() else {}
    out = []
    for srf in scene.surfaces:
        if srf.kind not in ("table", "counter") or not rules.flat_support((ctx.p.scene or {}).get("flat_supports", True), srf.name):
            continue
        e = (extra.get("surfaces") or {}).get(srf.name) or {}
        plane = e.get("plane") or [0.0, 0.0, float(srf.top_z)]
        P = Polygon(srf.polygon).buffer(0).simplify(0.01).buffer(-rules.FLAT_SUPPORT_INSET_M)
        for prim, o in (extra.get("objects") or {}).items():
            if o.get("support") == srf.name and prim not in moved:
                P = P.difference(box(o["bbox_lo"][0], o["bbox_lo"][1], o["bbox_hi"][0], o["bbox_hi"][1]).buffer(0.01))
        if P.is_empty or P.area < 0.02:
            continue
        out.append({"name": srf.name, "poly": P, "plane": [float(v) for v in plane[:3]], "offset": rules.FLAT_SUPPORT_OFFSET_M})
    return out


def physics_scenes(scene_path: str) -> List[str]:
    """PhysicsScene prims of a background. The SimReady real2sim scans ship a bare /World/PhysicsScene: no rate, so
    PhysX takes its default 60 Hz for it whatever app.physics_step says, next to genie's own /physicsScene (sim.log:
    "Physics scenes stepping is not the same"), and the robot's 32 solver iterations apply. Either one drives PBD
    particles through a container's bottom (bmkgen/fluid.py FLUID_MAX_POS_ITERS): 12-16 hotel lobby, the cola bottle
    lost 59 % standing on the table before the arm moved."""
    try:
        from pxr import Usd, UsdPhysics
        st = Usd.Stage.Open(scene_path, Usd.Stage.LoadNone)
        return [str(p.GetPath()) for p in st.Traverse() if p.IsA(UsdPhysics.Scene)] if st else []
    except Exception:  # noqa: BLE001 - unreadable here (asset on another host): the scene keeps its own rate
        return []


def world_xform(scene_path: str):
    """local-to-world matrix of /World in a scene layer (row-vector Gf.Matrix4d list), None for identity / unreadable"""
    try:
        from pxr import Gf, Usd, UsdGeom
        st = Usd.Stage.Open(scene_path)
        w = st.GetPrimAtPath("/World") if st else None
        if not w:
            return None
        M = UsdGeom.Xformable(w).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return None if Gf.IsClose(M, Gf.Matrix4d(1.0), 1e-9) else [list(M.GetRow(i)) for i in range(4)]
    except Exception:  # noqa: BLE001 - plates then in world coordinates as before
        return None


def plate_mesh(poly, plane, offset: float, thick: float):
    """prism over a (multi)polygon: top on z = a x + b y + c + offset, `thick` deep. Returns (points, counts, indices)"""
    from shapely.geometry import Polygon
    from shapely.ops import triangulate
    pts, cnt, idx = [], [], []
    a, b, c = plane

    def vid(x, y, top):
        pts.append((float(x), float(y), float(a * x + b * y + c + offset - (0.0 if top else thick))))
        return len(pts) - 1
    polys = list(poly.geoms) if poly.geom_type == "MultiPolygon" else [poly]
    for pg in polys:
        if pg.geom_type != "Polygon" or pg.area < 1e-4:
            continue
        for t in triangulate(pg):
            if not pg.contains(t.representative_point()):
                continue
            xy = list(t.exterior.coords)[:3]
            if Polygon(xy).exterior.is_ccw is False:
                xy = xy[::-1]
            idx += [vid(x, y, True) for x, y in xy]
            cnt.append(3)
            idx += [vid(x, y, False) for x, y in xy[::-1]]
            cnt.append(3)
        for ring in [pg.exterior] + list(pg.interiors):
            cs = list(ring.coords)
            for (x0, y0), (x1, y1) in zip(cs[:-1], cs[1:]):
                idx += [vid(x0, y0, False), vid(x1, y1, False), vid(x1, y1, True), vid(x0, y0, True)]
                cnt.append(4)
    return pts, cnt, idx


def plate_boxes(poly, plane, offset: float, thick: float, strip: float = 0.02):
    """the plate of plate_mesh as convex boxes: horizontal strips `strip` deep, each cut to the x intervals the polygon
    covers over the whole strip, vertically equal strips merged. Returns [(center xyz, size xyz, quat wxyz)].
    Deformables need it (12-10 dt_towel, meeting table): the triangle prism of plate_mesh (unshared vertices, sliver
    triangles) let cloth nodes pass through: 457 of 777 towel nodes fell into a plate-only table, and with the table plane
    below it a corner caught in the plate and started folded over (dog-ear), so the fold's corner pairs were 7 cm off.
    The towel on one box lies flat (0.0 mm spread)."""
    import math as _m
    from shapely.geometry import LineString
    a, b, c = plane
    polys = list(poly.geoms) if poly.geom_type == "MultiPolygon" else [poly]
    nz = 1.0 / _m.sqrt(a * a + b * b + 1.0)
    nx, ny = -a * nz, -b * nz
    ang = _m.acos(max(-1.0, min(1.0, nz)))           # rotation z -> plane normal about axis (-ny, nx, 0)
    ax_l = _m.hypot(nx, ny)
    q = (1.0, 0.0, 0.0, 0.0) if ax_l < 1e-9 else (_m.cos(ang / 2), -ny / ax_l * _m.sin(ang / 2), nx / ax_l * _m.sin(ang / 2), 0.0)
    rows = []
    for pg in polys:
        if pg.geom_type != "Polygon" or pg.area < 1e-4:
            continue
        x0, y0, x1, y1 = pg.bounds
        y = y0
        while y < y1 - 1e-6:
            ya, yb = y, min(y + strip, y1)
            ivs = None
            for yy in (ya + 1e-4, (ya + yb) / 2, yb - 1e-4):
                g = pg.intersection(LineString([(x0 - 1, yy), (x1 + 1, yy)]))
                segs = [] if g.is_empty else [list(t.coords) for t in (g.geoms if hasattr(g, "geoms") else [g])
                                               if t.geom_type == "LineString"]
                cur = sorted((min(s_[0][0], s_[-1][0]), max(s_[0][0], s_[-1][0])) for s_ in segs)
                if ivs is None:
                    ivs = cur
                else:
                    ivs = [(max(p0, r0), min(p1, r1)) for p0, p1 in ivs for r0, r1 in cur if min(p1, r1) - max(p0, r0) > 0.01]
            rows.append((ya, yb, [iv for iv in (ivs or []) if iv[1] - iv[0] > 0.01]))
            y = yb
    out, open_ = [], {}
    for ya, yb, ivs in rows + [(None, None, [])]:
        keys = {(round(i0, 3), round(i1, 3)) for i0, i1 in ivs}
        for k in list(open_):
            if k not in keys or open_[k][1] != ya:
                y_lo, y_hi = open_.pop(k)
                out.append((k, y_lo, y_hi))
        for k in keys:
            if k in open_:
                open_[k] = (open_[k][0], yb)
            else:
                open_[k] = (ya, yb)
    boxes = []
    for (i0, i1), y_lo, y_hi in out:
        cx, cy = (i0 + i1) / 2, (y_lo + y_hi) / 2
        top = a * cx + b * cy + c + offset
        boxes.append(((cx - nx * thick / 2, cy - ny * thick / 2, top - nz * thick / 2), (i1 - i0, y_hi - y_lo, thick), q))
    return boxes


_OFF: Dict[str, List[str]] = {}


def disabled_colliders(ctx, scene_usd: str) -> List[str]:
    """prims of the genie background with CollisionAPI but physics:collisionEnabled = false. genie_sim scenes ship most
    furniture like that (home_b_aligned 39 of 47 meshes incl. the dining table, laboratory_2 176): s2 / SceneCloud plan
    on those surfaces, but in the simulator objects fall through them (2026-11-29: the cola started on the floor)"""
    if scene_usd not in _OFF:
        from pxr import Usd, UsdPhysics
        host_root = next((h for h, c in ctx.p.path_map if c == "/geniesim_assets"), None)
        st = Usd.Stage.Open(str(Path(host_root) / scene_usd) if host_root else scene_usd)
        out = []
        for prim in st.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                a = prim.GetAttribute("physics:collisionEnabled")
                if a and a.HasAuthoredValue() and a.Get() is False:
                    out.append(str(prim.GetPath()))
        _OFF[scene_usd] = out
    return _OFF[scene_usd]


def write_wrapper(ctx, name: str, scene_usd: str, moved: List[str], freeze: Optional[List[str]] = None,
                  enable: Optional[List[str]] = None, lock: Optional[dict] = None, plates: Optional[List[dict]] = None,
                  physics_hz: Optional[float] = None) -> str:
    """<out>/scenes/<name>.usda = genie background + `active = false` on the moved scene prims (+ kinematic on the
    `freeze` prims: project scene.freeze_props); returns the path relative to the assets root (genie's convention)
    physics_hz: the background's own PhysicsScene prims step at this rate (liquid tasks, see physics_scenes)"""
    from pxr import Sdf
    assets_root_ctr = "/geniesim_assets"
    host_root = next((h for h, c in ctx.p.path_map if c == assets_root_ctr), None)
    d = ctx.out / "scenes"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{name}.usda"
    if f.exists():
        f.unlink()
    layer = Sdf.Layer.CreateNew(str(f))
    layer.subLayerPaths.append(f"{assets_root_ctr}/{scene_usd}")
    layer.defaultPrim = "World"
    for prim in moved:
        parts = Sdf.Path(prim).GetPrefixes()
        for q in parts:
            sp = Sdf.CreatePrimInLayer(layer, q)
            sp.specifier = Sdf.SpecifierOver
        layer.GetPrimAtPath(prim).active = False
    for prim in freeze or []:
        if any(prim == m or prim.startswith(m + "/") for m in moved):
            continue
        for q in Sdf.Path(prim).GetPrefixes():
            Sdf.CreatePrimInLayer(layer, q).specifier = Sdf.SpecifierOver
        a = Sdf.AttributeSpec(layer.GetPrimAtPath(prim), "physics:kinematicEnabled", Sdf.ValueTypeNames.Bool)
        a.default = True
    art = lock or {}                    # scene.freeze_props, articulated props -> static furniture

    def _over(prim):
        for q in Sdf.Path(prim).GetPrefixes():
            if not layer.GetPrimAtPath(q):
                Sdf.CreatePrimInLayer(layer, q).specifier = Sdf.SpecifierOver
        return layer.GetPrimAtPath(prim)

    def _kept(prim):
        return not any(prim == m or prim.startswith(m + "/") for m in moved)
    for prim in [p for p in art.get("roots", []) if _kept(p)]:
        _over(prim).SetInfo("apiSchemas", Sdf.TokenListOp.Create(deletedItems=["PhysicsArticulationRootAPI", "PhysxArticulationAPI"]))
    for prim in [p for p in art.get("joints", []) if _kept(p)]:
        ps = _over(prim)
        a = ps.attributes.get("physics:jointEnabled") or Sdf.AttributeSpec(ps, "physics:jointEnabled", Sdf.ValueTypeNames.Bool)
        a.default = False
    for prim in [p for p in art.get("links", []) if _kept(p)]:
        ps = _over(prim)
        a = ps.attributes.get("physics:kinematicEnabled") or Sdf.AttributeSpec(ps, "physics:kinematicEnabled", Sdf.ValueTypeNames.Bool)
        a.default = True
    from .fluid import FLUID_MAX_POS_ITERS
    for prim in (physics_scenes(str(Path(host_root) / scene_usd) if host_root else scene_usd) if physics_hz else []):
        ps = _over(prim)
        ps.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysxSceneAPI"]))
        Sdf.AttributeSpec(ps, "physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt).default = int(round(physics_hz))
        Sdf.AttributeSpec(ps, "physxScene:maxPositionIterationCount", Sdf.ValueTypeNames.UInt).default = FLUID_MAX_POS_ITERS
    if plates:                          # scene.flat_supports (flat_plates)
        from pxr import Vt
        root = Sdf.CreatePrimInLayer(layer, "/World/BmkFlatSupports")
        root.specifier = Sdf.SpecifierDef
        root.typeName = "Xform"
        # the plates are in world coordinates (s2), but they sit under /World, which may carry its own transform (SimReady
        # real2sim scenes: the floor shift, hotel +1.32 m; 12-09 the plates floated 1.32 m above the tables): undo it
        Mw = world_xform(str(Path(host_root) / scene_usd) if host_root else scene_usd)
        if Mw is not None:
            from pxr import Gf
            Sdf.AttributeSpec(root, "xformOp:transform", Sdf.ValueTypeNames.Matrix4d).default = Gf.Matrix4d(Mw).GetInverse()
            Sdf.AttributeSpec(root, "xformOpOrder", Sdf.ValueTypeNames.TokenArray, variability=Sdf.VariabilityUniform).default = \
                Vt.TokenArray(["xformOp:transform"])
        for pt in plates:
            if pt.get("boxes"):
                from pxr import Gf
                nm = re.sub(r'[^A-Za-z0-9_]', '_', pt['name'])
                grp = Sdf.CreatePrimInLayer(layer, f"/World/BmkFlatSupports/{nm}")
                grp.specifier = Sdf.SpecifierDef
                grp.typeName = "Xform"
                for j, (ctr, size, q) in enumerate(plate_boxes(pt["poly"], pt["plane"], pt["offset"], rules.FLAT_SUPPORT_THICK_M)):
                    bs = Sdf.CreatePrimInLayer(layer, f"/World/BmkFlatSupports/{nm}/b{j:03d}")
                    bs.specifier = Sdf.SpecifierDef
                    bs.typeName = "Cube"
                    bs.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysicsCollisionAPI"]))
                    for n, tp, v in (("size", Sdf.ValueTypeNames.Double, 1.0),
                                     ("xformOp:translate", Sdf.ValueTypeNames.Double3, Gf.Vec3d(*ctr)),
                                     ("xformOp:orient", Sdf.ValueTypeNames.Quatd, Gf.Quatd(q[0], Gf.Vec3d(*q[1:]))),
                                     ("xformOp:scale", Sdf.ValueTypeNames.Double3, Gf.Vec3d(*size)),
                                     ("visibility", Sdf.ValueTypeNames.Token, "invisible")):
                        Sdf.AttributeSpec(bs, n, tp).default = v
                    Sdf.AttributeSpec(bs, "xformOpOrder", Sdf.ValueTypeNames.TokenArray, variability=Sdf.VariabilityUniform).default = \
                        Vt.TokenArray(["xformOp:translate", "xformOp:orient", "xformOp:scale"])
                continue
            P, C, I = plate_mesh(pt["poly"], pt["plane"], pt["offset"], rules.FLAT_SUPPORT_THICK_M)
            if not C:
                continue
            ms = Sdf.CreatePrimInLayer(layer, f"/World/BmkFlatSupports/{re.sub(r'[^A-Za-z0-9_]', '_', pt['name'])}")
            ms.specifier = Sdf.SpecifierDef
            ms.typeName = "Mesh"
            ms.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]))
            for n, tp, v in (("points", Sdf.ValueTypeNames.Point3fArray, Vt.Vec3fArray(P)),
                             ("faceVertexCounts", Sdf.ValueTypeNames.IntArray, Vt.IntArray(C)),
                             ("faceVertexIndices", Sdf.ValueTypeNames.IntArray, Vt.IntArray(I)),
                             ("physics:approximation", Sdf.ValueTypeNames.Token, "none"),
                             ("visibility", Sdf.ValueTypeNames.Token, "invisible")):
                Sdf.AttributeSpec(ms, n, tp).default = v
    for prim in enable or []:           # scene.enable_collisions
        if any(prim == m or prim.startswith(m + "/") for m in moved):
            continue
        for q in Sdf.Path(prim).GetPrefixes():
            if not layer.GetPrimAtPath(q):
                Sdf.CreatePrimInLayer(layer, q).specifier = Sdf.SpecifierOver
        ps = layer.GetPrimAtPath(prim)
        a = ps.attributes.get("physics:collisionEnabled") or Sdf.AttributeSpec(ps, "physics:collisionEnabled",
                                                                               Sdf.ValueTypeNames.Bool)
        a.default = True
    layer.Save()
    hp = str(f)
    for h, c in ctx.p.path_map:
        if hp.startswith(c):
            hp = h + hp[len(c):]
    return hp[len(host_root) + 1:] if host_root and hp.startswith(host_root) else hp


def build_layout(ctx, task: TaskSpec, layout: Layout, scene: SceneMeta, assets: Dict[str, AssetMeta],
                 card: Optional[RobotCard]) -> dict:
    """write the genie files of one layout; return the manifest entry (host paths)"""
    from . import primitives
    p = ctx.p
    rc = robot_cfg(p, card)
    gs = Path(ctx.local(str(gs_root(p))))
    i = layout_index(layout)
    name = task_name(p.name, task.task_id, i)
    if layout.parent and "_" in layout.name:      # s10 variant L4_s0007 -> ..._l4_s0007 (never overwrite the base task)
        name += "_" + slug(layout.name.split("_", 1)[1]).lower()
    normalize(task, layout)
    objs = []
    for pl in layout.placements:
        a = assets.get(pl.asset_id)
        usd = a.usd if a and a.usd else next((x["path"] for x in p.assets if x["id"] == pl.asset_id), "")
        objs.append({"name": obj_name(pl.prim), "asset_id": pl.asset_id, "usd": ctx.ctr(usd), "xyz": [float(v) for v in pl.xyz],
                     "yaw": float(pl.yaw_deg), "roll": float((layout.params.get("lie") or {}).get(pl.prim, 0.0))})
        ce = next((x for x in p.assets if x["id"] == pl.asset_id), {}).get("cloth")
        if ce:                         # FEM towel: s0..s5 used the rigid proxy, genie gets the deformable (bmkgen/cloth.py)
            from . import cloth as _cloth
            _cloth.ensure_asset(ctx.local(ce["usd"]), None, ce.get("spec"))
            objs[-1]["cloth_usd"] = ctx.ctr(ce["usd"])
        else:
            try:
                objs[-1]["rigid_links"] = rigid_links(ctx.local(usd))
            except Exception:  # noqa: BLE001 - unreadable asset: the hook applies the API as before
                pass
        fo = (layout.params.get("floor_objects") or {}).get(pl.prim) or {}
        # layout.params.fixed_prims / pinned: a placed object pinned where it stands (a tabletop appliance, or
        # the 12-11 push BMKs' target pad / frame). A real 13 kg microwave does not slide when its door is
        # pushed; the box-collider friction of the sim does not hold it against a position-controlled
        # fingertip push (12-10 BMK-1: the body was shoved 0.21 m).
        pinned = (pl.prim in (layout.params.get("fixed_prims") or [])
                  or pl.prim in (layout.params.get("pinned") or ()))
        if fo.get("fixed") or pinned:   # not checked for a start drop (s7)
            objs[-1]["fixed"] = True
            # articulated (fridge): heavy root link; plain rigid body (person): kinematic
            objs[-1]["fixed_link"] = root_link(ctx.local(usd))
            if pinned:   # layout.params.fixed_kg (bind.fix_kg) raises it where a push still shifts the body
                objs[-1]["fixed_kg"] = float(layout.params.get("fixed_kg") or PINNED_ART_ROOT_KG)
        if pl.support == "floor":      # s5 spawns floor objects rules.FLOOR_SPAWN_CLEAR_M up: s7 expects that drop
            objs[-1]["spawn_clear_m"] = float(rules.FLOOR_SPAWN_CLEAR_M)
        phys = (layout.params.get("physics") or {}).get(obj_name(pl.prim))
        if phys:                       # s10 variant: physics values drawn inside the s1b ranges
            objs[-1]["physics"] = dict(phys)
    scene_dir = p.scene.get("genie_scene_dir", "")
    scene_usd = p.scene.get("genie_scene_usd") or (scene_dir.rstrip("/") + "/background.usda")
    moved = layout.params.get("moved_scene_objects") or []
    # scene.freeze_props: the background's own dynamic clutter becomes kinematic (still collides, cannot tip over by
    # itself): genie_sim laboratory_2 props settle / tip in every episode and the judge then ends it with a fatal
    # knock_over on a prop nobody touched (2026-11-29, feasibility run)
    freeze = scene_props(ctx, scene_usd) if p.scene.get("freeze_props") else []
    lock = scene_prop_arts(ctx, scene_usd) if p.scene.get("freeze_props") else {}
    enable = disabled_colliders(ctx, scene_usd) if p.scene.get("enable_collisions") else []
    plates = flat_plates(ctx, scene, moved) if p.scene.get("flat_supports") else []
    # scene.flat_support_boxes (default: on when the project has a cloth asset): the plates as convex boxes (plate_boxes)
    if p.scene.get("flat_support_boxes", any(isinstance(x, dict) and x.get("cloth") for x in p.assets)):
        for pt in plates:
            pt["boxes"] = True
    if plates:                         # objects on a plated surface start on the plate (s5 placed them on the plane)
        on = {pt["name"]: pt["offset"] for pt in plates}
        for o, pl in zip(objs, layout.placements):
            if pl.support in on:
                o["xyz"][2] = round(o["xyz"][2] + on[pl.support], 5)
    bnd = task_bindings(task, layout)
    # liquid: the background's own PhysicsScene at the task's rate too, or the particles leak through the container
    hz = float(rc["physics_step"]) if task.template == "pour" or (bnd.get("fluid") or {}).get("template") else None
    if moved or freeze or enable or lock or plates or hz:     # scene objects re-placed by s5 (e.g. the microwave): deactivate them in a per-layout scene wrapper
        scene_usd = write_wrapper(ctx, name, scene_usd, moved, freeze, enable, lock, plates, hz)
    ov = p.scene.get("physics_overrides")
    fl, app = None, None
    if task.template == "pour" or (bnd.get("fluid") or {}).get("template"):     # pour / liq_carry: the filled source
        fc = bnd.get("fluid") or {}
        pl = placement_for(layout, bnd["obj"])
        # the source's pose as written for the simulator: with scene.flat_supports the object starts on the plate,
        # plate offset higher than s5 placed it; the particles have to move with it (12-16 hotel lobby: they stayed
        # at pl.xyz, inside the bottle's base, and kicked the bottle 3 cm across the table before the robot moved)
        o_src = next((o for o, q in zip(objs, layout.placements) if q.prim == pl.prim), None)
        fl = {"tpl": fluid_template(fc), "xyz": list(o_src["xyz"] if o_src is not None else pl.xyz), "yaw": pl.yaw_deg}
        app = {"enable_gpu_dynamics": True}     # PBD particles only simulate on the GPU (rate: project robot.physics_step)
    # before the first shared file is written: write_task_files checks too, but by then this project had already
    # overwritten the other project's llm_task scene (12-14 review)
    check_owner(gs / f"benchmark/config/eval_tasks/{name}.json", scene_usd)
    files = write_scene(gs / "benchmark/config/llm_task" / name / "0", objs, ctx.local(ov) if ov else None,
                        f"bmkgen {p.name} {task.task_id} {layout.name}", f"{slug(p.name)}_{name}", fluid=fl)
    oid = bnd.get("obj") or bnd.get("art") or bnd.get("cart") or (bnd.get("objs") or [""])[0]
    en = (assets[oid].aliases[0] if oid in assets and assets[oid].aliases else str(oid).replace("_", " "))
    instr = (task.instructions_en or task.instructions_zh or [task.task_id])[0]
    t_max_steps = int(round(task.t_max_s * float(rc["control_hz"])))
    start = (layout.robot_xy[0], layout.robot_xy[1], layout.robot_yaw_deg)
    su = (p.raw.get("scene") or {}).get("usd")
    start_z = robot_spawn_z(ctx.local(su) if su else None, start)
    files += write_task_files(gs, name, rc, start, scene_usd, scene_dir, objs, genie_acts(task, layout, scene, rc["arm"], en),
                              instr, t_max_steps, start_z=start_z, app=app)
    from . import repair as _repair
    ov = _repair.oracle_overrides(ctx, task.task_id, layout.name)
    lay_p = layout
    if ov:
        import copy as _copy
        lay_p = _copy.copy(layout)
        lay_p.params = dict(layout.params, repair=ov)
    try:
        plan = primitives.build_plan(task, lay_p, scene, assets, rc)
    except Exception as e:             # the genie task is still valid (s7 / null policies); s8 reports the plan error
        plan = {"task_id": task.task_id, "layout": layout.name, "error": f"{type(e).__name__}: {e}", "arm": rc["arm"],
                "ik_cfg": rc["ik_cfg"], "init_state": rc["init_state"], "start": list(start), "steps": []}
    plan_path = ctx.path("s6_build", task.task_id, f"{layout.name}_plan.json")
    plan_path.write_text(json.dumps(plan, indent=1))
    return {"task": name, "task_id": task.task_id, "layout": layout.name, "template": task.template,
            "spec": task.card_yaml, "card_id": task.bindings.get("card_id"), "platform": rc["platform"],
            "bindings": card_bindings(task, layout, scene, assets), "robot": list(start), "robot_spawn_z": start_z, "arm": rc["arm"],
            "route": layout.params["_nav"]["paths"], "stances": layout.params["_nav"]["stances"], "scene_usd": scene_usd, "plan": str(plan_path), "instruction": instr,
            "t_max_steps": t_max_steps, "control_hz": rc["control_hz"], "objects": objs,
            "files": [str(f) for f in files], **hook_env(layout)}


def hook_env(layout: Layout) -> dict:
    """{"hook_env": {VAR: value}} for the judge hook of every episode of this layout (s7 / s8 / s9 / export), or {}:
    BMK_HUMAN = the scripted person of a hand-over layout (evaluate_sim_bmk bmk/human.py)
    BMK_CLOTH = FEM cloth signal config (bmkgen/cloth.py)"""
    env = {}
    if layout.params.get("human"):
        env["BMK_HUMAN"] = json.dumps(layout.params["human"])
    if layout.params.get("cloth"):     # FEM cloth judge signals (bmkgen/cloth.py; container prim -> contract id)
        c = dict(layout.params["cloth"])
        if c.get("container"):
            c["container"] = obj_name(c["container"])
        env["BMK_CLOTH"] = json.dumps(c)
    return {"hook_env": env} if env else {}


def build_all(ctx, tasks: List[TaskSpec], layouts: Dict[str, List[Layout]], scene: SceneMeta,
              assets: Dict[str, AssetMeta], card: Optional[RobotCard]) -> List[dict]:
    p = ctx.p
    rc = robot_cfg(p, card)
    gs = Path(ctx.local(str(gs_root(p))))
    man, objs_all = [], []
    from .pipeline import content_hash, reuse_key
    try:
        rk = reuse_key(ctx, "s6_build")
    except Exception:  # noqa: BLE001 - outside the pipeline (tests): always build
        rk = None
    prev = {(e["task_id"], e["layout"]): e for e in load_manifest(ctx)} if rk else {}
    n_reused = 0
    for t in tasks:
        for L in layouts.get(t.task_id, []):
            bh = content_hash(rk, t.to_dict(), L.to_dict()) if rk else None
            e = prev.get((t.task_id, L.name))
            if bh and e and e.get("build_hash") == bh and all(Path(ctx.local(f)).exists() for f in e["files"] + [e["plan"]]):
                n_reused += 1          # same layout, task, code and upstream: the genie files on disk are current
            else:
                e = build_layout(ctx, t, L, scene, assets, card)
                e["build_hash"] = bh
            man.append(e)
            objs_all += e["objects"]
    if n_reused:
        ctx.log(f"[s6] reused {n_reused}/{len(man)} unchanged layouts")
    ip = update_init_states(gs, p.name, [e["task"] for e in man], rc)
    contract = write_contract(ctx.out / "contract.yaml", objs_all, assets)
    for e in man:
        e["contract"] = str(contract)
    (ctx.out / "manifest_g2m.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    files = sorted({f for e in man for f in e["files"]} | {str(ip)})
    # host paths for s11 (this stage may run on either side)
    host = []
    for f in files:
        for h, c in p.path_map:
            if f.startswith(c):
                f = h + f[len(c):]
                break
        host.append(f)
    (ctx.out / "genie_files.json").write_text(json.dumps(host, indent=1))
    return man


def load_manifest(ctx) -> List[dict]:
    f = ctx.out / "manifest_g2m.json"
    return json.loads(f.read_text()) if f.exists() else []


