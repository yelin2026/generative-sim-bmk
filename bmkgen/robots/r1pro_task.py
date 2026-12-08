"""s6 for the Galaxea R1 Pro + Wuji hand (robot.preset r1pro): one task USD per layout for evaluate_sim_bmk's R1 Pro
runner (tools/r1pro/run_episode.py), the manifest and the reference-solution plans (docs/R1PRO.md). Same layout as
robots/g1_task.py without the G1 parts (no Dex1 physics layer, no pelvis height, no squat):

  <out>/r1pro_tasks/<name>.usda        root layer: customLayerData {init_joint_positions_deg, layout_json, robot}
      subLayers  <out>/r1pro_tasks/<name>/scene.usda   foreground objects /World/Objects/<Name> (genie_task.write_scene)
                 /geniesim_assets/<background>          scene USD or the per-layout wrapper (genie_task.write_wrapper)
      /World/Task      customData task {task_id, layout, instruction_en / zh, robot_xy, robot_yaw_deg, source}
      /World/Robot     reference to the combined R1 Pro + Wuji USD (robot/galaxea_r1pro/r1pro_wuji.usda), Xform at the
                       layout start (x, y, yaw) on the floor; the base then moves on the virtual joints
                       base_footprint_{x,y,rz}_joint relative to it (the runner sets the drives / root fixed joint)
  <out>/contract.yaml   prims /World/Objects/<Name>, robot_radius_m, control_hz 30
  <out>/manifest_r1pro.json   per layout (docs/R1PRO.md "Manifest")
  artifacts/s6_build/<task_id>/<layout>_plan_r1pro.json   reference-solution plan (docs/R1PRO.md "Plan")
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

from .. import genie_task as GT
from ..schema import AssetMeta, Layout, RobotCard, SceneMeta, TaskSpec
from . import r1pro as R1

MANIFEST = "manifest_r1pro.json"
TASK_DIR = "r1pro_tasks"
ASSETS_CTR = "/geniesim_assets"
PLAN_TEMPLATES = ("pick_place", "place_on", "place_slot", "shelf_to_cart", "cart_to_surface")
NAV_TEMPLATES = ("nav_point", "nav_goto", "nav_avoid")
GRASP_MARGIN_M = 0.0        # r1pro_hand limits are object widths already (s3 adds rules.GRASP_MARGIN_M for s1)


def _rel_assets(ctx, host_path: str) -> str:
    root = next((h for h, c in ctx.p.path_map if c == ASSETS_CTR), None)
    hp = str(host_path)
    return hp[len(root) + 1:] if root and hp.startswith(root) else hp


def grasp_type(width_m: float) -> str:
    lim = R1.hand_limits()
    return "pinch" if width_m <= lim.get("pinch", 0.0) - GRASP_MARGIN_M else "power"


def ceiling_z(scene: Optional[SceneMeta], xy, z: float) -> Optional[float]:
    """top z of the lowest scene surface above (x, y, z) (the shelf board over a layer), None if open above"""
    if scene is None:
        return None
    from shapely.geometry import Point, Polygon
    pt = Point(float(xy[0]), float(xy[1]))
    tops = []
    for s in scene.surfaces:
        if s.top_z > z + 0.03 and s.polygon and len(s.polygon) >= 3 and Polygon(s.polygon).buffer(0.02).contains(pt):
            tops.append(float(s.top_z))
    return round(min(tops), 4) if tops else None


def plan(task: TaskSpec, layout: Layout, assets: Dict[str, AssetMeta], scene: Optional[SceneMeta] = None) -> dict:
    """reference-solution plan of one layout for bmkgen/oracle_server_r1pro.py: start, stances (grasp / place or the
    nav goal), the object, its s1 grasps (object frame) that fit the Wuji hand, place target / drop point. Poses are
    re-read from ground truth at run time."""
    sites = layout.params.get("sites") or []
    out = {"task_id": task.task_id, "layout": layout.name, "template": task.template, "arm": "right",
           "start": [float(layout.robot_xy[0]), float(layout.robot_xy[1]), float(layout.robot_yaw_deg)]}
    if task.template in NAV_TEMPLATES:
        geo = layout.params.get("geo") or {}
        goal = geo.get("goal_stance") or (sites[0]["stance"] if sites else None)
        if goal is None:
            out["error"] = "navigation layout without a goal stance"
            return out
        out.update(kind="nav", sites=[{"key": "goal", "stance": [float(v) for v in goal]}])
        return out
    if task.template not in PLAN_TEMPLATES:
        out["error"] = f"template {task.template}: not supported by the R1 Pro reference solution yet"
        return out
    g = next((t for st in sites for t in st.get("targets", []) if t.get("kind") == "grasp"), None)
    pl = next((t for st in sites for t in st.get("targets", []) if t.get("kind") in ("place", "drop")), None)
    if g is None or pl is None or len(sites) < 2:
        out["error"] = "layout without a grasp site and a place site"
        return out
    mode = "drop" if pl.get("kind") == "drop" else "place"
    if mode == "drop":                     # container point (container frame) -> world: object origin released there
        cpl = next(((x.xyz, x.yaw_deg) for x in layout.placements if x.prim == pl["obj"]), None)
        fo = (layout.params.get("floor_objects") or {}).get(pl["obj"])
        if cpl is None and fo:
            cpl = ((fo["xy"][0], fo["xy"][1], fo["z"]), fo.get("yaw_deg", 0.0))
        if cpl is None:
            out["error"] = f"drop target container {pl['obj']} not placed"
            return out
        (cx, cy, cz), cyaw = cpl
        c, s_ = math.cos(math.radians(cyaw)), math.sin(math.radians(cyaw))
        lx, ly, lz = pl["local"]
        pl = dict(pl, xyz=[cx + c * lx - s_ * ly, cy + s_ * lx + c * ly, cz + lz])
    aid = next((x.asset_id for x in layout.placements if x.prim == g["obj"]), None)
    a = assets.get(aid)
    wmax = R1.max_width() - GRASP_MARGIN_M
    out.update(kind="pick_place", obj=GT.obj_name(g["obj"]), obj_prim=g["obj"], asset_id=aid,
               size_m=list(a.size_m) if a else None, bottom_offset_m=float(a.bottom_offset_m) if a else 0.0,
               com=list(a.com) if a else [0.0, 0.0, 0.0],
               grasps=[{"kind": x.kind, "pos": list(x.pos), "approach": list(x.approach), "closing": list(x.closing),
                        "width_m": float(x.width_m), "score": float(x.score), "grasp_type": grasp_type(float(x.width_m))}
                       for x in (a.grasps if a else []) if x.width_m <= wmax and x.kind != "handle"],
               sites=[{"key": "grasp", "stance": [float(v) for v in sites[0]["stance"]]},
                      {"key": "place", "stance": [float(v) for v in sites[1]["stance"]], "xyz": [float(v) for v in pl["xyz"]],
                       "mode": mode}])
    top = task.template == "cart_to_surface"          # out of the cart basket: hand from above
    out["grasps"] = [x for x in out["grasps"] if (x["approach"][2] < -0.5) == top] or out["grasps"]
    out["grasp_mode"] = "top" if top else "side"
    gpl = next((x for x in layout.placements if x.prim == g["obj"]), None)
    if gpl is not None:                    # shelf board above the grasp / place point (s5 plan check: hand below it)
        cz = ceiling_z(scene, gpl.xyz[:2], float(gpl.xyz[2]))
        if cz is not None:
            out["sites"][0]["ceiling_z"] = cz
    cz = ceiling_z(scene, pl["xyz"][:2], float(pl["xyz"][2]))
    if cz is not None and mode == "place":
        out["sites"][1]["ceiling_z"] = cz
    if not out["grasps"]:
        out["error"] = f"{aid}: no grasp fits the Wuji hand ({R1.max_width()} m)"
    return out


def add_routes(out: dict, layout: Layout) -> dict:
    """s5 nav routes into the plan sites: site i gets the route of the i-th nav stance key (pick/place: src -> grasp,
    dst -> place; nav: goal), [[x, y, yaw_deg], ...] ending at / near the site's stance (the oracle drives through it)"""
    nav = layout.params.get("_nav") or {}
    paths = nav.get("paths") or {}
    keys = nav.get("site_keys") or list((nav.get("stances") or {}).keys()) or list(paths.keys())
    for site, k in zip(out.get("sites") or [], keys):
        r = paths.get(k)
        if r:
            site["route"] = [[round(float(v), 4) for v in w] for w in r]
            site["route_key"] = k
    return out


def torso_hint(layout: Layout) -> Optional[dict]:
    """torso joints (rad, torso_joint1..4) the s5 plan check solved the grasp / place with (robots/r1pro_reach)"""
    d = ((layout.checks or {}).get("plan") or {}).get("detail") or {}
    if not d.get("torso_grasp"):
        return None
    return {"joints": list(R1.TORSO), "grasp": d.get("torso_grasp"), "place": d.get("torso_place")}


def init_deg() -> Dict[str, float]:
    return R1.deg(R1.init_joints())


def write_task_usd(f: Path, objects_layer: str, background_ctr: str, robot_usd_ctr: str, start, task_info: dict,
                   init: Dict[str, float], layout_json: dict) -> Path:
    from pxr import Gf, Sdf, Usd, UsdGeom
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists():
        f.unlink()
    layer = Sdf.Layer.CreateNew(str(f))
    layer.subLayerPaths.append(str(objects_layer))
    layer.subLayerPaths.append(background_ctr)
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(stage.OverridePrim("/World"))
    task = stage.DefinePrim("/World/Task", "Scope")
    task.SetCustomDataByKey("task", {k: (json.dumps(v) if isinstance(v, (tuple, list, dict)) else v) for k, v in task_info.items()})
    robot = UsdGeom.Xform.Define(stage, "/World/Robot")
    robot.GetPrim().GetReferences().AddReference(robot_usd_ctr)
    x, y, yaw = float(start[0]), float(start[1]), float(start[2])
    robot.ClearXformOpOrder()
    pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y, R1.BASE_HEIGHT_M))
    robot.AddTransformOp(opSuffix="pose").Set(pose)
    robot.GetPrim().SetCustomDataByKey("r1pro", {"start": [x, y, yaw], "base_joints": json.dumps(R1.BASE_JOINTS),
                                                 "note": "base on the virtual joints, relative to this Xform"})
    layer.customLayerData = {"init_joint_positions_deg": init, "layout_json": json.dumps(layout_json, ensure_ascii=False),
                             "robot": "r1pro_wuji", "source": "generative-sim-bmk bmkgen/robots/r1pro_task.py"}
    layer.Save()
    return f


def build_layout(ctx, task: TaskSpec, layout: Layout, scene: SceneMeta, assets: Dict[str, AssetMeta],
                 card: Optional[RobotCard]) -> dict:
    p = ctx.p
    r = p.robot
    i = GT.layout_index(layout)
    name = GT.task_name(p.name, task.task_id, i)
    if layout.parent and "_" in layout.name:
        name += "_" + GT.slug(layout.name.split("_", 1)[1]).lower()
    GT.normalize(task, layout)
    objs = []
    for pl in layout.placements:
        a = assets.get(pl.asset_id)
        usd = a.usd if a and a.usd else next((x["path"] for x in p.assets if x["id"] == pl.asset_id), "")
        objs.append({"name": GT.obj_name(pl.prim), "asset_id": pl.asset_id, "usd": ctx.ctr(usd),
                     "xyz": [float(v) for v in pl.xyz], "yaw": float(pl.yaw_deg)})
        phys = (layout.params.get("physics") or {}).get(GT.obj_name(pl.prim))
        if phys:
            objs[-1]["physics"] = dict(phys)
    scene_dir = p.scene.get("genie_scene_dir", "")
    bg = p.scene.get("genie_scene_usd") or (scene_dir.rstrip("/") + "/background.usda")
    moved = layout.params.get("moved_scene_objects") or []
    freeze = GT.scene_props(ctx, bg) if p.scene.get("freeze_props") else []
    enable = GT.disabled_colliders(ctx, bg) if p.scene.get("enable_collisions") else []
    if moved or freeze or enable:
        bg = GT.write_wrapper(ctx, name, bg, moved, freeze, enable)
    d = ctx.out / TASK_DIR / name
    ov = p.scene.get("physics_overrides")
    files = GT.write_scene(d, objs, ctx.local(ov) if ov else None, f"bmkgen {p.name} {task.task_id} {layout.name} (R1 Pro)",
                           f"{GT.slug(p.name)}_{name}")
    instr_en = (task.instructions_en or [task.task_id])[0]
    instr_zh = (task.instructions_zh or [instr_en])[0]
    start = (layout.robot_xy[0], layout.robot_xy[1], layout.robot_yaw_deg)
    info = {"task_id": task.task_id, "layout": layout.name, "instruction_en": instr_en, "instruction_zh": instr_zh,
            "robot_xy": [float(start[0]), float(start[1])], "robot_yaw_deg": float(start[2]),
            "source": "generative-sim-bmk", "project": p.name}
    f = write_task_usd(ctx.out / TASK_DIR / f"{name}.usda", ctx.ctr(str(d / "scene.usda")), f"{ASSETS_CTR}/{bg}",
                       ctx.ctr(r.get("usd", "")), start, info, init_deg(),
                       {"task_id": task.task_id, "layout": layout.name, "stances": layout.params.get("_nav", {}).get("stances")})
    files.append(f)
    t_max_steps = int(round(task.t_max_s * R1.CONTROL_HZ))
    pl_ = add_routes(plan(task, layout, assets, scene), layout)
    th = torso_hint(layout)
    if th and pl_.get("kind") == "pick_place":
        pl_["torso_hint"] = th
    plan_path = ctx.path("s6_build", task.task_id, f"{layout.name}_plan_r1pro.json")
    plan_path.write_text(json.dumps(pl_, indent=1))
    return {"task": name, "task_id": task.task_id, "layout": layout.name, "template": task.template,
            "spec": task.card_yaml, "card_id": task.bindings.get("card_id"), "platform": r.get("platform", "r1pro_wuji"),
            "bindings": GT.card_bindings(task, layout, scene, assets), "robot": [float(v) for v in start],
            "arm": "right", "route": (layout.params.get("_nav") or {}).get("paths"),
            "stances": (layout.params.get("_nav") or {}).get("stances"),
            "scene_usd": _rel_assets(ctx, str(f)), "instruction": instr_en, "instruction_zh": instr_zh,
            "t_max_steps": t_max_steps, "control_hz": R1.CONTROL_HZ, "physics_hz": R1.PHYSICS_HZ,
            "objects": objs, "plan": str(plan_path), "files": [str(x) for x in files]}


def write_contract(path: Path, objs: List[dict], assets: Dict[str, AssetMeta]) -> Path:
    import yaml
    GT.write_contract(path, objs, assets)
    d = yaml.safe_load(path.read_text())
    for c in d["categories"].values():
        for inst in c["instances"]:
            inst["prim"] = inst["prim"].replace("/Workspace/Objects/", "/World/Objects/")
    d.update(source="generative-sim-bmk bmkgen/robots/r1pro_task.py (foreground objects, Galaxea R1 Pro + Wuji runner)",
             robot_radius_m=R1.FOOTPRINT_RADIUS_M, control_hz=R1.CONTROL_HZ, grip_nominal_n=0)
    path.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False))
    return path


def build_all(ctx, tasks: List[TaskSpec], layouts: Dict[str, List[Layout]], scene: SceneMeta,
              assets: Dict[str, AssetMeta], card: Optional[RobotCard]) -> List[dict]:
    man, objs_all = [], []
    for t in tasks:
        for L in layouts.get(t.task_id, []):
            e = build_layout(ctx, t, L, scene, assets, card)
            man.append(e)
            objs_all += e["objects"]
    contract = write_contract(ctx.out / "contract.yaml", objs_all, assets)
    for e in man:
        e["contract"] = str(contract)
    (ctx.out / MANIFEST).write_text(json.dumps(man, indent=1, ensure_ascii=False))
    return man
