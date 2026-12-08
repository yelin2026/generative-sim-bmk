"""s6 for the Unitree G1 (robot.preset g1): one task USD per layout for evaluate_sim_bmk's G1 runner
(tools/g1/run_episode.py --scene), in the layout kosmo/build_tasks.py writes for the hand-made kosmo G1 tasks:

  <out>/g1_tasks/<name>.usda           root layer: customLayerData {init_joint_positions_deg, layout_json}
      subLayers  <out>/g1_tasks/physics_overrides.usda   BMK1 Dex1 physics (robots/g1_dex1_physics.usda: finger mimic,
                                                    rubber pads; the runner does not load it, kosmo task files sublayer it too)
                 <out>/g1_tasks/<name>/scene.usda   foreground objects /World/Objects/<Name> (genie_task.write_scene:
                                                    payload + pose, contact report, physics overrides / s10 values)
                 /geniesim_assets/<background>      scene USD or the per-layout wrapper (genie_task.write_wrapper)
      /World/Task      customData task {task_id, layout, instruction_en / zh, robot_xy, robot_yaw_deg, source}
      /World/Robot     G1 USD reference (the runner swaps in its own Dex1 USD), pose at the layout's start, pelvis at
                       PELVIS_Z; base-fix USD: root_joint frame0 pinned there (the runner moves it for --start-pose)
      /World/Robot/d435_link/head_cam   head camera (same as kosmo/build_tasks.py)
  <out>/contract.yaml   prims /World/Objects/<Name> (the runner's OBJECTS_ROOT)
  <out>/manifest_g1.json   per layout: task, task_id, layout, spec, platform g1_dex1, base, bindings, robot (start),
                       arm, instruction, scene_usd (the task USD relative to the assets root), control_hz, t_max_steps,
                       objects, stances / route (reference solution only), files
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

from .. import genie_task as GT
from ..schema import AssetMeta, Layout, RobotCard, SceneMeta, TaskSpec
from . import g1 as G1

MANIFEST = "manifest_g1.json"
ASSETS_CTR = "/geniesim_assets"


def _rel_assets(ctx, host_path: str) -> str:
    """host path under the assets root -> path relative to it (the manifest's scene_usd convention)"""
    root = next((h for h, c in ctx.p.path_map if c == ASSETS_CTR), None)
    hp = str(host_path)
    return hp[len(root) + 1:] if root and hp.startswith(root) else hp


def write_task_usd(f: Path, physics_layer: str, objects_layer: str, background_ctr: str, robot_usd_ctr: str, start, task_info: dict,
                   init_deg: Dict[str, float], fixed_base: bool, layout_json: dict) -> Path:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists():
        f.unlink()
    layer = Sdf.Layer.CreateNew(str(f))
    layer.subLayerPaths.append(physics_layer)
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
    pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y, G1.PELVIS_Z))
    robot.AddTransformOp(opSuffix="pose").Set(pose)
    if fixed_base:
        rj = UsdPhysics.Joint(stage.OverridePrim("/World/Robot/root_joint"))
        rj.CreateLocalPos0Attr().Set(Gf.Vec3f(x, y, G1.PELVIS_Z))
        q = Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw).GetQuat()
        rj.CreateLocalRot0Attr().Set(Gf.Quatf(q.GetReal(), *[float(v) for v in q.GetImaginary()]))
    for jn, deg in init_deg.items():
        j = stage.OverridePrim(f"/World/Robot/joints/{jn}")
        j.CreateAttribute("drive:angular:physics:targetPosition", Sdf.ValueTypeNames.Float).Set(float(deg))
    cam = UsdGeom.Camera.Define(stage, "/World/Robot/d435_link/head_cam")
    cam.CreateFocalLengthAttr(11.0)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50))
    cam.AddTransformOp().Set(Gf.Matrix4d(0, -1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0, 0, 0, 1))
    layer.customLayerData = {"init_joint_positions_deg": init_deg, "layout_json": json.dumps(layout_json, ensure_ascii=False),
                             "source": "generative-sim-bmk bmkgen/robots/g1_task.py"}
    layer.Save()
    return f


PLAN_TEMPLATES = ("pick_place", "place_on", "place_slot", "shelf_to_cart", "cart_to_surface")   # oracle_server_g1.py
# squat (runner action base_height, SONIC): pelvis heights the runner reaches (run_episode SQUAT_TABLE) and how far the
# item centre must be above the pelvis for the level palm (oracle IK table 12-07: centre 0.10 above the pelvis reaches
# 0.30-0.40 m ahead, 0.02 below does not)
SQUAT_LEVELS = (0.640, 0.567, 0.519)
ITEM_ABOVE_PELVIS_M = 0.02      # side grasp from here up (the s5 plan check with jitter decides the reach)
TOP_ABOVE_PELVIS_M = -0.07    # top grasp: grip centre down to this below the pelvis (IK table 12-07: -0.05 at
                              # 0.30 m ahead costs 0-0.02, -0.10 costs 0.02-0.05)


# 12-07 sub-tests sub_c1D / c2D / c3D looked like 34-40 cm squat drift (SQUAT was off since); 12-08 g1-squat-loco:
# SONIC squat + reach drifts 1-3 cm, the big numbers were the hand pushing on furniture and the walk-back counted as
# drift. Squatting works with the runner ARM_CONTACT_STOP (oracle ORACLE_ARM_STOP=1); G1_SQUAT=1 turns it on (default
# off: the accepted standing packages stay as they are).
SQUAT = os.environ.get("G1_SQUAT", "0") == "1"


def pelvis_for(z_item: float, top: bool = False) -> float:
    """pelvis height to work at for an item (grip centre) at z_item: standing if high enough, else the highest squat
    (SQUAT) or None (too low for the standing G1)"""
    need = TOP_ABOVE_PELVIS_M if top else ITEM_ABOVE_PELVIS_M
    if z_item - G1.PELVIS_Z >= need:
        return G1.PELVIS_Z
    if not SQUAT:
        return None
    for z in SQUAT_LEVELS:
        if z_item - z >= need:
            return z
    return SQUAT_LEVELS[-1]
NAV_TEMPLATES = ("nav_point", "nav_goto", "nav_avoid")   # walk to the goal stance, stop facing the landmark


def plan(task: TaskSpec, layout: Layout, assets: Dict[str, AssetMeta]) -> dict:
    """reference-solution plan of one layout for bmkgen/oracle_server_g1.py: the object, its s1 grasps (object frame;
    side grasps whose pads would hit the support are already gone), the grasp and place stances of s5 and the place
    target. Poses are re-read from ground truth at run time; the stances are where to walk."""
    sites = layout.params.get("sites") or []
    out = {"task_id": task.task_id, "layout": layout.name, "template": task.template, "arm": "right",
           "start": [float(layout.robot_xy[0]), float(layout.robot_xy[1]), float(layout.robot_yaw_deg)], "steps": []}
    if task.template in NAV_TEMPLATES:
        geo = layout.params.get("geo") or {}
        goal = geo.get("goal_stance") or (sites[0]["stance"] if sites else None)
        if goal is None:
            out["error"] = "navigation layout without a goal stance"
            return out
        out.update(kind="nav", sites=[{"key": "goal", "stance": [float(v) for v in goal]}])
        return out
    if task.template not in PLAN_TEMPLATES:
        out["error"] = f"template {task.template}: not supported by the G1 reference solution yet"
        return out
    g = next((t for st in sites for t in st.get("targets", []) if t.get("kind") == "grasp"), None)
    pl = next((t for st in sites for t in st.get("targets", []) if t.get("kind") in ("place", "drop")), None)
    if g is None or pl is None or len(sites) < 2:
        out["error"] = "layout without a grasp site and a place site"
        return out
    mode = "drop" if pl.get("kind") == "drop" else "place"
    if mode == "drop":                     # container point (container frame) -> world: item origin released there
        cpl = next(((x.xyz, x.yaw_deg) for x in layout.placements if x.prim == pl["obj"]), None)
        fo = (layout.params.get("floor_objects") or {}).get(pl["obj"])     # s5: floor objects are not placements yet
        if cpl is None and fo:
            cpl = ((fo["xy"][0], fo["xy"][1], fo["z"]), fo.get("yaw_deg", 0.0))
        if cpl is None:
            out["error"] = f"drop target container {pl['obj']} not placed"
            return out
        (cx, cy, cz), cyaw = cpl
        c, s_ = math.cos(math.radians(cyaw)), math.sin(math.radians(cyaw))
        lx, ly, lz = pl["local"]
        pl = dict(pl, xyz=[cx + c * lx - s_ * ly, cy + s_ * lx + c * ly, cz + lz])
    name = GT.obj_name(g["obj"])
    aid = next((x.asset_id for x in layout.placements if x.prim == g["obj"]), None)
    a = assets.get(aid)
    out.update(obj=name, obj_prim=g["obj"], asset_id=aid,
               size_m=list(a.size_m) if a else None, bottom_offset_m=float(a.bottom_offset_m) if a else 0.0,
               com=list(a.com) if a else [0.0, 0.0, 0.0],
               grasps=[{"kind": x.kind, "pos": list(x.pos), "approach": list(x.approach), "closing": list(x.closing),
                        "width_m": float(x.width_m), "score": float(x.score)} for x in (a.grasps if a else [])
                       if x.width_m <= G1.DEX1["max_width_m"] - 0.01],
               sites=[{"key": "grasp", "stance": [float(v) for v in sites[0]["stance"]]},
                      {"key": "place", "stance": [float(v) for v in sites[1]["stance"]], "xyz": [float(v) for v in pl["xyz"]],
                       "mode": mode}])
    gpl = next((x for x in layout.placements if x.prim == g["obj"]), None)
    zc = float(gpl.xyz[2]) + float((list(a.com) if a else [0, 0, 0])[2]) if gpl else G1.PELVIS_Z + 0.1
    # level palm (side grasp) when the item centre is high enough standing, else fingers down (top grasp)
    top = zc - G1.PELVIS_Z < ITEM_ABOVE_PELVIS_M
    if top and SQUAT and pelvis_for(zc, False) is not None and zc - SQUAT_LEVELS[-1] >= ITEM_ABOVE_PELVIS_M:
        top = False                       # squat to a level-palm side grasp (top grasps from the low table knocked
                                          # the apple off in 10 of 10 layouts, 12-07 batch 3)
    out["grasps"] = [x for x in out["grasps"] if (x["approach"][2] < -0.5) == top] or out["grasps"]
    out["sites"][0]["pelvis_z"] = pelvis_for(zc, top)
    out["sites"][1]["pelvis_z"] = pelvis_for(float(pl["xyz"][2]) + (float(a.com[2]) if a else 0.0), top)
    out["grasp_mode"] = "top" if top else "side"
    for k in (0, 1):
        if out["sites"][k]["pelvis_z"] is None:
            out["error"] = (f"{out['sites'][k]['key']} height {zc if k == 0 else pl['xyz'][2]:.3f} m: too low for the "
                            f"standing G1 ({'top' if top else 'side'} grasp; squatting drifts, g1_task.SQUAT)")
            return out
    if not out["grasps"]:
        out["error"] = f"{aid}: no grasp fits the Dex1 ({G1.DEX1['max_width_m']} m)"
    return out


def init_deg() -> Dict[str, float]:
    return {j: round(math.degrees(v), 3) for s in ("left", "right") for j, v in G1.tucked(s).items()}


def build_layout(ctx, task: TaskSpec, layout: Layout, scene: SceneMeta, assets: Dict[str, AssetMeta],
                 card: Optional[RobotCard]) -> dict:
    p = ctx.p
    r = p.robot
    base = r.get("base", "floating")
    ctl = G1.control(base)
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
    d = ctx.out / "g1_tasks" / name
    ov = p.scene.get("physics_overrides")
    files = GT.write_scene(d, objs, ctx.local(ov) if ov else None, f"bmkgen {p.name} {task.task_id} {layout.name} (G1)",
                           f"{GT.slug(p.name)}_{name}")
    instr_en = (task.instructions_en or [task.task_id])[0]
    instr_zh = (task.instructions_zh or [instr_en])[0]
    start = (layout.robot_xy[0], layout.robot_xy[1], layout.robot_yaw_deg)
    info = {"task_id": task.task_id, "layout": layout.name, "instruction_en": instr_en, "instruction_zh": instr_zh,
            "robot_xy": [float(start[0]), float(start[1])], "robot_yaw_deg": float(start[2]),
            "source": "generative-sim-bmk", "project": p.name}
    phys = ctx.out / "g1_tasks" / "physics_overrides.usda"
    if not phys.exists() or phys.read_bytes() != G1.PHYSICS_LAYER.read_bytes():
        phys.write_bytes(G1.PHYSICS_LAYER.read_bytes())
    files.append(phys)
    f = write_task_usd(ctx.out / "g1_tasks" / f"{name}.usda", ctx.ctr(str(phys)), ctx.ctr(str(d / "scene.usda")), f"{ASSETS_CTR}/{bg}",
                       ctx.ctr(r.get("usd", "")), start, info, init_deg(), base == "fixed",
                       {"task_id": task.task_id, "layout": layout.name, "stances": layout.params.get("_nav", {}).get("stances")})
    files.append(f)
    t_max_steps = int(round(task.t_max_s * float(ctl["control_hz"])))
    plan_path = ctx.path("s6_build", task.task_id, f"{layout.name}_plan_g1.json")
    plan_path.write_text(json.dumps(plan(task, layout, assets), indent=1))
    return {"task": name, "task_id": task.task_id, "layout": layout.name, "template": task.template,
            "spec": task.card_yaml, "card_id": task.bindings.get("card_id"), "platform": r.get("platform", "g1_dex1"),
            "base": base, "bindings": GT.card_bindings(task, layout, scene, assets), "robot": list(start),
            "arm": "right", "route": (layout.params.get("_nav") or {}).get("paths"), "stances": (layout.params.get("_nav") or {}).get("stances"),
            "scene_usd": _rel_assets(ctx, str(f)), "instruction": instr_en, "instruction_zh": instr_zh,
            "t_max_steps": t_max_steps, "control_hz": ctl["control_hz"], "physics_hz": ctl["physics_hz"],
            "objects": objs, "plan": str(plan_path), "files": [str(x) for x in files]}


def write_contract(path: Path, objs: List[dict], assets: Dict[str, AssetMeta]) -> Path:
    import yaml
    GT.write_contract(path, objs, assets)
    d = yaml.safe_load(path.read_text())
    for c in d["categories"].values():
        for inst in c["instances"]:
            inst["prim"] = inst["prim"].replace("/Workspace/Objects/", "/World/Objects/")
    d.update(source="generative-sim-bmk bmkgen/robots/g1_task.py (foreground objects, Unitree G1 runner)",
             robot_radius_m=G1.FOOTPRINT_RADIUS_M, control_hz=G1.control("floating")["control_hz"],
             grip_nominal_n=0)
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
