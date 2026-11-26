"""s1_annotate: 资产语义与可操作性标注

Input : s0 meta + normalized USD
Output: artifacts/s1_annotate/<id>.json (AssetMeta complete), renders/<id>_{front,side,top}.png,
        <id>/asset.usda (thin layer over the s0 USD with the mass / friction this stage filled in; AssetMeta.usd)
  category/name/aliases: provided asset.json -> LLM on renders + file name (llm) -> review
  grasps      : provided interaction points -> antipodal sampling on the collider mesh, filtered by the robot's
                gripper width from s3 if available (code); handle parts by name/LLM (llm) -> score
  mass/COM    : solid volume x DENSITY_BY_CATEGORY[category] (code + default -> review if it matters)
  friction    : FRICTION_BY_MATERIAL[material], material from category / LLM (default/llm -> review)
  stable poses: trimesh.poses.compute_stable_poses (code)
  container   : cavity detection by ray casting from above inside the bbox (code) -> inner box
  joints      : handle prim near the moving link's free edge (code) + LLM confirmation from renders
Checks: at least one grasp with width <= gripper max - GRASP_MARGIN_M (else the object is marked non-graspable)

Notes: category is a coarse class from CATEGORIES (the fine name goes to aliases). The gripper width is read from
artifacts/s3_robot/robot_card.json when it exists (s3 runs later; PROJECT_KEYS includes `robot` so a robot change
reruns this stage), else G2 90d parallel gripper DEFAULT_GRIPPER_MAX_W.
"""
from __future__ import annotations

import ast
import json
import os
import traceback
from pathlib import Path

import numpy as np

from .. import geom, rules
from ..schema import AssetMeta, Grasp, RobotCard

needs_isaac = False
USES_LLM = True
PROJECT_KEYS: list = ["assets", "robot"]
CODE_DEPS: list = ["geom.py"]

DEFAULT_GRIPPER_MAX_W = 0.10
CATEGORIES = ["fruit", "bottle", "can", "box", "kettle", "cup", "cart", "basket", "appliance", "cabinet", "other"]
CONTAINERS = ("cart", "basket")
MATERIALS = [k for k in rules.FRICTION_BY_MATERIAL if k != "default"]
MATERIAL_OF = {"fruit": "fruit", "bottle": "plastic", "can": "metal", "box": "paper", "kettle": "metal", "cup": "glass",
               "cart": "metal", "basket": "plastic", "appliance": "metal", "cabinet": "metal"}
NAME_ZH = {"fruit": "水果", "bottle": "瓶装饮料", "can": "罐装饮料", "box": "盒子", "kettle": "水壶", "cup": "杯子",
           "cart": "购物车", "basket": "篮子", "appliance": "电器", "cabinet": "柜子", "other": "物品"}
KEYWORDS = [  # (substring of id / path / hints, category, fine name zh) - first match wins
    ("orange_juice", "bottle", "橙汁"), ("grape_juice", "bottle", "葡萄汁"), ("juice", "bottle", "果汁"),
    ("cola", "can", "可乐"), ("soda", "can", "汽水"), ("can_", "can", "罐子"),
    ("orange", "fruit", "橙子"), ("apple", "fruit", "苹果"), ("banana", "fruit", "香蕉"), ("lemon", "fruit", "柠檬"),
    ("pear", "fruit", "梨"), ("fruit", "fruit", "水果"),
    ("bottle", "bottle", "瓶子"), ("beverage", "bottle", "饮料"), ("water", "bottle", "水"),
    ("shopping_cart", "cart", "购物车"), ("cart", "cart", "推车"), ("trolley", "cart", "推车"),
    ("basket", "basket", "篮子"), ("microwave", "appliance", "微波炉"), ("oven", "appliance", "烤箱"),
    ("cabinet", "cabinet", "柜子"), ("drawer", "cabinet", "抽屉柜"), ("fridge", "cabinet", "冰箱"),
    ("thermos", "kettle", "保温壶"), ("kettle", "kettle", "水壶"), ("mug", "cup", "马克杯"), ("cup", "cup", "杯子"),
    ("box", "box", "盒子"),
]
SIZE_RANGE = {"fruit": (0.02, 0.25), "bottle": (0.05, 0.5), "can": (0.05, 0.3), "cup": (0.04, 0.3),
              "kettle": (0.1, 0.5), "cart": (0.4, 1.6), "basket": (0.15, 0.8), "appliance": (0.15, 1.2),
              "cabinet": (0.2, 2.5), "box": (0.02, 1.0), "other": (0.0, 10.0)}
LLM_SYSTEM = ("You label 3D assets for a robot manipulation benchmark. Look at the orthographic renders (grey shading, "
              "same scale in all views) and use the file path and hints. Answer only with the JSON object.")
LLM_SCHEMA = {"type": "object", "properties": {
    "category": {"type": "string", "enum": CATEGORIES},
    "fine_name_en": {"type": "string"},
    "name_zh": {"type": "string", "description": "short everyday Chinese name, e.g. 橙子 / 可乐 / 购物车"},
    "aliases": {"type": "array", "items": {"type": "string"}, "description": "other Chinese / English names"},
    "material": {"type": "string", "enum": MATERIALS, "description": "material of the outer surface a gripper touches"},
    "confidence": {"type": "number"}},
    "required": ["category", "name_zh", "aliases", "material", "confidence"]}


def provided(ctx) -> bool:
    return False


def run(ctx) -> dict:
    s0 = ctx.art / "s0_ingest"
    res = {"ok": True, "assets": {}, "failed": []}
    maxw, wsrc = gripper_width(ctx)
    for a in ctx.p.assets:
        aid = a["id"]
        mp = s0 / aid / "meta.json"
        if not mp.exists():
            res["failed"].append(aid)
            ctx.review.add(f"s1.{aid}.no_s0", "s1_annotate", f"{aid}: no s0 meta (ingest failed)", source="code", blocking=True)
            continue
        try:
            m = annotate_one(ctx, AssetMeta.load(mp), maxw, wsrc)
            res["assets"][aid] = {"category": m.category, "name_zh": m.name_zh, "mass_kg": round(m.mass_kg, 3),
                                  "grasps": len(m.grasps), "min_grasp_w": round(min([g.width_m for g in m.grasps], default=0), 4),
                                  "container": m.container_inner is not None}
            ctx.log(f"[s1_annotate] {aid}: {res['assets'][aid]}")
        except Exception as e:
            ctx.log(f"[s1_annotate] {aid} FAILED: {type(e).__name__}: {e}")
            ctx.review.add(f"s1.{aid}.annotate_failed", "s1_annotate", f"{aid}: annotation failed: {type(e).__name__}: {e}",
                           evidence={"trace": traceback.format_exc()[-1500:]}, source="code", blocking=True)
            res["failed"].append(aid)
    res["gripper_max_width_m"], res["gripper_source"] = maxw, wsrc
    return res


def gripper_width(ctx):
    p = ctx.art / "s3_robot" / "robot_card.json"
    if p.exists():
        try:
            card = RobotCard.load(p)
            ws = [g.max_width_m for g in card.grippers.values() if g.max_width_m]
            if ws:
                return float(max(ws)), "robot_card"
        except Exception as e:
            ctx.log(f"[s1_annotate] robot_card unreadable ({e}); default gripper width")
    return DEFAULT_GRIPPER_MAX_W, "default"


# ----------------------------------------------------------------------------- one asset
def annotate_one(ctx, m: AssetMeta, maxw: float, wsrc: str) -> AssetMeta:
    aid = m.asset_id
    st = geom.open_stage(m.usd)
    root = st.GetDefaultPrim().GetPath()
    vis = geom.prim_mesh(st, root)
    renders = geom.render_views(vis, ctx.path("s1_annotate", "renders", "x").parent, aid)
    _semantics(ctx, m, vis, renders)
    _physics(ctx, m, vis)
    _grasps(ctx, m, st, vis, maxw, wsrc)
    if not m.articulated:
        m.stable_poses = [T.ravel().tolist() for T, _ in geom.stable_poses(vis)]
        m.source["stable_poses"] = "code"
    if m.category in CONTAINERS:
        if m.container_inner is None:
            cav = geom.cavity_box(vis)
            m.container_inner = {"lo": cav["lo"], "hi": cav["hi"]} if cav else None
            m.source["container_inner"] = "code"
        if m.container_inner is None:
            ctx.review.add(f"s1.{aid}.container", "s1_annotate", f"{aid}: category {m.category} but no cavity found",
                           source="code", blocking=True)
    else:
        m.container_inner = None
        m.source.pop("container_inner", None)
    m.usd = str(_write_layer(ctx, m))
    m.save(ctx.path("s1_annotate", f"{aid}.json"))
    return m


def _provided_json(src: str):
    d = Path(src).parent
    p = d / "asset.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return None
    return None


def _hints(src: str) -> dict:
    """free-text metadata shipped next to the file (genie description.py / object_parameters.json): LLM evidence only"""
    d, out = Path(src).parent, {}
    try:
        if (d / "description.py").exists():
            out["description"] = ast.literal_eval((d / "description.py").read_text().strip())
    except Exception:
        pass
    try:
        if (d / "object_parameters.json").exists():
            o = json.loads((d / "object_parameters.json").read_text())
            out["parameters"] = {k: o[k] for k in ("category", "semantic_name", "color") if k in o}
    except Exception:
        pass
    return out


def _keyword(text: str):
    t = text.lower()
    for k, cat, zh in KEYWORDS:
        if k in t:
            return cat, zh, k
    return None


def _semantics(ctx, m: AssetMeta, vis, renders):
    aid = m.asset_id
    pj = _provided_json(m.src)
    desc = (pj or {}).get("description") or {}
    if desc.get("category") or desc.get("name"):
        fine = str(desc.get("category", ""))
        kw = _keyword(f"{fine} {aid}")
        m.category = fine if fine in CATEGORIES else (kw[0] if kw else "other")
        m.name_zh = desc.get("name") or (kw[1] if kw else NAME_ZH[m.category])
        m.aliases = list(dict.fromkeys([x for x in [fine] + list(desc.get("aliases", [])) if x and x != m.category]))
        m.source.update(category="provided", name_zh="provided", aliases="provided")
        _drop_stale(ctx, f"s1.{aid}.category")
        mats = [x.get("material", "") for x in (pj.get("visual") or {}).get("materials", [])]
        m.notes.append(f"material from asset.json: {mats}" if mats else "no material in asset.json")
        m.source["material"] = "default"
        _material_note(m, MATERIAL_OF.get(m.category, "default"))
        return
    hints = _hints(m.src)
    size = [round(x, 3) for x in m.size_m]
    rel = "/".join(Path(m.src).parts[-4:])
    prompt = (f"Asset id: {aid}\nFile: {rel}\nBounding box (x, y, z; z is up) in metres: {size}\n"
              f"Articulated: {m.articulated} (joints: {[j.name for j in m.joints]})\n"
              f"Hints shipped with the file: {json.dumps(hints, ensure_ascii=False) if hints else 'none'}\n"
              "Classify the object: category (coarse class), everyday Chinese name, aliases, surface material.")
    ans = ctx.llm.ask(LLM_SYSTEM, prompt, schema=LLM_SCHEMA, images=renders, tag=f"s1_category_{aid}")
    if isinstance(ans, dict) and ans.get("category") in CATEGORIES:
        m.category, m.name_zh = ans["category"], str(ans.get("name_zh") or NAME_ZH[ans["category"]])
        m.aliases = [str(x) for x in ans.get("aliases", [])][:8]
        if ans.get("fine_name_en"):
            m.aliases = list(dict.fromkeys([str(ans["fine_name_en"])] + m.aliases))
        m.source.update(category="llm", name_zh="llm", aliases="llm")
        _drop_stale(ctx, f"s1.{aid}.category")
        mat = ans.get("material") if ans.get("material") in MATERIALS else MATERIAL_OF.get(m.category, "default")
        m.source["material"] = "llm"
        _material_note(m, mat)
        lo, hi = SIZE_RANGE.get(m.category, (0, 10))
        ok = lo <= max(m.size_m) <= hi and (m.category not in CONTAINERS or m.container_inner is not None)
        if not ok or float(ans.get("confidence", 1)) < 0.5:
            ctx.review.add(f"s1.{aid}.category", "s1_annotate", f"{aid}: LLM says {m.category} ({m.name_zh}) but the "
                           f"code check failed (size {max(m.size_m):.2f} m, range {lo}-{hi}; confidence "
                           f"{ans.get('confidence')})", proposed=ans, source="llm", evidence={"renders": [str(r) for r in renders]})
        return
    kw = _keyword(f"{aid} {m.src} {json.dumps(hints, ensure_ascii=False)}")
    cat, zh = (kw[0], kw[1]) if kw else ("other", NAME_ZH["other"])
    rid = f"s1.{aid}.category"
    ctx.review.add(rid, "s1_annotate", f"{aid}: category guessed from the file name ({kw[2] if kw else 'no keyword'}) - "
                   "confirm category / name_zh", proposed={"category": cat, "name_zh": zh}, source="default",
                   evidence={"renders": [str(r) for r in renders], "hints": hints})
    v = ctx.review.resolve(rid, {"category": cat, "name_zh": zh}) or {}
    m.category = v.get("category", cat) if v.get("category") in CATEGORIES else cat
    m.name_zh = v.get("name_zh", zh)
    m.aliases = [k for k in [aid] if k != m.category]
    human = ctx.review.decided(rid) is not None
    m.source.update(category="human" if human else "default", name_zh="human" if human else "default", aliases="default")
    m.source["material"] = "default"
    _material_note(m, MATERIAL_OF.get(m.category, "default"))


def _drop_stale(ctx, rid):
    """a better source answered: remove an undecided fallback item left by an earlier (e.g. LLM-off) run"""
    if rid in ctx.review.items and not ctx.review.decided(rid):
        ctx.review.items.pop(rid)


def _material_note(m: AssetMeta, mat: str):
    m.notes = [n for n in m.notes if not n.startswith("material: ")] + [f"material: {mat}"]


def _material(m: AssetMeta) -> str:
    for n in m.notes:
        if n.startswith("material: "):
            return n[len("material: "):]
    return MATERIAL_OF.get(m.category, "default")


def _physics(ctx, m: AssetMeta, vis):
    aid = m.asset_id
    if not m.articulated:
        flagged = m.source.get("mass_kg") == "provided_flagged"
        if m.source.get("mass_kg") != "provided" or m.mass_kg <= 0:
            V, how = geom.solid_volume(vis)
            rho = rules.DENSITY_BY_CATEGORY.get(m.category, rules.DENSITY_BY_CATEGORY["default"])
            est = rho * V
            prop = float(min(est, rules.MAX_DYNAMIC_MASS_KG))
            rid = f"s1.{aid}.mass"
            q = (f"{aid}: mass {prop:.3f} kg from {how} volume {V * 1e3:.2f} L x {rho} kg/m3 ({m.category})"
                 + (f"; authored {m.mass_kg:.1f} kg exceeded MAX_DYNAMIC_MASS_KG" if flagged else "")
                 + (f"; clamped from {est:.1f} kg" if est > prop else ""))
            ctx.review.add(rid, "s1_annotate", q, proposed=round(prop, 4), source="code",
                           evidence={"volume_m3": V, "how": how, "density": rho, "authored": m.mass_kg if flagged else None})
            v = ctx.review.resolve(rid, prop)
            m.mass_kg = float(v if v is not None else prop)
            m.source["mass_kg"] = "human" if ctx.review.decided(rid) else "code"
            m.notes.append(q)
            if m.source.get("com") != "provided":
                try:
                    c = vis.center_mass if vis.is_watertight else vis.convex_hull.center_mass
                    m.com, m.source["com"] = tuple(float(x) for x in c), "code"
                except Exception:
                    pass
    if _wheeled(m):
        # a wheeled container (shopping cart) without wheel joints: rolling approximated by low floor friction and a
        # realistic mass (BMK1 used 12 kg and low-friction wheels for the Kosmo cart; 25.7 kg on mu 0.5 did not slide)
        if m.mass_kg > rules.CART_MASS_KG and m.source.get("mass_kg") != "provided":
            m.notes.append(f"wheeled container: mass {m.mass_kg:.1f} -> {rules.CART_MASS_KG} kg (rules.CART_MASS_KG)")
            m.mass_kg, m.source["mass_kg"] = rules.CART_MASS_KG, "default"
        m.static_friction, m.dynamic_friction = rules.CART_FLOOR_FRICTION
        m.restitution = rules.RESTITUTION_DEFAULT
        m.source.update(static_friction="default", dynamic_friction="default", restitution="default")
        ctx.review.add(f"s1.{aid}.wheels", "s1_annotate", f"{aid}: no wheel joints; rolling approximated by friction "
                       f"{rules.CART_FLOOR_FRICTION} and mass {m.mass_kg} kg", proposed=list(rules.CART_FLOOR_FRICTION),
                       source="default")
    elif m.source.get("static_friction") != "provided":
        sf, df = rules.FRICTION_BY_MATERIAL.get(_material(m), rules.FRICTION_BY_MATERIAL["default"])
        m.static_friction, m.dynamic_friction, m.restitution = sf, df, rules.RESTITUTION_DEFAULT
        m.source.update(static_friction="default", dynamic_friction="default", restitution="default")


def _wheeled(m: AssetMeta) -> bool:
    text = " ".join([m.category, m.asset_id, m.name_zh] + list(m.aliases)).lower()
    return bool(m.container_inner) and any(k in text for k in ("cart", "trolley", "购物车", "推车"))


def _grasps(ctx, m: AssetMeta, st, vis, maxw, wsrc):
    aid = m.asset_id
    lim = maxw - rules.GRASP_MARGIN_M
    gs = []
    if m.articulated:
        for j in m.joints:
            if not j.handle_prim:
                continue
            h = geom.prim_mesh(st, j.handle_prim, purposes=("default", "render", "guide", "proxy"), include_invisible=True)
            if len(h.faces) == 0:
                continue
            lo, hi = geom.bbox(h)
            c = (lo + hi) / 2
            vlo, vhi = geom.bbox(vis)
            out = c - (vlo + vhi) / 2                    # the handle sits on the outside face of the closed door
            k = int(np.argmax(np.abs(out) / np.maximum(vhi - vlo, 1e-6) * (np.arange(3) != 2)))
            approach = np.zeros(3)
            approach[k] = -np.sign(out[k])
            ext = hi - lo
            cands = [i for i in range(3) if i != k]
            ci = min(cands, key=lambda i: ext[i])         # close across the thin direction of the bar
            closing = np.zeros(3)
            closing[ci] = 1.0
            w = float(ext[ci])
            gs.append(Grasp(pos=tuple(c.tolist()), approach=tuple(approach.tolist()), closing=tuple(closing.tolist()),
                            width_m=w, kind="handle", score=1.0 if w <= lim else 0.2, source="code"))
            if w < rules.HANDLE_MIN_THICKNESS_M:
                m.notes.append(f"handle of {j.name} only {w * 1000:.0f} mm thick (< HANDLE_MIN_THICKNESS_M)")
    else:
        com = m.com if m.source.get("com") else None
        for g in geom.antipodal_grasps(vis, maxw, margin=rules.GRASP_MARGIN_M, com=com, n_samples=1000):
            gs.append(Grasp(pos=tuple(g["pos"]), approach=tuple(g["approach"]), closing=tuple(g["closing"]),
                            width_m=g["width_m"], kind=g["kind"], score=g["score"], source="code"))
    m.grasps = gs
    m.source["grasps"] = "code"
    m.source["gripper_width"] = wsrc
    if not any(g.width_m <= lim for g in gs):
        m.notes.append(f"non_graspable: no grasp with width <= {lim:.3f} m (gripper {maxw:.3f} m, {wsrc})")
        if m.category not in CONTAINERS + ("appliance", "cabinet"):
            ctx.review.add(f"s1.{aid}.non_graspable", "s1_annotate", f"{aid}: no two-finger grasp fits the gripper "
                           f"({maxw:.3f} m)", source="code", evidence={"size_m": list(m.size_m)})


def _write_layer(ctx, m: AssetMeta) -> Path:
    """thin USD layer over the s0 asset carrying the values this stage filled in (mass, COM, physics material)"""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
    out = ctx.path("s1_annotate", m.asset_id, "asset.usda")
    if out.exists():
        out.unlink()
    s0usd = Path(ctx.art / "s0_ingest" / m.asset_id / "asset.usda")
    st = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    name = geom.safe_name(m.asset_id)
    root = st.DefinePrim(f"/{name}")
    rel = os.path.relpath(str(s0usd), str(out.parent))
    root.GetReferences().AddReference(rel if rel.startswith(".") else "./" + rel)
    st.SetDefaultPrim(root)
    if not m.articulated:
        ma = UsdPhysics.MassAPI.Apply(root)
        if m.source.get("mass_kg") != "provided":
            ma.CreateMassAttr(float(m.mass_kg))
        if m.source.get("com") == "code":
            ma.CreateCenterOfMassAttr(Gf.Vec3f(*[float(x) for x in m.com]))
    if m.source.get("static_friction") != "provided":
        mat = UsdShade.Material.Define(st, root.GetPath().AppendChild("bmkgen_physics_material"))
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(float(m.static_friction))
        pm.CreateDynamicFrictionAttr(float(m.dynamic_friction))
        pm.CreateRestitutionAttr(float(m.restitution))
        UsdShade.MaterialBindingAPI.Apply(root).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    st.GetRootLayer().Save()
    return out
