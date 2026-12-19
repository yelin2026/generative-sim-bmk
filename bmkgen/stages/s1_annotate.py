"""s1_annotate: 资产语义与可操作性标注

Input : s0 meta + normalized USD
Output: artifacts/s1_annotate/<id>.json (AssetMeta complete), renders/<id>_{front,side,top}.png,
        <id>/asset.usda (thin layer over the s0 USD with the mass / friction this stage filled in; AssetMeta.usd)
  category/name/aliases: provided asset.json -> LLM on renders + file name (llm) -> review
  grasps      : provided interaction points -> antipodal sampling on the collider mesh, filtered by the robot's
                gripper width from s3 if available (code); handle parts by name/LLM (llm) -> score
  mass/COM    : the LLM only classifies (material, structure solid / filled_liquid / hollow_empty / assembly, fill
                fraction; the question needs no s1 answer, so it runs in parallel with the category question), asked physics.llm_votes times (rules.PHYS_LLM_VOTES, parallel); code computes the mass from
                the solid volume and hull area with rules.PHYS_MATERIALS (bmkgen/phys_ranges.estimate): majority
                answer = nominal, the spread of the answers + the material's density range = {lo, hi}, stored in
                AssetMeta.phys with the votes and the agreement. Used only where the asset provides no mass; the
                estimate is still made for every asset (s1b ranges, plausibility). Low agreement / wide range -> review
  friction    : PHYS_MATERIALS[majority material].mu (range = union over the voted materials); LLM off: category
                defaults (MATERIAL_OF / STRUCTURE_OF) with the full material range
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
from .. import provided as _provided_mod
from ..schema import AssetMeta, Grasp, RobotCard

needs_isaac = False
USES_LLM = True
PROJECT_KEYS: list = ["assets", "robot"]
PROVIDED = (("asset", "annotation"),)   # bmkgen/provided.py
PHYS_FIELDS = ("mass_kg", "static_friction", "dynamic_friction", "restitution")
CODE_DEPS: list = ["geom.py", "phys_ranges.py", "nest.py"]

DEFAULT_GRIPPER_MAX_W = 0.10
CATEGORIES = ["fruit", "bottle", "can", "box", "kettle", "cup", "cart", "basket", "appliance", "cabinet", "other"]
CONTAINERS = ("cart", "basket", "bowl", "plate", "tray", "trash_can", "bin", "storage_bin")   # bowl..bin: capability templates (11-30)
MATERIALS = [k for k in rules.FRICTION_BY_MATERIAL if k != "default"]
MATERIAL_OF = {"fruit": "fruit", "bottle": "plastic", "can": "metal", "box": "paper", "kettle": "metal", "cup": "glass",
               "cart": "metal", "basket": "plastic", "appliance": "metal", "cabinet": "metal"}
# LLM-off fallback of the material votes (phys_ranges.estimate): structure per category
STRUCTURE_OF = {"fruit": "solid", "bottle": "filled_liquid", "can": "filled_liquid", "box": "hollow_empty",
                "kettle": "hollow_empty", "cup": "hollow_empty", "cart": "frame", "basket": "hollow_empty",
                "appliance": "appliance", "cabinet": "appliance", "other": "solid"}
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
    from concurrent.futures import ThreadPoolExecutor
    # pass 1 of every asset in parallel (s1.workers threads; mostly the category LLM call, grasp sampling and renders,
    # numpy / network bound) and every asset's material votes at once: before, assets ran one after the other and the
    # 7 Kosmo assets took ~75 s of pass 1 alone (2026-11-28 16:25 cold run)
    pool = ThreadPoolExecutor(max_workers=max(4, len(ctx.p.assets)))
    workers = int((ctx.p.raw.get("s1") or {}).get("workers", 4))
    _WANT_CAVITY.clear()
    _WANT_CAVITY.update(bound_containers(ctx))
    todo = []
    for a in ctx.p.assets:
        aid = a["id"]
        mp = s0 / aid / "meta.json"
        if not mp.exists():
            res["failed"].append(aid)
            ctx.review.add(f"s1.{aid}.no_s0", "s1_annotate", f"{aid}: no s0 meta (ingest failed)", source="code", blocking=True)
            continue
        todo.append((aid, mp))

    def first(item):
        aid, mp = item
        try:
            return annotate_one(ctx, AssetMeta.load(mp), maxw, wsrc, pool), None
        except Exception as e:  # noqa: BLE001 - reported below, in asset order
            return None, (e, traceback.format_exc()[-1500:])
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        outs = list(ex.map(first, todo))
    pending = []
    for (aid, _), (r, err) in zip(todo, outs):
        if err is None:
            pending.append(r)
            continue
        e, tb = err
        ctx.log(f"[s1_annotate] {aid} FAILED: {type(e).__name__}: {e}")
        ctx.review.add(f"s1.{aid}.annotate_failed", "s1_annotate", f"{aid}: annotation failed: {type(e).__name__}: {e}",
                       evidence={"trace": tb}, source="code", blocking=True)
        res["failed"].append(aid)
    for m, vis, fut in pending:                    # pass 2: votes -> physics values, USD layer, save
        aid = m.asset_id
        try:
            finish_one(ctx, m, vis, fut.result())
            res["assets"][aid] = {"category": m.category, "name_zh": m.name_zh, "mass_kg": round(m.mass_kg, 3),
                                  **used_ranges(m),
                                  "mass_estimate": [m.phys.get("mass_kg", {}).get(k) for k in ("lo", "hi")],
                                  "material": m.phys.get("material"), "agreement": m.phys.get("material_agreement"),
                                  "grasps": len(m.grasps), "min_grasp_w": round(min([g.width_m for g in m.grasps], default=0), 4),
                                  "container": m.container_inner is not None}
            ctx.log(f"[s1_annotate] {aid}: {res['assets'][aid]}")
        except Exception as e:
            ctx.log(f"[s1_annotate] {aid} FAILED: {type(e).__name__}: {e}")
            ctx.review.add(f"s1.{aid}.annotate_failed", "s1_annotate", f"{aid}: annotation failed: {type(e).__name__}: {e}",
                           evidence={"trace": traceback.format_exc()[-1500:]}, source="code", blocking=True)
            res["failed"].append(aid)
    pool.shutdown()
    res["gripper_max_width_m"], res["gripper_source"] = maxw, wsrc
    res["llm_votes"] = votes_n(ctx)
    return res


def votes_n(ctx) -> int:
    return int((ctx.p.raw.get("physics") or {}).get("llm_votes", rules.PHYS_LLM_VOTES))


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


def gripper_pad_tip(ctx) -> float:
    p = ctx.art / "s3_robot" / "robot_card.json"
    try:
        return float((RobotCard.load(p).control or {}).get("pad_tip_m") or 0.0) if p.exists() else 0.0
    except Exception:
        return 0.0


def gripper_pad_width(ctx) -> float:
    """finger pad width of the robot's gripper when its card names one (robot_card control.pad_width_m: the G1 Dex1 pads
    are 28.4 mm); 0 = unknown (G2: no filter)"""
    p = ctx.art / "s3_robot" / "robot_card.json"
    try:
        return float((RobotCard.load(p).control or {}).get("pad_width_m") or 0.0) if p.exists() else 0.0
    except Exception:
        return 0.0


PAD_FLOOR_CLEAR_M = 0.003       # side grasps: the pads' lowest point at least this far above the object's bottom
TIP_FLOOR_CLEAR_M = 0.004       # top grasps: fingertips at least this far above the support (the planner's descent)
MIN_PAD_CONTACT_M = 0.008       # ... and at least this much pad length on the object above that


def top_height_ok(g, bottom_z: float, top_z: float, pad_tip: float) -> bool:
    """a near-vertical approach on a table: the fingertips stop TIP_FLOOR_CLEAR_M above the support, the pads' contact
    zone ends pad_tip before the tips, so the object must rise MIN_PAD_CONTACT_M above that (G1 Dex1: >= 14.5 mm; the
    11 mm keycap is not top-graspable from a table: s1b's narrow pedestal lets the tips pass below it, a table does not)"""
    if abs(float(np.asarray(g.approach, float)[2])) < 0.5:
        return True
    return top_z - bottom_z >= TIP_FLOOR_CLEAR_M + pad_tip + MIN_PAD_CONTACT_M


def pad_floor_ok(g, bottom_z: float, pad_w: float) -> bool:
    """a near-horizontal approach (|approach z| < 0.5) puts the pad width axis (closing x approach) close to vertical:
    the pads then reach pad_w / 2 below the grasp point and would sit in the support (11-30 Dex1 sub-test T4: a 15 mm
    box pinched from the side on a table -> pads 6.7 mm inside the table, PhysX blow-up at the first step). Top grasps
    pass: their depth is the planner's choice"""
    ap, cl = np.asarray(g.approach, float), np.asarray(g.closing, float)
    if abs(ap[2]) >= 0.5:
        return True
    x = np.cross(cl, ap)
    return float(g.pos[2]) - pad_w / 2 * abs(float(x[2]) / max(np.linalg.norm(x), 1e-9)) >= bottom_z + PAD_FLOOR_CLEAR_M


# ----------------------------------------------------------------------------- one asset
def annotate_one(ctx, m: AssetMeta, maxw: float, wsrc: str, pool=None):
    """pass 1 (everything but the physics values): returns (meta, mesh, future of the material votes).
    Fields the asset provides (bmkgen/provided.py section "annotation") are taken as given and their step skipped."""
    aid = m.asset_id
    given = {k: v for k, v in (_provided_mod.asset_by_id(ctx, aid).get("annotation") or {}).items()
             if k in AssetMeta.__dataclass_fields__}
    if given:
        src_map = dict(m.source)
        m = AssetMeta.from_dict({**m.to_dict(), **given})
        m.source = {**src_map, **{k: "provided" for k in given}}
        if "mass_kg" in given:
            m.notes = [n for n in m.notes if n != rules.USD_MASS_NOTE]
            if _provided_mod.asset_by_id(ctx, aid).get("simready"):   # library metadata, not a human value
                m.notes.append(rules.LIB_MASS_NOTE)
        if "static_friction" in given:
            m.notes = [n for n in m.notes if n != rules.USD_MU_NOTE]
        m.notes.append(f"s1: provided {sorted(given)}")
    st = geom.open_stage(m.usd)
    root = st.GetDefaultPrim().GetPath()
    vis = geom.prim_mesh(st, root)
    renders = geom.render_views(vis, ctx.path("s1_annotate", "renders", "x").parent, aid)
    all_phys = all(k in given for k in PHYS_FIELDS) or "phys" in given
    fut = _Done([]) if all_phys else _ask_votes(ctx, m, renders, pool)   # mass + frictions given: no material votes
    if "category" not in given and "name_zh" not in given:
        _semantics(ctx, m, vis, renders)
    if "com" not in given:
        _com(m, vis)
    _MAXW[m.asset_id] = maxw
    if "grasps" not in given:
        _grasps(ctx, m, st, vis, maxw, wsrc)
    if not m.articulated and "stable_poses" not in given:
        m.stable_poses = [T.ravel().tolist() for T, _ in geom.stable_poses(vis)]
        m.source["stable_poses"] = "code"
    if "container_inner" in given:
        if m.category in CONTAINERS and m.container_inner is None:
            ctx.review.add(f"s1.{aid}.container", "s1_annotate", f"{aid}: category {m.category} but the provided "
                           "container_inner is empty", source="provided", blocking=True)
    elif m.category in CONTAINERS or m.asset_id in _WANT_CAVITY:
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
    return m, vis, fut


_WANT_CAVITY: set = set()   # ids bound as a container / stand (run -> annotate_one)
_MAXW: dict = {}          # gripper max width per asset (annotate_one -> finish_one)


def bound_containers(ctx) -> set:
    """asset ids a task binds as its container or its stand. Their cavity is measured whatever their category:
    CONTAINERS below is a list of eight, and 12-13 sr33 showed what an author's container outside it costs -
    FINE-1's organizer (category "box"), FINE-3's paper cup ("cup") and FINE-2's battery holder ("other") all
    annotated with container_inner None, so place_in aimed at the top of the bounding box and the judge box was
    the whole asset plus 10 cm of slack: the BMK accepted the item resting on the lid and never tested the
    insertion it is named after. Reading the bindings keeps this to assets the author already calls containers,
    so s4 invents no new container tasks."""
    out = set()
    tasks = ctx.p.raw.get("tasks") or {}
    groups = [v for v in tasks.values() if isinstance(v, list)]
    for specs in groups:
        for spec in specs:
            if not isinstance(spec, dict):     # tasks.templates is a list of template names, not of task specs
                continue
            for k, v in (spec.get("bind") or {}).items():
                if k in ("container", "stand", "c1", "c2") and isinstance(v, str):
                    out.add(v)
    return out


def body_grasps(m: AssetMeta, vis, maxw, force: bool = False) -> int:
    """heavy tall item without a grasp near its centre of mass height: level body grasps there (rules.HEAVY_GRASP_*),
    put first (the planner takes the first grasp; s1b tests the best side grasp). Returns how many were added.
    force (annotation body_grasp: true): whatever the mass, height and other grasps - the author wants the item held
    from the side (12-16 hotel lobby: a glass taken from above slid in the fingers, its rim 8 cm at a 8 cm jaw)."""
    import numpy as np
    if m.articulated or not maxw or (m.container_inner and not force):
        return 0
    if not force and float(m.mass_kg) < rules.HEAVY_GRASP_MASS_KG:
        return 0
    lo, hi = geom.bbox(vis)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ext = hi - lo
    h = float(ext[2])
    lim = float(maxw) - rules.GRASP_MARGIN_M
    if h < rules.HEAVY_GRASP_TALL_RATIO * float(min(ext[0], ext[1])) and not force:
        return 0
    com = np.asarray(m.com if m.com is not None else (lo + hi) / 2, float)
    zc = float(min(max(com[2], lo[2] + rules.SIDE_GRASP_MIN_ABOVE_SUPPORT_M), hi[2] - rules.HEAVY_GRASP_TOP_CLEAR_M))
    if not force and any(abs(float(g.pos[2]) - zc) <= rules.HEAVY_GRASP_NEAR_COM_FRAC * h and g.kind != "handle"
                         for g in m.grasps):
        return 0
    V = np.asarray(vis.vertices, float)
    band = V[np.abs(V[:, 2] - zc) < max(0.01, 0.05 * h)]
    if len(band) < 4:
        band = V
    c = (band[:, :2].min(0) + band[:, :2].max(0)) / 2
    added = []
    top = max([g.score for g in m.grasps], default=1.0)
    for ax in (0, 1):                                  # closing along x or y; approach along the other axis, both sides
        w = float(band[:, ax].max() - band[:, ax].min())
        if w > lim:
            continue
        closing = [0.0, 0.0, 0.0]
        closing[ax] = 1.0
        d = float(band[:, 1 - ax].max() - band[:, 1 - ax].min())      # depth along the approach
        for sgn in (1.0, -1.0):
            app = [0.0, 0.0, 0.0]
            app[1 - ax] = sgn
            # Grasp.pos is the gripper centre: just outside the near face, the fingers reach in past the middle
            # (12-10: the centre on the object axis put the palm inside the carton, every branch rejected)
            back = d / 2 + rules.BODY_GRASP_PALM_CLEAR_M
            pos = (float(c[0]) - app[0] * back, float(c[1]) - app[1] * back, zc)
            added.append(Grasp(pos=pos, approach=tuple(app), closing=tuple(closing),
                               width_m=round(w, 5), kind="pinch", score=round(top + 0.1 - 0.01 * len(added), 4),
                               source="code:body_com"))
    if added:
        added.sort(key=lambda g: g.width_m)            # the narrower body width first
        m.grasps = added + list(m.grasps)
        m.notes.append(f"body grasps at the COM height z {zc:.3f} ({len(added)}): "
                       + ("annotation body_grasp: true" if force else
                          f"{m.mass_kg:.2f} kg, {h:.3f} m tall, no grasp within {rules.HEAVY_GRASP_NEAR_COM_FRAC:g} x "
                          "height of the COM (rules.HEAVY_GRASP_*)"))
    return len(added)


def finish_one(ctx, m: AssetMeta, vis, votes) -> AssetMeta:
    """pass 2: material votes -> AssetMeta.phys + mass / friction where not provided, USD layer, save"""
    _physics(ctx, m, vis, votes)
    ann = _provided_mod.asset_by_id(ctx, m.asset_id).get("annotation") or {}
    if "grasps" not in ann:
        body_grasps(m, vis, _MAXW.get(m.asset_id), force=bool(ann.get("body_grasp")))
    m.usd = str(_write_layer(ctx, m))
    m.save(ctx.path("s1_annotate", f"{m.asset_id}.json"))
    return m


class _Done:
    def __init__(self, v):
        self.v = v

    def result(self):
        return self.v


def _ask_votes(ctx, m: AssetMeta, renders, pool):
    """material / structure / fill question, physics.llm_votes times (phys_ranges.material_votes); a future"""
    from .. import phys_ranges as PR
    n = votes_n(ctx)
    if not ctx.llm.enabled or n <= 0:
        return _Done([])
    hints = _hints(m.src)
    rel = "/".join(Path(m.src).parts[-4:])
    prompt = (f"Asset id: {m.asset_id}\n"
              f"File: {rel}\nBounding box (x, y, z; z up) in metres: {[round(x, 3) for x in m.size_m]}\n"
              f"Articulated: {m.articulated}\n"
              f"Hints shipped with the file: {json.dumps(hints, ensure_ascii=False) if hints else 'none'}\n"
              "Classify the main material, the structure and (drinks / liquids only) how full it is.")
    args = (ctx.llm, prompt, renders, f"s1_material_{m.asset_id}", n)
    return pool.submit(PR.material_votes, *args) if pool is not None else _Done(PR.material_votes(*args))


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


def _com(m: AssetMeta, vis):
    if not m.articulated and m.source.get("com") != "provided":
        try:
            c = vis.center_mass if vis.is_watertight else vis.convex_hull.center_mass
            m.com, m.source["com"] = tuple(float(x) for x in c), "code"
        except Exception:
            pass


def _physics(ctx, m: AssetMeta, vis, votes=None):
    from .. import phys_ranges as PR
    aid = m.asset_id
    try:
        V, how = geom.solid_volume(vis)
        A = float(vis.convex_hull.area)
    except Exception:  # noqa: BLE001
        V, how, A = None, "none", None
    est = PR.estimate(list(votes or []), V, A, fallback_material=MATERIAL_OF.get(m.category, "plastic"),
                      fallback_structure=fallback_structure(m))
    est["volume_how"] = how
    m.phys = est
    m.source["phys"] = est["source"]
    if est["source"] == "llm_votes":
        m.source["material"] = "llm_votes"
        _material_note(m, est["material"])
    rid_u = f"s1.{aid}.phys_uncertain"
    if est["uncertain"] and est["source"] == "llm_votes":
        ctx.review.add(rid_u, "s1_annotate", f"{aid}: material answers disagree ({est['material_votes']}, structure "
                       f"{est['structure_votes']}) or the mass range is wide ({est.get('mass_kg', {}).get('rel_range')})",
                       proposed={"material": est["material"], "structure": est["structure"]}, source="llm",
                       evidence={k: est.get(k) for k in ("mass_kg", "fill_fraction", "fill_sd")})
    else:
        _drop_stale(ctx, rid_u)
    implaus = None
    if not m.articulated and usd_mass_implausible(m, est):
        implaus = float(m.mass_kg)
        m.source["mass_kg"] = "provided_flagged"
        if rules.LIB_MASS_NOTE in m.notes:
            m.notes.append(rules.LIB_MASS_REPLACED_NOTE)
    if not m.articulated:
        flagged = m.source.get("mass_kg") == "provided_flagged"
        if (m.source.get("mass_kg") != "provided" or m.mass_kg <= 0) and est.get("mass_kg"):
            est_m = est["mass_kg"]["nominal"]
            prop = float(max(min(est_m, rules.MAX_DYNAMIC_MASS_KG), rules.MIN_DYNAMIC_MASS_KG))
            rid = f"s1.{aid}.mass"
            q = (f"{aid}: mass {prop:.3f} kg = {est['structure']} {est['material']} ({est['material_agreement']:.0%} of "
                 f"{est['votes']} answers; {est['source']}), {how} volume {V * 1e3:.2f} L, range "
                 f"{est['mass_kg']['lo']:.3f}-{est['mass_kg']['hi']:.3f} kg"
                 + (f"; USD authored {implaus:.3f} kg is outside the estimate x/÷ {rules.USD_MASS_IMPLAUSIBLE_FACTOR:g}"
                    if implaus is not None else
                    f"; authored {m.mass_kg:.1f} kg exceeded MAX_DYNAMIC_MASS_KG" if flagged else "")
                 + (f"; clamped from {est_m:.1f} kg" if est_m > prop else "")
                 + (f"; raised from {est_m:.4f} kg (MIN_DYNAMIC_MASS_KG)" if est_m < prop else ""))
            if flagged or est["uncertain"] or est_m > prop or est["source"] != "llm_votes":
                ctx.review.add(rid, "s1_annotate", q, proposed=round(prop, 4), source="code",
                               evidence={"volume_m3": V, "how": how, "estimate": est["mass_kg"],
                                         "authored": implaus if implaus is not None else m.mass_kg if flagged else None})
            else:
                _drop_stale(ctx, rid)
            v = ctx.review.resolve(rid, prop) if rid in ctx.review.items else None
            m.mass_kg = float(v if v is not None else prop)
            m.source["mass_kg"] = "human" if ctx.review.decided(rid) else "code"
            m.notes = [n for n in m.notes if not n.startswith(f"{aid}: mass ")] + [q]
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
    elif usd_mu_implausible(m):
        mu = m.phys["static_friction"]
        q = (f"{aid}: USD friction {m.static_friction:.2f} / {m.dynamic_friction:.2f} is outside the {m.phys.get('material')} "
             f"range {mu['lo']}-{mu['hi']}; using {mu['nominal']}")
        ctx.review.add(f"s1.{aid}.usd_friction", "s1_annotate", q, proposed=mu["nominal"], source="code",
                       evidence={"authored": [m.static_friction, m.dynamic_friction], "range": [mu["lo"], mu["hi"]]})
        m.notes = [n for n in m.notes if not n.startswith(f"{aid}: USD friction ")] + [q]
        m.source["static_friction"] = "code"
        _physics_friction(m)
    elif m.source.get("static_friction") != "provided":
        _physics_friction(m)


def _physics_friction(m: AssetMeta):
    m.static_friction = float(m.phys["static_friction"]["nominal"])
    m.dynamic_friction = float(m.phys["dynamic_friction"]["nominal"])
    m.restitution = float(m.phys["restitution"]["nominal"])
    s_ = "code" if m.phys["source"] == "llm_votes" else "default"
    m.source.update(static_friction=s_, dynamic_friction=s_, restitution="default")


def usd_mu_implausible(m: AssetMeta) -> bool:
    """a friction authored in the asset USD (s0 note rules.USD_MU_NOTE) outside the voted materials' mu range
    (12-01: scraper mu 0.2 on a plastic estimate 0.3-0.6 slid out of the jaw)"""
    e = (m.phys or {}).get("static_friction")
    if m.source.get("static_friction") != "provided" or rules.USD_MU_NOTE not in m.notes or not e:
        return False
    if m.phys.get("source") != "llm_votes":
        return False
    return not (float(e["lo"]) - 1e-6 <= float(m.static_friction) <= float(e["hi"]) + 1e-6)


def fallback_structure(m: AssetMeta) -> str:
    """structure without LLM votes: per category, except items named as a drink (rules.LIQUID_NAME_WORDS) are filled"""
    st = STRUCTURE_OF.get(m.category, "solid")
    if m.category in ("box", "bottle", "can", "other") and not m.container_inner:
        txt = " ".join([m.name_zh or ""] + list(m.aliases or [])).lower()
        if any(w in txt for w in rules.LIQUID_NAME_WORDS) and not any(w in txt for w in rules.LIQUID_NAME_EXCLUDE):
            return "filled_liquid"
    return st


def usd_mass_implausible(m: AssetMeta, est: dict) -> bool:
    """a mass authored in the asset USD (s0 note rules.USD_MASS_NOTE) or given by an asset library's metadata
    (rules.LIB_MASS_NOTE, SimReady) far outside the material estimate: the asset
    authors often leave 0.1 / 1 kg placeholders or scale errors, and a too heavy object slips out of the jaw"""
    e = (est or {}).get("mass_kg")
    if m.source.get("mass_kg") != "provided" or not e or m.mass_kg <= 0 or \
            not (rules.USD_MASS_NOTE in m.notes or rules.LIB_MASS_NOTE in m.notes):
        return False
    if est.get("source") != "llm_votes" and est.get("uncertain"):
        return False
    if rules.USD_MASS_NOTE not in m.notes and est.get("structure") != "filled_liquid" and             (est.get("source") != "llm_votes" or est.get("uncertain")):
        # a library mass is only overruled by a trustworthy estimate: a sealed drink (water x fill is a physical
        # floor) or agreeing LLM votes. 12-10 sr33 audit: the LLM-off category estimate would have replaced 30 of 60
        # library masses, many wrongly (stool 5.9 -> 67 kg, paper cup 6 -> 138 g, iron 0.83 -> 2.4 kg)
        return False
    f = rules.USD_MASS_IMPLAUSIBLE_FACTOR
    return m.mass_kg > float(e["hi"]) * f or m.mass_kg < float(e["lo"]) / f


def used_ranges(m: AssetMeta) -> dict:
    """{"mass_range", "mu_range"}: the [lo, hi] s1b will give the final values (phys_ranges.range_for: a provided value
    keeps its own value as the nominal and gets the material's relative spread around it; lo <= value <= hi). The
    material estimate's own range (m.phys) is not centred on a provided value and is logged as "mass_estimate"."""
    from .. import phys_ranges as PR
    out = {}
    for key, k in (("mass_range", "mass_kg"), ("mu_range", "static_friction")):
        if k == "mass_kg" and m.articulated:
            continue
        v = getattr(m, k)
        if v is None or not m.phys:
            continue
        out[key] = PR.range_for(k, float(v), m.source.get(k, "code"), m.phys, _wheeled(m))
    return out


def _wheeled(m: AssetMeta) -> bool:
    text = " ".join([m.category, m.asset_id, m.name_zh] + list(m.aliases)).lower()
    return bool(m.container_inner) and any(k in text for k in ("cart", "trolley", "购物车", "推车"))


def collider_boxes(st, root_path: str) -> list:
    """4x4 local-to-root matrices (row-vector convention, unit cube) of the s0 cavity box colliders"""
    from pxr import Usd, UsdGeom, UsdPhysics
    grp = st.GetPrimAtPath(root_path + "/bmkgen_colliders")
    if not grp or not grp.IsValid():
        return []
    xc = UsdGeom.XformCache()
    R = np.linalg.inv(np.asarray(xc.GetLocalToWorldTransform(st.GetPrimAtPath(root_path)), dtype=float))
    return [np.asarray(xc.GetLocalToWorldTransform(c), dtype=float) @ R for c in Usd.PrimRange(grp)
            if c.IsA(UsdGeom.Cube) and c.HasAPI(UsdPhysics.CollisionAPI)]


def boxes_mesh(boxes):
    """one trimesh of the collider boxes (root frame)"""
    import trimesh
    ms = []
    for M in boxes:
        b = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
        b.apply_transform(np.asarray(M, float).T)          # USD row-vector matrix -> column-vector transform
        ms.append(b)
    return trimesh.util.concatenate(ms)


def box_dist(pt, M) -> float:
    """distance from a point (root frame) to a unit cube placed by M (0 inside)"""
    q = np.append(np.asarray(pt, float), 1.0) @ np.linalg.inv(M)
    c = np.clip(q[:3], -0.5, 0.5)
    back = np.append(c, 1.0) @ M
    return float(np.linalg.norm(back[:3] - np.asarray(pt, float)))


def grasp_on_colliders(g, boxes) -> bool:
    """the collider boxes give the grasp what the mesh promised: along the closing line through pos the boxes span
    width_m (within -6 / +4 mm), centred on pos, and end inside the finger stroke on both sides. The measuring
    jug's grasps were all on its handle or at the handle root, which the cavity boxes do not cover; in the simulator
    the fingers closed on nothing or pushed the jug away (feasibility run 2026-11-29)"""
    pos, cl, w = np.asarray(g.pos, float), np.asarray(g.closing, float), float(g.width_m)
    reach = w / 2 + rules.GRASP_COLLIDER_STROKE_M
    ts = np.arange(-reach, reach + 1e-9, 0.001)
    occ = [t for t in ts if min(box_dist(pos + t * cl, M) for M in boxes) <= 1e-6]
    if not occ:
        return False
    lo, hi = min(occ), max(occ)
    if lo <= -reach + 0.0015 or hi >= reach - 0.0015:          # wider than the stroke: the fingers never close on it
        return False
    span = hi - lo
    return (w - rules.GRASP_COLLIDER_TOL_M - 0.002 <= span <= w + rules.GRASP_COLLIDER_TOL_M
            and abs((lo + hi) / 2) <= rules.GRASP_COLLIDER_TOL_M)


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
        sup = float(geom.bbox(vis)[0][2])           # resting as delivered: the lowest point is on the table
        for g in geom.antipodal_grasps(vis, maxw, margin=rules.GRASP_MARGIN_M, com=com, n_samples=1000,
                                       clear=rules.GRASP_FINGER_CLEAR_M, support_z=sup,
                                       support_clear=rules.GRASP_SUPPORT_CLEAR_M):
            gs.append(Grasp(pos=tuple(g["pos"]), approach=tuple(g["approach"]), closing=tuple(g["closing"]),
                            width_m=g["width_m"], kind=g["kind"], score=g["score"], source="code"))
        if m.collider == "boxes":         # s0 replaced the colliders by cavity boxes: grasps the boxes can hold
            boxes = collider_boxes(st, f"/{geom.safe_name(aid)}")
            if boxes:
                n0 = len(gs)
                gs = [g for g in gs if grasp_on_colliders(g, boxes)]
                # grasps sampled on the colliders themselves (wall / rim pinches), the mesh sampler found only the handle
                for g in geom.antipodal_grasps(boxes_mesh(boxes), maxw, margin=rules.GRASP_MARGIN_M, com=com,
                                               clear=rules.GRASP_FINGER_CLEAR_M, support_z=sup,
                                               support_clear=rules.GRASP_SUPPORT_CLEAR_M,
                                               n_samples=1000):
                    gg = Grasp(pos=tuple(g["pos"]), approach=tuple(g["approach"]), closing=tuple(g["closing"]),
                               width_m=g["width_m"], kind=g["kind"], score=g["score"], source="code:colliders")
                    if grasp_on_colliders(gg, boxes):
                        gs.append(gg)
                gs = sorted(gs, key=lambda g: -g.score)[:24]
                m.notes.append(f"box colliders: {n0} mesh grasps -> {sum(g.source == 'code' for g in gs)} on the boxes, "
                               f"+{sum(g.source == 'code:colliders' for g in gs)} sampled on the boxes")
    pad_w = gripper_pad_width(ctx)
    if pad_w and not m.articulated:
        lo, hi = geom.bbox(vis)
        bottom, top = float(lo[2]), float(hi[2])
        n0 = len(gs)
        gs = [g for g in gs if pad_floor_ok(g, bottom, pad_w)]
        if len(gs) < n0:
            m.notes.append(f"{n0 - len(gs)} side grasps dropped: the {pad_w * 1000:.1f} mm pads would reach into the support "
                           f"(grasp point < {pad_w / 2 * 1000 + PAD_FLOOR_CLEAR_M * 1000:.0f} mm above the bottom)")
        pad_tip = gripper_pad_tip(ctx)
        if pad_tip:
            n1 = len(gs)
            gs = [g for g in gs if top_height_ok(g, bottom, top, pad_tip)]
            if len(gs) < n1:
                m.notes.append(f"{n1 - len(gs)} top grasps dropped: object {1000 * (top - bottom):.0f} mm tall, the pads reach "
                               f"it only {1000 * (TIP_FLOOR_CLEAR_M + pad_tip):.1f} mm above the support (need "
                               f"{1000 * MIN_PAD_CONTACT_M:.0f} mm contact)")
    rim = next((x.get("rim_grasps") for x in (getattr(ctx.p, "assets", None) or []) if x.get("id") == aid), None)
    if rim:     # fine nest BMKs (12-10): thin-walled bowls / cups get top pinches of the rim wall (bmkgen/nest.py)
        from .. import nest
        cfg = rim if isinstance(rim, dict) else {}
        n0 = len(gs)
        gs = [Grasp(pos=tuple(g["pos"]), approach=tuple(g["approach"]), closing=tuple(g["closing"]), width_m=g["width_m"],
                    kind=g["kind"], score=g["score"], source=g["source"])
              for g in nest.rim_grasps(m.usd, n=int(cfg.get("n", 12)), depth_m=float(cfg.get("depth_m", 0.012)))]
        m.notes.append(f"rim_grasps: {len(gs)} rim pinches (nest.rim_grasps) replace {n0} searched grasps")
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
