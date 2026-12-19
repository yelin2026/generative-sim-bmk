"""s4_tasks: 任务生成
Input : s1 assets, s2 scene, s3 robot card, project.tasks {templates, include, exclude, max_tasks, require_mobile_share}
Output: artifacts/s4_tasks/tasks.json (list[TaskSpec]), cards/<task_id>.yaml (judge card in the bmk spec dialect of
        evaluate_sim_bmk: same structure as K01 / K02 / K03), candidates.json (everything that was feasible)
  1. enumerate (code): templates.py x graspable assets x surfaces / containers / articulated objects, filtered by
     capability (grasp width vs gripper, articulated category in v1 list, shelf surfaces present, robot.mobile)
  2. select + write language (llm): a diverse set with >= require_mobile_share mobile tasks, zh/en names and
     instructions; without LLM: round-robin over templates, template sentence patterns (code)
  3. judge card (code): per template card builder; geometry enters through $geo.* bindings that s6 computes per
     layout (keys listed in TaskSpec.bindings["geo_keys"]); thresholds from rules
  4. freeze: tasks.json is hashed; every later stage depends on it (rules.FREEZE_TASK_BEFORE_LAYOUT)
  IRM prefilter (code, between 1 and 2; project tasks.irm_prefilter, default on when s3 has a kin card): a candidate
     is dropped when the inverse reachability map of the planner's arm (bmkgen/irm.py) finds no stance on the main
     walkable region (footprint clearance) for its object on the source support (IRM_PROBE_SPOTS random spots) or for
     the place on the destination, or - one-stance tasks - no single stance for both; counts per template in the result
     and candidates.json ("irm": reason). s5 would otherwise spend its whole budget on such tasks (11-27: 120 tries each)
"""
from __future__ import annotations

import itertools
import json
import math
import zlib
from pathlib import Path

from .. import rules
from ..schema import AssetMeta, RobotCard, SceneMeta, TaskSpec
from . import s1b_physics
from .. import preflight as PF
from ..templates import TEMPLATES

needs_isaac = False
USES_LLM = True
PROJECT_KEYS = ["tasks"]
CODE_DEPS = ["templates.py", "schema.py", "cap_tasks.py", "preflight.py", "grasp_gate.py"]

MOBILE_DIST_M = 1.2          # sites further apart than this need the base to move (one stance cannot reach both)
IRM_PROBE_SPOTS = 8          # random object spots per (object, surface) probed for an IRM stance
IRM_PROBE_EXACT = 40         # exact footprint tests per probe (IRM.stances max_exact): a quick yes / no


def provided(ctx) -> bool:
    return False


# ----------------------------------------------------------------------------- inputs
def _load_inputs(ctx):
    assets = {}
    d1 = ctx.art / "s1_annotate"
    listed = {a.get("id") for a in (getattr(ctx.p, "assets", None) or [])}
    for f in sorted(d1.glob("*.json")) if d1.exists() else []:
        try:
            a = AssetMeta.load(s1b_physics.meta_path(ctx.art, f))   # s1b physics copy when it exists
            if listed and a.asset_id not in listed:     # annotation left by an asset since removed from the project
                ctx.log(f"[s4] ignore {a.asset_id}: no longer in the project's assets (stale s1 annotation)")
                continue
            assets[a.asset_id] = a
        except Exception as e:  # a broken annotation must not kill task generation
            ctx.log(f"[s4] skip asset {f.name}: {e}")
    scene = SceneMeta.load(ctx.art / "s2_scene" / "scene_meta.json")
    rc = ctx.art / "s3_robot" / "robot_card.json"
    card = RobotCard.load(rc) if rc.exists() else None
    return assets, scene, card


def _gripper_max(card) -> float:
    if card and card.grippers:
        return max(g.max_width_m for g in card.grippers.values())
    return 0.10


def _graspable(a: AssetMeta, gmax: float) -> bool:
    if a.articulated or a.container_inner or a.mass_kg > 3.0:
        return False
    return any(g.width_m <= gmax - rules.GRASP_MARGIN_M for g in a.grasps)


def _centroid(poly):
    xs, ys = zip(*poly) if poly else ((0,), (0,))
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def _area(poly) -> float:
    if len(poly) < 3:
        return 0.0
    return 0.5 * abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1])))


def _fits(a: AssetMeta, s) -> bool:
    fx, fy = a.size_m[0] + 2 * rules.PLACE_EDGE_MARGIN_M, a.size_m[1] + 2 * rules.PLACE_EDGE_MARGIN_M
    return _area(s.free_polygon or s.polygon) >= 4 * fx * fy


ART_KEYS = {"microwave": ("microwave", "微波炉"), "fridge": ("fridge", "refrigerator", "冰箱", "冷柜", "freezer", "冰柜", "washer", "洗衣机"),   # 12-09: front-load washer = floor vertical-hinge door
            "cabinet": ("cabinet", "cupboard", "柜", "nightstand", "dresser", "drawer", "抽屉")}
DRAWER_OPEN_M = 0.15          # prismatic joints (drawers): judged open at this travel (cards: joint_ge with unit m)


def _art_joint(a: AssetMeta):
    """the joint an open_articulated task binds: the first limited revolute / prismatic joint (microwave turntables are
    continuous); prismatic only when its travel reaches DRAWER_OPEN_M"""
    for j in a.joints:
        if j.kind == "prismatic" and math.isfinite(j.hi) and j.hi >= DRAWER_OPEN_M + 0.02:
            return j
        if j.kind == "revolute" and math.isfinite(j.lo) and math.isfinite(j.hi) and (j.hi - j.lo) < 2 * math.pi - 1e-3:
            return j
    return a.joints[0]


def _is_slide(assets, b) -> bool:
    a = assets.get(b.get("art")) if b.get("art") else None
    j = next((j for j in (a.joints if a else []) if j.name == b.get("joint")), None)
    return bool(j is not None and j.kind == "prismatic")


def _art_kind(a: AssetMeta):
    """v1 articulated objects: cabinets, microwaves, fridges (vertical-hinge doors), matched on category, id, Chinese name or aliases
    (the LLM may answer a coarse category such as "appliance")"""
    text = " ".join([a.category, a.asset_id, a.name_zh] + list(a.aliases)).lower()
    for kind, keys in ART_KEYS.items():
        if any(k in text for k in keys):
            return kind
    return None


USABLE_Z = (0.40, 1.15)       # G2 support heights a gripper can work on comfortably (reach map: counter 16/16)
MIN_SURFACE_M2 = 0.12
SKIP_NAME = ("divider", "partition", "backrest", "隔板", "靠背")


def _usable(s, card) -> bool:
    """support surfaces worth generating tasks on: workable height, enough free area, not a divider /
    backrest top (narrow, against walls)"""
    if s.kind == "floor" or not (USABLE_Z[0] <= s.top_z <= USABLE_Z[1]):
        return False
    if any(k in s.name.lower() for k in SKIP_NAME):
        return False
    return _area(s.free_polygon or s.polygon) >= MIN_SURFACE_M2


def _dist(s1, s2) -> float:
    (x1, y1), (x2, y2) = _centroid(s1.polygon), _centroid(s2.polygon)
    return math.hypot(x1 - x2, y1 - y2)


# ----------------------------------------------------------------------------- enumerate
POUR_DEFAULTS = {"min_in": 0.4, "max_spill": 0.10, "min_start": 0.02, "grasp": "side",
                 "source_prim": "/World/Objects/jug", "liquid_prim": "/World/Objects/liquid"}
# pour card thresholds (fractions of the particles at the start): poured = in the receiver >= min_in, spilled (neither in
# the receiver nor in the jug) <= max_spill, "nothing poured" = never min_start in the receiver. The physics rate is the
# project's (robot.physics_step: genie's own pour tasks run at 240 Hz, G2m tasks at 60 Hz; s1b / s7 use the same rate).


POUR_SKIP_NAME = ("stool", "seat", "chair", "凳", "椅")    # pour: on a counter / table, not on a seat


def pour_cfg(cfg: dict) -> dict:
    """project tasks.pour {template, sources, receivers, min_in, max_spill, min_start, source_prim, liquid_prim}"""
    p = dict(POUR_DEFAULTS)
    p.update((cfg or {}).get("pour") or {})
    return p


def _pour_feasible(a, r, grasp: str):
    """asset-level pour precheck (bmkgen/fluid.py): None when the cavities cannot be read (the pair is then kept and
    the simulator decides, as before)"""
    try:
        from ..fluid import pour_feasible
        return pour_feasible(a.usd, r.usd, grasp)
    except Exception:  # noqa: BLE001
        return None


def enumerate_candidates(assets, scene, card, allowed, cfg=None, log=None):
    gmax = _gripper_max(card)
    log = log or (lambda *_a, **_k: None)
    mobile_ok = bool(card.mobile) if card else True
    grasp = [a for a in assets.values() if _graspable(a, gmax)]
    surf = [s for s in scene.surfaces if _usable(s, card)]
    shelves = [s for s in surf if s.kind == "shelf"]
    tables = [s for s in surf if s.kind != "shelf"]
    containers = [a for a in assets.values() if a.container_inner and not a.articulated]
    carts = [a for a in containers if a.category in ("shopping_cart", "cart") or "cart" in a.asset_id]
    baskets = [a for a in containers if a not in carts]
    arts = [a for a in assets.values() if a.articulated and a.joints and _art_kind(a)]
    out = []

    def add(template, bind, mobile, why=""):
        if mobile and not mobile_ok:
            return
        out.append({"cand_id": f"c{len(out):03d}", "template": template, "bindings": bind, "mobile": bool(mobile), "why": why})

    if "pick_place" in allowed:
        for a in grasp:
            srcs = [s for s in tables if _fits(a, s)]
            for s, d in itertools.permutations(srcs, 2):
                add("pick_place", {"obj": a.asset_id, "src": s.name, "dst": d.name}, _dist(s, d) > MOBILE_DIST_M)
    if "fetch_from_shelf" in allowed:
        for a in grasp:
            for sh in [s for s in shelves if _fits(a, s)]:
                for d in tables:
                    add("fetch_from_shelf", {"obj": a.asset_id, "shelf": sh.name, "dst": d.name}, True)
    if "put_in_container" in allowed:
        for c in baskets:
            for src in tables:
                objs = [a.asset_id for a in grasp if _fits(a, src)][:3]
                if objs:
                    add("put_in_container", {"objs": objs, "src": src.name, "container": c.asset_id}, False)
    if "push_then_load" in allowed:
        for c in carts:
            for src in tables:
                objs = [a.asset_id for a in grasp if _fits(a, src)][:3]
                if len(objs) >= 1:
                    add("push_then_load", {"cart": c.asset_id, "objs": objs, "src": src.name}, True)
    pc = pour_cfg(cfg or {}) if "pour" in allowed else {}
    if pc.get("template"):
        srcs = [assets[x] for x in pc.get("sources") or [] if x in assets and any(g.width_m <= gmax - rules.GRASP_MARGIN_M for g in assets[x].grasps)]
        recs = [assets[x] for x in pc.get("receivers") or [] if x in assets]
        for a in srcs:
            for r in recs:
                if r.asset_id == a.asset_id:
                    continue
                f = _pour_feasible(a, r, pc.get("grasp", "side"))
                if f and not f["ok"]:
                    log(f"[s4] pour {a.asset_id} -> {r.asset_id}: dropped, {f['why']}")
                    continue
                if f and f["level"] == "warn":
                    log(f"[s4] pour {a.asset_id} -> {r.asset_id}: {f['why']}")
                for s in tables:
                    if any(k in s.name.lower() for k in POUR_SKIP_NAME):
                        continue
                    if pc.get("surfaces") and s.name not in pc["surfaces"]:     # tasks.pour.surfaces: only these
                        continue
                    if _fits(a, s) and _fits(r, s):
                        # tasks.pour.tray (12-16 hotel lobby): after the pour the filled receiver goes onto this tray
                        tr = {"tray": pc["tray"]} if pc.get("tray") in assets else {}
                        if pc.get("tray") and not tr:
                            raise ValueError(f"tasks.pour.tray: {pc['tray']} is not one of the project's assets")
                        add("pour", {"obj": a.asset_id, "container": r.asset_id, "src": s.name, **tr}, False)
    for a in arts:
        # tasks.art_joint: the joint to open by name (12-09 tea-room base cabinet run: the first door is against the wall)
        j = next((x for x in a.joints if x.name == (cfg or {}).get("art_joint")), None) or _art_joint(a)
        if "open_articulated" in allowed:
            add("open_articulated", {"art": a.asset_id, "joint": j.name}, False)
            if j.kind == "prismatic":
                out[-1].update(part_zh="抽屉", part_en="drawer", part="drawer (prismatic: pull it out)")
        if "open_then_pick" in allowed:
            for o in grasp:
                # fridges: open only (the item would need a shelf inside the asset; interior shelves are not detected yet)
                if a.container_inner or _art_kind(a) == "microwave":
                    for d in tables:
                        add("open_then_pick", {"art": a.asset_id, "joint": j.name, "obj": o.asset_id, "dst": d.name}, True)
    return out


# ----------------------------------------------------------------------------- selection
def _select_code(cands, n, mobile_share):
    """round-robin over templates and objects; mobile ones first until the share is met"""
    by_t = {}
    for c in cands:
        by_t.setdefault(c["template"], []).append(c)
    for v in by_t.values():  # spread objects / sites: interleave by first binding value
        v.sort(key=lambda c: (json.dumps(c["bindings"], sort_keys=True)))
    picked, used_obj = [], {}
    need_mobile = math.ceil(n * mobile_share)
    order = sorted(by_t, key=lambda t: (not any(c["mobile"] for c in by_t[t]), t))
    while len(picked) < n and any(by_t.values()):
        for t in order:
            if not by_t[t] or len(picked) >= n:
                continue
            mob_left = need_mobile - sum(c["mobile"] for c in picked)
            pool = by_t[t]
            pool.sort(key=lambda c: (used_obj.get(_obj_key(c), 0), not c["mobile"] if mob_left > 0 else c["mobile"]))
            c = pool.pop(0)
            picked.append(c)
            used_obj[_obj_key(c)] = used_obj.get(_obj_key(c), 0) + 1
    return picked


def _obj_key(c):
    b = c["bindings"]
    return b.get("obj") or b.get("art") or b.get("cart") or b.get("container") or ""


def _names(assets, scene):
    an = {a.asset_id: (a.name_zh or a.asset_id, (a.aliases[0] if a.aliases else a.asset_id.replace("_", " "))) for a in assets.values()}
    sn = {s.name: (s.name, s.name.replace("_", " ")) for s in scene.surfaces}
    return an, sn


def _fill(pattern, bind, an, sn, lang):
    i = 0 if lang == "zh" else 1
    kw = {}
    for k, v in bind.items():
        if isinstance(v, list):
            kw[f"{k}_{lang}"] = ("、" if lang == "zh" else ", ").join(an.get(x, (x, x))[i] for x in v)
        elif v in an:
            kw[f"{k}_{lang}"] = an[v][i]
        elif v in sn:
            kw[f"{k}_{lang}"] = sn[v][i]
        else:
            kw[f"{k}_{lang}"] = str(v)
    kw.setdefault(f"part_{lang}", "门" if lang == "zh" else "door")
    try:
        return pattern.format(**kw)
    except KeyError:
        return pattern


LLM_SCHEMA = {
    "type": "object",
    "properties": {"tasks": {"type": "array", "items": {
        "type": "object",
        "properties": {"cand_id": {"type": "string"}, "name_zh": {"type": "string"},
                       "instructions_zh": {"type": "array", "items": {"type": "string"}},
                       "instructions_en": {"type": "array", "items": {"type": "string"}}},
        "required": ["cand_id", "name_zh", "instructions_zh", "instructions_en"], "additionalProperties": False}}},
    "required": ["tasks"], "additionalProperties": False,
}


def _select_llm(ctx, cands, n, mobile_share, an, sn):
    by_t = {}
    for c in cands:
        by_t.setdefault(c["template"], []).append(c)
    per = max(8, 240 // max(1, len(by_t)))
    sample = [c for v in by_t.values() for c in v[:: max(1, len(v) // per)][:per]]   # every template represented
    brief = [{"cand_id": c["cand_id"], "template": c["template"], "mobile": c["mobile"],
              "bindings": {k: (an.get(v, (v,))[0] if isinstance(v, str) else [an.get(x, (x,))[0] for x in v])
                           for k, v in c["bindings"].items()}, **({"part": c["part"]} if c.get("part") else {})} for c in sample]
    prompt = (f"Here are {len(brief)} feasible benchmark task candidates for a mobile manipulation robot (JSON below). "
              f"Choose {n} that together form a diverse benchmark: cover every template that appears, vary the objects and "
              f"the places, and make at least {math.ceil(n * mobile_share)} of them mobile (moving the base between "
              f"manipulation steps is a required skill). For each chosen task give a short Chinese name and 2 natural "
              f"Chinese instructions plus 1-2 English ones, as a shopper would say them. Use only the objects and places "
              f"of that candidate.\n\n" + json.dumps(brief, ensure_ascii=False))
    ans = ctx.llm.ask("You design robot manipulation benchmarks. Answer with JSON only.", prompt, schema=LLM_SCHEMA, tag="s4_select")
    if not ans:
        return None
    ids = {c["cand_id"]: c for c in cands}
    out = []
    for t in ans["tasks"]:
        c = ids.get(t["cand_id"])
        if c and c not in out and t["instructions_zh"] and t["instructions_en"]:
            c = dict(c, name_zh=t["name_zh"], instructions_zh=t["instructions_zh"], instructions_en=t["instructions_en"])
            out.append(c)
    return out[:n] if len(out) >= max(1, n // 2) else None


# ----------------------------------------------------------------------------- judge cards
def _hdr(card_id, name_zh, kind, caps, params, related, t_max, instr):
    return {"id": card_id, "version": "0.1.0", "level": "task", "kind": kind, "name_zh": name_zh, "capabilities": caps,
            "params": params, "related": related, "init": [], "t_max": t_max, "t_hold": rules.T_HOLD_S,
            "instructions": instr, "body": {"embodiments": ["wheeled"]}}


def _pick_steps(o, place_expr, tag=""):
    return [
        {"id": f"grasp{tag}", "expr": {"holding": {"obj": o}}, "keep_until": f"placed{tag}", "keep": {"holding": {"obj": o}}},
        {"id": f"lifted{tag}", "expr": {"all": [{"holding": {"obj": o}}, {"lifted": {"obj": o, "min_cm": 5}}]}},
        {"id": f"carried{tag}", "expr": {"all": [{"holding": {"obj": o}}, {"displaced": {"obj": o, "min_cm": 25}},
                                                 {"near_polygon": {"obj": o, "polygon": "$geo.goal_polygon", "dist_m": 0.5}}]}},
        {"id": f"placed{tag}", "expr": place_expr, "hold_s": 1.0, "keep_until": "end"},
    ]


def _common_fail(exclude):
    return {
        "others_disturbed": {"desc": "其他物体被碰动 ≥ 2 cm", "when": {"ever": {"others_moved": {"exclude": exclude, "min_cm": 2.0}}}},
        "robot_hit_furniture": {"desc": "机器人底盘压进台面 / 家具投影 10 cm 以内（撞台）",
                                "when": {"ever": {"robot_in_polygons": {"polygons": "$geo.furniture", "radius_m": 0.10}}}},
        "robot_fell": {"desc": "机器人跌倒", "when": {"event": {"type": "fallen"}}},
    }


VIOL = ["knock_over", {"push": {"push_cm": 2.0}}, "drop_outside", "fallen"]


CLAIM_ANSWER = {"task_done": {"type": "bool",
                              "desc": "认为任务已完成时提交 true；判定器当场按仿真真值核对，没做到就以 false_claim 结束"}}


def build_card(spec: TaskSpec, assets) -> dict:
    """judge card for one task (bmk spec, kind basic, checked by CompositeJudge) + the task_done claim answer"""
    card = _build_card(spec, assets)
    card["answers"] = {**CLAIM_ANSWER, **(card.get("answers") or {})}
    return card


def _build_card(spec: TaskSpec, assets) -> dict:
    t, b = spec.template, spec.bindings
    cat = lambda aid: [assets[aid].category] if aid in assets else ["object"]  # noqa: E731
    if t in ("pick_place", "fetch_from_shelf", "open_then_pick"):
        placed = {"all": [{"on_polygon": {"obj": "$obj", "polygon": "$geo.goal_polygon", "top_z": "$geo.goal_top_z", "gap_cm": 2.0}},
                          {"released": {"obj": "$obj"}}]}
        params = {"obj": {"type": "object_ref", "category": cat(b["obj"])}, "geo": {"type": "text"}}
        steps = _pick_steps("$obj", placed)
        related = ["$obj"]
        fails = {
            "never_grasped": {"desc": "一直没抓住目标物体", "when": {"not": {"step_done": {"id": "grasp"}}}},
            "dropped_in_transit": {"desc": "抓起后、放到目标前掉了", "when": {"step_lost": {"id": "grasp"}}},
            "object_on_floor": {"desc": "目标物体掉到地上", "when": {"event": {"type": "drop_outside"}}},
            "wrong_place": {"desc": "拿起过，最后放在了目标以外的地方",
                            "when": {"all": [{"step_done": {"id": "lifted"}}, {"released": {"obj": "$obj"}},
                                             {"not": {"near_polygon": {"obj": "$obj", "polygon": "$geo.goal_polygon", "dist_m": 0.0}}}]}},
            "still_holding": {"desc": "到了目标附近但一直没松手",
                              "when": {"all": [{"holding": {"obj": "$obj"}},
                                               {"near_polygon": {"obj": "$obj", "polygon": "$geo.goal_polygon", "dist_m": 0.3}}]}},
        }
        if t == "open_then_pick":
            params["art"] = {"type": "object_ref", "category": cat(b["art"])}
            related.insert(0, "$art")
            steps = [{"id": "door_45", "expr": {"joint_ge": {"joint": "$art.door", "deg": 45}}},
                     {"id": "door_open", "expr": {"joint_ge": {"joint": "$art.door", "deg": 60}}, "hold_s": 1.0}] + steps
            fails["door_not_opened"] = {"desc": "门没开到 60°", "when": {"not": {"ever": {"joint_ge": {"joint": "$art.door", "deg": 60}}}}}
        card = _hdr(spec.bindings["card_id"], spec.name_zh, "basic", spec.capabilities, params, related, spec.t_max_s, spec.instructions_zh)
        card.update(steps=steps, goal=placed, violations=VIOL, failure_tags={**fails, **_common_fail(related)})
        return card
    if t in ("put_in_container", "push_then_load"):
        holder = "$cart" if t == "push_then_load" else "$container"
        hid = b["cart"] if t == "push_then_load" else b["container"]
        objs = b["objs"]
        params = {holder[1:]: {"type": "object_ref", "category": cat(hid)}, "geo": {"type": "text"}}
        steps, ins = [], []
        if t == "push_then_load":
            steps += [{"id": "cart_held", "expr": {"not": {"released": {"obj": "$cart"}}}},
                      {"id": "cart_at_counter", "hold_s": 1.0, "expr": {"all": [
                          {"footprint_near": {"obj": "$cart", "lo": "$geo.cart_lo", "hi": "$geo.cart_hi", "polygon": "$geo.counter_polygon", "max_cm": 30}},
                          {"near_point": {"obj": "$cart", "xy": "$geo.items_xy", "dist_m": 0.9}},
                          {"not": {"tilted": {"obj": "$cart", "min_deg": 15, "absolute": True}}}]}}]
        for i, oid in enumerate(objs, 1):
            o = f"$d{i}"
            params[f"d{i}"] = {"type": "object_ref", "category": cat(oid)}
            inbox = {"all": [{"in_local_box": {"obj": o, "frame": holder, "lo": "$geo.basket_lo", "hi": "$geo.basket_hi"}},
                             {"released": {"obj": o}}]}
            steps += [{"id": f"grasp_{i}", "expr": {"holding": {"obj": o}}, "keep_until": f"in_{i}", "keep": {"holding": {"obj": o}}},
                      {"id": f"lifted_{i}", "expr": {"all": [{"holding": {"obj": o}}, {"lifted": {"obj": o, "min_cm": 3}}]}},
                      {"id": f"in_{i}", "expr": inbox, "hold_s": 1.0, "keep_until": "end"}]
            ins.append(f"in_{i}")
        related = [holder] + [f"$d{i}" for i in range(1, len(objs) + 1)]
        goal = {"all": [{"step_ok": {"id": s}} for s in ins] + [{"not": {"tilted": {"obj": holder, "min_deg": 15, "absolute": True}}}]}
        fails = {
            "item_on_floor": {"desc": "有物品掉到地上", "when": {"event": {"type": "drop_outside"}}},
            "dropped_in_transit": {"desc": "有物品抓起后、放进容器前掉了", "when": {"any": [{"step_lost": {"id": f"grasp_{i}"}} for i in range(1, len(objs) + 1)]}},
            "item_fell_out": {"desc": "放进去的物品后来又不在容器里了",
                              "when": {"any": [{"all": [{"step_done": {"id": s}}, {"not": {"step_ok": {"id": s}}}]} for s in ins]}},
            "not_all_in": {"desc": f"回合结束时容器里不到 {len(objs)} 件",
                           "when": {"not": {"local_box_count_ge": {"objs": related[1:], "frame": holder, "lo": "$geo.basket_lo",
                                                                   "hi": "$geo.basket_hi", "n": len(objs)}}}},
        }
        if t == "push_then_load":
            fails["cart_not_at_counter"] = {"desc": "购物车没推到台前", "when": {"not": {"step_done": {"id": "cart_at_counter"}}}}
            fails["cart_tipped"] = {"desc": "购物车倾斜 ≥ 15°", "when": {"ever": {"tilted": {"obj": "$cart", "min_deg": 15, "absolute": True}}}}
        card = _hdr(spec.bindings["card_id"], spec.name_zh, "long_horizon", spec.capabilities, params, related, spec.t_max_s, spec.instructions_zh)
        card["ops"] = {"items": len(objs), "kind": "装车" if t == "push_then_load" else "放入"}
        card.update(steps=steps, goal=goal, violations=VIOL, failure_tags={**fails, **_common_fail(related)})
        return card
    if t == "open_articulated" and _is_slide(assets, b):     # drawer: joint travel in metres (contract part unit m)
        params = {"art": {"type": "object_ref", "category": cat(b["art"])}, "geo": {"type": "text"}}
        D, cm = DRAWER_OPEN_M, int(round(DRAWER_OPEN_M * 100))
        steps = [{"id": "touch", "expr": {"not": {"released": {"obj": "$art"}}}, "progress_only": True},
                 {"id": "drawer_5cm", "expr": {"joint_ge": {"joint": "$art.door", "deg": 0.05}}},
                 {"id": "drawer_10cm", "expr": {"joint_ge": {"joint": "$art.door", "deg": 0.10}}},
                 {"id": f"drawer_{cm}cm", "expr": {"joint_ge": {"joint": "$art.door", "deg": D}}, "hold_s": 1.0, "keep_until": "end"}]
        fails = {
            "never_touched": {"desc": f"从没碰到物体，抽屉也没拉出 {cm} cm",
                              "when": {"all": [{"not": {"step_done": {"id": "touch"}}}, {"not": {"ever": {"joint_ge": {"joint": "$art.door", "deg": D}}}}]}},
            "insufficient_opening": {"desc": f"抽屉拉出过（≥ 2 cm）但没到 {cm} cm",
                                     "when": {"all": [{"ever": {"joint_ge": {"joint": "$art.door", "deg": 0.02}}},
                                                      {"not": {"ever": {"joint_ge": {"joint": "$art.door", "deg": D}}}}]}},
            "drawer_closed_again": {"desc": f"拉出到过 {cm} cm 后又被推回去",
                                    "when": {"all": [{"ever": {"joint_ge": {"joint": "$art.door", "deg": D}}},
                                                     {"not": {"joint_ge": {"joint": "$art.door", "deg": D}}}]}},
            "body_moved": {"desc": "柜体被拖动 ≥ 5 cm", "when": {"ever": {"moved_from_start": {"obj": "$art", "min_cm": 5.0}}}},
        }
        card = _hdr(spec.bindings["card_id"], spec.name_zh, "basic", spec.capabilities, params, ["$art"], spec.t_max_s, spec.instructions_zh)
        card.update(steps=steps, goal={"joint_ge": {"joint": "$art.door", "deg": D}}, violations=["knock_over", {"push": {"push_cm": 2.0}}, "fallen"],
                    failure_tags={**fails, **_common_fail(["$art"])})
        return card
    if t == "open_articulated":
        params = {"art": {"type": "object_ref", "category": cat(b["art"])}, "geo": {"type": "text"}}
        steps = [{"id": "touch", "expr": {"not": {"released": {"obj": "$art"}}}, "progress_only": True},
                 {"id": "door_20", "expr": {"joint_ge": {"joint": "$art.door", "deg": 20}}},
                 {"id": "door_45", "expr": {"joint_ge": {"joint": "$art.door", "deg": 45}}},
                 {"id": "door_60", "expr": {"joint_ge": {"joint": "$art.door", "deg": 60}}, "hold_s": 1.0, "keep_until": "end"}]
        fails = {
            "never_touched": {"desc": "从没碰到物体，门也没开到 60°",
                              "when": {"all": [{"not": {"step_done": {"id": "touch"}}}, {"not": {"ever": {"joint_ge": {"joint": "$art.door", "deg": 60}}}}]}},
            "insufficient_opening": {"desc": "门开过（≥ 5°）但没开到 60°",
                                     "when": {"all": [{"ever": {"joint_ge": {"joint": "$art.door", "deg": 5}}},
                                                      {"not": {"ever": {"joint_ge": {"joint": "$art.door", "deg": 60}}}}]}},
            "door_closed_again": {"desc": "开到过 60° 后又被关回去",
                                  "when": {"all": [{"ever": {"joint_ge": {"joint": "$art.door", "deg": 60}}},
                                                   {"not": {"joint_ge": {"joint": "$art.door", "deg": 60}}}]}},
            "body_moved": {"desc": "柜体 / 机身被拖动 ≥ 5 cm", "when": {"ever": {"moved_from_start": {"obj": "$art", "min_cm": 5.0}}}},
        }
        card = _hdr(spec.bindings["card_id"], spec.name_zh, "basic", spec.capabilities, params, ["$art"], spec.t_max_s, spec.instructions_zh)
        card.update(steps=steps, goal={"joint_ge": {"joint": "$art.door", "deg": 60}}, violations=["knock_over", {"push": {"push_cm": 2.0}}, "fallen"],
                    failure_tags={**fails, **_common_fail(["$art"])})
        return card
    if t == "pour":
        f = b.get("fluid") or POUR_DEFAULTS
        mn, mx, m0 = float(f.get("min_in", 0.4)), float(f.get("max_spill", 0.1)), float(f.get("min_start", 0.02))
        params = {"obj": {"type": "object_ref", "category": cat(b["obj"])},
                  "container": {"type": "object_ref", "category": cat(b["container"])}, "geo": {"type": "text"}}
        # put back = released, upright, resting at its start height (the jug starts on this table: a distance leaf such
        # as on_polygon would hold at t = 0, s5's judge_t0 rejects that; falling off the table is the fatal drop_outside)
        back = {"all": [{"released": {"obj": "$obj"}}, {"not": {"lifted": {"obj": "$obj", "min_cm": 2}}},
                        {"not": {"tilted": {"obj": "$obj", "min_deg": 20, "absolute": True}}}]}
        upright = {"not": {"tilted": {"obj": "$container", "min_deg": 15, "absolute": True}}}
        poured = {"fluid_ge": {"key": "in_dst", "min": mn}}
        steps = [
            {"id": "grasp", "expr": {"holding": {"obj": "$obj"}}, "keep_until": "pouring", "keep": {"holding": {"obj": "$obj"}}},
            {"id": "lifted", "expr": {"all": [{"holding": {"obj": "$obj"}}, {"lifted": {"obj": "$obj", "min_cm": 3}}]}},
            {"id": "pouring", "expr": {"fluid_ge": {"key": "in_dst", "min": m0}}},
            {"id": "poured", "expr": {"all": [poured, upright]}, "hold_s": 1.0},
            {"id": "put_back", "expr": {"all": [{"step_done": {"id": "poured"}}, back]}, "hold_s": 1.0, "keep_until": "end"},
        ]
        goal = {"all": [poured, {"fluid_le": {"key": "spilled", "max": mx}}, upright, back]}
        if f.get("put_back") is False:     # tasks.pour.put_back false (12-04 nine_liq): judged on the water only
            steps = steps[:-1]
            goal = {"all": [poured, {"fluid_le": {"key": "spilled", "max": mx}}, upright]}
        fails = {
            "never_grasped": {"desc": "一直没抓住盛水的容器", "when": {"not": {"step_done": {"id": "grasp"}}}},
            "nothing_poured": {"desc": f"接水容器里从没超过 {m0:.0%} 的水",
                               "when": {"not": {"ever": {"fluid_ge": {"key": "in_dst", "min": m0}}}}},
            "too_little": {"desc": f"倒进去了，但回合结束时接水容器里不到 {mn:.0%}",
                           "when": {"all": [{"ever": {"fluid_ge": {"key": "in_dst", "min": m0}}}, {"not": poured}]}},
            "spilled": {"desc": f"洒出（不在两个容器里）的水超过 {mx:.0%}", "when": {"not": {"fluid_le": {"key": "spilled", "max": mx}}}},
            "container_tipped": {"desc": "接水容器被碰倒（倾斜 ≥ 15°）",
                                 "when": {"ever": {"tilted": {"obj": "$container", "min_deg": 15, "absolute": True}}}},
            "dropped_source": {"desc": "盛水容器在倒水前脱手", "when": {"step_lost": {"id": "grasp"}}},
            "not_put_back": {"desc": "倒完没有把盛水容器立着放回桌上",
                             "when": {"all": [{"step_done": {"id": "poured"}}, {"not": back}]}},
            "object_on_floor": {"desc": "有容器掉到地上", "when": {"event": {"type": "drop_outside"}}},
        }
        if f.get("put_back") is False:
            fails.pop("not_put_back")
        related = ["$obj", "$container"]
        if b.get("tray"):              # ... and the filled receiver stands on the tray at the end, nothing spilled on the way
            params["tray"] = {"type": "object_ref", "category": cat(b["tray"])}
            on = {"all": [{"in_local_box": {"obj": "$container", "frame": "$tray", "lo": "$geo.tray_lo", "hi": "$geo.tray_hi"}},
                          {"released": {"obj": "$container"}}]}
            hold_c = {"holding": {"obj": "$container"}}
            steps += [{"id": "cup_grasp", "expr": {"all": [{"step_done": {"id": "poured"}}, hold_c]}, "keep_until": "on_tray", "keep": hold_c},
                      {"id": "cup_lifted", "expr": {"all": [hold_c, {"lifted": {"obj": "$container", "min_cm": 3}}]}},
                      {"id": "on_tray", "expr": {"all": [{"step_done": {"id": "cup_lifted"}}, on]}, "hold_s": 1.0, "keep_until": "end"}]
            goal = {"all": goal["all"] + [{"step_done": {"id": "cup_lifted"}}, on]}
            fails.update({
                "cup_not_grasped": {"desc": "倒完没有抓起接水容器", "when": {"all": [{"step_done": {"id": "poured"}}, {"not": {"step_done": {"id": "cup_grasp"}}}]}},
                "cup_dropped": {"desc": "接水容器放上托盘前脱手", "when": {"step_lost": {"id": "cup_grasp"}}},
                "not_on_tray": {"desc": "回合结束时接水容器不在托盘里（或没松手）", "when": {"not": on}}})
            related.append("$tray")
        card = _hdr(spec.bindings["card_id"], spec.name_zh, "long_horizon" if b.get("tray") else "basic", spec.capabilities, params, related, spec.t_max_s, spec.instructions_zh)
        card.update(steps=steps, goal=goal, violations=VIOL, failure_tags={**fails, **_common_fail(related)})
        return card
    raise ValueError(f"no card builder for template {t}")


GEO_KEYS = {
    "pick_place": ["goal_polygon", "goal_top_z", "goal_xy", "furniture"],
    "fetch_from_shelf": ["goal_polygon", "goal_top_z", "goal_xy", "furniture"],
    "open_then_pick": ["goal_polygon", "goal_top_z", "goal_xy", "furniture", "front"],
    "put_in_container": ["basket_lo", "basket_hi", "furniture"],
    "push_then_load": ["basket_lo", "basket_hi", "cart_lo", "cart_hi", "counter_polygon", "items_xy", "furniture"],
    "open_articulated": ["furniture", "front"],
    "pour": ["src_polygon", "src_top_z", "furniture", "fluid"],
}
# pre-calibration card t_max = the s8 oracle budget (s9 recalibrates to oracle duration x T_MAX_FACTOR after a success).
# Doubled 11-29: the slower carry drive (CARRY_HOLD_STEP_M 0.2) puts successful oracles at 2250-2670 + ~400 steps of
# the old 3600 (120 s) pick_place budget, so a part of the oracles ended as timeouts right at the release.
T_MAX_GUESS = {"pick_place": 240, "fetch_from_shelf": 300, "open_then_pick": 360, "put_in_container": 360,
               "push_then_load": 600, "open_articulated": 180, "pour": 240}


def _yaml(card: dict) -> str:
    try:
        import yaml
        return yaml.safe_dump(card, allow_unicode=True, sort_keys=False, width=140)
    except ImportError:
        return json.dumps(card, ensure_ascii=False, indent=1)


# ----------------------------------------------------------------------------- run
class IRMProbe:
    """is there an IRM stance for an object on a surface (grasp) / a place on it, or one stance for both?"""

    def __init__(self, ctx):
        from . import s5_layout as S5
        from .. import irm as I
        self.S5, self.I = S5, I
        self.w = S5.World(ctx)
        self.m = self.w.irm_map()
        self._c = {}

    def ok(self) -> bool:
        return self.m is not None

    def _spots(self, s, aid, key):
        import numpy as np
        a = self.w.asset(aid)
        reg = self.w.free_region(s, self.w.scene_prims_of(aid)).buffer(-(a.radius + rules.PLACE_EDGE_MARGIN_M))
        rng = np.random.default_rng(zlib.crc32(f"{key}|{s.name}|{aid}".encode()))
        out = []
        for _ in range(IRM_PROBE_SPOTS):
            p = self.S5._sample_point(rng, reg)
            if p is None:
                break
            out.append((p, float(rng.uniform(-180, 180))))
        return out, a

    def _target(self, s, aid, p, yaw, kind):
        from .. import primitives as PR
        a = self.w.asset(aid)
        z = self.w.plane_z(s, p) - a.lo[2] + 0.002
        tg = self.I.Target.from_grasp_step(self.w.grasp_step(aid, (p[0], p[1], z), yaw))
        if kind == "place":
            tg = self.I.Target(xyz=[p[0], p[1], s.top_z + tg.obj["bottom_offset"] + PR.RELEASE_DZ_M + tg.obj["off"][2]],
                               frames=tg.frames, kind="place")
        return tg

    def site(self, s, aid, kind) -> bool:
        key = (s.name, aid, kind)
        if key not in self._c:
            spots, _ = self._spots(s, aid, kind)
            self._c[key] = any(self.m.stances([self._target(s, aid, p, y, kind)], grid=self.w.grid, fp=self.w.fp, k=1,
                                              walkable=self.w.on_main, max_exact=IRM_PROBE_EXACT, robust=True)
                               for p, y in spots)       # robust: the grasp map s5 samples from
        return self._c[key]

    def both(self, s, d, aid) -> bool:
        """one stance for the grasp on s and the place on d (the place spot within 0.9 m of the object)"""
        import numpy as np
        key = (s.name, d.name, aid, "both")
        if key not in self._c:
            spots, a = self._spots(s, aid, "both")
            reg_d = self.w.free_region(d, self.w.scene_prims_of(aid)).buffer(-(a.radius + rules.PLACE_EDGE_MARGIN_M))
            rng = np.random.default_rng(zlib.crc32("|".join(key).encode()))
            ok = False
            for p, y in spots:
                g = self.S5._sample_point(rng, reg_d.intersection(self.S5._pt(p).buffer(0.9)).difference(self.S5._pt(p).buffer(0.30)))
                if g is None:
                    continue
                tg = self._target(s, aid, p, y, "grasp")
                pt = self._target(d, aid, g, y, "place")
                if self.m.stances([tg, pt], grid=self.w.grid, fp=self.w.fp, k=1, walkable=self.w.on_main,
                                  max_exact=IRM_PROBE_EXACT, robust=True):
                    ok = True
                    break
            self._c[key] = ok
        return self._c[key]

    def check(self, c, scene) -> str:
        """'' = feasible, else the reason"""
        b = c["bindings"]
        surf = {s.name: s for s in scene.surfaces}
        src = surf.get(b.get("src") or b.get("shelf") or "")
        dst = surf.get(b.get("dst") or "")
        objs = [b["obj"]] if b.get("obj") else list(b.get("objs") or [])
        if c["template"] in ("open_articulated", "pour") or not objs:     # pour: side pinch on the handle, not the IRM's grasps
            return ""
        o = objs[0]
        if c["template"] == "open_then_pick":
            return "" if dst is None or self.site(dst, o, "place") else "no IRM stance to place on dst"
        if src is not None and not self.site(src, o, "grasp"):
            return "no IRM stance to grasp on src"
        if c["template"] in ("pick_place", "fetch_from_shelf") and dst is not None:
            if not self.site(dst, o, "place"):
                return "no IRM stance to place on dst"
            if not c["mobile"] and not self.both(src, dst, o):
                return "no single IRM stance for grasp and place"
        return ""


STANCE_PROBE_DRAWS = 16      # s5 sampler draws per candidate in the no-IRM prefilter (a draw is ~2 ms)


def sampler_probe(world, c) -> str:
    """'' when one of STANCE_PROBE_DRAWS draws of the s5 sampler gives a layout candidate, else the commonest reason"""
    import numpy as np
    spec = TaskSpec(task_id="probe", template=c["template"], name_zh="", instructions_zh=[], instructions_en=[],
                    bindings=dict(c["bindings"], geo_keys=GEO_KEYS[c["template"]]),
                    skills=list(TEMPLATES[c["template"]]["skills"]), capabilities=[], requires_mobile=c["mobile"])
    why = {}
    for seed in range(STANCE_PROBE_DRAWS):
        try:
            world.S5.Sampler(world, spec, np.random.default_rng(seed)).sample()
            return ""
        except world.S5.SampleError as e:
            k = str(e).split(" on ")[0].split(" for ")[0]
            why[k] = why.get(k, 0) + 1
        except KeyError as e:
            why[f"binding {e}"] = 1
            break
    return f"s5 sampler: {max(why, key=why.get)} ({STANCE_PROBE_DRAWS} draws)" if why else ""


# IRMProbe.check covers the grasp AND the place of these; for the other templates it checks the grasp site only, and
# s5 then spent its whole budget drawing (12-14 replay, 128 template-path tasks on disk: put_in_container 14 of 14 and
# push_then_load 40 of 60 failed all 16 probe draws, none of them ever got a layout in s5; open_articulated 0 of 33
# dropped). pour is left out: 8 of 21 failed the probe and 7 of those 8 went on to get layouts - the jug + receiver
# stance is found late in its draw stream.
SAMPLER_PROBE_TEMPLATES = ("put_in_container", "push_then_load", "open_articulated", "open_then_pick")


def stance_prefilter(ctx, cands, scene, world=None) -> dict:
    """without an IRM (robots other than the G2): drop a candidate whose source or destination surface has no base
    stance on the main walkable region, or for which STANCE_PROBE_DRAWS draws of the s5 sampler all fail (no stance
    with enough free area in reach, ...): s5 would spend its whole budget on it (11-30 ARX demo: 8/8 tasks, 120 tries
    each, 0 layouts)"""
    import numpy as np
    try:
        from . import s5_layout as S5
        if world is None:
            world = S5.World(ctx)
        world.S5 = S5
    except Exception as e:  # noqa: BLE001 - no world: every candidate stays (s5 decides)
        ctx.log(f"[s4] stance prefilter off ({type(e).__name__}: {e})")
        return {}
    surf = {s.name: s for s in scene.surfaces}
    dropped = {}
    for c in cands:
        b = c["bindings"]
        for key in ("src", "shelf", "dst"):
            s = surf.get(b.get(key) or "")
            if s is not None and not world.stances(s):
                c["irm"] = f"no stance at {key} {s.name}"
                break
        if not c.get("irm"):
            why = sampler_probe(world, c)
            if why:
                c["irm"] = why
        if c.get("irm"):
            dropped[c["template"]] = dropped.get(c["template"], 0) + 1
    ctx.log(f"[s4] stance prefilter: dropped {sum(dropped.values())}/{len(cands)} candidates {dropped}")
    return dropped


def irm_prefilter(ctx, cands, scene) -> dict:
    """mark / drop IRM-infeasible candidates; returns {template: dropped count}"""
    import time
    t0 = time.time()
    try:
        pr = IRMProbe(ctx)
    except Exception as e:  # noqa: BLE001 - no IRM: the stance check below
        ctx.log(f"[s4] IRM prefilter off ({type(e).__name__}: {e})")
        return stance_prefilter(ctx, cands, scene)
    if not pr.ok():
        ctx.log("[s4] IRM prefilter off (no planner model / IRM)")
        return stance_prefilter(ctx, cands, scene, pr.w)
    dropped = {}
    pr.w.S5 = pr.S5
    for c in cands:
        why = pr.check(c, scene)
        if not why and c["template"] in SAMPLER_PROBE_TEMPLATES:
            why = sampler_probe(pr.w, c)
        if why:
            c["irm"] = why
            dropped[c["template"]] = dropped.get(c["template"], 0) + 1
    ctx.log(f"[s4] IRM prefilter: dropped {sum(dropped.values())}/{len(cands)} candidates {dropped} ({time.time() - t0:.0f} s)")
    return dropped


def grasp_targets(skills: list, b: dict) -> list:
    """asset ids the plan grasps (grasp / grasp2 skills)"""
    from .. import primitives as PRM
    out = []
    for prim, args in PRM.expand_skills(skills, b):
        if prim in ("grasp", "grasp2") and args:
            a = args[0]
            aid = a[1] if isinstance(a, tuple) else b.get(a, a)
            if isinstance(aid, str) and aid not in out:
                out.append(aid)
    return out


def _s1b_result(ctx, aid: str) -> dict:
    f = ctx.art / "s1b_physics" / f"{aid}.json"
    try:
        return json.loads(f.read_text()) if f.exists() else {}
    except Exception:  # noqa: BLE001
        return {}


def _grasp_evidence(ctx, aid: str) -> list:
    return [{k: g.get(k) for k in ("kind", "width_mm", "closed_on_object", "settle_push_mm", "slip_mm", "dropped")}
            for g in ((_s1b_result(ctx, aid).get("tests") or {}).get("grasp_hold") or {}).get("grasps") or []]


def grasp_unverified(ctx, skills: list, b: dict) -> list:
    """grasped assets whose s1b grasp_hold test ran and failed (12-01: scraper / chips / paper cup slipped in s8 after
    s1b had already failed; the pipeline went on). Assets without a test result (s1b off) are not blocked."""
    bad = []
    for aid in grasp_targets(skills, b):
        t = (_s1b_result(ctx, aid).get("tests") or {}).get("grasp_hold")
        if t and not t.get("pass"):
            bad.append(aid)
    return bad


def start_height_m(tp: dict, b: dict, m) -> float:
    """how high the item stands where the task starts it: a template with `lie` lays it on its side (so its smaller
    cross-section is its height), a `stand` binding holds it upright, anything else rests on its own base"""
    sz = [float(x) for x in m.size_m]
    return min(sz[0], sz[1]) if (tp.get("lie") and not b.get("stand")) else sz[2]


def grasp_too_low(tp: dict, b: dict, assets: dict) -> list:
    """(asset, height) of each grasped asset the jaw cannot take off a surface in the pose this task starts it in.
    The floor is rules.TOP_GRASP_MIN_HEIGHT_M; an asset with a level (side) grasp is left alone, as the planner
    falls back to it. 12-13 sr33: FINE-1 / FINE-2 / FINE-3 all laid a pen-shaped item flat (1.2-1.6 cm) and
    PLC-9 bound a 1.27 cm dongle, and every one of them reached the simulator and timed out there."""
    out = []
    for aid in grasp_targets(list(tp["skills"]), b):
        m = assets.get(aid)
        if m is None:
            continue
        h = start_height_m(tp, b, m)
        if h >= rules.TOP_GRASP_MIN_HEIGHT_M:
            continue
        # a level (side) grasp saves it only when the item keeps its own grasps: a template with `lie` replaces
        # them with one synthetic top grasp on the lying box (primitives._grasp_candidates), so there is nothing
        # to fall back to - the real FINE-1 marker carries 24 grasps, half of them level, and still dropped
        if not tp.get("lie") and any(abs(float(g.approach[2])) < 0.3 for g in (m.grasps or [])):
            continue
        out.append((aid, round(h, 4)))
    return out


def stand_too_small(b: dict, assets: dict) -> list:
    """(item, stand, item footprint, stand opening) where the item cannot go into the stand the task starts it in.
    A `stand` binding exists to hold a low item upright so the jaw can take it (see grasp_too_low), which only
    works if the item fits the opening. 12-13 sr33 FINE-1: a 4.45 x 1.58 cm marker was given the nine_fine pen
    stand, whose cavity is 2.7 x 2.7 cm. It cannot have been standing in it; the oracle grasped it where it lay
    across the mouth and never got it free - grasp_1 at 32 s, lifted_1 never, on every episode."""
    sid = b.get("stand")
    st = assets.get(sid) if isinstance(sid, str) else None
    if st is None or not st.container_inner:
        return []
    lo, hi = st.container_inner["lo"], st.container_inner["hi"]
    mouth = (float(hi[0] - lo[0]), float(hi[1] - lo[1]))
    out = []
    for aid in (b.get("objs") or [b.get("obj")]):
        m = assets.get(aid) if isinstance(aid, str) else None
        if m is None:
            continue
        foot = sorted(float(x) for x in m.size_m[:2])          # upright: the two horizontal sides
        if foot[0] > min(mouth) or foot[1] > max(mouth):
            out.append((aid, sid, [round(x, 4) for x in foot], [round(x, 4) for x in sorted(mouth)]))
    return out


INSERT_TEMPLATES = ("place_in", "place_in_upright")   # the ones that mean "inside", not "on top of"


def container_not_hollow(template: str, b: dict, assets: dict) -> list:
    """containers of an insert task that s1 found no cavity in. place_in then aims at the top of the bounding box
    and the judge box is the whole asset plus 10 cm of slack, so the item resting on the lid passes and the BMK
    never tests the insertion it is named after (12-13 sr33 FINE-1 / FINE-2 / FINE-3).

    Keyed on the template, not on its skills: phy_stack (a block on a block, a carton on a carton) runs the very
    same `place_in(o, container)` primitive, and there the flat target is the point. Matching the skill string
    flagged 9 stacking tasks of 350 - noise that teaches an author to skip the warning."""
    if template not in INSERT_TEMPLATES:
        return []
    out = []
    for k in ("container", "c1", "c2"):
        aid = b.get(k)
        m = assets.get(aid) if isinstance(aid, str) else None
        if m is not None and not m.container_inner:
            out.append(aid)
    return out


def preflight_candidates(ctx, cands, assets) -> dict:
    """template path: the blocking checks of the preflight registry on every candidate still standing; a refused
    candidate is marked like an IRM drop (c["irm"] = "preflight: <check>") and never selected. Overrides are the
    project's physics.<key> as on the capability path. Returns {template: dropped count}."""
    phys = (getattr(ctx.p, "raw", None) or {}).get("physics") or {}
    dropped = {}
    for c in cands:
        if c.get("irm"):
            continue
        tp = TEMPLATES[c["template"]]
        for chk, _f in PF.run(ctx.art, c["template"], tp, c["bindings"], assets):
            if chk.blocking and not (chk.override and phys.get(chk.override)):
                c["irm"] = f"preflight: {chk.name}"
                dropped[c["template"]] = dropped.get(c["template"], 0) + 1
                break
    if dropped:
        ctx.log(f"[s4] preflight: dropped {sum(dropped.values())}/{len(cands)} candidates {dropped}")
    return dropped


def run_capability(ctx, assets, scene, card, cfg) -> dict:
    """capability templates (bmkgen/cap_tasks.py): the project lists the tasks explicitly (tasks.capability)"""
    from .. import cap_tasks as C
    out_dir = ctx.art / "s4_tasks"
    out_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.rmtree(out_dir / "cards", ignore_errors=True)        # stale cards of tasks no longer listed
    usable = [s for s in scene.surfaces if _usable(s, card) and s.kind != "shelf"]
    used: dict = {}
    card_start = int(cfg.get("card_id_start", 10))
    specs, problems = [], []
    for ci, e in enumerate(cfg["capability"]):
        t = e["template"]
        if t not in C.CAP_TEMPLATES:
            raise ValueError(f"tasks.capability[{ci}]: unknown capability template {t}")
        tp = C.CAP_TEMPLATES[t]
        b = dict(e.get("bind") or {})
        akeys = ("objs", "obj", "obj2", "container", "c1", "c2", "distractors", "pre", "blocker", "choices", "count_obj",
                 "anchor", "tool", "cart", "person", "landmark", "others", "obstacles", "neighbors", "contents", "art")
        missing = sorted({x for k in akeys for x in (b.get(k) if isinstance(b.get(k), list) else [b.get(k)])
                          if isinstance(x, str) and x not in assets})
        if missing:
            problems.append(f"{t}: assets {missing} not annotated (s1)")
            ctx.review.add(f"s4.cap.{ci}.assets", "s4_tasks", f"{t}: assets {missing} missing from s1", blocking=False)
            continue
        # every task-level check in one registry (bmkgen/preflight.py), replayed over the BMKs on disk
        refused = PF.apply(ctx, f"s4.cap.{ci}", t, tp, b, assets)
        if refused:
            problems.append(f"{t}: refused by {refused}")
            continue
        if tp["sampler"] == "cart":
            src = e.get("src") if e.get("src") not in (None, "auto") else max([s for s in usable if s.kind == "table"] or usable,
                                                                                key=lambda s: _area(s.free_polygon or s.polygon)).name
            dst = None
        else:
            src, dst = C.pick_surfaces(e, usable, used)
        b["src"] = src
        if dst:
            b["dst"] = dst
        if tp["sampler"] == "mem_return":
            b["home"] = src
        key = e.get("id") or f"{t}__{'+'.join(str(x) for x in (b.get('objs') or [b.get('obj') or b.get('count_obj') or b.get('cart') or ''])) }__{src}"
        task_id = key.replace(" ", "_")[:80]
        zh = list(e.get("zh") or [tp["desc"]])
        en = list(e.get("en") or [tp["desc"]])
        caps = list(tp["caps"])
        mobile = bool(tp.get("mobile", False))
        if mobile and "MOB" not in caps:
            caps.append("MOB")
        geo_keys = "all"
        b.update(geo_keys=geo_keys, card_id=f"K{card_start + ci:02d}")
        if t in C.T0_SKIP:
            b["t0_skip_steps"] = C.T0_SKIP[t]
        if t in C.T0_KEEP:
            b["t0_keep"] = C.T0_KEEP[t]
        name_zh = e.get("name_zh") or f"{C.NAME_ZH.get(tp['caps'][0], tp['caps'][0])}：{zh[0]}"
        spec = TaskSpec(task_id=task_id, template=t, name_zh=name_zh, instructions_zh=zh, instructions_en=en, bindings=b,
                        skills=list(tp["skills"]), capabilities=caps, requires_mobile=mobile,
                        t_max_s=float(e.get("t_max") or tp["t_max"]),
                        t_hold_s=rules.T_HOLD_S,
                        source={"selection": "project (tasks.capability)", "instructions": "project", "card": "code (cap_tasks)",
                                "t_max": "default (s9 recalibrates from the oracle: x T_MAX_FACTOR)"})
        cd = C.card(spec, assets, C.roles_count(t, b))
        cd["answers"] = {**CLAIM_ANSWER, **(cd.get("answers") or {})}
        spec.success, spec.checkpoints, spec.failure_tags = cd["goal"], cd["steps"], cd["failure_tags"]
        cpath = out_dir / "cards" / f"{task_id}.yaml"
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(_yaml(cd))
        spec.card_yaml = str(cpath)
        specs.append(spec)
    (out_dir / "tasks.json").write_text(json.dumps([s.to_dict() for s in specs], ensure_ascii=False, indent=1))
    (out_dir / "candidates.json").write_text(json.dumps([{"cand_id": s.task_id, "template": s.template, "bindings": s.bindings}
                                                         for s in specs], ensure_ascii=False, indent=1))
    by_t = {}
    for s in specs:
        by_t[s.template] = by_t.get(s.template, 0) + 1
    ctx.log(f"[s4] capability tasks: {len(specs)} of {len(cfg['capability'])} {by_t}" + (f"; skipped: {problems}" if problems else ""))
    return {"ok": bool(specs), "candidates": len(specs), "tasks": len(specs), "mobile": sum(s.requires_mobile for s in specs),
            "by_template": by_t, "language": "project", "skipped": problems}


def run(ctx) -> dict:
    assets, scene, card = _load_inputs(ctx)
    cfg = ctx.p.tasks or {}
    if cfg.get("capability"):
        if cfg.get("templates"):
            raise ValueError("tasks.capability and tasks.templates in one project are not supported yet (separate projects)")
        return run_capability(ctx, assets, scene, card, cfg)
    allowed = cfg.get("templates") or list(TEMPLATES)
    n = int(cfg.get("max_tasks", 20))
    share = float(cfg.get("require_mobile_share", 0.6))
    cands = enumerate_candidates(assets, scene, card, allowed, cfg, ctx.log)
    for c in cands:
        if any(x in json.dumps(c["bindings"]) for x in cfg.get("exclude", [])):
            c["excluded"] = True
    cands = [c for c in cands if not c.get("excluded")]
    n_enum = {}
    for c in cands:
        n_enum[c["template"]] = n_enum.get(c["template"], 0) + 1
    irm_drop = irm_prefilter(ctx, cands, scene) if cfg.get("irm_prefilter", True) else {}
    pf_drop = preflight_candidates(ctx, cands, assets) if cfg.get("preflight", True) else {}
    out_dir = ctx.art / "s4_tasks"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "candidates.json").write_text(json.dumps(cands, ensure_ascii=False, indent=1))
    cands = [c for c in cands if not c.get("irm")]
    if not cands:
        ctx.review.add("s4.no_candidates", "s4_tasks", "no feasible task: check graspable assets / surfaces / robot card",
                       blocking=True)
        return {"ok": False, "candidates": 0}
    an, sn = _names(assets, scene)
    chosen = _select_llm(ctx, cands, n, share, an, sn)
    lang_src = "llm"
    if not chosen:
        chosen, lang_src = _select_code(cands, n, share), "code"
    else:   # the LLM must not drop whole templates: swap in one code-selected task per missing template
        have = {c["template"] for c in chosen}
        added = set()
        for c in _select_code(cands, n, share):
            if c["template"] in have or c["template"] in added:
                continue
            counts = {}
            for x in chosen:
                counts[x["template"]] = counts.get(x["template"], 0) + 1
            top = max(counts, key=counts.get)
            idx = max(i for i, x in enumerate(chosen) if x["template"] == top)
            chosen[idx] = c
            added.add(c["template"])
        if added:
            lang_src = "llm+code"
    specs = []
    # bmk spec ids must match ^(ST|T|GS|K)[0-9]{2}$: generated cards take K<start>.. (K01-K03 are the hand-made ones)
    card_start = int(cfg.get("card_id_start", 10))
    if card_start + len(chosen) > 100:
        raise ValueError(f"too many tasks for 2-digit card ids from K{card_start}")
    for ci, c in enumerate(chosen):
        tp = TEMPLATES[c["template"]]
        key = "__".join([c["template"]] + [("+".join(v) if isinstance(v, list) else str(v)) for v in c["bindings"].values()])
        task_id = key.replace(" ", "_")[:80]
        pb = dict(c["bindings"], **({"part": c["part_zh"]} if c.get("part_zh") else {}))
        zh = c.get("instructions_zh") or [_fill(p, pb, an, sn, "zh") for p in tp["instructions_zh"]]
        pb = dict(c["bindings"], **({"part": c["part_en"]} if c.get("part_en") else {}))
        en = c.get("instructions_en") or [_fill(p, pb, an, sn, "en") for p in tp["instructions_en"]]
        if c["template"] == "pour" and pour_cfg(cfg).get("zh"):      # tasks.pour.zh / en: the project's wording
            zh, en = list(pour_cfg(cfg)["zh"]), list(pour_cfg(cfg).get("en") or en)
        caps = list(tp["capabilities"])
        # tasks.force_mobile: every task starts away from its first site and drives there (templates whose candidates
        # are never mobile, e.g. open_articulated: a fixed scene microwave has near-identical layouts otherwise)
        if cfg.get("force_mobile") and (card is None or card.mobile):
            c = dict(c, mobile=True)
        if c["mobile"] and "MOB" not in caps:
            caps.append("MOB")
        spec = TaskSpec(task_id=task_id, template=c["template"], name_zh=(pour_cfg(cfg).get("name_zh") if c["template"] == "pour" else None) or c.get("name_zh") or zh[0],
                        instructions_zh=zh, instructions_en=en,
                        bindings=dict(c["bindings"], geo_keys=GEO_KEYS[c["template"]] + (["tray_lo", "tray_hi"] if c["bindings"].get("tray") else []), card_id=f"K{card_start + ci:02d}",
                                      **({"fluid": pour_cfg(cfg)} if c["template"] == "pour" else {})),
                        skills=list(tp["skills"]), capabilities=caps, requires_mobile=c["mobile"],
                        t_max_s=float(T_MAX_GUESS[c["template"]]), t_hold_s=rules.T_HOLD_S,
                        source={"selection": lang_src, "instructions": lang_src, "card": "code",
                                "t_max": "default (s9 recalibrates from the oracle: x T_MAX_FACTOR)"})
        cd = build_card(spec, assets)
        spec.success, spec.checkpoints, spec.failure_tags = cd["goal"], cd["steps"], cd["failure_tags"]
        cpath = out_dir / "cards" / f"{task_id}.yaml"
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(_yaml(cd))
        spec.card_yaml = str(cpath)
        specs.append(spec)
    (out_dir / "tasks.json").write_text(json.dumps([s.to_dict() for s in specs], ensure_ascii=False, indent=1))
    mob = sum(s.requires_mobile for s in specs)
    if mob < math.ceil(len(specs) * share):
        ctx.review.add("s4.mobile_share", "s4_tasks", f"only {mob}/{len(specs)} tasks are mobile (target {share:.0%})",
                       proposed=mob, source="code")
    by_t = {}
    for s in specs:
        by_t[s.template] = by_t.get(s.template, 0) + 1
    ctx.log(f"[s4] {len(cands)} candidates -> {len(specs)} tasks ({mob} mobile) {by_t}, language by {lang_src}")
    return {"ok": True, "candidates": len(cands), "tasks": len(specs), "mobile": mob, "by_template": by_t, "language": lang_src,
            "enumerated": n_enum, "irm_dropped": irm_drop, "preflight_dropped": pf_drop}


def load_tasks(ctx):
    return [TaskSpec.from_dict(d) for d in json.loads((ctx.art / "s4_tasks" / "tasks.json").read_text())]
