"""Ego episode -> genie scene + bmkgen project (input mode 2; the pipeline itself is unchanged from s0 on).

  python -m bmkgen.ego.build <episode dir> --name <project name> [--project projects/<name>.yaml] [--host gpu4]
                            [--sync gpu4]     (copy the scene / objects into that host's assets mirror)

writes
  {assets_root}/background/ego/<episode>/background.usda   synthesized scene (bmkgen/ego/synth.py), genie_scene_dir
  {assets_root}/background/ego/<episode>/ego_scene.json    supports / clutter boxes / goal spots / notes
  {assets_root}/objects/ego/<episode>/<mesh>               the tracked objects' meshes (one copy per mesh file)
  projects/<name>.yaml                                     the project (input: {kind: ego, ...} records the source)

Task version "carry and place" (12-06, user choice): one capability task per hold segment, template place_on, with the
recorded layout given (bind.at, s5 Sampler._pick_place_irm): the object at its recorded start pose, the goal spot on
the end support near its recorded end pose (synth.pick_goals: hung cups -> under the hook), the robot starting where
the person stood when the previous object was put down, the other objects where they were at that moment (still
waiting on the start support / already on the end support at their goal spots). The instruction names the object by
its rank left -> right among the same-kind objects still on the start support, seen from where the person stood.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path
from typing import Optional

import numpy as np

from .. import rules, sitecfg
from . import inspect, reader, replay, synth

ROBOT_G2 = {"id": "g2_crsb_90d", "platform": "g2_crsb_90d", "robot_cfg": "G2_crsB_90d_wbc.json",
            "urdf": "{genie_sim}/source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf",
            "usd": "{assets_root}/robot/G2_crsB_90d/robot_full_body_collision.usda", "mobile": True}
# the G2 capability card s3 computed for kosmo_teahouse (11-29; reused by the store projects): s3 skipped when present
ROBOT_G2_CARD = "bmkgen_out/kosmo_teahouse_g2m/artifacts/s3_robot/robot_card.json"
LLM = {"enabled": True, "backend": "gemini", "model": "gemini-4-argon", "fallback_models": ["gemini-4-hydrogen"], "effort": "high"}
RANK_ZH = {1: [""], 2: ["左边的", "右边的"], 3: ["最左边的", "中间的", "最右边的"]}
RANK_EN = {1: [""], 2: ["left ", "right "], 3: ["leftmost ", "middle ", "rightmost "]}


# hang cups (handle pinch): contact patch radius for torsional friction, ~ a rubber pad's patch on a 15 mm handle bar
# (PhysX default 0: the pinched cup swung about the closing axis, 12-07)
EGO_TORSIONAL_PATCH_M = 0.005

def _yaw(T) -> float:
    return math.degrees(math.atan2(T[1, 0], T[0, 0]))


def _base_name(name_zh: str) -> str:
    return re.sub(r"\s*\d+\s*$", "", name_zh or "").strip()


def _words(oid: str) -> str:
    return re.sub(r"_?\d+$", "", oid).replace("_", " ")


def _usd_physics(path) -> dict:
    """contact material of a delivered USD (first PhysicsMaterialAPI prim): static / dynamic friction, restitution"""
    try:
        from pxr import Usd, UsdPhysics
        st = Usd.Stage.Open(str(path))
        for p in st.Traverse():
            if p.HasAPI(UsdPhysics.MaterialAPI):
                m = UsdPhysics.MaterialAPI(p)
                out = {"static_friction": m.GetStaticFrictionAttr().Get(), "dynamic_friction": m.GetDynamicFrictionAttr().Get(),
                       "restitution": m.GetRestitutionAttr().Get()}
                return {k: round(float(v), 4) for k, v in out.items() if v is not None}
    except Exception:  # noqa: BLE001 - no pxr / unreadable: s1 estimates them
        pass
    return {}


def episode_plan(ep, S: dict, sc: synth.EgoScene) -> dict:
    """per object: start placement (bbox-centre origin, as s0 normalises a mesh), goal, robot start, the others"""
    fz = sc.floor_z_slam
    segs = S["segments"]
    objs = {}
    for oid, o in ep.objects.items():
        V = None
        if o.mesh:
            from .scene import mesh_vertices
            V = mesh_vertices(o.mesh)
        # the asset frame s0 keeps: a USD stays in its own frame (= the tracking frame); a bare mesh is re-centred on
        # its bbox centre (s0 _ingest_mesh)
        c = np.zeros(3) if o.usd or V is None else (V.min(axis=0) + V.max(axis=0)) / 2
        r = float(np.linalg.norm((V.max(axis=0) - V.min(axis=0))[:2]) / 2) if V is not None else 0.06
        objs[oid] = {"centre": c, "radius": r}
    plan = []
    for k, s in enumerate(segs):
        oid = s["obj"]
        if s["pose_before"] is None or oid not in sc.goals:
            continue
        T = np.asarray(s["pose_before"])
        p = synth.to_sim(T[:3, :3] @ objs[oid]["centre"] + T[:3, 3], fz)
        f0 = segs[k - 1]["release"] if k > 0 else 0          # where the person stood before walking to this object
        h = synth.to_sim(ep.T_world_head[f0, :3, 3], fz)
        face = math.degrees(math.atan2(p[1] - h[1], p[0] - h[0]))
        still = []
        for j, s2 in enumerate(segs):
            if j == k or s2["pose_before"] is None:
                continue
            o2 = s2["obj"]
            if j > k:                                          # not taken yet: where it rests on the start support
                T2 = np.asarray(s2["pose_before"])
                q = synth.to_sim(T2[:3, :3] @ objs[o2]["centre"] + T2[:3, 3], fz)
                still.append([o2, round(float(q[0]), 4), round(float(q[1]), 4), round(_yaw(T2), 2)])
            elif o2 in sc.goals:                               # put down earlier: on the end support at its goal
                T2 = np.asarray(s2["pose_after"] or s2["pose_before"])
                still.append([o2, sc.goals[o2][0], sc.goals[o2][1], round(_yaw(T2), 2), "dst"])
        # rank of the object among the same-kind ones still on the start support, left -> right as the person saw them
        same = [x for x in [[oid, p[0], p[1]]] + [s_ for s_ in still if len(s_) == 4]
                if _words(x[0]) == _words(oid)]
        d = np.array([math.cos(math.radians(face)), math.sin(math.radians(face))])
        right = np.array([d[1], -d[0]])
        order = sorted(same, key=lambda x: float(np.dot(np.array([x[1], x[2]]) - h[:2], right)))
        rank = [x[0] for x in order].index(oid)
        plan.append({"obj": oid, "frames": [s["grasp"], s["release"]], "xy": [round(float(p[0]), 4), round(float(p[1]), 4)],
                     "yaw": round(_yaw(T), 2), "goal_xy": sc.goals[oid],
                     "start": [round(float(h[0]), 4), round(float(h[1]), 4), round(face, 2)],
                     "still": still, "rank": rank, "n_same": len(same), "radius": round(objs[oid]["radius"], 4)})
    return {"tasks": plan}


def _handle_colliders(usd: str) -> list:
    """["Handle_*"] when the delivered USD has collider prims named Handle_* (s0 keeps them next to the cavity
    boxes, so the handle can be grasped; 12-06: the cup bodies are wider than the G2 jaw, rim pinches were lost)"""
    from pxr import Usd, UsdPhysics
    st = Usd.Stage.Open(str(usd))
    for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.CollisionAPI) and p.GetName().lower().startswith("handle"):
            return [p.GetName().split("_")[0] + "_*"]
    return []


def add_rack(sc: synth.EgoScene, Ssc: dict) -> list:
    """hang version: a back plate standing on the end support and one rod per recorded hook (the handle point of a hung
    object at its end pose, SLAM frame), rods along the loop axis pointing to the aisle (the start support side),
    lowered to EGO_HOOK_Z_M and spread to EGO_HOOK_MIN_GAP_M. Returns the hooks [{id, obj, point, dir, rod_lo, rod_hi}]
    (sim frame) and adds the boxes to sc."""
    fx = Ssc.get("end_fixture") or {}
    hooks = [h for h in fx.get("hooks") or []]
    if not hooks:
        raise ValueError("hang version: no hooks in the recording (no object ends hung)")
    fz = sc.floor_z_slam
    P = np.array([synth.to_sim(np.array(h["point"], float), fz) for h in hooks])
    A = np.array([h["loop_axis"] for h in hooks], float)[:, :2]
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    n = A[0].copy()
    for a in A[1:]:
        n += a if float(np.dot(a, n)) >= 0 else -a
    n /= np.linalg.norm(n)
    aisle = np.mean(np.array(sc.supports["start"]["polygon"]), axis=0) - P[:, :2].mean(axis=0)
    if float(np.dot(n, aisle)) < 0:
        n = -n
    e = np.array([n[1], -n[0]])                                     # along the rack
    c = P.mean(axis=0)
    from shapely.geometry import LineString, Polygon
    ring = Polygon(sc.supports["end"]["polygon"]).exterior
    hit = ring.intersection(LineString([tuple(c[:2]), tuple(c[:2] + n * 3.0)]))
    if not hit.is_empty:                                            # front edge of the end support along the rods
        pts = [hit] if hit.geom_type == "Point" else list(getattr(hit, "geoms", []))
        d = min(float(np.dot(np.array([q.x, q.y]) - c[:2], n)) for q in pts)
        if d > rules.EGO_RACK_FRONT_M:
            c[:2] += n * (d - rules.EGO_RACK_FRONT_M)
            sc.notes.append(f"hooks brought forward {d - rules.EGO_RACK_FRONT_M:.3f} m ({d:.3f} -> {rules.EGO_RACK_FRONT_M:.3f} m "
                            f"behind the end support front edge, robot reach)")
    s = (P[:, :2] - c[:2]) @ e
    order = np.argsort(s)
    gap = max(rules.EGO_HOOK_MIN_GAP_M, float(np.min(np.diff(np.sort(s)))) if len(s) > 1 else 0.0)
    s_new = np.empty(len(s))
    s_new[order] = (np.arange(len(s)) - (len(s) - 1) / 2) * gap
    z = min(float(P[:, 2].max()), rules.EGO_HOOK_Z_M)
    if z < float(P[:, 2].max()):
        sc.notes.append(f"hooks lowered from {float(P[:, 2].max()):.3f} to {z:.3f} m above the floor (robot reach)")
    yaw = math.degrees(math.atan2(n[1], n[0]))
    top = sc.supports["end"]["top_z"]
    L, hole = rules.EGO_ROD_LEN_M, rules.EGO_HOOK_HOLE_FROM_PLATE_M
    out = []
    for i, h in enumerate(hooks):
        p = np.array([*(c[:2] + e * s_new[i]), z])
        n3 = np.array([n[0], n[1], 0.0])
        mid = p + n3 * (L / 2 - hole)
        sc.boxes.append(synth.Box(name=f"rod_{i + 1}", center=mid.round(4).tolist(), size=[L, rules.EGO_ROD_W_M, rules.EGO_ROD_W_M],
                                  yaw_deg=round(yaw, 2), color=[0.75, 0.75, 0.78], kind="rod"))
        a0, a1 = p - n3 * 0.05, p + n3 * (L - hole)
        r = rules.EGO_ROD_W_M / 2 + 0.003
        out.append({"id": f"Hook{i + 1}", "obj": h["obj"], "point": p.round(4).tolist(), "dir": n.round(4).tolist(),
                    "rod_lo": (np.minimum(a0, a1) - r).round(4).tolist(), "rod_hi": (np.maximum(a0, a1) + r).round(4).tolist()})
    plate_c = c[:2] - n * (hole + 0.01)
    # end-support clutter boxes (the scanned rack / wall behind it) are cut back to behind the plate: the rods and the
    # hung cups need the space in front of it (12-06: end_clutter_1, 2.07 x 0.36 x 0.69 m, held the hook points)
    back = plate_c - n * 0.01                                       # plate back face (point on it)
    for b in list(sc.boxes):
        if b.kind != "clutter" or not b.name.startswith("end_"):
            continue
        yw = math.radians(b.yaw_deg)
        u = np.array([-math.sin(yw), math.cos(yw)])                 # box local y
        if float(np.dot(u, n)) < 0:
            u = -u
        cu = float(np.dot(np.array(b.center[:2]), u))
        lo_u, hi_u = cu - b.size[1] / 2, cu + b.size[1] / 2
        if b.center[2] + b.size[2] / 2 < z - 0.15:                  # low clutter: below the hung cups
            continue
        lim = float(np.dot(back, u)) - rules.EGO_RACK_CLUTTER_CLEAR_M
        if hi_u <= lim:
            continue
        if lim <= lo_u + 0.02:
            sc.boxes.remove(b)
            sc.notes.append(f"hang rack: clutter {b.name} removed (in front of the rack plate)")
            continue
        d = hi_u - lim
        b.size = [b.size[0], round(b.size[1] - d, 4), b.size[2]]
        b.center = [round(b.center[0] - u[0] * d / 2, 4), round(b.center[1] - u[1] * d / 2, 4), b.center[2]]
        sc.notes.append(f"hang rack: clutter {b.name} cut back {d:.3f} m (behind the rack plate)")
    span = float(s_new.max() - s_new.min()) + 0.20
    hz = z + 0.08 - top
    sc.boxes.append(synth.Box(name="rack_plate", center=[round(float(plate_c[0]), 4), round(float(plate_c[1]), 4), round(top + hz / 2, 4)],
                              size=[0.02, round(span, 3), round(hz, 3)], yaw_deg=round(yaw, 2), color=[0.55, 0.4, 0.28],
                              kind="rack"))
    sc.notes.append(f"hang rack: {len(out)} rods at {z:.3f} m, {gap:.3f} m apart, along {np.round(n, 3).tolist()}")
    return out


def project_dict(name: str, ep, S: dict, sc: synth.EgoScene, plan: dict, scene_rel: str, obj_rel: dict, host: str,
                 card: bool = False, scene_sha: str = "", version: str = "carry_place", hooks=None) -> dict:
    sup = sc.supports
    robot = dict(ROBOT_G2)
    if card:
        robot["provided"] = {"card": "{assets_root}/" + ROBOT_G2_CARD}
    assets = []
    for oid, o in ep.objects.items():
        nz = _base_name(o.name_zh) or _words(oid)
        # category = the id's last word (the delivery has no category field; "small_white_cup_1" -> cup); mass and
        # contact material from the delivery: s1 asks the LLM for none of them
        ann = {"category": _words(oid).split()[-1], "name_zh": nz, "aliases": [_words(oid)]}
        if o.mass_kg:
            ann["mass_kg"] = round(float(o.mass_kg), 4)
        if o.usd:
            ann.update(_usd_physics(o.usd))
        a = {"id": oid, "path": "{assets_root}/" + obj_rel[oid], "provided": {"annotation": ann}}
        kc = _handle_colliders(o.usd) if o.usd else []
        if version == "hang":           # the delivered colliders as they are (the cavity boxes fill the handle hole)
            a["keep_colliders"] = True
            a["angular_damping"] = rules.EGO_HANG_DAMPING
            a["torsional_patch_m"] = EGO_TORSIONAL_PATCH_M
            ann["grasps"] = [{"pos": list(rules.EGO_HANG_GRASP), "approach": [0.0, 0.0, -1.0], "closing": [0.0, 1.0, 0.0],
                              "width_m": 0.015, "kind": "top", "score": 1.0, "source": "ego:hang"}]
        elif kc:
            a["keep_colliders"] = kc
        assets.append(a)
    names = {a["id"]: a["provided"]["annotation"]["name_zh"] for a in assets}
    tasks = []
    hk = {h["obj"]: h for h in hooks or []}
    for t in plan["tasks"]:
        oid = t["obj"]
        if version == "hang":
            h = hk[oid]
            n = min(t["n_same"], 3)
            rz, re_ = RANK_ZH[n][min(t["rank"], n - 1)], RANK_EN[n][min(t["rank"], n - 1)]
            nz, ne = names[oid], _words(oid)
            src_c = np.mean(np.array(sup["start"]["polygon"]), axis=0)
            dst_c = np.mean(np.array(sup["end"]["polygon"]), axis=0)
            hz = h["point"][2] + rules.EGO_HANG_GRASP[2] - rules.EGO_HANG_HOLE[2]
            tasks.append({
                "id": f"ego_hang_{oid}", "template": "hang_on",
                "src": {"at": [round(float(src_c[0]), 4), round(float(src_c[1]), 4), sup["start"]["top_z"]]},
                "dst": {"at": [round(float(dst_c[0]), 4), round(float(dst_c[1]), 4), sup["end"]["top_z"]]},
                "bind": {"obj": oid,
                         "hang": {"hook": h["id"], "point": h["point"], "dir": h["dir"], "hole": list(rules.EGO_HANG_HOLE)},
                         "at": {"xy": t["xy"], "yaw": t["yaw"], "goal_xy": h["point"][:2], "goal_z": round(hz, 4),
                                "start": t["start"], "still": [x for x in t["still"] if len(x) == 4],
                                "min_nav_m": rules.EGO_MIN_NAV_M, "min_object_gap_m": rules.EGO_MIN_OBJECT_GAP_M,
                                "yaw_alt_deg": list(rules.EGO_YAW_ALT_DEG), "max_branch_dq": rules.EGO_MAX_BRANCH_DQ, "hang_turn_max_deg": rules.EGO_HANG_TURN_MAX_DEG, "approach_clear_m": rules.EGO_APPROACH_CLEAR_M,
                                "approach_lift_m": list(rules.EGO_APPROACH_LIFT_M),
                                "source": f"ego {ep.episode_id} frames {t['frames'][0]}-{t['frames'][1]}"}},
                "name_zh": f"EGO.HANG 把{nz}挂到杯架挂钩上",
                "zh": [f"把台面上{rz}那只{nz}拿过去，挂到对面杯架的挂钩上"],
                "en": [f"Take the {re_}{ne} from the worktop and hang it on a hook of the cup rack on the other side."]})
            continue
        n = min(t["n_same"], 3)
        rz, re_ = RANK_ZH[n][min(t["rank"], n - 1)], RANK_EN[n][min(t["rank"], n - 1)]
        nz, ne = names[oid], _words(oid)
        src_c = np.mean(np.array(sup["start"]["polygon"]), axis=0)
        dst_c = np.mean(np.array(sup["end"]["polygon"]), axis=0)
        tasks.append({
            "id": f"ego_{oid}", "template": "place_on",
            "src": {"at": [round(float(src_c[0]), 4), round(float(src_c[1]), 4), sup["start"]["top_z"]]},
            "dst": {"at": [round(float(dst_c[0]), 4), round(float(dst_c[1]), 4), sup["end"]["top_z"]]},
            "bind": {"obj": oid, "at": {"xy": t["xy"], "yaw": t["yaw"], "goal_xy": t["goal_xy"], "start": t["start"],
                                        "still": t["still"], "min_nav_m": rules.EGO_MIN_NAV_M,
                                        "min_object_gap_m": rules.EGO_MIN_OBJECT_GAP_M,
                                        "yaw_alt_deg": list(rules.EGO_YAW_ALT_DEG),
                                        "max_branch_dq": rules.EGO_MAX_BRANCH_DQ, "approach_clear_m": rules.EGO_APPROACH_CLEAR_M,
                                "approach_lift_m": list(rules.EGO_APPROACH_LIFT_M),
                                        "source": f"ego {ep.episode_id} frames {t['frames'][0]}-{t['frames'][1]}"}},
            "name_zh": f"EGO.CARRY 把{nz}从台面搬到对面柜台",
            "zh": [f"把台面上{rz}那只{nz}拿到对面的柜台上放下"],
            "en": [f"Take the {re_}{ne} from the worktop to the counter on the other side and put it down."]})
    return {
        "name": name,
        "out": "{assets_root}/bmkgen_out/" + name,
        "input": {"kind": "ego", "dir": str(ep.root), "episode": ep.episode_id, "version": version,
                  "scene": scene_rel + "/ego_scene.json", **({"lowered": sc.lowered} if sc.lowered else {})},
        "path_map": [["{assets_root}", "/geniesim_assets"], ["{genie_sim}", "/workspace"]],
        # sim_support off: the synthesized colliders are convex boxes (= their meshes), and the probe would start Isaac
        # on the machine running s2 (the workstation: no sims there by day)
        # sha256: the stage cache keys hash the project's scene section, not the USD it names (12-06: a regenerated
        # scene kept the old s2 result) -> the content hash is part of the section
        "scene": {"usd": "{assets_root}/" + scene_rel + "/background.usda", "genie_scene_dir": scene_rel,
                  "enable_collisions": True, "sim_support": False, "sha256": scene_sha},
        "assets": assets,
        "robot": robot,
        "tasks": {"templates": [], "require_mobile_share": 0.0, "capability": tasks},
        "layout": {"host": host, "per_task": 1},
        "physics": {"host": host},
        "llm": dict(LLM),
        "isaac": {"cmd": "tools/run_in_isaac.sh"},
        "external": {"bmk_repo": "{bmk_repo}", "bmk_mirror": "{bmk_mirror}", "genie_sim": "{genie_sim}"},
        **({"contract_extra": {
            "parts": {a["id"]: {"hang_hole": {"derive": "local_box", "lo": list(rules.EGO_HANG_HOLE_BOX[0]),
                                              "hi": list(rules.EGO_HANG_HOLE_BOX[1])}} for a in assets},
            "instances": [{"category": "hook", "id": h["id"], "name_zh": f"挂钩{i + 1}", "prim": f"/World/Scene/rod_{i + 1}",
                           "parts": {"rod": {"derive": "world_box", "lo": h["rod_lo"], "hi": h["rod_hi"]}}}
                          for i, h in enumerate(hooks)]}} if version == "hang" else {}),
    }


def sync(host: str, rels, log=print) -> None:
    """copy the generated scene / object dirs into a sim host's assets mirror (its path_map entry for assets_root): the
    remote stages check that their inputs match the workstation's (s1b_remote / s5_remote digest)"""
    import subprocess
    h = sitecfg.host(host)
    ar = str(Path(sitecfg.path("assets_root")).expanduser())
    remote = next((r for l_, r in h.get("path_map") or [] if l_.rstrip("/") == ar.rstrip("/")), None)
    if remote is None:
        raise ValueError(f"host {host}: no path_map entry for assets_root {ar}")
    for rel in rels:
        subprocess.run(["ssh", h["ssh"], "mkdir", "-p", f"{remote}/{rel}"], check=True, timeout=120)
        subprocess.run(["rsync", "-a", f"{ar}/{rel}/", f"{h['ssh']}:{remote}/{rel}/"], check=True, timeout=1800)
        log(f"[ego.build] synced {rel} -> {host}:{remote}/{rel}")


def _yaml(d) -> str:
    import yaml
    return yaml.safe_dump(d, allow_unicode=True, sort_keys=False, width=140, default_flow_style=None)


def build(root: str, name: str, project_path: Path, host: str = "gpu4", scan: bool = True, sync_hosts=(),
          variant: str = "", no_clutter=(), alone: bool = False,
          max_top: Optional[float] = rules.EGO_G2_MAX_SUPPORT_TOP_M, version: str = "carry_place", log=print) -> dict:
    ep = reader.load(root)
    S = inspect.summarize(ep)
    rp_path = replay.find(root)
    if rp_path is None or not replay.complete(rp_path):
        raise FileNotFoundError(f"{root}: replay-data.js missing or cut (needed for the scene points)")
    rp = replay.load(rp_path, names={"scene_vertices", "scene_rgb"})
    from .scene import mesh_vertices
    rs = [float(np.linalg.norm((V.max(0) - V.min(0))[:2]) / 2)
          for V in (mesh_vertices(o.mesh) for o in ep.objects.values() if o.mesh)]
    radius = max(rs) if rs else 0.06                  # goal spacing: the largest object footprint
    sc = synth.build(ep, S["scene"], rp, radius=radius, max_top=max_top,
                     clutter_roles=[r for r in ("start", "end") if r not in no_clutter])
    hooks = add_rack(sc, S["scene"]) if version == "hang" else None
    ar = Path(sitecfg.path("assets_root")).expanduser()
    if version == "hang" and not variant:
        variant = "hang"
    scene_rel = f"background/ego/{ep.episode_id}" + (f"_{variant}" if variant else "")   # debug variants: own scene dir
    sd = ar / scene_rel
    sd.mkdir(parents=True, exist_ok=True)
    synth.write_usd(sc, str(sd / "background.tmp.usda"), scan=scan)
    (sd / "background.tmp.usda").replace(sd / "background.usda")
    od = ar / "objects" / "ego" / ep.episode_id
    od.mkdir(parents=True, exist_ok=True)
    obj_rel = {}
    for oid, o in ep.objects.items():
        # the instance USD(Z) when shipped (Z up, metres, rigid body, mass, ceramic material, convex collider pieces:
        # 12-06 cups), else the bare mesh (s0 guesses its axes: the cup OBJ came out lying on its side, 12-06)
        srcf = o.usd or o.mesh
        if not srcf:
            raise ValueError(f"{oid}: no USD / mesh in the delivery")
        dst = od / Path(srcf).name
        if not dst.exists() or dst.stat().st_size != Path(srcf).stat().st_size:
            shutil.copy2(srcf, dst)
        obj_rel[oid] = str(dst.relative_to(ar))
    plan = episode_plan(ep, S, sc)
    if alone:                                         # debug: each object alone (no other objects in its layout)
        for t in plan["tasks"]:
            t["still"] = []
    (sd / "ego_scene.json").write_text(json.dumps({**sc.to_dict(), "plan": plan, "segments": S["segments"], "hooks": hooks},
                                                  ensure_ascii=False, indent=1, default=float))
    import hashlib
    sha = hashlib.sha256((sd / "background.usda").read_bytes()).hexdigest()[:16]
    P = project_dict(name, ep, S, sc, plan, scene_rel, obj_rel, host, card=(ar / ROBOT_G2_CARD).is_file(), scene_sha=sha,
                     version=version, hooks=hooks)
    project_path.parent.mkdir(parents=True, exist_ok=True)
    project_path.write_text(f"# generated by python -m bmkgen.ego.build from {root} (ego input, {version} version)\n"
                            + _yaml(P))
    log(f"[ego.build] scene {sd / 'background.usda'} ({len(sc.boxes)} boxes, {0 if sc.scan is None else len(sc.scan)} "
        f"backdrop points); {len(plan['tasks'])} tasks -> {project_path}")
    for n in sc.notes:
        log(f"[ego.build] note: {n}")
    for hname in sync_hosts:
        sync(hname, [scene_rel, str(od.relative_to(ar))], log=log)
    return {"scene": str(sd), "project": str(project_path), "tasks": len(plan["tasks"]), "notes": sc.notes}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bmkgen.ego.build")
    ap.add_argument("episode")
    ap.add_argument("--name", required=True, help="project name (also the output dir name)")
    ap.add_argument("--project", default=None, help="project file to write (default projects/<name>.yaml)")
    ap.add_argument("--host", default="gpu4", help="layout / physics host of the project (site file host name)")
    ap.add_argument("--no-scan", action="store_true", help="no backdrop point cloud in the scene")
    ap.add_argument("--variant", default="", help="debug: scene dir suffix (background/ego/<episode>_<variant>)")
    ap.add_argument("--no-clutter", action="append", default=[], choices=["start", "end"],
                    help="debug: leave out the clutter boxes of this support")
    ap.add_argument("--alone", action="store_true", help="debug: each object alone in its layout (no other objects)")
    ap.add_argument("--version", default="carry_place", choices=["carry_place", "hang"],
                    help="carry_place: put the objects down on the end support; hang: hang them on synthesized hook rods")
    ap.add_argument("--max-top", type=float, default=rules.EGO_G2_MAX_SUPPORT_TOP_M,
                    help="lower supports above this (m above the floor) to it: the robot's reach (default: G2); <= 0 keeps "
                         "the recorded heights")
    ap.add_argument("--sync", action="append", default=[], metavar="HOST",
                    help="also copy the scene / objects into this sim host's assets mirror (repeatable; gpu4 and gpu4b "
                         "share one CPFS mirror)")
    a = ap.parse_args(argv)
    build(a.episode, a.name, Path(a.project or f"projects/{a.name}.yaml"), host=a.host, scan=not a.no_scan,
          sync_hosts=a.sync, max_top=a.max_top if a.max_top and a.max_top > 0 else None, variant=a.variant,
          no_clutter=a.no_clutter, alone=a.alone, version=a.version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
