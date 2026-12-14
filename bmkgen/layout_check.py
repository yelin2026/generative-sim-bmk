"""`bmkgen layout-check <project>`: can this layout work at all, and if not, what has to change?

12-10/11 on BMK-1 the expensive failures were not simulation failures, they were design failures found late:

  * the item sat where no stance that could swing the door could reach it (27 of 50 candidates failed on exactly
    that, but the breakdown only existed inside the s5 sampler),
  * the arm was on the far side of the hinge, so opening the door meant reaching 0.22 m across the body,
  * the goal was at the middle of the cavity, 0.77 m from the robot, outside the 0.70 m reach band,
  * the door was asked to open 85 deg, which no stance can hold through a rigid arc on the G2.

Each is geometry plus a handful of cheap reach lookups, so this answers them in seconds, before s5 samples
anything, and says what to change: the arm, the opening angle, where the item goes, whether two stances are
needed. Only the hinge card (a scene-free feasibility grid) costs real time, and it is cached.

Read it as a pre-flight, not a verdict: it uses the reach model, not the planner, so it rules designs OUT
cheaply and never promises one will plan.
"""
from __future__ import annotations

import json
import math
from typing import List, Optional

REACH_MARGIN_M = 0.02
ARMS = ("left", "right")
ANGLES = (85.0, 70.0, 60.0, 45.0)      # a rigid arc past about 60 deg has no solution on the G2 (12-11)


def _world(project: str):
    from .pipeline import Ctx, Project
    from .stages import s5_layout as S5
    return S5.World(Ctx(Project.load(project), llm_enabled=False))


def _cap(proj, task: Optional[str]):
    caps = (proj.tasks or {}).get("capability") or []
    for c in caps:
        if task is None or c.get("id") == task:
            return c
    return None


def check(project: str, task: Optional[str] = None) -> dict:
    import numpy as np
    from . import cap_tasks as C, hinge_card as HC
    from .stages import s5_layout as S5
    w = _world(project)
    cap = _cap(w.ctx.p, task)
    if cap is None:
        return {"verdict": "skip", "why": ["no capability task in this project"]}
    b = cap.get("bind") or {}
    if "art" not in b or "pose" not in b:
        return {"verdict": "skip", "why": [f"{cap.get('id')}: not an articulated put-away task"]}

    a, oa = w.asset(b["art"]), w.asset(b["obj"])
    pose = b["pose"]
    ax, ay, ayaw = (float(v) for v in pose["art"])
    yaw = math.radians(ayaw)
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    center = np.array([ax, ay])
    f_loc = np.asarray(a.front[:2], float)
    f_loc = f_loc / max(1e-9, float(np.linalg.norm(f_loc)))
    n = R @ f_loc                                             # outward normal of the door face (world)
    yaw_r = math.atan2(-n[1], -n[0])
    fwd, left = -n, np.array([-math.sin(yaw_r), math.cos(yaw_r)])
    h = np.asarray(a.handle if a.handle is not None else [0.4 * a.hi[0], a.lo[1], 0.0], float)
    h_w = center + R @ h[:2]
    src = C._S5() and None                                    # keep the import used; surface comes from the sampler
    why: List[str] = []
    # by name, then by bind.surface_hints as s5 does: s2 names this surface S01 when the LLM is down and
    # center_table when it answers, and a name miss used to fall back to top_z 0.0 - the asset on the floor, every
    # angle 0 stances, and the message blamed the handle (12-13: half a day on L2/L3 of the microwave BMK)
    surf = next((s for s in (w.meta.surfaces or []) if s.name == cap.get("src")), None)
    if surf is None:
        try:
            surf = w.surface(cap.get("src"), b.get("surface_hints"))
        except Exception:                                      # noqa: BLE001
            surf = None
    if surf is None:
        why.append(f"surface {cap.get('src')!r} is not in the scene: s2 has "
                   f"{[s.name for s in (w.meta.surfaces or [])][:6]}. Fix task.src or add bind.surface_hints - "
                   f"every check below placed the asset on the floor and means nothing.")
    top_z = float(surf.top_z) if surf is not None else 0.0
    z = top_z - a.lo[2] + 0.002
    open_deg = float(b.get("open_deg", 60.0))
    out = {"task": cap.get("id"), "art": b["art"], "obj": b["obj"], "open_deg": open_deg}

    arm = ((w.ctx.p.robot or {}).get("arm") if hasattr(w.ctx.p, "robot") else None) or (w.rc or {}).get("arm")

    # ---- the door sweep: does the item stand in it?
    hinge_xy = center + R @ np.asarray(_hinge_local(w, a, b.get("joint")) or [0.0, 0.0], float)[:2]
    ox, oy = (float(v) for v in pose["obj"][:2])
    r_item = float(max(oa.hi[0] - oa.lo[0], oa.hi[1] - oa.lo[1])) / 2
    d_hinge = float(np.linalg.norm(np.array([ox, oy]) - hinge_xy))
    r_door = float(np.linalg.norm(h_w - hinge_xy))
    ang_item = math.degrees(math.atan2(*(np.array([ox, oy]) - hinge_xy)[::-1]))
    ang_shut = math.degrees(math.atan2(*(h_w - hinge_xy)[::-1]))
    swept = abs(((ang_item - ang_shut + 180) % 360) - 180)
    out["door_sweep"] = {"item_from_hinge_m": round(d_hinge, 3), "door_radius_m": round(r_door, 3),
                         "item_angle_from_shut_deg": round(swept, 1)}
    if d_hinge - r_item < r_door and swept < open_deg + 10:
        why.append(f"the item stands inside the door sweep ({swept:.0f} deg from the shut door, within its "
                   f"{r_door:.2f} m radius): the door will hit it. Move it beyond the hinge or past the open door.")

    # ---- reach: the item and the goal from the stances that can work the handle
    task_d = C._door_task(_task_spec(w, cap), b["art"], b.get("joint"))
    # which arm, and how far this door can be swung: measured, not assumed (both are cached hinge cards)
    grid = {}
    arm0, plan0 = w.rc.get("arm"), list(getattr(w, "plan_arms", []) or [])
    def _reset_planners():
        # HingeCards / World cache a HostPlanner built for whichever arm asked first: without this every arm's
        # card was planned with the first arm and cached under the other arm's key
        w._planner = None
        w.hinge_cards()._planner = None
    for arm_ in (ARMS if not arm else [arm] + [x for x in ARMS if x != arm]):
        w.rc["arm"] = arm_
        _reset_planners()
        if plan0:
            w.plan_arms = [a_.name for a_ in w.card.arms if a_.name.lower().startswith(arm_[0])] or plan0
        for deg in sorted({open_deg, *ANGLES}, reverse=True):
            grid[(arm_, deg)] = len(_card_cells(w, task_d, b, a, center, h_w, fwd, left, yaw_r, z, deg, quick=True))
    w.rc["arm"] = arm0
    _reset_planners()
    if plan0:
        w.plan_arms = plan0
    out["stances_by_arm_angle"] = {f"{k[0]}@{k[1]:.0f}": v for k, v in sorted(grid.items())}
    best = max(grid.items(), key=lambda kv: (kv[1], kv[0][1]))
    cells = _card_cells(w, task_d, b, a, center, h_w, fwd, left, yaw_r, z, open_deg) if arm else []
    out["door_stances"] = len(cells)
    out["arm"] = {"configured": arm, "best": best[0][0], "best_open_deg": best[0][1], "best_stances": best[1]}
    if best[1] == 0:
        why.append("no stance can swing this door at any of the angles tried: check the handle with "
                   "`bmkgen door-check` (grip_d 0 = nothing to pull), or set push_open true to pull part way and "
                   "push the rest with the fingertips.")
    elif not cells:
        why.append(f"no stance can swing this door {open_deg:.0f} deg with arm {arm}. The best combination tried "
                   f"is arm {best[0][0]} at {best[0][1]:.0f} deg ({best[1]} stances).")
    elif best[1] > 2 * max(len(cells), 1):
        why.append(f"arm {best[0][0]} at {best[0][1]:.0f} deg has {best[1]} stances against {len(cells)} for the "
                   f"configured arm {arm} at {open_deg:.0f} deg: worth switching.")
    inner = b.get("inner") or {}
    gl = np.asarray(inner.get("goal") or [0.0, 0.0], float)
    g_w = center + R @ gl
    g_z = z + float(inner.get("z", 0.0)) - oa.lo[2] + 0.01
    i_z = top_z - oa.lo[2] + 0.002 + float(oa.hi[2] - oa.lo[2]) / 2
    ap = "side" if b.get("side_grasp", True) else "top"
    best = {"item": 0, "goal": 0, "both": 0}
    for st in cells:
        sxy = np.asarray(h_w) - fwd * st[0] - left * st[1]
        stance = (float(sxy[0]), float(sxy[1]), yaw_r)
        ok_i = S5.reach(w.card, _to_base(stance, [ox, oy, i_z], w.base_z), ap, REACH_MARGIN_M, arms=w.plan_arms)["ok"]
        ok_g = S5.reach(w.card, _to_base(stance, [g_w[0], g_w[1], g_z], w.base_z), ap, REACH_MARGIN_M,
                        arms=w.plan_arms)["ok"]
        best["item"] += ok_i
        best["goal"] += ok_g
        best["both"] += ok_i and ok_g
    out["reach_from_door_stances"] = best
    if cells and not best["both"]:
        if best["goal"] and not best["item"]:
            why.append("every stance that can open the door is out of reach of the item: move the item towards "
                       "the handle side, or let the robot step (two stances).")
        elif best["item"] and not best["goal"]:
            why.append("the goal inside the cavity is out of reach from every door stance: put the goal nearer "
                       "the mouth (goal_dy), bring the container to the table edge, or use two stances.")
        else:
            why.append("no door stance reaches either the item or the goal: this needs two stances (open from "
                       "further back, step in to load).")
        out["two_stance"] = True
    verdict = "reject" if not cells else ("warn" if why else "ok")
    out.update(verdict=verdict, why=why)
    return out


def _task_spec(w, cap):
    import json as _json
    from .schema import TaskSpec
    p = w.ctx.art / "s4_tasks" / "tasks.json"
    if p.exists():
        for t in _json.loads(p.read_text()):
            if t.get("task_id") == cap.get("id") or t.get("id") == cap.get("id"):
                return TaskSpec.from_dict(t)
    raise FileNotFoundError("run s4_tasks first (bmkgen run <project> --until s4_tasks)")


def _hinge_local(w, a, joint):
    from . import primitives as PR
    try:
        return PR._hinge_local(a.usd if hasattr(a, "usd") else None, joint)
    except Exception:  # noqa: BLE001 - without it the sweep test is skipped
        return None


def _to_base(stance, p, base_z):
    c, s = math.cos(stance[2]), math.sin(stance[2])
    dx, dy = p[0] - stance[0], p[1] - stance[1]
    return [c * dx + s * dy, -s * dx + c * dy, p[2] - base_z]


def _card_cells(w, task_d, b, a, center, h_w, fwd, left, yaw_r, z, open_deg, quick: bool = False) -> list:
    """feasible handle-offset cells of the hinge card (cached)"""
    import numpy as np
    from . import hinge_card as HC
    from .stages import s5_layout as S5
    prim = "/World/Objects/Art"
    pl = S5.Placement(prim, b["art"], (float(center[0]), float(center[1]), round(z, 4)),
                      float(b["pose"]["art"][2]), task_d.bindings.get("src") or "")
    f_loc = np.asarray(a.front[:2], float)
    f_loc = f_loc / max(1e-9, float(np.linalg.norm(f_loc)))
    tg = {"kind": "handle", "obj": prim, "local": [float(v) for v in (a.handle if a.handle is not None else [0, 0, 0])],
          "approach": [float(-f_loc[0]), float(-f_loc[1]), 0.0], **({"grip_d": round(a.grip_d, 4)} if a.grip_d else {})}

    def make(st_):
        L = S5.Layout(task_id=task_d.task_id, name="", robot_xy=(round(st_[0], 4), round(st_[1], 4)),
                      robot_yaw_deg=round(math.degrees(st_[2]), 2), placements=[pl],
                      stance_xy=(st_[0], st_[1]), stance_yaw_deg=math.degrees(st_[2]),
                      params={"geo": {}, "sites": [{"stance": S5._st(st_), "targets": [tg]}], "floor_objects": {},
                              "moved_scene_objects": [], "primary_xy": [float(center[0]), float(center[1])],
                              "robot_footprint": [w.fp.front, w.fp.back, w.fp.half_width],
                              "nav_radius": w.nav_radius, "requires_mobile": False, "shelf_grasp": {},
                              "door": {"joint": b.get("joint"), "hinge_side": 1.0,
                                       "front_local": [float(v) for v in f_loc], "full": True},
                              "open_deg": float(open_deg)})
        return L
    key = HC.card_key(w, b["art"], str(b.get("joint")), float(z + (a.handle[2] if a.handle is not None else 0.0)
                                                              - w.meta.floor_z), float(open_deg))
    c = w.hinge_cards().get(key + ("_q" if quick else ""),
                            lambda: HC.build_card(w, task_d, make, h_w, fwd, left, yaw_r, quick=quick))
    return [tuple(x) for x in (c.get("ok") or [])]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="bmkgen layout-check",
                                 description="can this articulated put-away layout work, and what must change")
    ap.add_argument("project")
    ap.add_argument("--task")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = check(a.project, a.task)
    if a.json:
        print(json.dumps(r, indent=1))
        return 0
    print(f"{r.get('task')}  {r.get('art')} + {r.get('obj')}  open {r.get('open_deg')} deg -> {r['verdict'].upper()}")
    for w_ in r.get("why") or []:
        print("   -", w_)
    if "door_stances" in r:
        print(f"   door stances {r['door_stances']}   reach from them {r.get('reach_from_door_stances')}")
    if r.get("door_sweep"):
        print(f"   sweep {r['door_sweep']}")
    if r.get("arm"):
        am = r["arm"]
        print("   arm %s -> best %s at %.0f deg (%d stances)"
              % (am["configured"], am["best"], am["best_open_deg"], am["best_stances"]))
        print("   scan", r.get("stances_by_arm_angle"))
    return 1 if r["verdict"] == "reject" else 0


if __name__ == "__main__":
    raise SystemExit(main())
