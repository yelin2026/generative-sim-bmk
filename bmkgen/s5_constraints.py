"""s5 layout.constraint_gen: draw the cart layouts inside the region the plan check can accept instead of drawing
anywhere and rejecting afterwards (RoboCasa / ProcTHOR / Holodeck style constraint placement).

12-07/08 profile (bmkgen_out/20261207_s5prof, seeds replayed with their geometry): 95-99 % of the s5 CPU of the
cart / shelf tasks went into plan checks that failed, and the failures are geometric, not positional (the same
0.25 m cell holds accepted and rejected layouts):
  * the stance next to the parked cart is 0.06-0.098 m from the cart box, while primitives' drive check wants the
    base >= rules.FLOOR_OBJ_DRIVE_CLEAR_M from every floor object at every pose of the leg - its end pose (the
    stance) included (plc3 332 + grs3 116 plan rejections, each after 4 hopeless re-plans of the leg);
  * the two stances of a cart layout are 0.01-0.3 m apart but 60-180 deg turned: the base turns (nearly) in place
    next to the shelf / counter and the idle arm (drive check, plc3 484 rejections, 57 % of its plan CPU) or the
    held item + arm (carry check, grs3 3211 rejections, 93 %) sweeps into it.
Offline check on replayed seeds (grs3 604, 5 accepted): floor_ok rejects 474 failed seeds and no accepted one.

Constraints (same envelopes, sweep function and thresholds as reach_check.HostPlanner / s5 _floor_drive_check):
  floor_ok   base footprint at a stance >= FLOOR_OBJ_DRIVE_CLEAR_M from the cart box (shapely polygon distance, as
             _floor_drive_check). Exact: the stance is a pose of the drive sweep.
  turn_ok    for two stances closer than TURN_NEAR_M: the leg between them (the straight segment - the A* path of a
             near leg -, each yaw profile of the plan check: genie_task._leg_path + primitives.drive_poses) clears
             the scene for at least one profile: base box + idle arm >= DRIVE_SCENE_CLEAR_M (the planner's envelope,
             verified point for point). The held item + arm (carry check) is left to the plan check: the IRM carry
             configuration is not the planner's branch and rejected 1 of 5 accepted grs3 seeds. Not the cart:
             _floor_drive_check sweeps a leg from its first waypoint on, which for a near leg is the stance (floor_ok).
             (A first version swept the turn in place at either end and rejected 2 of 5 accepted grs3 seeds: blend
             turns while it moves.) It is a proposal filter, not a replacement: the
             plan check (real A* path, wider path, the planner's own carry branches) still decides every layout.
Kept random: a share of the draws (layout.constraint_raw_share, default RAW_SHARE, chosen by the draw's seed so
draws stay a pure function of (task, seed)) ignores the constraints, so a region the constraints would miss is
still found and the layouts keep their spread (dedupe rule _similar unchanged).
Cache: turn results per World (2 cm / 1 deg keys) - the IRM proposes the same few stances again and again."""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np

from . import rules

TURN_NEAR_M = 0.30          # stances closer than this: the leg between them is (nearly) a turn in place
RAW_SHARE = 0.15            # draws that ignore the constraints (layout.constraint_raw_share)


def enabled(w) -> bool:
    return bool(w.cfg.get("constraint_gen"))


def raw_draw(w, seed: int) -> bool:
    """this draw ignores the constraints (pure function of the seed, the sampler rng stream is not touched)"""
    share = float(w.cfg.get("constraint_raw_share", RAW_SHARE))
    return (int(seed) * 2654435761 % 1000) < int(round(share * 1000))


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


YAW_MODES = ("blend", "turn_first", "follow", "turn_last")      # genie_task.YAW_MODES (the plan check tries each)


def leg_poses(st_a, st_b, mode: str):
    """base poses [x, y, yaw deg] the plan check sweeps on the leg a -> b (stances (x, y, yaw rad)) with yaw profile
    mode: genie_task._leg_path on the straight path (a near leg: the A* path is the segment), primitives.drive_poses"""
    from . import genie_task, primitives as PR
    a = [float(st_a[0]), float(st_a[1]), math.degrees(st_a[2])]
    b = [float(st_b[0]), float(st_b[1]), math.degrees(st_b[2])]
    wp = genie_task._leg_path([a[:2], b[:2]], a[2], b, mode)
    return PR.drive_poses(a, [{"op": "navigate", "path": wp}], start=True)


def floor_ok(w, st, polys: Sequence) -> bool:
    """base footprint at stance st = (x, y, yaw rad) >= FLOOR_OBJ_DRIVE_CLEAR_M from every polygon (the stance is the
    last pose of its drive leg, which s5 _floor_drive_check sweeps). Always applied by the cart samplers (not only
    with constraint_gen): a stance closer than that is a certain plan rejection"""
    from shapely.geometry import Polygon
    rb = Polygon(w.fp.corners(st[:2], st[2]))
    return all(rb.distance(q) >= rules.FLOOR_OBJ_DRIVE_CLEAR_M for q in polys)


def cart_poly(fl: dict):
    """the floor object's box as a shapely polygon (as s5 _floor_drive_check)"""
    from shapely.geometry import Polygon
    from .stages import s5_layout as S5
    cfp, off = S5.rect_fp(fl["lo"], fl["hi"])
    yaw = math.radians(fl["yaw_deg"])
    return Polygon(cfp.corners(np.asarray(fl["xy"], float) + S5._rot(yaw) @ np.asarray(off, float), yaw))


class Constraints:
    """per World: drive envelope, turn cache"""

    def __init__(self, w):
        from . import primitives as PR
        self.w = w
        self.M = w.irm_map()
        self.scene = w.scene()
        self.M._tracker()
        self.pts_d, self.rad_d = PR.drive_envelope([self.M._idle])         # HostPlanner.drive_check while holding
        self._turn: Dict[tuple, bool] = {}
        self.n = {"floor_rej": 0, "turn_rej": 0, "turn_ok": 0}

    @classmethod
    def of(cls, w) -> "Constraints":
        c = getattr(w, "_cg", None)
        if c is None:
            c = w._cg = cls(w)
        return c

    # ------------------------------------------------------------------ floor objects
    def floor_ok(self, st, polys: Sequence) -> bool:
        """base footprint at stance st = (x, y, yaw rad) >= FLOOR_OBJ_DRIVE_CLEAR_M from every polygon"""
        ok = floor_ok(self.w, st, polys)
        if not ok:
            self.n["floor_rej"] += 1
        return ok

    # ------------------------------------------------------------------ turn between two near stances
    def _clear(self, poses) -> bool:
        """the sweep of HostPlanner.drive_check while holding (base box + idle arm) over poses"""
        from . import primitives as PR
        cl, _ = PR.sweep_clearance(self.pts_d, self.rad_d, poses, scene=self.scene, cap=rules.DRIVE_SCENE_CLEAR_M + 0.05)
        return cl >= rules.DRIVE_SCENE_CLEAR_M

    def turn_ok(self, st_a, st_b) -> bool:
        """stances (x, y, yaw rad) a -> b: True when they are TURN_NEAR_M or more apart, or the leg a -> b (straight,
        one of the planner's yaw profiles) clears (module doc)"""
        if math.dist(st_a[:2], st_b[:2]) >= TURN_NEAR_M:
            return True
        y0, y1 = math.degrees(st_a[2]), math.degrees(st_b[2])
        key = (round(st_a[0] / 0.02), round(st_a[1] / 0.02), round(y0), round(st_b[0] / 0.02), round(st_b[1] / 0.02),
               round(y1))
        r = self._turn.get(key)
        if r is None:
            r = any(self._clear(leg_poses(st_a, st_b, m)) for m in YAW_MODES)
            self._turn[key] = r
        self.n["turn_ok" if r else "turn_rej"] += 1
        return r


def of_sampler(S) -> Optional[Constraints]:
    """the Sampler's constraints (Sampler.cg set by s5 _draw), or None (off / raw draw / no IRM)"""
    if not getattr(S, "cg_on", False) or S.w.irm_map() is None:
        return None
    return Constraints.of(S.w)
