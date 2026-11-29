"""abort-on-miss for the reference solution (bmkgen/oracle_server.py --abort-on-miss): the gripper closed on the grasp
object but the hand is empty -> the rest of the plan (lift, drive, place, release) cannot change the outcome, so the
oracle stops its plan and idles (sim_launch early stop then fast-forwards the judge to its own end, as for a drop).

Empty hand, per inference while the grip is commanded closed on the grasp object (from the first closed grip after the
descend onto it until the next open grip; not for two-handed cart grips):
  * the object is not among the gripper's contacts, and the gripper reports no contact at all, and
  * either the fingers are (almost) fully closed (|q - closed| <= MISS_Q_TOL: nothing can be between them),
    or the object is far from the gripper centre (> planned grasp offset + MISS_DIST_M: the hand never reached it,
    e.g. the approach stalled 37 cm short, feas3 pen L2 2026-11-29, or it slipped out and fell)
  for MISS_CALLS inferences in a row (the counter resets on any inference that is not empty).
The plan is only cut when no later grasp (descend onto an object) follows: a later block could still grasp something
and change the failure tags, so multi-object plans keep running after a miss of an earlier object.
Recoverable situations are not affected: the approach stall recovery (oracle_server alt route) runs before the grip,
and the plan has no re-grasp step, so a hand that closed empty stays empty for the rest of the plan.
"""
from __future__ import annotations

import math

MISS_Q_TOL = 0.03          # rad from fully closed (G2 right_effector 0 open .. -0.909 closed)
MISS_DIST_M = 0.08         # object centre beyond the planned grasp offset + this from the gripper centre = not in the hand
MISS_CALLS = 3             # consecutive empty inferences


def last_grasp_index(steps) -> int:
    """index of the last descend onto an object (a grasp block) in the expanded executor steps; -1 without one"""
    k = -1
    for i, s in enumerate(steps or []):
        if s.get("kind") == "jt" and s.get("name") == "descend" and (s.get("fix") or {}).get("obj"):
            k = i
    return k


def planned_offset(fix) -> float:
    """distance planned grasp point - object centre (base frame, metres) of a descend step's fix; 0 when unknown"""
    try:
        g, o = fix["g"], fix["o_nom"]
        return float(math.dist([float(x) for x in g[:3]], [float(x) for x in o[:3]]))
    except (KeyError, TypeError, ValueError):
        return 0.0


def hand_empty(obj, touching, grip_q, closed: float, dist, offset: float = 0.0) -> bool:
    """one inference: True when the hand holds nothing (see module doc). touching: the arm's gripper contact names;
    grip_q: the arm's gripper joint position (None unknown); dist: object - gripper centre (m, None unknown)"""
    touching = list(touching or [])
    if obj in touching or touching:
        return False
    shut = grip_q is not None and abs(float(grip_q) - float(closed)) <= MISS_Q_TOL
    far = dist is not None and float(dist) > float(offset) + MISS_DIST_M
    return bool(shut or far)


class MissCheck:
    """per-episode state: arm() at the first closed grip on the grasp object, disarm() at an open grip, update() once per
    inference; update returns True once the plan should be cut"""

    def __init__(self, enabled: bool, closed: float, steps=None):
        self.enabled, self.closed = enabled, float(closed)
        self.last_grasp = last_grasp_index(steps)
        self.obj, self.offset, self.count, self.fired = None, 0.0, 0, False

    def arm(self, obj, offset: float = 0.0):
        if self.obj is None and obj:
            self.obj, self.offset, self.count = obj, float(offset or 0.0), 0

    def disarm(self):
        self.obj, self.count = None, 0

    def update(self, i: int, touching, grip_q, dist) -> bool:
        if not self.enabled or self.obj is None or self.fired:
            return False
        if hand_empty(self.obj, touching, grip_q, self.closed, dist, self.offset):
            self.count += 1
        else:
            self.count = 0
        if self.count >= MISS_CALLS and i > self.last_grasp:
            self.fired = True
        return self.fired
