"""Grasp rehearsal: run the reference solution only as far as the lift, and stop.

The expensive failures are decided early and discovered late. Of the 34 tasks on disk that never produced a
passing layout (12-13), the classifier put 42 of 56 failures on grasp_missed, slip_lift or
knocked_before_grasp - the gripper not getting or not keeping the object. Every one of those was already
settled by the time the hand came up, and every one of them still cost a full episode to t_max (2701 steps,
~220 s at the measured 0.082 s/step), three repeats of it, and up to repair.MAX_ROUNDS rounds of the same.

A rehearsal cuts the expanded steps after the lift that follows the first grasp and holds the grip for a
moment so a slip shows. What it does not do is predict: three cheap predictive gates were measured against
this same corpus (tools/family_health.py records them) and two were wrong. This does not guess which tasks
are infeasible - it makes finding out cost seconds instead of minutes, for every family alike, without
knowing anything about the family.

The verdict comes from machinery that already exists: --abort-on-miss (the grip closed and the hand is empty,
bmkgen/grasp_miss.py) and --abort-on-drop (the object left the hand). A rehearsal that reaches its end without
either, with the object risen off its support, is a grasp the full episode may be spent on.
"""
from __future__ import annotations

from typing import List, Optional

HOLD_N = 20              # inferences holding the closed grip after the lift: long enough for a slip to show
LIFT_MIN_M = 0.02        # the grasp object must end this far above where the layout put it


def cut(steps: List[dict]) -> Optional[List[dict]]:
    """the steps through the first grasp and the lift that follows it, plus a hold; None when there is no grasp.

    Structure, not names (bmkgen/primitives.py builds them): a grasp block is a "descend" jt whose fix names the
    object, then the closed grips, then the segment that takes the hand away with the object in it."""
    gi = next((i for i, s in enumerate(steps or [])
               if s.get("kind") == "jt" and s.get("name") == "descend" and (s.get("fix") or {}).get("obj")), -1)
    if gi < 0:
        return None                                   # no grasp in this plan: nothing to rehearse
    j = gi + 1
    while j < len(steps) and steps[j].get("kind") == "grip":
        j += 1
    if j >= len(steps):
        return None                                   # the plan ends at the grip: the full episode is the rehearsal
    k = j
    while k < len(steps) and steps[k].get("kind") != "jt":
        k += 1
    if k >= len(steps):
        return None
    return list(steps[: k + 1]) + [{"kind": "grip", "grip": "closed", "n": HOLD_N}]


def grasp_object(steps: List[dict]) -> Optional[str]:
    """the object the first grasp block closes on"""
    for s in steps or []:
        if s.get("kind") == "jt" and s.get("name") == "descend" and (s.get("fix") or {}).get("obj"):
            return s["fix"]["obj"]
    return None


def verdict(end_z: Optional[float], start_z: Optional[float], aborted: str = "") -> dict:
    """did the rehearsal end with the object in the hand? aborted: the oracle's abort reason, if any"""
    if aborted:
        return {"held": False, "why": f"the oracle aborted the rehearsal: {aborted}"}
    if end_z is None or start_z is None:
        return {"held": None, "why": "the object's height was not recorded"}
    dz = float(end_z) - float(start_z)
    if dz < LIFT_MIN_M:
        return {"held": False, "dz_m": round(dz, 4),
                "why": f"the object rose {dz * 100:.1f} cm, less than the {LIFT_MIN_M * 100:.0f} cm a lift must clear"}
    return {"held": True, "dz_m": round(dz, 4), "why": f"the object came up {dz * 100:.1f} cm with the hand"}
