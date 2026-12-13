"""which stage decided a failure, and which stage could have caught it.

Ported from BEHAVIOR-1K: OmniGibson's ActionPrimitiveError.Reason splits every failure into PRE_CONDITION /
SAMPLING / PLANNING / EXECUTION / POST_CONDITION (omnigibson/action_primitives/action_primitive_set_base.py),
an axis orthogonal to what exec_doctor.classify already gives us. classify says WHAT broke (grasp_missed,
fluid_spill); this says WHERE it was decided and, more usefully, the earliest stage that had the facts to
refuse it.

The gap between those two is the missing gate, and it is what makes the 2nd..Nth instance of a family cheap:
a failure caught while drawing a layout costs a redraw (seconds), the same failure caught by the judge costs
a full episode plus its share of Isaac's ~93 s startup (minutes). So gap x frequency ranks which gate to
build next - see summarize().

Stages, in the order our pipeline runs them:
  asset     s0/s1b: the asset itself (grasp tests, physics plausibility, fluid colliders, fit envelope)
  layout    s5: where the objects and the robot stand (reach, clearance, neighbour gaps, plan check)
  plan      s6/primitives.build_plan and the oracle server's expansion
  exec      the simulator episode
  judge     s9 predicates on the final state
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

STAGES: Tuple[str, ...] = ("asset", "layout", "plan", "exec", "judge")
COST_S: Dict[str, float] = {      # what one failure at this stage costs before it is known, order of magnitude
    "asset": 1.0,                 # a check over the asset's own tests
    "layout": 5.0,                # a redraw: s5 plan check (12-12: deterministic, ~5 s a candidate)
    "plan": 20.0,                 # build_plan + expansion
    "exec": 150.0,                # an episode, plus its share of Isaac's ~93 s startup
    "judge": 150.0,               # the same episode, judged at the end
}

# failure type -> (stage that decided it, earliest stage that had the facts, why that stage could have known)
TABLE: Dict[str, Tuple[str, Optional[str], str]] = {
    "plan_error": ("plan", "layout", "a layout that leaves no plan should not have been drawn: s5's plan check"),
    "plan_joint_limit": ("plan", "layout", "the stance put the target outside the arm's range"),
    "descend_blocked": ("exec", "layout", "the neighbours above the target were there at draw time"),
    "knocked_before_grasp": ("exec", "layout", "the object gap to the neighbour was known at draw time"),
    "grasp_missed": ("exec", "asset", "s1b's grasp tests say which kinds hold this asset"),
    "slip": ("exec", "asset", "s1b grasp tests / physics plausibility of the asset"),
    "slip_lift": ("exec", "asset", "s1b grasp tests: the kind that held under load"),
    "slip_carry": ("exec", "asset", "s1b grasp tests under the carry pose"),
    "slip_place": ("exec", "plan", "the release height and the approach the plan chose"),
    "slip_reorient": ("exec", "asset", "turning in the jaw is a grasp-kind property s1b measures"),
    "bimanual_no_hold": ("exec", "plan", "where the plan put the two hands on the box faces"),
    "fluid_container_leak": ("judge", "asset", "the container's fluid colliders (tools/fluid_prep.py)"),
    "fluid_spill": ("judge", "plan", "the pour standoff and tilt profile the plan chose"),
    "goal_unmet": ("judge", "plan", "every checkpoint was reached: the plan met its own steps, not the goal"),
    "unknown": ("exec", None, ""),
}
_STALLED = ("exec", "plan", "a segment that cannot finish in t_max is a pace the plan set")


def stage_of(failure_type: str) -> Tuple[str, Optional[str], str]:
    """(decided_at, catchable_at, why) for an exec_doctor.classify type; unknown types decide at exec."""
    if failure_type in TABLE:
        return TABLE[failure_type]
    if failure_type.startswith("stalled_"):
        return _STALLED
    return ("exec", None, "")


def gap(decided: str, catchable: Optional[str]) -> int:
    """how many stages earlier it could have been refused (0 = caught where it was decided)"""
    if not catchable or decided not in STAGES or catchable not in STAGES:
        return 0
    return max(0, STAGES.index(decided) - STAGES.index(catchable))


def annotate(cls: dict) -> dict:
    """add the stage fields to an exec_doctor.classify result, in place"""
    d, c, why = stage_of(str(cls.get("type") or ""))
    cls["decided_at"] = d
    cls["catchable_at"] = c
    cls["stage_gap"] = gap(d, c)
    if why:
        cls["catchable_why"] = why
    return cls


def summarize(types: Iterable[str]) -> dict:
    """failures by stage, and the gates worth building: each (catchable_at, type) with what it is costing.

    `saved_s` is what the gate would have saved if it had refused these: the cost where they were decided
    less the cost of the check itself. It is an order of magnitude, not a measurement - the point is the
    ranking, not the number."""
    by_decided: Dict[str, int] = {}
    gates: Dict[Tuple[str, str], dict] = {}
    n = 0
    for t in types:
        n += 1
        d, c, why = stage_of(str(t))
        by_decided[d] = by_decided.get(d, 0) + 1
        if not c or gap(d, c) == 0:
            continue
        g = gates.setdefault((c, str(t)), {"catchable_at": c, "type": str(t), "n": 0, "decided_at": d,
                                           "gap": gap(d, c), "why": why, "saved_s": 0.0})
        g["n"] += 1
        g["saved_s"] = round(g["n"] * (COST_S.get(d, 0.0) - COST_S.get(c, 0.0)), 1)
    ranked: List[dict] = sorted(gates.values(), key=lambda g: -g["saved_s"])
    return {"n": n, "by_decided_at": by_decided, "gates": ranked,
            "late": sum(g["n"] for g in ranked), "saved_s": round(sum(g["saved_s"] for g in ranked), 1)}
