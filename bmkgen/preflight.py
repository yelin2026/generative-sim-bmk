"""One registry for the checks that refuse a task from its bindings and its assets' own measurements, before s5 draws.

Until 12-14 these lived where each was written: four blocks inlined in s4's capability loop, grasp_gate in a module
nothing called, and nothing at all on the template path (pick_place, fetch_from_shelf, ...), so a pen lying flat
was refused as a capability task and passed straight through as a pick_place one. Every check here sees the same
inputs - the artifacts dir (for s1b's test results), the template, the template's definition, the bindings and the
s1/s1b asset annotations - so each one runs on both paths and, just as important, on every task already on disk:
tools/preflight_replay.py replays this registry, and a blocking check ships only with zero false positives there
(a refused task that some layout of passed).

A check that needs the scene or the robot's reach (asset_fit, the IRM prefilter, s5's plan check, s6's nest_gate)
is not here: those need a World, and they stay in their stage.

Each entry says what it was measured to do. `blocking` drops the task (a blocking review item, as before);
otherwise the finding is filed as a non-blocking review item and the task is kept. `override` names a
project physics.<key> that keeps a blocked task anyway, and a review item decided by the user does the same.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Check:
    name: str
    find: Callable[..., list]               # (art, template, tp, bindings, assets) -> findings ([] = pass)
    say: Callable[[str, list], str]         # (template, findings) -> the review message
    blocking: bool
    override: str = ""                      # project physics.<override>: true keeps a blocked task
    evidence: Optional[Callable[..., Any]] = None    # (art, findings) -> review evidence
    measured: str = ""                      # what preflight_replay said when it was wired in


def _s4():
    from .stages import s4_tasks as S4      # lazily: s4 imports this module
    return S4


class _Art:
    """the bit of a stage context the s4 helpers read (ctx.art)"""

    def __init__(self, art):
        self.art = Path(art)


def _grasp_unverified(art, template, tp, b, assets):
    return _s4().grasp_unverified(_Art(art), list(tp.get("skills") or []), b)


HOLD_SKILL = re.compile(r"^(handover|hold|lift|carry|pick)\w*\(([^)]*)\)")


def _held_by_skill(tp, b) -> list:
    """assets a hand takes in a skill grasp_targets does not expand (handover(obj), hold_*(...)): not every binding -
    replaying that put a counted tangerine and a basket the item is taken out of under the gate (12-14)"""
    out = []
    for sk in tp.get("skills") or []:
        m = HOLD_SKILL.match(str(sk).strip())
        if not m:
            continue
        for arg in (x.strip() for x in m.group(2).split(",")):
            v = b.get(arg)
            for aid in (v if isinstance(v, list) else [v]):
                if isinstance(aid, str) and aid not in out:
                    out.append(aid)
    return out


def _grasp_gate(art, template, tp, b, assets):
    from . import grasp_gate
    targets = _s4().grasp_targets(list(tp.get("skills") or []), b)
    targets += [a for a in _held_by_skill(tp, b) if a not in targets]
    v = grasp_gate.verdict(art, {f"grasp{i}": aid for i, aid in enumerate(targets)})
    return [v] if v else []


def _grasp_too_low(art, template, tp, b, assets):
    return _s4().grasp_too_low(tp, b, assets)


def _stand_too_small(art, template, tp, b, assets):
    return _s4().stand_too_small(b, assets)


def _container_not_hollow(art, template, tp, b, assets):
    return _s4().container_not_hollow(template, b, assets)


def _say_unverified(t, bad):
    return (f"{t}: the grasped asset(s) {bad} did not hold in the s1b grasp test (no grasp held + carried). The task "
            "is kept: one failed kind is not a verdict (the planner may use another); grasp_gate refuses the task "
            "when every kind s1b tried failed")


def _say_gate(t, f):
    return (f"{t}: {f[0]['why']}. Kept: 10 of 23 such tasks on disk passed anyway (12-14 replay); if the oracle "
            "fails at the grasp, this is where to look first")


def _say_low(t, low):
    from . import rules
    return (f"{t}: " + "; ".join(f"{a} is {h * 100:.1f} cm high where this task starts it" for a, h in low)
            + f" - under the {rules.TOP_GRASP_MIN_HEIGHT_M * 100:.1f} cm the jaw needs to take anything off a "
              "surface, so the lift drops it. Start it standing instead: bind a stand (bind.stand, as "
              "projects/nine_fine.yaml does for its pen) and use place_in, or pick a taller object")


def _say_stand(t, wedged):
    return (f"{t}: " + "; ".join(f"{a} is {f[0]*100:.1f} x {f[1]*100:.1f} cm across and the {s} opening is "
                                f"{o[0]*100:.1f} x {o[1]*100:.1f} cm" for a, s, f, o in wedged)
            + " - it cannot be standing in it, so the arm grasps it where it lies across the mouth and never "
              "lifts it free. Bind a stand it fits, or an item that fits this stand")


def _say_hollow(t, flat):
    return (f"{t}: s1 found no cavity in {flat}, so the place aims at the top of the bounding box and the judge box "
            "is the whole asset plus 10 cm: the item resting on top passes and the insertion is never tested. Give "
            "the asset container_inner in the project, or bind a container that has one")


REGISTRY: Tuple[Check, ...] = (
    # s1b's grasp test does not predict the oracle. Replayed over the 534 tasks on disk on 12-14, blocking on a
    # failed test would have refused 56 tasks, 40 of which passed (wuji lotion, measuring jug, pen cup, mug ...);
    # seven projects that hit it had to set physics.allow_unverified_grasp. Both forms warn now.
    Check("grasp_unverified", _grasp_unverified, _say_unverified, blocking=False,
          evidence=lambda art, bad: {aid: _s4()._grasp_evidence(_Art(art), aid) for aid in bad},
          measured="12-14 replay, 534 tasks: 56 flagged, 16 dead, 40 passed -> warning only"),
    # every kind tried failed (two or more): still 10 of 23 passed - the same screwdriver s1b data is dead in
    # feas3_fine and passes in feas3_fine_grip, the grip fix being in the planner, not the asset
    Check("grasp_gate", _grasp_gate, _say_gate, blocking=False,
          evidence=lambda art, f: f[0], measured="12-14 replay, 534 tasks: 23 flagged, 13 dead, 10 passed -> warning only"),
    Check("grasp_too_low", _grasp_too_low, _say_low, blocking=True,
          evidence=lambda art, low: {a: {"start_height_m": h} for a, h in low}, measured="12-14 replay, 534 tasks: 5 refused, 5 dead, 0 passed"),
    Check("stand_too_small", _stand_too_small, _say_stand, blocking=True,
          evidence=lambda art, w: {a: {"footprint_m": f, "stand": s, "opening_m": o} for a, s, f, o in w},
          measured="12-14 replay, 534 tasks: 1 refused, 1 dead, 0 passed"),
    Check("container_not_hollow", _container_not_hollow, _say_hollow, blocking=False,
          measured="12-14 replay, 534 tasks: 3 flagged, 1 passed (a saucer: it runs, it tests no insertion)"),
)

BY_NAME: Dict[str, Check] = {c.name: c for c in REGISTRY}


def run(art, template: str, tp: dict, b: dict, assets: dict, only=None) -> List[Tuple[Check, list]]:
    """[(check, findings)] for every registered check that found something, in registry order"""
    out = []
    for c in REGISTRY:
        if only is not None and c.name not in only:
            continue
        f = c.find(art, template, tp, b, assets)
        if f:
            out.append((c, f))
    return out


def apply(ctx, rid_prefix: str, template: str, tp: dict, b: dict, assets: dict) -> Optional[str]:
    """run the registry for one task and file what it found: the first blocking finding that is not overridden or
    already decided by the user is returned (the task is dropped), the rest become review items.

    Review ids are `<rid_prefix>.<check name>`; a stale item of a check that now passes is removed unless decided."""
    phys = (getattr(ctx.p, "raw", None) or {}).get("physics") or {}
    found = {c.name: f for c, f in run(ctx.art, template, tp, b, assets)}
    for c in REGISTRY:
        rid = f"{rid_prefix}.{c.name}"
        f = found.get(c.name)
        if not f:
            if rid in ctx.review.items and not ctx.review.decided(rid):
                ctx.review.items.pop(rid)
            continue
        if ctx.review.decided(rid):
            continue
        if c.blocking and c.override and phys.get(c.override):
            continue
        ev = c.evidence(ctx.art, f) if c.evidence else None
        kw = {"evidence": ev} if ev is not None else {}
        ctx.review.add(rid, "s4_tasks", c.say(template, f), source="code", blocking=c.blocking, **kw)
        if c.blocking:
            return c.name
    return None
