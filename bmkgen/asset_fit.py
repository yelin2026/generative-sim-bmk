"""Say, before s5 draws anything, that a bound asset is outside what this surface and this robot admit.

12-11/12, dt_cloth_in: a 0.20 m container on a 0.766 m table. s5 drew 1500 layouts, then 3000, then 25 against each
of the s5 doctor's 13 patches, and every rejection count named the sampler or "verify_expand" -- never the asset. The
day cost was not the sim time, it was that no stage ever stated the one fact that mattered.

It could have. Each check the pipeline owns is per draw or per layout (kin.reachable on a point, reach_check.verify
on a layout, feas_prior on a task's draws, plan_precheck on a path), so a misfitting asset fails one draw at a time
and the counts average it away. What is missing is a statement about the ASSET, and it only has to be made once per
(surface height, robot, role): tools/asset_envelope.py measures it by sweeping the real pipeline, and this reads the
result back.

The bounds live in bmkgen/data/asset_envelope.json, keyed by surface height and robot rather than by scene, because
that is what the reach envelope actually depends on. They are measurements, not proofs, so a breach is reported
loudly and does not stop the run; layout.asset_fit: "strict" makes it stop.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from . import rules

DATA = Path(__file__).resolve().parent / "data" / "asset_envelope.json"
SURFACE_TOL_M = 0.06        # a recorded bound carries to surfaces within this much of the one it was measured on


def _entries() -> list:
    try:
        return json.loads(DATA.read_text()).get("entries") or []
    except (OSError, ValueError):
        return []


def bound(robot: str, role: str, surface_z: float):
    """the recorded ceiling for this role, or None: the nearest surface height within SURFACE_TOL_M"""
    best = None
    for e in _entries():
        if e.get("role") != role or str(e.get("robot", "")).lower() != str(robot or "").lower():
            continue
        d = abs(float(e["surface_z"]) - float(surface_z))
        if d <= SURFACE_TOL_M and (best is None or d < best[0]):
            best = (d, e)
    return None if best is None else best[1]


def check(w, task, surface_z: float, robot: str, variants: dict = None) -> List[dict]:
    """every asset `task` can put in a role -- the bound one and its layout.asset_variants -- that is over the ceiling

    The variants need checking in their own right: s5 draws and plans with the BOUND asset only, and the variant
    layouts are copies of L0 with the asset swapped in, never replanned. So a variant that does not fit is not caught
    by anything until the oracle fails on that layout, which is the same late, unattributed failure this module
    exists to prevent -- one step further down the pipeline (12-12, BMK-3's second and third container styles).
    """
    out = []
    for role, aid in (task.bindings or {}).items():
        if not isinstance(aid, str):
            continue
        e = bound(robot, role, surface_z)
        if e is None:
            continue
        for a in [aid] + [v for v in ((variants or {}).get(aid) or []) if v != aid]:
            try:
                h = float(w.asset(a).size[2])
            except Exception:
                continue
            if h > float(e["max_height_m"]) + 1e-6:
                out.append({"role": role, "asset": a, "height_m": round(h, 4), "variant_of": None if a == aid else aid,
                            "max_height_m": float(e["max_height_m"]), "surface_z": round(float(surface_z), 3),
                            "measured": e.get("measured", ""), "evidence": e.get("evidence", "")})
    return out


def report(ctx, w, task, surface_z: float, robot: str, strict: bool = False, variants: dict = None) -> List[dict]:
    """log the breaches and file one blocking review item each; raise when strict"""
    bad = check(w, task, surface_z, robot, variants)
    for g in grip_check(ctx, w, task, getattr(w, "card", None)):
        msg = f"{g['asset']} does not fit the jaw as the task's {g['role']}: {g['msg']}."
        ctx.log(f"[asset_fit] {task.task_id}: {msg}")
        ctx.review.add(f"s5.{task.task_id}.asset_fit.{g['check']}.{g['asset']}", "s5_layout", msg, source="code",
                       blocking=True, evidence=g)
        bad.append(g)
    for b in [x for x in bad if "check" not in x]:
        as_ = f"the task's {b['role']}" if not b.get("variant_of") else f"a {b['role']} variant of {b['variant_of']}"
        msg = (f"{b['asset']} is {b['height_m']:.3f} m tall as {as_}, over the {b['max_height_m']:.3f} m "
               f"that {robot} was measured to manage on a {b['surface_z']:.2f} m surface ({b['measured']}). "
               + ("s5 will draw layouts the arm cannot plan and report them as sampler rejections."
                  if not b.get("variant_of") else
                  "Variant layouts are copies of L0 with the asset swapped in and are never replanned, so this one "
                  "fails first at the oracle."))
        ctx.log(f"[asset_fit] {task.task_id}: {msg}")
        ctx.review.add(f"s5.{task.task_id}.asset_fit.{b['asset']}", "s5_layout", msg, source="code",
                       blocking=True, evidence=b)
    if bad and strict:
        raise RuntimeError(f"asset_fit: {len(bad)} bound asset(s) outside the measured envelope; "
                           "re-measure with tools/asset_envelope.py or choose another asset")
    return bad


# --------------------------------------------------------------------------------- gripper geometry
# The envelope above is measured. These are arithmetic: the jaw opening against the asset's own sides, decided
# before s5 draws instead of one failed grasp at a time. Every number below cost a day of oracle rounds.
#
# A role says what the two hands do with the asset, so the same box can be fine as something to pick up and
# hopeless as something to hand over. Templates declare it (cap_tasks CAP_TEMPLATES[...]["fit_roles"]) and a
# project can override it with layout.fit_roles.
HELD_MARGIN_M = 0.020        # a receiver the other hand works on: 12-12 BIM-1, an 8.8 cm cup holder and an 8.0 cm
                             # pen cup both closed to -0.909 (empty) and were shoved across the table, while the
                             # 6.25 cm paper cup held. So a held receiver needs about 2 cm more room than the
                             # GRASP_MARGIN_M a bare pick needs.
ROLL_ROUND_TOL_M = 0.006     # |width - height| under this, lying down = a cylinder on its side
ROLL_LONG_RATIO = 2.0        # ... and this much longer than it is thick
ROLE_CHECKS = {
    "grasp": ("jaw_any",),           # one hand picks it up
    "handover": ("jaw_any", "jaw_both"),  # ... and the other takes it from the first, crossed on the other pair of faces
    "held": ("jaw_held",),           # one hand holds it while the other works on it
    "static": (),                    # nothing grips it (every asset is checked for rolling anyway)
}


def _jaw_m(card) -> float:
    """the widest the jaws open, from the robot card (the G2 90d jaw when the card says nothing)"""
    for g in (getattr(card, "grippers", None) or {}).values():
        w = float(getattr(g, "max_width_m", 0.0) or 0.0)
        if w > 0:
            return w
    return 0.0897


DEFAULT_ROLES = {"obj": "grasp", "item": "grasp", "mover": "grasp"}   # what a role of that name almost always is


def _fit_roles(ctx, task) -> dict:
    """role -> name in ROLE_CHECKS: the usual meaning of the role name, then the template's own declaration
    (cap_tasks CAP_TEMPLATES[...]["fit_roles"]), then layout.fit_roles"""
    out = dict(DEFAULT_ROLES)
    try:
        from .cap_tasks import CAP_TEMPLATES
        out.update((CAP_TEMPLATES.get(getattr(task, "template", "")) or {}).get("fit_roles") or {})
    except Exception:  # noqa: BLE001 - a project with no capability templates
        pass
    try:
        out.update(((ctx.p.raw.get("layout") or {}).get("fit_roles")) or {})
    except Exception:  # noqa: BLE001
        pass
    return out


def grip_check(ctx, w, task, card) -> List[dict]:
    """every bound asset the jaw cannot do what the task needs with: [{asset, role, check, msg, ...}]"""
    jaw = _jaw_m(card)
    roles = _fit_roles(ctx, task)
    out = []
    for role, aid in (task.bindings or {}).items():
        if not isinstance(aid, str):
            continue
        try:
            sx, sy, sz = (float(v) for v in w.asset(aid).size)
        except Exception:  # noqa: BLE001 - an asset s5 has no box for is not ours to judge
            continue
        lo, hi = min(sx, sy), max(sx, sy)
        checks = ROLE_CHECKS.get(roles.get(role, ""), ())
        if "jaw_any" in checks and lo > jaw - rules.GRASP_MARGIN_M:
            out.append({"asset": aid, "role": role, "check": "jaw_any", "sides_m": [round(lo, 4), round(hi, 4)],
                        "limit_m": round(jaw - rules.GRASP_MARGIN_M, 4),
                        "msg": f"its narrowest pair of faces is {lo * 100:.1f} cm, over the "
                               f"{(jaw - rules.GRASP_MARGIN_M) * 100:.1f} cm the jaw grips: neither hand can hold it"})
        elif "jaw_both" in checks and hi > jaw - rules.GRASP_MARGIN_M:
            out.append({"asset": aid, "role": role, "check": "jaw_both", "sides_m": [round(lo, 4), round(hi, 4)],
                        "limit_m": round(jaw - rules.GRASP_MARGIN_M, 4),
                        "msg": f"a handover needs BOTH horizontal sides inside the jaw -- one hand holds one pair of "
                               f"faces and the other crosses it on the other pair -- and this one is "
                               f"{lo * 100:.1f} x {hi * 100:.1f} cm"})
        if "jaw_held" in checks and lo > jaw - HELD_MARGIN_M:
            out.append({"asset": aid, "role": role, "check": "jaw_held", "sides_m": [round(lo, 4), round(hi, 4)],
                        "limit_m": round(jaw - HELD_MARGIN_M, 4),
                        "msg": f"it is {lo * 100:.1f} cm across where the holding hand grips, and a receiver held "
                               f"while the other hand works needs to be under "
                               f"{(jaw - HELD_MARGIN_M) * 100:.1f} cm: wider than that, the jaw shuts past it and "
                               f"pushes it away instead"})
        # rolling needs the round cross-section's axis HORIZONTAL: the height matches one footprint side and the
        # other side is the long one. A can standing on the table is just as round and does not roll.
        if abs(sz - lo) < ROLL_ROUND_TOL_M and hi > ROLL_LONG_RATIO * sz:
            a, b_, c = sorted((sx, sy, sz))
            out.append({"asset": aid, "role": role, "check": "rolls",
                        "sides_m": [round(sx, 4), round(sy, 4), round(sz, 4)], "limit_m": None,
                        "msg": f"it is a {c * 100:.0f} cm cylinder lying on its side ({a * 100:.1f} x "
                               f"{b_ * 100:.1f} cm across): it rolls while the scene settles, and the grasp, which "
                               f"aims at where the layout put it, then closes on air"})
    return out
