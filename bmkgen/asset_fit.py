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


def check(w, task, surface_z: float, robot: str) -> List[dict]:
    """every bound asset of `task` whose height is over the recorded ceiling for its role"""
    out = []
    for role, aid in (task.bindings or {}).items():
        if not isinstance(aid, str):
            continue
        e = bound(robot, role, surface_z)
        if e is None:
            continue
        try:
            h = float(w.asset(aid).size[2])
        except Exception:
            continue
        if h > float(e["max_height_m"]) + 1e-6:
            out.append({"role": role, "asset": aid, "height_m": round(h, 4),
                        "max_height_m": float(e["max_height_m"]), "surface_z": round(float(surface_z), 3),
                        "measured": e.get("measured", ""), "evidence": e.get("evidence", "")})
    return out


def report(ctx, w, task, surface_z: float, robot: str, strict: bool = False) -> List[dict]:
    """log the breaches and file one blocking review item each; raise when strict"""
    bad = check(w, task, surface_z, robot)
    for b in bad:
        msg = (f"{b['asset']} is {b['height_m']:.3f} m tall as the task's {b['role']}, over the {b['max_height_m']:.3f} m "
               f"that {robot} was measured to manage on a {b['surface_z']:.2f} m surface ({b['measured']}). s5 will "
               f"draw layouts the arm cannot plan and report them as sampler rejections.")
        ctx.log(f"[asset_fit] {task.task_id}: {msg}")
        ctx.review.add(f"s5.{task.task_id}.asset_fit.{b['asset']}", "s5_layout", msg, source="code",
                       blocking=True, evidence=b)
    if bad and strict:
        raise RuntimeError(f"asset_fit: {len(bad)} bound asset(s) outside the measured envelope; "
                           "re-measure with tools/asset_envelope.py or choose another asset")
    return bad
