"""Geometry gate for nest_in plans: the reference solution checked against the judge, on the workstation, in ~1 s.

Every ST-1 bug of 12-10/11 cost a full sim round (25-40 min on a sim host) and every one of them was visible in the
built plan: the place target was the child's origin while a handled bowl's origin is 10 cm off its bore axis (the
carried bowl shoved the container 15 cm), the judge box was built on the origin instead of the AABB centre the judge
reads, and the lift did not clear the rim once the rim pinch let the bowl sag. s6 runs this on every built nest plan
before anything is shipped to a sim host; a failure is a blocking review item and the stage fails.

Checked per nested pair, from the built plan + the manifest's geo boxes + the s1b sag:
  axis   the child's bore axis lands on its parent's (within the radial gap at rest)
  judge  the child's seated AABB centre sits inside $geo.nest_lo_i / nest_hi_i with a margin
  lift   the carried child's bottom clears the top it passes, sag included
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List

import numpy as np

AXIS_TOL_M = 0.004          # the axes may differ by this much before the radial gap decides
JUDGE_MARGIN_M = 0.002      # the seated AABB centre must be this far inside the judge box
LIFT_CLEAR_M = 0.01         # the carried bottom must clear the top it passes by this much, after the sag


def _rot(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s], [s, c]])


def _geo(entry: dict) -> dict:
    """the $geo dict of a built task (wherever the manifest keeps it)"""
    def walk(d):
        if isinstance(d, dict):
            if any(str(k).startswith("nest_lo_") for k in d):
                yield d
            for v in d.values():
                yield from walk(v)
        elif isinstance(d, list):
            for v in d:
                yield from walk(v)
    return next(walk(entry), {})


def _sag_m(ctx, aid: str) -> float:
    f = ctx.art / "s1b_physics" / f"{aid}.json"
    try:
        gs = ((json.loads(f.read_text()).get("tests") or {}).get("grasp_hold") or {}).get("grasps") or []
    except Exception:  # noqa: BLE001 - s1b off: no sag known, the planned clearance stands on its own
        return 0.0
    return max([float(g.get("sag_mm") or 0.0) for g in gs] or [0.0]) / 1000.0


def check(ctx, manifest: list) -> List[str]:
    """[] when every built nest_in plan agrees with the judge, else one line per problem"""
    from .. import nest
    out: List[str] = []
    for e in manifest or []:
        geo = _geo(e)
        if not geo:
            continue
        try:
            plan = json.loads(Path(ctx.local(e["plan"])).read_text())
        except Exception as ex:  # noqa: BLE001
            out.append(f"{e.get('task')}: plan unreadable ({type(ex).__name__}: {ex})")
            continue
        obj = {o["name"]: o for o in e.get("objects") or []}
        steps = plan.get("steps") or []
        places = [s for s in steps if s.get("op") == "place_in"]
        if not places:
            continue
        aid_of = {s["obj"]: s["asset_id"] for s in steps if s.get("op") == "grasp"}
        prim_of = {v: k for k, v in aid_of.items()}

        def prof(aid):
            p = ctx.art / "s0_ingest" / aid / "asset.usda"
            return nest.profile(str(p)) if p.exists() else None

        for i, s in enumerate(places, 1):
            ch = s.get("obj")                       # asset id of the item being placed
            ref = s.get("ref") or {}
            pname = ref.get("obj")
            tag = f"{e.get('task')} place {i} ({ch})"
            if not pname:
                out.append(f"{tag}: the plan carries no parent reference, so the oracle cannot aim at the parent")
                continue
            if pname not in obj:
                out.append(f"{tag}: parent '{pname}' is not an object of this task ({sorted(obj)})")
                continue
            par = obj[pname]["asset_id"]
            pp, cp = prof(par), prof(ch)
            if pp is None or cp is None:
                continue
            cname = prim_of.get(ch, ch)
            pyaw = float(obj[pname].get("yaw") or 0.0)
            cyaw = float((obj.get(cname) or {}).get("yaw") or 0.0)
            tgt = np.asarray(s["target"], float)
            pxy = np.asarray(ref["xy"], float)
            # the parent's origin z: on the table, or - when it is itself nested earlier in the chain - seated there
            prev = next((x for x in places[: i - 1] if x.get("obj") == par), None)
            pz = float(obj[pname]["xyz"][2]) if prev is None else float(prev["target"][2]) - pp["z0"]
            # 1. axis: where the child's bore axis lands vs the parent's
            axis_p = _rot(pyaw) @ np.asarray(pp["c"]) + pxy
            axis_c = _rot(cyaw) @ np.asarray(cp["c"]) + tgt[:2]
            d = float(np.linalg.norm(axis_c - axis_p))
            gap = float((s.get("rest") or {}).get("min_gap_m") or 0.0)
            if d > max(AXIS_TOL_M, gap):
                out.append(f"{tag}: lands {d*100:.1f} cm off {pname}'s bore axis (radial gap {gap*100:.1f} cm): "
                           f"it would hit the rim and shove the container")
            # 2. judge: the seated AABB centre inside the box
            lo, hi = geo.get(f"nest_lo_{i}"), geo.get(f"nest_hi_{i}")
            if lo and hi:
                dbb = _rot(cyaw - pyaw) @ (np.asarray(cp.get("bb") or cp["c"]) - np.asarray(cp["c"]))
                q = _rot(-pyaw) @ (axis_c + dbb - pxy)
                qz = float(tgt[2]) - cp["z0"] + (cp["z1"] + cp["z0"]) / 2.0 - pz
                m = min(q[0] - lo[0], hi[0] - q[0], q[1] - lo[1], hi[1] - q[1], qz - lo[2], hi[2] - qz)
                if m < JUDGE_MARGIN_M:
                    out.append(f"{tag}: seated, its AABB centre is {m*100:.1f} cm inside the judge box "
                               f"(centre {[round(float(q[0]), 4), round(float(q[1]), 4), round(qz, 4)]}, "
                               f"box {lo} .. {hi}): the step can never hold")
            # 3. lift: the carried bottom over the top it passes, sag included
            li = _lift_before(steps, s)
            if li is not None and cname in obj:
                bottom = float(obj[cname]["xyz"][2]) + cp["z0"] + float(li["dz"]) - _sag_m(ctx, ch)
                top = pz + pp["z1"]
                for prev in places[:i - 1]:         # ... and over what is already nested in it
                    pa = prof(prev["obj"])
                    if pa is not None:
                        top = max(top, float(prev["target"][2]) - pa["z0"] + pa["z1"])
                if bottom - top < LIFT_CLEAR_M:
                    out.append(f"{tag}: carried {(bottom-top)*100:.1f} cm over the rim it passes "
                               f"(lift {float(li['dz'])*100:.1f} cm, sag {_sag_m(ctx, ch)*100:.1f} cm): it would scrape")
    return out


def screen(ctx) -> List[str]:
    """the radial clearance of every nest_in chain, before s5 samples a single layout.

    12-11 ST-1 spent 96 minutes of simulation discovering that a pair with 1.5 mm of radial gap cannot be
    pinch-placed; the answer was in the colliders all along and takes a few seconds to read. cap_tasks.nest_chain
    raises the same SampleError, but only inside the sampling loop, after n_try attempts, with the reason buried
    among the other reasons a sample was dropped."""
    from .. import nest
    from ..cap_tasks import NEST_MIN_GAP_M
    out: List[str] = []
    raw = getattr(ctx.p, "raw", None) or {}
    for t in ((raw.get("tasks") or {}).get("capability") or []):
        if t.get("template") != "nest_in":
            continue
        b = t.get("bind") or {}
        floor = float(b.get("min_gap_m") or NEST_MIN_GAP_M)
        chain = [b.get("container")] + list(b.get("objs") or [])
        if not all(chain):
            continue
        usd = {a: str(ctx.art / "s0_ingest" / a / "asset.usda") for a in chain}
        if not all(Path(u).exists() for u in usd.values()):
            continue                      # s0 has not run yet: nothing to screen
        for par, ch in zip(chain, chain[1:]):
            try:
                r = nest.rest_offset(usd[par], usd[ch])
            except Exception as ex:  # noqa: BLE001 - an unreadable collider is a problem to report, not to raise
                out.append(f"{t.get('id')}: {ch} in {par}: {type(ex).__name__}: {ex}")
                continue
            if r is None:
                out.append(f"{t.get('id')}: {ch} does not enter {par} at all (nest.rest_offset)")
                continue
            g = float(r["min_gap_m"])
            if g < floor:
                s = nest.fit_scale(usd[par], usd[ch], floor)
                out.append(f"{t.get('id')}: {ch} clears {par} by {g*100:.2f} cm, under the {floor*100:.1f} cm "
                           f"a pinch-placed item needs"
                           + (f"; scale {ch} to {s} of its size" if s else f"; {ch} is too wide for {par}"))
            else:
                ctx.log(f"[s5] nest screen: {ch} clears {par} by {g*100:.2f} cm")
    return out


def _lift_before(steps: list, place: dict):
    for s in reversed(steps[: steps.index(place)]):
        if s.get("op") == "lift":
            return s
        if s.get("op") == "release":
            return None
    return None
