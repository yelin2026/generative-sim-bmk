"""Admissibility of an openable container (hinged door + cavity) for an open -> put in -> close BMK.

Written after 12-10/11, where most of the time on BMK-1 went into discovering in simulation what the geometry
already said:
  * a mini fridge whose door has no pull bar: the planner pinches the flat panel, the door never moves, and the
    item is then pressed against the shut door. One sim round is ~10 min, and the sim-level repair agent can only
    tune the grasp, so it burned three more rounds on the wrong knob.
  * a microwave whose cavity is 0.19 m high: the hand needs ~0.14 m above a top-grasped item, so only a level
    side grasp fits - and that shoves a free-standing bottle over (it moved 0.26 m at the grip). Five sim rounds.
  * doors no stance can swing: the G2 wrist runs out at about 60 deg of rigid arc, and the standoff an arc needs
    does not overlap the reach the cavity needs (-> two stances, or a narrower door).

All of that is geometry, so it is measured here in seconds, before any layout or simulation.

  handle   taken from the same reader the pipeline uses (s5_layout._usd_info): a pull bar gives grip_d > 0.
           grip_d == 0 means the planner would close on the flat door face -> the door cannot be pulled open.
  cavity   occupancy grid of the body link's collision parts; the free region that reaches the mouth is the
           usable cavity (floor, ceiling, mouth plane, extent) -> layout bind.inner.
  grasp    cavity headroom vs item height + HAND_ABOVE_M: top grasp (robust) or level side grasp (fragile).

verdict is ok / warn / reject with the reasons, plus the bind values the measurements imply.
"""
from __future__ import annotations

import json
import math
from typing import List, Optional, Tuple

HAND_ABOVE_M = 0.14            # wrist + fingers above a top-grasped item (G2; a 0.19 m microwave cavity fails)
CELL_M = 0.02                  # cavity occupancy grid
RIGID_ARC_MAX_DEG = 60.0       # G2: a rigid handle arc past this has an empty hinge card (12-11 microwave, fridge)
DOOR_LIMIT_MIN_DEG = 20.0      # a joint opening less than this is not a door
DOOR_LIMIT_MAX_DEG = 200.0     # ... and more than this is a spinner (microwave turntable: continuous)


def _stage(usd: str):
    from pxr import Usd
    st = Usd.Stage.Open(str(usd))
    if st is None:
        raise FileNotFoundError(usd)
    return st


def _colliders(st, link_name: str) -> List[dict]:
    """collision prims under a link, as boxes in the asset frame"""
    from pxr import Usd, UsdGeom, UsdPhysics
    root = st.GetDefaultPrim()
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide", "proxy"])
    inv = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0).GetInverse()
    out = []
    for p in Usd.PrimRange(root):
        if link_name not in str(p.GetPath()) or not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if p.GetAttribute("physics:collisionEnabled").Get() is False:
            continue
        r = bc.ComputeWorldBound(p)
        r.Transform(inv)
        a = r.ComputeAlignedRange()
        if not a.IsEmpty():
            out.append({"path": str(p.GetPath()), "lo": [float(v) for v in a.GetMin()],
                        "hi": [float(v) for v in a.GetMax()]})
    return out


def doors(st) -> List[dict]:
    """revolute joints that behave like a door: a finite limit between DOOR_LIMIT_MIN/MAX degrees"""
    from pxr import Usd, UsdPhysics
    out = []
    for p in Usd.PrimRange(st.GetDefaultPrim()):
        if not p.IsA(UsdPhysics.RevoluteJoint):
            continue
        j = UsdPhysics.RevoluteJoint(p)
        lo, hi = j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()
        if lo is None or hi is None or not all(map(math.isfinite, (lo, hi))):
            continue
        span = abs(float(hi) - float(lo))
        if not (DOOR_LIMIT_MIN_DEG <= span <= DOOR_LIMIT_MAX_DEG):
            continue
        b0 = [str(x) for x in (j.GetBody0Rel().GetTargets() or [])]
        b1 = [str(x) for x in (j.GetBody1Rel().GetTargets() or [])]
        out.append({"name": p.GetName(), "span_deg": round(span, 1), "lo_deg": round(float(lo), 1),
                    "hi_deg": round(float(hi), 1), "door": b1[0] if b1 else None, "body": b0[0] if b0 else None})
    return out


def cavity_of(st, body_path: str, front: Tuple[float, float], cell: float = CELL_M) -> Optional[dict]:
    """usable cavity of the body link: occupancy grid of its collision parts, then the free region that reaches
    the mouth (the front face). Returns the box, the floor / ceiling and the mouth plane in the asset frame."""
    import numpy as np
    from collections import deque
    cols = _colliders(st, body_path.split("/")[-1])
    if not cols:
        return None
    lo = np.array([min(c["lo"][i] for c in cols) for i in range(3)], float)
    hi = np.array([max(c["hi"][i] for c in cols) for i in range(3)], float)
    n = np.maximum(((hi - lo) / cell).astype(int), 1)
    if n.prod() > 4_000_000:
        return None
    occ = np.zeros(tuple(n), bool)
    axes = [lo[i] + (np.arange(n[i]) + 0.5) * cell for i in range(3)]
    for c in cols:
        sl = tuple(slice(int(np.searchsorted(axes[i], c["lo"][i])), int(np.searchsorted(axes[i], c["hi"][i])))
                   for i in range(3))
        occ[sl] = True
    free = ~occ
    ax = 0 if abs(front[0]) > abs(front[1]) else 1
    side = float(front[ax]) > 0
    seed_i = None
    for k in range(0, min(8, n[ax])):
        i = (n[ax] - 1 - k) if side else k
        sl = [slice(None)] * 3
        sl[ax] = i
        if free[tuple(sl)].any():
            seed_i = i
            break
    if seed_i is None:
        return None
    reach = np.zeros_like(free)
    q = deque()
    rest = [i for i in range(3) if i != ax]
    sl = [slice(None)] * 3
    sl[ax] = seed_i
    for a, b in np.argwhere(free[tuple(sl)]):
        p = [0, 0, 0]
        p[ax], p[rest[0]], p[rest[1]] = seed_i, int(a), int(b)
        if not reach[tuple(p)]:
            reach[tuple(p)] = True
            q.append(tuple(p))
    while q:
        c0 = q.popleft()
        for i in range(3):
            for d in (-1, 1):
                p = list(c0)
                p[i] += d
                if 0 <= p[i] < n[i] and free[tuple(p)] and not reach[tuple(p)]:
                    reach[tuple(p)] = True
                    q.append(tuple(p))
    pts = np.argwhere(reach)
    if len(pts) < 8:
        return None
    clo, chi = lo + pts.min(0) * cell, lo + (pts.max(0) + 1) * cell
    return {"lo": [round(float(v), 4) for v in clo], "hi": [round(float(v), 4) for v in chi],
            "floor_z": round(float(clo[2]), 4), "headroom_m": round(float(chi[2] - clo[2]), 4),
            "mouth": round(float(chi[ax] if side else clo[ax]), 4), "front_axis": int(ax),
            "depth_m": round(float(chi[ax] - clo[ax]), 4), "cells": int(len(pts))}


def check(usd: str, joint: Optional[str] = None, item_h_m: Optional[float] = None,
          item_w_m: Optional[float] = None, jaw_m: float = 0.0896) -> dict:
    """measure one openable container and say whether an open -> put in -> close BMK can work with it"""
    from .stages.s5_layout import _usd_info
    st = _stage(usd)
    ds = doors(st)
    if not ds:
        return {"usd": usd, "verdict": "reject", "why": ["no door-like revolute joint (finite limit "
                                                         f"{DOOR_LIMIT_MIN_DEG:.0f}-{DOOR_LIMIT_MAX_DEG:.0f} deg)"]}
    d = next((x for x in ds if x["name"] == joint), None) if joint else None
    if d is None:
        d = max(ds, key=lambda x: x["span_deg"])
    lo, hi, handle, front, slide, grip_d = _usd_info(usd)
    why, verdict, bind = [], "ok", {"joint": d["name"], "doors": [x["name"] for x in ds]}

    # ---- handle: the planner pinches a pull bar; without one it closes on the flat door face
    bind["grip_d"] = round(float(grip_d or 0.0), 4)
    if not grip_d:
        verdict = "reject"
        why.append("no pull bar on the door (grip_d = 0): the planner would close the gripper on the flat panel "
                   "and the door will not move (12-11 mini fridge, in sim)")
    elif handle is not None:
        bind["handle"] = [round(float(v), 4) for v in handle]

    # ---- opening angle the wrist can hold through a rigid arc
    if d["span_deg"] > RIGID_ARC_MAX_DEG:
        bind["open_deg"] = RIGID_ARC_MAX_DEG
        why.append(f"door opens to {d['span_deg']:.0f} deg but a rigid handle arc past {RIGID_ARC_MAX_DEG:.0f} deg "
                   "has an empty hinge card on the G2: plan for 60 deg, or pull part way and push the rest")
    else:
        bind["open_deg"] = float(d["span_deg"])

    # ---- cavity
    cav = cavity_of(st, d["body"] or "", (float(front[0]), float(front[1])))
    if cav is None:
        verdict = "warn" if verdict == "ok" else verdict
        why.append("cavity could not be measured (a single collision mesh over the shell?): write bind.inner by hand")
    else:
        bind["inner_measured"] = cav
        # the shape _s_art_put_close reads: x / y ranges of the cavity (asset frame), the floor, and "front" = the
        # mouth's coordinate ALONG the outward front axis (signed: abs() flipped it for a door facing -x / -y)
        ax = int(cav["front_axis"])
        bind["inner"] = {"x": [cav["lo"][0], cav["hi"][0]], "y": [cav["lo"][1], cav["hi"][1]], "z": cav["floor_z"],
                         "front": round(float(cav["mouth"]) * (1.0 if float(front[ax]) >= 0 else -1.0), 4),
                         "headroom": cav["headroom_m"]}
        if item_h_m is not None:
            need = round(item_h_m + HAND_ABOVE_M, 3)
            bind["side_grasp"] = cav["headroom_m"] < need
            if bind["side_grasp"]:
                verdict = "warn" if verdict == "ok" else verdict
                why.append(f"headroom {cav['headroom_m']:.2f} m < item {item_h_m:.3f} + hand {HAND_ABOVE_M:.2f} = "
                           f"{need:.2f}: only a level side grasp fits, and that shoves a free-standing item over "
                           "(12-11 microwave: 0.26 m at the grip). Take a taller container or a shorter item.")
            else:
                why.append(f"headroom {cav['headroom_m']:.2f} m >= {need:.2f}: the item can be taken from above")
    if item_w_m is not None and item_w_m > jaw_m - 0.008:
        verdict = "reject"
        why.append(f"item {item_w_m:.3f} m wide does not fit the {jaw_m:.3f} m jaws")

    # ---- two stances: a wide door needs standoff the cavity cannot be reached from
    bind["door_width_m"] = round(float(max(hi[0] - lo[0], hi[1] - lo[1])), 3)
    if cav is not None and cav["depth_m"] > 0.25:
        why.append(f"cavity is {cav['depth_m']:.2f} m deep: put the goal near the mouth and expect two stances "
                   "(open from further back, step in to load)")
    return {"usd": usd, "joint": d["name"], "verdict": verdict, "why": why, "bind": bind}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="openable-container admissibility (handle / cavity / grasp)")
    ap.add_argument("usd", nargs="+")
    ap.add_argument("--joint")
    ap.add_argument("--item-h", type=float, help="item height (m)")
    ap.add_argument("--item-w", type=float, help="item width (m)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    out = []
    for u in a.usd:
        try:
            out.append(check(u, a.joint, a.item_h, a.item_w))
        except Exception as e:  # noqa: BLE001 - one bad asset must not stop a scan
            out.append({"usd": u, "verdict": "error", "why": [f"{type(e).__name__}: {e}"]})
    if a.json:
        print(json.dumps(out, indent=1))
        return 0
    bad = 0
    for r in out:
        name = r["usd"].rstrip("/").split("/")[-2]
        print(f"== {name}  joint {r.get('joint')}  -> {r['verdict'].upper()}")
        bad += r["verdict"] in ("reject", "error")
        for w in r["why"]:
            print("   -", w)
        b = r.get("bind") or {}
        if b.get("inner_measured"):
            c = b["inner_measured"]
            print(f"   cavity {c['lo']} .. {c['hi']}  headroom {c['headroom_m']}  depth {c['depth_m']}  mouth {c['mouth']}")
        print(f"   grip_d {b.get('grip_d')}  door {b.get('door_width_m')} m  suggested open_deg {b.get('open_deg')}"
              + (f"  side_grasp {b['side_grasp']}" if "side_grasp" in b else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
