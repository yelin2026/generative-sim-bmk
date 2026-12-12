"""Probes: the questions asked by hand while debugging a layout, as commands.

Debugging the hinge BMKs on 12-10/11 meant writing the same three throwaway scripts over and over, and an agent
cannot write throwaway scripts. They are here so both a person and bmkgen's repair agents can ask:

  colliders  what collision parts does this link have, and where? (finds the pull bar on a door, or shows there
             is none - the mini fridge that cost a sim round had only the flat panel)
  reach      where can the planning arm reach, in the base frame? (a map of the grasp / place band: the 0.19 m
             microwave cavity sat 0.77 m away, outside the 0.70 m band, which the map shows at a glance)
  chain      for a capability layout, which stance fails at which step? (the per-candidate breakdown that the
             stance search keeps internally: "27 cannot reach the cup, 24 cannot start the door push, 13 clearance")

All three are read-only and take seconds.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional


# ----------------------------------------------------------------------------- colliders
def colliders(usd: str, link: str = "", named: str = "") -> list:
    """collision prims of a link (substring match), as boxes in the asset frame"""
    from pxr import Usd, UsdGeom, UsdPhysics
    st = Usd.Stage.Open(str(usd))
    if st is None:
        raise FileNotFoundError(usd)
    root = st.GetDefaultPrim()
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide", "proxy"])
    inv = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0).GetInverse()
    out = []
    for p in Usd.PrimRange(root):
        path = str(p.GetPath())
        if link and link not in path:
            continue
        if named and named.lower() not in path.lower():
            continue
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        r = bc.ComputeWorldBound(p)
        r.Transform(inv)
        a = r.ComputeAlignedRange()
        if a.IsEmpty():
            continue
        lo, hi = [float(v) for v in a.GetMin()], [float(v) for v in a.GetMax()]
        out.append({"path": path, "type": str(p.GetTypeName()),
                    "approx": p.GetAttribute("physics:approximation").Get(),
                    "enabled": p.GetAttribute("physics:collisionEnabled").Get(),
                    "lo": [round(v, 4) for v in lo], "hi": [round(v, 4) for v in hi],
                    "size": [round(hi[i] - lo[i], 4) for i in range(3)]})
    return out


# ----------------------------------------------------------------------------- reach
def reach_map(project: str, z: Optional[float] = None, approach: str = "top", arm: Optional[str] = None) -> dict:
    """where the planning arm reaches, in the base frame: a grid of x (forward) by y (left) at one height"""
    from .pipeline import Ctx, Project
    from .stages import s5_layout as S5
    w = S5.World(Ctx(Project.load(project), llm_enabled=False))
    arms = [arm] if arm else (w.plan_arms or None)
    zs = [z] if z is not None else [0.72, 0.80, 0.90, 1.00, 1.10]
    xs = [round(0.40 + 0.05 * i, 2) for i in range(10)]
    ys = [round(-0.40 + 0.10 * i, 2) for i in range(9)]
    rows = {}
    for zz in zs:
        rows[zz] = {x: "".join("o" if S5.reach(w.card, [x, y, zz], approach, arms=arms)["ok"] else "." for y in ys)
                    for x in xs}
    return {"approach": approach, "arms": arms or [a.name for a in (w.card.arms or [])], "y": ys, "rows": rows}


# ----------------------------------------------------------------------------- chain
def chain(project: str, task: Optional[str] = None) -> dict:
    """the stance search of a capability layout: how many candidates were tried and what each failed on.
    Reads the cached search (hinge_cards/chain*.json) and, when there is none, samples once to produce it."""
    from .pipeline import Ctx, Project
    ctx = Ctx(Project.load(project), llm_enabled=False)
    out = {"project": project, "searches": []}
    for f in sorted((ctx.out / "hinge_cards").glob("chain*.json")) if (ctx.out / "hinge_cards").exists() else []:
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        out["searches"].append({"file": f.name, "tried": d.get("tried"),
                                "stances": len(d.get("stances") or []),
                                "why": sorted((d.get("kinds") or {}).items(), key=lambda kv: -kv[1])})
    for f in sorted((ctx.out / "hinge_cards").glob("*.json")) if (ctx.out / "hinge_cards").exists() else []:
        if f.name.startswith("chain"):
            continue
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        out.setdefault("cards", []).append({"file": f.name, "ok_cells": len(d.get("ok") or []),
                                            "evaluated": d.get("evaluated"), "kinds": d.get("kinds"),
                                            "build_s": d.get("build_s")})
    if not out["searches"] and not out.get("cards"):
        out["note"] = "no hinge card cached yet: run s5 once (bmkgen run <project> --until s5_layout)"
    return out


# ----------------------------------------------------------------------------- stats
def stats(project: str) -> dict:
    """one row per task: did the first sim round pass, how many rounds, what margin the offline checks had, and
    which grasp / door strategy was used. Read from the artifacts of a finished run."""
    import json as _json
    from .pipeline import Ctx, Project
    ctx = Ctx(Project.load(project), llm_enabled=False)
    proj = ctx.p
    out: dict = {"project": Path(project).stem, "tasks": []}
    s5 = _read_json(ctx.art / "s5_layout" / "summary.json")
    cards = {}
    for f in sorted((ctx.out / "hinge_cards").glob("*.json")) if (ctx.out / "hinge_cards").exists() else []:
        d = _read_json(f)
        if not d:
            continue
        if f.name.startswith("chain"):
            cards.setdefault("chain", []).append({"tried": d.get("tried"), "kept": len(d.get("stances") or [])})
        else:
            cards.setdefault("card", []).append({"ok": len(d.get("ok") or []), "evaluated": d.get("evaluated")})
    acc = sorted((ctx.out / "accept").glob("*/summary.txt")) if (ctx.out / "accept").exists() else []
    rounds, first_pass = None, None
    for c in getattr(proj, "capability_tasks", None) or ((proj.tasks or {}).get("capability") or []):
        if not isinstance(c, dict):
            continue
        b_ = c.get("bind") or {}
        t = {"task": c.get("id"), "template": c.get("template"),
             "side_grasp": b_.get("side_grasp", True), "push_open": b_.get("push_open", True),
             "open_deg": b_.get("open_deg"), "arm": (proj.robot or {}).get("arm") if hasattr(proj, "robot") else None}
        st = ((s5 or {}).get("tasks") or {}).get(c.get("id")) or {}
        t.update(s5_accepted=st.get("accepted"), s5_tries=st.get("tries"),
                 s5_rejected=dict(list((st.get("rejected") or {}).items())[:3]))
        lay = _read_json(ctx.art / "s5_layout" / c.get("id", "") / "L0.json") or {}
        ch = ((lay.get("checks") or {}).get("clearance") or {}).get("detail") or {}
        t["margin"] = {k: ch.get(k) for k in ("robot_start", "min_object_gap") if ch.get(k) is not None}
        t.update(cards=cards, accept_runs=len(acc))
        out["tasks"].append(t)
    out["note"] = ("margin: robot_start / min_object_gap are the static clearances s5 kept; cards: feasible cells "
                   "of the hinge card and stance pairs kept. Collect these across BMKs to set the threshold at "
                   "which the agent is worth calling, instead of judging difficulty up front.")
    return out


def _read_json(f: Path):
    import json as _json
    try:
        return _json.loads(Path(f).read_text())
    except (OSError, ValueError):
        return None


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="bmkgen probe", description="read-only probes used when debugging a layout")
    sub = ap.add_subparsers(dest="what", required=True)
    c = sub.add_parser("colliders", help="collision parts of a link (find a pull bar, or show there is none)")
    c.add_argument("usd")
    c.add_argument("--link", default="", help="substring of the link path, e.g. door")
    c.add_argument("--named", default="", help="only parts whose path contains this, e.g. pull")
    r = sub.add_parser("reach", help="where the planning arm reaches, in the base frame")
    r.add_argument("project")
    r.add_argument("--z", type=float, help="one height (m); default: a few heights")
    r.add_argument("--approach", default="top", choices=["top", "side"])
    r.add_argument("--arm")
    h = sub.add_parser("chain", help="stance search of a capability layout: tried, kept, and what failed")
    h.add_argument("project")
    t = sub.add_parser("stats", help="per-BMK record: rounds, margins, grasp / door strategy")
    t.add_argument("project")
    ap.add_argument  # noqa: B018
    for p in (c, r, h, t):
        p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.what == "colliders":
        rows = colliders(a.usd, a.link, a.named)
        if a.json:
            print(json.dumps(rows, indent=1))
            return 0
        if not rows:
            print("no collision parts match")
            return 1
        for x in rows:
            short = "/".join(x["path"].split("/")[-3:])
            print(f"{short:55s} {x['type']:8s} size {x['size']}  lo {x['lo']}  hi {x['hi']}"
                  + ("" if x["enabled"] in (None, True) else "  DISABLED"))
        return 0
    if a.what == "reach":
        m = reach_map(a.project, a.z, a.approach, a.arm)
        if a.json:
            print(json.dumps(m, indent=1))
            return 0
        print(f"arm {m['arms']}  approach {m['approach']}   columns y = {m['y']} (left +)")
        for zz, rows in m["rows"].items():
            print(f"  z {zz:.2f}: " + "  ".join(f"x{x:.2f}:{s}" for x, s in rows.items()))
        return 0
    if a.what == "stats":
        m = stats(a.project)
        if a.json:
            print(json.dumps(m, indent=1))
            return 0
        for t0 in m["tasks"]:
            print(f"{m['project']}/{t0['task']}  {t0['template']}  arm {t0['arm']}  open {t0['open_deg']} "
                  f"push_open {t0['push_open']} side_grasp {t0['side_grasp']}")
            print(f"   s5 {t0['s5_accepted']}/{t0['s5_tries']} tries  rejected {t0['s5_rejected']}")
            print(f"   margin {t0['margin']}  cards {t0['cards']}  accept runs {t0['accept_runs']}")
        return 0
    m = chain(a.project)
    if a.json:
        print(json.dumps(m, indent=1))
        return 0
    for s in m["searches"]:
        print(f"stance search {s['file']}: {s['tried']} tried, {s['stances']} kept")
        for k, n in s["why"]:
            print(f"   {n:4d}  {k[:150]}")
    for c0 in m.get("cards", []):
        print(f"hinge card {c0['file']}: {c0['ok_cells']} feasible of {c0['evaluated']} cells in {c0['build_s']} s"
              f"  {c0['kinds']}")
    if m.get("note"):
        print(m["note"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
