"""Every reason an asset cannot do its job in a nesting BMK, read off the geometry, before any stage runs.

12-12 ST-2 cost nine pipeline rounds to learn five things, one per round, each round four minutes and a devbox GPU:
the mirror had never seen the asset; the middle cup's 5.2 mm rim could not be pinched; the same cup was 7.6 cm wide,
so the jaws could not take it whole either; the third cup came out 3 cm across and 12 g; the pot was so light that
closing the jaws shoved it 17 mm. Four of the five are in the collider meshes and the project file, and reading them
takes about a second each.

    python -m bmkgen.cli preflight projects/fine/fine_st2_l1.yaml [more.yaml ...]

What it cannot answer, and does not pretend to: whether a pinch holds. Rim walls of 4.0, 7.4 and 11.4 mm have
slipped while 5.7 and 8.0 mm held, so a rim pinch is always reported as a risk with its measured numbers, never as a
verdict. s1b decides that, and since 12-12 it tries several sectors rather than the one that happened to score best.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List

import yaml

MAX_OPEN_M = 0.07
GRASP_MARGIN_M = 0.01
MIN_DIM_M = 0.025          # ST-1 L3's small bowl is 5.5 x 3.2 cm and is picked up and nested every run, so 3.5
                           # cm was my guess, not a limit. Calibrated against the four layouts that pass.
MIN_MASS_KG = 0.02         # lighter and the jaws push it away instead of closing on it
PUSH_RISK_KG = 0.15        # under this a rim pinch tends to shove the object past PHYS_GRASP_PUSH_MM (10 mm)


def _assets(p: dict) -> dict:
    out = {}
    root = os.path.expanduser("~/codes/genie_sim_assets")
    for a in p.get("assets") or []:
        path = str(a.get("path") or "").replace("{assets_root}", root)
        out[a["id"]] = {"path": path, "scale": float(a.get("scale") or 1.0),
                        "rim": a.get("rim_grasps"), "cfg": a,
                        "mass": ((a.get("provided") or {}).get("annotation") or {}).get("mass_kg")}
    return out


def check(path: str) -> List[str]:
    from . import nest
    p = yaml.safe_load(open(path))
    A = _assets(p)
    out: List[str] = []
    lim = MAX_OPEN_M - GRASP_MARGIN_M
    prof = {}
    for aid, a in A.items():
        if not os.path.exists(a["path"]):
            out.append(f"{aid}: {a['path']} is not on this machine")
            continue
        try:
            pr = nest.profile(a["path"])
        except Exception as ex:  # noqa: BLE001
            out.append(f"{aid}: cannot read the colliders ({type(ex).__name__}: {ex})")
            continue
        prof[aid] = (pr, a)

    for t in ((p.get("tasks") or {}).get("capability") or []):
        if t.get("template") != "nest_in":
            continue
        b = t.get("bind") or {}
        chain = [b.get("container")] + list(b.get("objs") or [])
        floor = float(b.get("min_gap_m") or 0.01)
        for aid in chain:
            if aid not in prof:
                continue
            pr, a = prof[aid]
            s = a["scale"]
            dia, h = 2 * pr["rim_r"] * s, (pr["z1"] - pr["z0"]) * s
            held = aid != chain[0]          # the container is never picked up
            if held and min(dia, h) < MIN_DIM_M:
                out.append(f"{aid}: {dia*100:.1f} x {h*100:.1f} cm at scale {s} - under {MIN_DIM_M*100:.0f} cm, "
                           f"too small for the jaws to take off a table")
            if held and a["mass"] is not None and float(a["mass"]) < MIN_MASS_KG:
                out.append(f"{aid}: {float(a['mass'])*1000:.0f} g - under {MIN_MASS_KG*1000:.0f} g, the jaws will "
                           f"push it rather than close on it")
            if not held:
                continue
            wants_body = bool((a["rim"] or {}).get("body")) if isinstance(a["rim"], dict) else False
            body_ok = dia <= lim
            wall = 0.0
            try:
                rg = nest.rim_grasps(a["path"], n=12)
                wall = max([g["width_m"] for g in rg] or [0.0]) * s
            except Exception:  # noqa: BLE001
                pass
            if wants_body and not body_ok:
                # worth saying, not a verdict: ST-1 L3's small bowl asks for a body grasp at 7.2 cm, falls back to a
                # 6.6 mm rim pinch, and passes. What kills a layout is the pair below: too wide AND too thin.
                out.append(f"NOTE {aid}: asks for a body grasp but is {dia*100:.1f} cm across; the jaws take "
                           f"{lim*100:.1f} cm, so s1_annotate will fall back to a {wall*1000:.1f} mm rim pinch")
            if not body_ok and wall < nest.MIN_PINCH_W_M * s:
                out.append(f"{aid}: {dia*100:.1f} cm across (too wide to take whole) and its rim is "
                           f"{wall*1000:.1f} mm (too thin to pinch) - nothing can pick it up")
            elif not body_ok:
                m = a["mass"]
                risk = f", and at {float(m)*1000:.0f} g closing on the rim tends to shove it" if m and float(m) < PUSH_RISK_KG else ""
                out.append(f"NOTE {aid}: rim pinch only ({dia*100:.1f} cm across, wall {wall*1000:.1f} mm){risk}; "
                           f"s1b decides whether it holds")
        for par, ch in zip(chain, chain[1:]):
            if par not in prof or ch not in prof:
                continue
            try:
                r = nest.rest_offset(prof[par][0] and A[par]["path"], A[ch]["path"],
                                     child_scale=A[ch]["scale"] / max(A[par]["scale"], 1e-9))
            except Exception as ex:  # noqa: BLE001
                out.append(f"{ch} in {par}: {type(ex).__name__}: {ex}")
                continue
            if r is None:
                out.append(f"{ch} does not enter {par} at all")
            elif r["min_gap_m"] < floor:
                out.append(f"{ch} clears {par} by {r['min_gap_m']*100:.2f} cm, under the {floor*100:.1f} cm asked for")
            else:
                out.append(f"NOTE {ch} clears {par} by {r['min_gap_m']*100:.2f} cm")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("bmkgen preflight")
    ap.add_argument("projects", nargs="+")
    a = ap.parse_args(argv)
    bad = 0
    for path in a.projects:
        print(f"== {os.path.basename(path)}")
        lines = check(path)
        for ln in lines:
            print("   " + ln)
            bad += not ln.startswith("NOTE")
        if not lines:
            print("   nothing to check (no nest_in task)")
    print(f"\n{bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
