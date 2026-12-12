"""Candidate sets for a nest_in BMK: propose many, screen them offline, verify the survivors in parallel.

12-11 ST-1 cost three hours of serial guessing - swap the bowls, rescale, change the pinch, run a sim round, read the
failure, guess again - and every answer was already in the assets' geometry. This enumerates the choices that matter
(which model, which size ladder, which grasp), scores them from the collider profiles in seconds, and writes the
survivors out as projects to run side by side on both devboxes.

    python -m bmkgen.candidates objects/behavior1k_dec/bowl --want-gap 0.012 --max-open 0.07
    python -m bmkgen.candidates <dir> --from projects/fine/fine_st1_l3.yaml --out /tmp/cand --top 4

What the screen can and cannot say (measured 12-11): clearance, the gripper opening and reach are decided here, in
seconds. Whether a thin rim holds is NOT - walls of 4.0 / 7.4 / 11.4 mm all slipped while 5.7 and 8.0 mm held - so the
survivors still go to the sim, in parallel, and the grasp mode is part of what varies between them.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from typing import Dict, List, Optional

SCALE_LADDER = (0.75, 0.70, 0.66, 0.62, 0.58, 0.54, 0.50, 0.44, 0.38, 0.33, 0.30)
# 12-12: the jaws open 7 cm but need GRASP_MARGIN_M of room, so a body grasp wants 6 cm. Screening at 7 offered body
# grasps for 6.5 cm bowls; s1_annotate then quietly fell back to a rim pinch and s1b dropped the asset two rounds later.
GRASP_MARGIN_M = 0.01
MIN_PINCH_W_M = 0.005       # a thinner rim is pinched at your peril: offer the body grasp for that item instead
MIN_ITEM_R_M = 0.025        # smaller than this is a toy, not a bowl


def _profiles(usd_dir: str) -> Dict[str, dict]:
    from . import nest
    out = {}
    for d in sorted(glob.glob(os.path.join(usd_dir, "*"))):
        u = sorted(glob.glob(os.path.join(d, "usd", "*.usd"))) or sorted(glob.glob(os.path.join(d, "*.usd")))
        if not u:
            continue
        try:
            out[os.path.basename(d)] = {"usd": u[0], "p": nest.profile(u[0])}
        except Exception:  # noqa: BLE001 - an asset we cannot read is simply not a candidate
            continue
    return out


def nest_candidates(usd_dir: str, want_gap: float = 0.012, max_open: float = 0.07 - GRASP_MARGIN_M, n_items: int = 3,
                    depth_m: float = 0.012) -> List[dict]:
    """every (model, size ladder) that nests n_items deep with want_gap of clearance, best first.

    One model in several sizes, which is what a real nesting set is: 12-11 found 0 of 18x18x18 triples of different
    BEHAVIOR bowl models clearing 1 cm, because their walls are too steep for a smaller model to sink in."""
    from . import nest
    out = []
    for name, e in _profiles(usd_dir).items():
        u, p = e["usd"], e["p"]
        if p["rim_r"] * 2 < 2 * MIN_ITEM_R_M:
            continue
        for s in SCALE_LADDER:
            scales = [round(s ** i, 3) for i in range(n_items)]
            if p["rim_r"] * scales[-1] < MIN_ITEM_R_M:
                continue
            gaps, ok = [], True
            for i in range(n_items - 1):
                r = nest.rest_offset(u, u, child_scale=s)           # the pair, in the parent's own size
                if r is None or r["min_gap_m"] * scales[i] < want_gap:
                    ok = False
                    break
                gaps.append(round(r["min_gap_m"] * scales[i], 4))
            if not ok:
                continue
            grasp, walls = [], []
            for sc in scales:
                w = max([g["width_m"] for g in nest.rim_grasps(u, depth_m=depth_m / max(sc, 1e-6))] or [0.0]) * sc
                walls.append(round(w, 4))
                grasp.append("rim" if w >= MIN_PINCH_W_M else ("body" if 2 * p["rim_r"] * sc <= max_open else "none"))
            if "none" in grasp[1:]:                                 # the container is never picked up
                continue
            out.append({"model": name, "usd": u, "scales": scales, "gaps": gaps, "walls": walls, "grasp": grasp,
                        "rim_r": [round(p["rim_r"] * sc, 4) for sc in scales],
                        "height": [round((p["z1"] - p["z0"]) * sc, 4) for sc in scales],
                        # prefer items that stay a decent size, with clearance to spare and ordinary rim pinches
                        "score": round(min(gaps) * 10 + p["rim_r"] * scales[-1] * 5 - 0.3 * grasp.count("body"), 3)})
    out.sort(key=lambda c: -c["score"])
    return out


def write_variants(project: str, cands: List[dict], out_dir: str, assets_root: str = "{assets_root}",
                   ids=("bowl_big", "bowl_mid", "bowl_small"), top: int = 4) -> List[str]:
    """one project file per candidate, ready to run side by side"""
    import re
    base = open(project).read()
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.basename(project).rsplit(".", 1)[0]
    made = []
    for k, c in enumerate(cands[:top], 1):
        rel = c["usd"].split("objects/", 1)[-1]
        lines = []
        for ln in base.splitlines():
            m = re.match(r"\s*- \{id: (bowl_\w+),", ln)
            if m and m.group(1) in ids:
                i = ids.index(m.group(1))
                sc = c["scales"][i]
                g = "" if i == 0 else (" rim_grasps: {depth_m: 0.012},"
                                       if c["grasp"][i] == "rim" else " rim_grasps: {body: true, depth_m: 0.012},")
                mass = round(max(0.05, 0.4 * sc ** 3), 3)
                scl = "" if i == 0 else f" scale: {sc},"
                ln = (f'  - {{id: {m.group(1)}, path: "{assets_root}/objects/{rel}", keep_colliders: true,'
                      f'{scl}{g} provided: {{annotation: {{mass_kg: {mass}}}}}}}')
            lines.append(ln)
        txt = "\n".join(lines) + "\n"
        # its own name, out dir and oracle port: candidates run side by side on the same hosts
        txt = re.sub(r"(?m)^name: (\S+)", lambda m: f"name: {m.group(1)}_c{k}", txt, count=1)
        txt = re.sub(r"(?m)^out: \"(.*)\"", lambda m: f'out: "{m.group(1)}_c{k}"', txt, count=1)
        txt = re.sub(r"port_base: (\d+)", lambda m: f"port_base: {int(m.group(1)) + 100 * k}", txt, count=1)
        txt = re.sub(r"(?m)^(report: \{name_zh: \")", lambda m: m.group(1) + f"候选{k} {c['model']} ", txt, count=1)
        f = os.path.join(out_dir, f"{stem}_c{k}.yaml")
        open(f, "w").write(txt)
        made.append(f)
    return made


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bmkgen.candidates", description=__doc__.splitlines()[0])
    ap.add_argument("usd_dir", help="directory of assets, one folder per model")
    ap.add_argument("--want-gap", type=float, default=0.012)
    ap.add_argument("--max-open", type=float, default=0.07 - GRASP_MARGIN_M,
                    help="usable jaw width (the 7 cm opening less the grasp margin)")
    ap.add_argument("--items", type=int, default=3)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--from", dest="project", help="write candidate projects based on this one")
    ap.add_argument("--out", default="/tmp/bmk_candidates")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cands = nest_candidates(a.usd_dir, a.want_gap, a.max_open, a.items)
    if a.json:
        print(json.dumps(cands[:a.top], ensure_ascii=False, indent=1))
    else:
        print(f"{len(cands)} candidate set(s) clearing {a.want_gap*100:.1f} cm; best first:")
        for c in cands[:a.top]:
            print(f"  {c['model']:10s} scales {c['scales']}  gaps {[round(g*100,1) for g in c['gaps']]} cm  "
                  f"rim walls {[round(w*1000,1) for w in c['walls']]} mm  grasp {c['grasp']}  "
                  f"radii {[round(r*100,1) for r in c['rim_r']]} cm  score {c['score']}")
    if a.project:
        for f in write_variants(a.project, cands, a.out, top=min(a.top, 4)):
            print("wrote", f)
    return 0 if cands else 1


if __name__ == "__main__":
    sys.exit(main())
