"""Geometry gate for the cloth BMKs: the built layout against the judge's own thresholds, in milliseconds.

The judge (bmkgen/cloth.py) counts nodes: 80 % inside the container box for "in", 70 % of the opening disc under
cloth for "cover", corners within 5 cm and half the flat area for "fold". Three of those are decided before the
robot moves, by how big the towel is next to the container, and the layout carries both numbers. s6 runs this on
every built cloth plan, and exec_doctor reads it so the doctor does not spend sim rounds on a grip force when the
towel simply cannot cover the bowl.

Calibrated on the three accepted towel BMKs (12-05): DFM-1 puts a 32 x 24 cm towel through a 17.0 cm opening,
DFM-3 covers a 14.0 cm disc with a 24 cm side.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

COVER_RATIO = 1.3          # towel short side over the disc the judge samples (accepted: 1.71)
IN_SHORT_RATIO = 0.5       # container opening over the towel's short side (accepted: 0.71)
IN_LONG_RATIO = 0.4        # ... and over its long side (accepted: 0.53)


def facts(cl: dict, task: str = "") -> List[str]:
    """[] when the towel and the container can meet the judge, else one line per problem"""
    out: List[str] = []
    half = cl.get("half") or []
    if len(half) != 2:
        return out
    short, long_ = 2 * min(half), 2 * max(half)
    mode = cl.get("mode")
    pre = f"{task}: " if task else ""
    if mode == "cover":
        r = ((cl.get("disc") or {}).get("r"))
        if not r:
            return out
        d = 2 * float(r)
        if short < COVER_RATIO * d:
            out.append(f"{pre}the towel is {short*100:.0f} cm on its short side over a {d*100:.1f} cm opening "
                       f"({short/d:.2f}x, under {COVER_RATIO}x): the drape cannot keep 70 % of it covered, which "
                       f"is what the judge counts")
    elif mode == "in":
        lo, hi = cl.get("box_lo"), cl.get("box_hi")
        if not lo or not hi:
            return out
        op = min(hi[0] - lo[0], hi[1] - lo[1])
        bad = []
        if op < IN_SHORT_RATIO * short:
            bad.append(f"{IN_SHORT_RATIO}x its short side ({short*100:.0f} cm)")
        if op < IN_LONG_RATIO * long_:
            bad.append(f"{IN_LONG_RATIO}x its long side ({long_*100:.0f} cm)")
        if bad:
            out.append(f"{pre}the container opening is {op*100:.1f} cm, under " + " and under ".join(bad) +
                       ": the towel will drape over the rim, and the judge wants 80 % of its nodes inside")
    return out


def check(ctx, manifest: list) -> List[str]:
    """every built cloth plan in the manifest"""
    out: List[str] = []
    for e in manifest or []:
        cl = None
        for key in ("layout_params", "params"):
            d = e.get(key)
            if isinstance(d, dict) and d.get("cloth"):
                cl = d["cloth"]
                break
        if cl is None:
            p = e.get("layout_json") or e.get("layout_path")
            if p:
                try:
                    cl = ((json.loads(Path(ctx.local(p)).read_text()).get("params") or {}).get("cloth"))
                except Exception:  # noqa: BLE001
                    cl = None
        if cl:
            out += facts(cl, str(e.get("task") or e.get("task_id") or ""))
    return out


def from_artifacts(art: Path, task_id: str, layout: str) -> List[str]:
    """the same check straight off s5's layout file, for callers that have no manifest (exec_doctor)"""
    d = art / "s5_layout"
    for sub in sorted(d.glob("*")) if d.exists() else []:
        f = sub / f"{layout}.json"
        if not f.exists():
            continue
        try:
            L = json.loads(f.read_text())
        except Exception:  # noqa: BLE001
            continue
        L = L[0] if isinstance(L, list) and L else L
        if task_id and str(L.get("task_id") or "") != task_id:
            continue
        cl = (L.get("params") or {}).get("cloth")
        if cl:
            return facts(cl, task_id)
    return []
