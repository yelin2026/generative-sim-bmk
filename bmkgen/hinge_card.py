"""Hinge asset card (layout.hinge_card): per articulated asset, the handle positions in the robot base frame from which
the door block (grasp the handle, follow the joint, release) is kinematically plannable - computed once, scene-free,
and reused by every s5 draw / redraw / project with the same asset, joint, arm and handle height.

Industry pattern (RoboCasa / ManiSkill OpenCabinet: robot stance defined in the fixture frame; GAPartNet: part-level
canonical frame): instead of drawing the stance uniformly in a fixed handle window (FLOOR_ART_HANDLE_X/Y) and paying a
full plan check for every draw that the door arc cannot follow, s5 draws the stance from the card's feasible cells.
An asset whose card is empty is rejected at once ("hinge card: no feasible handle cell") instead of after n_try plan
checks.

The card is built from the same host replica s5's plan check uses (reach_check.HostPlanner) with the scene switched
off, on a grid of handle offsets (forward x, left y) in the base frame, for the layout s5 just drew (same asset pose,
same door / handle targets): only the stance moves. The scene is checked by the normal plan check afterwards.

Cache: <out>/hinge_cards/<key>.json and the shared cache (kind "hinge_cards"); key = asset usd content hash + joint +
arm + handle height (2 cm bins) + open_deg + grid + CARD_VERSION + robot card hash.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CARD_VERSION = 3
COARSE = 2                       # coarse pass: every 2nd cell (10 cm), then 5 cm around feasible ones
GRID_X = (0.40, 1.00, 0.05)      # handle forward of the base centre: start, stop (inclusive), step (m)
GRID_Y = (-0.45, 0.45, 0.05)     # handle to the left (+) / right (-) of the base centre
Z_BIN_M = 0.02
JITTER = 0.5                     # draws jitter inside +-JITTER x step around a feasible cell centre
CORE_FIRST = 0.8                 # share of draws from cells whose 4 neighbours are feasible too (robust to the s5 jitter)


def _axis(a, b, step):
    n = int(round((b - a) / step))
    return [round(a + k * step, 4) for k in range(n + 1)]


def _sha(path: Optional[str]) -> str:
    if not path:
        return "nousd"
    try:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:12]
    except OSError:
        return "nousd"


def card_key(w, aid: str, joint: str, z_rel: float, open_deg: float) -> str:
    a = w.asset(aid)
    usd = getattr(a, "usd", None) or (w.metas().get(aid).usd if w.metas().get(aid) else None)
    rc = json.dumps({k: w.rc.get(k) for k in ("arm", "init_state")}, sort_keys=True, default=str)
    zb = int(round(z_rel / Z_BIN_M))
    s = f"v{CARD_VERSION}|{_sha(usd)}|{joint}|{w.rc.get('arm')}|z{zb}|o{open_deg:.0f}|{GRID_X}|{GRID_Y}|" \
        f"{hashlib.sha1(rc.encode()).hexdigest()[:10]}"
    return f"{aid}_{hashlib.sha1(s.encode()).hexdigest()[:16]}"


class HingeCards:
    """per World: memory + disk cache of hinge cards, and the scene-free planner they are built with"""

    def __init__(self, w):
        self.w = w
        self.mem: Dict[str, dict] = {}
        self._planner = None
        self.stats = {"built": 0, "loaded": 0, "build_s": 0.0, "cells": 0, "draws": 0, "empty": 0}

    def planner(self):
        if self._planner is None:
            from . import reach_check
            st = self.w.rc["init_state"]
            self._planner = reach_check.HostPlanner(self.w.card, self.w.rc["arm"], st["body_state"], st["init_arm"],
                                                    scene=None, precheck=False)
        return self._planner

    def _path(self, key: str) -> Path:
        return Path(self.w.ctx.out) / "hinge_cards" / f"{key}.json"

    def get(self, key: str, build) -> dict:
        if key in self.mem:
            return self.mem[key]
        from . import shared_cache
        p = self._path(key)
        if shared_cache.fetch(p, "hinge_cards"):
            try:
                c = json.loads(p.read_text())
                self.mem[key] = c
                self.stats["loaded"] += 1
                return c
            except (OSError, ValueError):
                pass
        t0 = time.time()
        c = build()
        c["build_s"] = round(time.time() - t0, 2)
        self.stats["built"] += 1
        self.stats["build_s"] += c["build_s"]
        self.stats["cells"] += len(c.get("ok", [])) + len(c.get("bad", []))
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + f".{os.getpid()}.part")
            tmp.write_text(json.dumps(c))
            os.replace(tmp, p)
            shared_cache.publish(p, "hinge_cards")
        except OSError:
            pass
        self.mem[key] = c
        return c


def build_card(w, task, make_layout, h_w, fwd, left, yaw_r, log=print, quick: bool = False) -> dict:
    """evaluate the door block on the handle-offset grid: make_layout(stance) -> Layout for that stance (asset pose and
    targets fixed); returns {"ok": [[x, y], ...], "bad": [...], "kinds": {...}}.
    Coarse to fine: every COARSE-th cell first, then the fine cells within one coarse step of a feasible coarse cell
    (the feasible region is one connected blob a few coarse cells wide: 12-10 microwaves 7-23 of 247 fine cells)."""
    from . import reach_check
    np_ = __import__("numpy")
    pl = w.hinge_cards().planner()
    xs, ys = _axis(*GRID_X), _axis(*GRID_Y)
    res: Dict[Tuple[int, int], bool] = {}
    kinds: Dict[str, int] = {}

    def ev(i, j):
        if (i, j) in res:
            return res[(i, j)]
        xb, yb = xs[i], ys[j]
        sxy = np_.asarray(h_w) - fwd * xb - left * yb
        L = make_layout((float(sxy[0]), float(sxy[1]), yaw_r))
        try:
            plan = reach_check.build_plans(task, {"L": L}, w.meta, w.metas(), w.rc)["L"]
            r = reach_check.host_check(w.card, plan, pl)
        except Exception as e:  # noqa: BLE001 - a cell that cannot even be built is infeasible
            r = {"ok": False, "kind": f"build:{type(e).__name__}"}
        res[(i, j)] = bool(r.get("ok"))
        if not r.get("ok"):
            k = r.get("kind") or "other"
            kinds[k] = kinds.get(k, 0) + 1
        return res[(i, j)]

    C = COARSE
    # coarse cells anchored at the lateral offset 0 (handle straight ahead): a narrow feasible blob sits there
    # (12-10 S12 table microwaves at 70 deg: 1-2 fine cells around y=0, missed by a grid starting at -0.45)
    j0 = int(np_.argmin(np_.abs(np_.asarray(ys))))
    for i in range(0, len(xs), C):
        for j in range(j0 % C, len(ys), C):
            ev(i, j)
    seeds = [k for k, v in res.items() if v]
    if quick:            # layout-check scans arms x angles: the coarse pass is enough to say feasible / not
        ok_ = [[xs[i], ys[j]] for (i, j), v in sorted(res.items()) if v]
        return {"ok": ok_, "bad": [], "kinds": kinds, "grid": [list(GRID_X), list(GRID_Y)],
                "evaluated": len(res), "cells": len(ok_), "quick": True}
    if not seeds:        # nothing on the coarse grid: the blob may be narrower than one coarse step -> every fine cell
        for i in range(len(xs)):
            for j in range(len(ys)):
                ev(i, j)
        seeds = [k for k, v in res.items() if v]
    for i0, j0 in seeds:
        for i in range(max(0, i0 - C), min(len(xs), i0 + C + 1)):
            for j in range(max(0, j0 - C), min(len(ys), j0 + C + 1)):
                ev(i, j)
    # grow: a feasible fine cell at the edge of the evaluated area gets its neighbours evaluated too
    grow = True
    while grow:
        grow = False
        for (i0, j0), v in list(res.items()):
            if not v:
                continue
            for i, j in ((i0 + 1, j0), (i0 - 1, j0), (i0, j0 + 1), (i0, j0 - 1)):
                if 0 <= i < len(xs) and 0 <= j < len(ys) and (i, j) not in res:
                    ev(i, j)
                    grow = True
    ok = [[xs[i], ys[j]] for (i, j), v in sorted(res.items()) if v]
    bad = [[xs[i], ys[j]] for (i, j), v in sorted(res.items()) if not v]
    return {"version": CARD_VERSION, "ok": ok, "bad": bad, "kinds": kinds, "grid": [GRID_X, GRID_Y],
            "evaluated": len(res), "cells": len(xs) * len(ys)}


def core_cells(card: dict) -> List[List[float]]:
    """feasible cells whose 4 grid neighbours are feasible too"""
    sx, sy = card["grid"][0][2], card["grid"][1][2]
    s = {(round(x, 4), round(y, 4)) for x, y in card["ok"]}
    out = []
    for x, y in card["ok"]:
        if all((round(x + dx, 4), round(y + dy, 4)) in s for dx, dy in ((sx, 0), (-sx, 0), (0, sy), (0, -sy))):
            out.append([x, y])
    return out


def draw(card: dict, rng) -> Optional[Tuple[float, float]]:
    """a handle offset (x forward, y left) in the base frame from the card, jittered inside its cell"""
    if not card.get("ok"):
        return None
    core = core_cells(card)
    pool = core if core and rng.random() < CORE_FIRST else card["ok"]
    x, y = pool[int(rng.integers(len(pool)))]
    sx, sy = card["grid"][0][2], card["grid"][1][2]
    return (float(x + rng.uniform(-JITTER, JITTER) * sx), float(y + rng.uniform(-JITTER, JITTER) * sy))


def intersect(cards: List[dict]) -> dict:
    """cells feasible for every card (one robot stance for several asset variants at the same pose)"""
    if not cards:
        return {"ok": [], "bad": [], "grid": [GRID_X, GRID_Y]}
    sets = [{(round(x, 4), round(y, 4)) for x, y in c["ok"]} for c in cards]
    common = set.intersection(*sets)
    return {"ok": [list(v) for v in sorted(common)], "bad": [], "grid": cards[0]["grid"]}
