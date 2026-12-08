#!/usr/bin/env python3
"""Pinch synergy of a dexterous hand as a virtual parallel jaw (tools/dexhand/hand_specs.py hands: sharpa | wuji).

Per jaw width w: thumb / index / middle joints such that the thumb pad contact sits at c - a*w/2 and the index /
middle pad contacts' midpoint at c + a*w/2 (c, a fixed in the spec's root frame), index and middle side by side, and
every other hand point outside the sphere of radius w/2 + CLEAR_M around c (an object of that width fits between the
pads). Outer Nelder-Mead over c and the axis azimuth (elevation fixed by SYN_PHI0, default 0 = lateral jaw), then a
table over widths solved closed -> open with several seeds per width.

  python tools/dexhand/hand_synergy.py <sharpa|wuji> <right|left> <out dir>
  env: SYN_PHI0 (rad, default 0), SYN_FROM_LOG=<earlier log> (take its best evaluated c / a), SYN_WMAX (default 0.09)
Writes <out>/<hand>_<side>.json {hand, side, c, a, joints, extra, hold_zero, table[{w, q, err_m}]}.
"""
import json
import os
import re
import sys

import numpy as np
from scipy.optimize import least_squares, minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand_fk as HF  # noqa: E402
from hand_specs import spec  # noqa: E402

hand, side, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SP = spec(hand, side)
LIM = HF.limits(SP["urdf"])
free = SP["free"]
lo = np.array([LIM[n][0] for n in free]) + 1e-3
hi = np.array([LIM[n][1] for n in free]) - 1e-3
WMAX = float(os.environ.get("SYN_WMAX", "0.09"))
W_FIT = [WMAX, 0.075, 0.06, 0.04, 0.02]
W_TAB = [round(v, 3) for v in np.arange(0.0, WMAX + 1e-9, 0.005)][::-1]
PHI_FREE = os.environ.get("SYN_PHI0", "0") == "free"     # closing-axis elevation optimized too
PHI0 = 0.0 if PHI_FREE else float(os.environ.get("SYN_PHI0", "0"))
CLEAR_M = 0.002
W_CLEAR = float(os.environ.get("SYN_W_CLEAR", "300"))
BODY = HF.body_links(SP)
X0 = np.clip((lo + hi) / 2 * 0.5, lo, hi)


def axis(th, ph):
    return np.array([np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), np.sin(ph)])


def terms(x, c, a, w):
    q = HF.hand_q(SP, x)
    t, i, m = HF.pad_contacts(SP, q, c, a)
    pts = np.vstack(list(HF.world_points(SP, q, BODY, 120).values()))
    pen = np.clip(w / 2 + CLEAR_M - np.linalg.norm(pts - c, axis=1), 0, None)
    return t, i, m, pen


def resid(x, c, a, w):
    t, i, m, pen = terms(x, c, a, w)
    return np.r_[(t - (c - a * w / 2)) * 100, ((i + m) / 2 - (c + a * w / 2)) * 100,
                 (np.linalg.norm(i - m) - 0.022) * 30, np.sort(pen)[-10:] * W_CLEAR, (x - X0) * 0.02]


def err(x, c, a, w):
    t, i, m, pen = terms(x, c, a, w)
    return max(np.linalg.norm(t - (c - a * w / 2)), np.linalg.norm((i + m) / 2 - (c + a * w / 2)), float(pen.max()))


def solve(c, a, widths, seeds=1):
    x = X0.copy()
    out, errs = [], []
    rng = np.random.default_rng(1)
    for w in widths:
        best = None
        for k in range(seeds):
            xs = x if k == 0 else (X0 if k == 1 else rng.uniform(lo, hi))
            s = least_squares(resid, xs, bounds=(lo, hi), args=(c, a, w), max_nfev=300)
            if best is None or s.cost < best.cost:
                best = s
        x = best.x
        out.append(x.copy()); errs.append(err(x, c, a, w))
    return out, np.array(errs)


def obj(v):
    c, a = v[:3], axis(v[3], v[4] if PHI_FREE else PHI0)
    _, e = solve(c, a, sorted(W_FIT))
    f = float(np.sum(e ** 2))
    print(np.round(v, 3).tolist(), np.round(e * 1000, 1).tolist(), flush=True)
    return f


if os.environ.get("SYN_FROM_LOG"):
    cand = []
    for line in open(os.environ["SYN_FROM_LOG"]):
        mm = re.match(r"^\[([^\]]+)\] \[([^\]]+)\]$", line.strip())
        if mm:
            cand.append((max(float(t) for t in mm.group(2).split(",")), [float(t) for t in mm.group(1).split(",")]))
    bx = np.array(sorted(cand)[0][1])
else:
    # start: the pad midpoint and the thumb -> index direction of the half-closed hand
    xm = np.clip((lo + hi) / 2, lo, hi)
    q = HF.hand_q(SP, xm)
    wp = HF.world_points(SP, q, HF.pad_links(SP))
    tc = np.mean([wp[l].mean(0) for l in SP["pads"]["thumb"] if l in wp], axis=0)
    ic = np.mean([wp[l].mean(0) for l in SP["pads"]["index"] + SP["pads"]["middle"] if l in wp], axis=0)
    d = ic - tc
    th0 = float(np.arctan2(d[1], d[0]))
    best = None
    for c0, th in (((tc + ic) / 2, th0), ((tc + ic) / 2 + [0, 0, 0.02], th0), ((tc + ic) / 2, th0 + 0.4)):
        v0 = np.r_[c0, th, float(np.arctan2(d[2], np.hypot(d[0], d[1])))] if PHI_FREE else np.r_[c0, th]
        r = minimize(obj, v0, method="Nelder-Mead", options={"maxfev": 100 if PHI_FREE else 80, "xatol": 1e-3, "fatol": 1e-9})
        if best is None or r.fun < best.fun:
            best = r
    bx = best.x
c, a = bx[:3], axis(bx[3], bx[4] if (PHI_FREE and len(bx) > 4) else PHI0)
X, E = solve(c, a, W_TAB[::-1], seeds=4)
X, E = X[::-1], E[::-1]
print("BEST c", np.round(c, 4).tolist(), "a", np.round(a, 3).tolist())
for w, e in zip(W_TAB, E):
    print(f"w={w:.3f} err={e * 1000:.1f} mm")
os.makedirs(OUT, exist_ok=True)
json.dump({"hand": hand, "side": side, "c": c.tolist(), "a": a.tolist(), "joints": free, "extra": SP["extra"],
           "hold_zero": SP["hold_zero"], "table": [{"w": w, "q": x.tolist(), "err_m": float(e)} for w, x, e in zip(W_TAB, X, E)]},
          open(f"{OUT}/{hand}_{side}.json", "w"), indent=1)
