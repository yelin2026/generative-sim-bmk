"""s5 learned feasibility prior (layout.feas_prior): predict from the layout geometry, before plan_check, whether the
host plan check (primitives.build_plan + reach_check.host_check with its drive / carry replans) will fail, and skip
the draws it is confident about (TAMP feasibility classifiers: Wells et al. 2019, Driess et al. 2020).

features(w, task, L)  named, task-agnostic geometry of a layout that passed the static checks (stances, base-frame
                      targets, IRM classes, nav legs: length / min scene clearance along the path / cart sweep,
                      floor objects (cart) distances, start / stance clearances)
Model                 per task: standardised features -> L2 logistic regression (numpy, Newton steps) on class
                      weighted samples; p(ok). Trained from the task's labelled draws (earlier runs' feas log
                      + the folded draws of this run).
gate(F, Y, cfg)       the scheduler's gate from the task's labelled draws: None until >= min_pos plan-check passes
                      among >= min_n labelled draws; else the model + threshold = the q-quantile of the labelled
                      draws' scores (skip the draws that look worse than q of the plan-checked ones)
skip(gate, F, seed)   skip a draw scoring below the threshold, unless it is an exploration draw (a fixed share eps
                      of seeds, chosen from the seed: stable across runs and worker counts); explored and passed-gate
                      draws are plan-checked and their labels train the next gate (a skipped draw has no label)

Pure numpy. The gate depends only on the labelled draws it was built from (the scheduler passes it with the job,
like plan_mode_prior, so which gate a draw sees depends on the fold progress when it was issued).

12-08 offline (20261207_s5prof label streams replayed with features, online simulation as s5 runs it: q 0.5,
eps 0.15, loo 0.8): plc3 -37 % plan-check time (0 of 12 passes skipped), slot -20 % (0 of 6), grs3 -9 % (0 of 5;
without the leave-one-out check q 0.5 skipped 1 of 5: its features rank passes weakly, time-split AUC 0.67-0.76
vs 0.96-0.99 for plc3 / slot); grs3 warm-started from another seed stream's 588 labelled draws: -23 % (0 of 5).
12-08 A/B (mm-dev4b, base / feas_prior side by side, 16 workers each, same seed streams): plc3 12/12 layouts, draw
CPU -22 %, plan-check time -27 % (333 skips), wall -7 %; slot 6/6, CPU -15 %; grs3 5/6 = base, CPU -11 %; hri
3 x 6/6, gate never active (+0-1 %). Wall gains are smaller than CPU: the in-order fold window (2 x workers draws
in flight) waits on slow plan checks while the skipped draws finish early.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

MAX_SITES = 3
MAX_TARGETS = 2          # per site
MAX_FLOOR = 2


def _ang(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _path_stats(g, path) -> Dict[str, float]:
    if not path or len(path) < 2:
        return {"min": 3.0, "mean": 3.0, "p10": 3.0, "frac30": 0.0, "frac50": 0.0, "turn": 0.0}
    P = np.asarray(path, float)
    # densify to ~5 cm
    pts = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.linalg.norm(b - a) / 0.05))
        pts.extend(a + (b - a) * (k / n) for k in range(1, n + 1))
    pts = np.asarray(pts)
    c = np.array([g.clearance_at(p) for p in pts])
    # skip the first / last 0.3 m (start and park poses have their own clearance features)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    m = (s > 0.3) & (s < s[-1] - 0.3)
    cc = c[m] if m.any() else c
    d = np.diff(P, axis=0)
    h = np.arctan2(d[:, 1], d[:, 0])
    turn = float(np.sum(np.abs([_ang(b - a) for a, b in zip(h[:-1], h[1:])]))) if len(h) > 1 else 0.0
    return {"min": float(cc.min()), "mean": float(cc.mean()), "p10": float(np.percentile(cc, 10)),
            "frac30": float((cc < 0.30).mean()), "frac50": float((cc < 0.50).mean()), "turn": turn}


def features(w, task, L) -> Dict[str, float]:
    """named features of a layout after check_layout (L.checks has reach / nav / clearance); missing = absent key"""
    from .stages import s5_layout as S
    P = L.params or {}
    ck = L.checks or {}
    f: Dict[str, float] = {}
    sites = P.get("sites") or []
    plc = {p.prim: p for p in L.placements}
    floor = P.get("floor_objects") or {}
    f["n_sites"] = len(sites)
    f["start_x"], f["start_y"] = float(L.robot_xy[0]), float(L.robot_xy[1])
    ry = math.radians(L.robot_yaw_deg)
    f["start_c"], f["start_s"] = math.cos(ry), math.sin(ry)
    reach = ((ck.get("reach") or {}).get("detail") or {}).get("targets") or []
    cl = (ck.get("clearance") or {}).get("detail") or {}
    f["cl_start"] = float(cl.get("robot_start") or 0.0)
    for si, s in enumerate(sites[:MAX_SITES]):
        x, y, yd = s["stance"][0], s["stance"][1], s["stance"][2]
        yaw = math.radians(yd)
        k = f"s{si}_"
        f[k + "x"], f[k + "y"], f[k + "c"], f[k + "s"] = float(x), float(y), math.cos(yaw), math.sin(yaw)
        if cl.get(f"stance_{si}") is not None:
            f[k + "cl"] = float(cl[f"stance_{si}"])
        f[k + "cl_grid"] = w.grid.clearance_at((x, y))
        R = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
        tgs = [t for t in reach if t.get("site") == si]
        for ti, t in enumerate(tgs[:MAX_TARGETS]):
            kk = f"{k}t{ti}_"
            xyz = t.get("xyz") or [x, y, 0.0]
            b = R @ (np.asarray(xyz[:2], float) - [x, y])
            f[kk + "bx"], f[kk + "by"], f[kk + "z"] = float(b[0]), float(b[1]), float(xyz[2])
            f[kk + "dist"] = float(np.hypot(*b))
            f[kk + "bear"] = abs(math.degrees(math.atan2(b[1], b[0])))
            f[kk + "grasp"] = 1.0 if t.get("kind") == "grasp" else 0.0
            if t.get("classes") is not None:
                f[kk + "ncls"] = float(len(t["classes"]))
            if t.get("margin") is not None:
                f[kk + "margin"] = float(t["margin"])
    # nav legs (pts: start, site 0, site 1, ...)
    legs = ((ck.get("nav") or {}).get("detail") or {}).get("legs") or []
    g_obs = S._obstacle_grid(w, L)
    tot = 0.0
    worst = 3.0
    for li, lg in enumerate(legs[:MAX_SITES]):
        k = f"leg{li}_"
        ln = float(lg.get("length") or 0.0)
        tot += ln
        f[k + "len"] = ln
        if lg.get("cart_sweep_min_clear") is not None:
            f[k + "cart_sweep"] = float(lg["cart_sweep_min_clear"])
        if ln > 0.05:
            ps = _path_stats(g_obs, lg.get("path"))
            for a, v in ps.items():
                f[k + "clr_" + a] = v
            worst = min(worst, ps["min"])
            a0 = legs[li]
            # heading change start -> end of the leg vs the straight line (turning in place at the ends)
            pts = [(L.robot_xy[0], L.robot_xy[1], ry)] + [(s["stance"][0], s["stance"][1], math.radians(s["stance"][2]))
                                                         for s in sites]
            fr, to = pts[a0.get("from", li)], pts[a0.get("to", li + 1)]
            h = math.atan2(to[1] - fr[1], to[0] - fr[0])
            f[k + "dyaw_start"] = abs(_ang(h - fr[2]))
            f[k + "dyaw_end"] = abs(_ang(to[2] - h))
    f["nav_total"] = tot
    f["nav_clr_min"] = worst
    # floor objects (cart): pose relative to each stance, clearances
    for fi, (prim, fo) in enumerate(sorted(floor.items())[:MAX_FLOOR]):
        k = f"fo{fi}_"
        fx, fy = float(fo["xy"][0]), float(fo["xy"][1])
        f[k + "held"] = 1.0 if fo.get("held") else 0.0
        f[k + "x"], f[k + "y"] = fx, fy
        fyaw = math.radians(fo.get("yaw_deg", 0.0))
        f[k + "c"], f[k + "s"] = math.cos(fyaw), math.sin(fyaw)
        if cl.get(f"floor:{prim}") is not None:
            f[k + "cl"] = float(cl[f"floor:{prim}"])
        if cl.get(f"robot_vs:{prim}") is not None:
            f[k + "vs_start"] = float(cl[f"robot_vs:{prim}"])
        for si, s in enumerate(sites[:MAX_SITES]):
            x, y, yd = s["stance"][0], s["stance"][1], math.radians(s["stance"][2])
            d = np.array([fx - x, fy - y])
            f[f"{k}s{si}_d"] = float(np.hypot(*d))
            f[f"{k}s{si}_bear"] = abs(math.degrees(_ang(math.atan2(d[1], d[0]) - yd)))
            f[f"{k}s{si}_dyaw"] = abs(math.degrees(_ang(fyaw - yd)))
    pr = P.get("primary_xy")
    if pr:
        f["prim_x"], f["prim_y"] = float(pr[0]), float(pr[1])
    if cl.get("min_object_gap") is not None:
        f["obj_gap"] = float(cl["min_object_gap"])
    rb = (ck.get("robust") or {}).get("detail") or {}
    f["robust_n"] = float(rb.get("tests") or 0)
    return {k: (float(v) if v is not None and np.isfinite(v) else 0.0) for k, v in f.items()}


# ============================================================================= model
class Model:
    """per-task L2 logistic regression on standardised features; keys = the training data's feature names (a
    missing feature -> its training mean + a 'missing' flag folded in as 0)"""

    def __init__(self, keys: List[str], mu, sd, wgt, b, base_rate: float, n: int, n_pos: int):
        self.keys, self.mu, self.sd, self.w, self.b = keys, np.asarray(mu), np.asarray(sd), np.asarray(wgt), float(b)
        self.base_rate, self.n, self.n_pos = base_rate, n, n_pos

    def to_dict(self):
        return {"keys": self.keys, "mu": self.mu.tolist(), "sd": self.sd.tolist(), "w": self.w.tolist(), "b": self.b,
                "base_rate": self.base_rate, "n": self.n, "n_pos": self.n_pos}

    @classmethod
    def from_dict(cls, d):
        return cls(d["keys"], d["mu"], d["sd"], d["w"], d["b"], d["base_rate"], d["n"], d["n_pos"])

    def matrix(self, F: Sequence[Dict[str, float]]):
        X = np.array([[x.get(k, m) for k, m in zip(self.keys, self.mu)] for x in F], float)
        return (X - self.mu) / self.sd

    def p_ok(self, F: Sequence[Dict[str, float]]) -> np.ndarray:
        z = self.matrix(F) @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def score(self, F) -> np.ndarray:
        """p(ok) relative to the training pass rate (1 = average draw)"""
        return self.p_ok(F) / max(self.base_rate, 1e-6)

    def score_xy(self, keys: List[str], X: np.ndarray) -> np.ndarray:
        """score of a feature matrix with columns keys (NaN / missing column -> training mean)"""
        col = {k: i for i, k in enumerate(keys)}
        Z = np.tile(self.mu, (len(X), 1))
        for j, k in enumerate(self.keys):
            if k in col:
                v = X[:, col[k]]
                Z[:, j] = np.where(np.isfinite(v), v, self.mu[j])
        z = ((Z - self.mu) / self.sd) @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))) / max(self.base_rate, 1e-6)


def _matrix(F: Sequence[Dict[str, float]]):
    keys = sorted({k for x in F for k in x})
    X = np.array([[x.get(k, np.nan) for k in keys] for x in F], float).reshape(len(F), len(keys))
    return keys, X


def fit(F: Sequence[Dict[str, float]], y: Sequence[int], l2: float = 1.0, pos_weight: Optional[float] = None,
        min_pos: int = 2, iters: int = 25) -> Optional[Model]:
    """L2 logistic regression (Newton); positives up-weighted to balance the classes (pos_weight None = n_neg/n_pos,
    capped 200). None when there are fewer than min_pos positives or no negatives."""
    keys, X = _matrix(F)
    return fit_xy(keys, X, y, l2, pos_weight, min_pos, iters)


def fit_xy(keys: List[str], X: np.ndarray, y, l2: float = 1.0, pos_weight: Optional[float] = None,
           min_pos: int = 2, iters: int = 25) -> Optional[Model]:
    """fit on a feature matrix (NaN = missing -> column mean)"""
    y = np.asarray(y, float)
    n_pos = int(y.sum())
    if n_pos < min_pos or n_pos == len(y):
        return None
    with np.errstate(all="ignore"):
        mu = np.nanmean(X, 0) if len(X) else np.zeros(X.shape[1])
    mu = np.where(np.isfinite(mu), mu, 0.0)
    X = np.where(np.isfinite(X), X, mu)
    sd = X.std(0)
    keep = sd > 1e-9
    keys = [k for k, kp in zip(keys, keep) if kp]
    X, mu, sd = X[:, keep], mu[keep], sd[keep]
    Z = (X - mu) / sd
    pw = pos_weight if pos_weight is not None else min(200.0, (len(y) - n_pos) / n_pos)
    sw = np.where(y > 0, pw, 1.0)
    sw = sw / sw.mean()
    d = Z.shape[1]
    beta = np.zeros(d + 1)
    A = np.hstack([Z, np.ones((len(y), 1))])
    reg = np.full(d + 1, l2)
    reg[-1] = 1e-6
    for _ in range(iters):
        z = np.clip(A @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        g = A.T @ (sw * (p - y)) + reg * beta
        H = (A * (sw * p * (1 - p))[:, None]).T @ A + np.diag(reg)
        step = np.linalg.solve(H, g)
        beta -= step
        if np.abs(step).max() < 1e-6:
            break
    m = Model(keys, mu, sd, beta[:-1], beta[-1], 1.0, len(y), n_pos)
    # score scale: p(ok) over the mean predicted p(ok) of the training draws (weighted scale)
    m.base_rate = float(np.mean(1.0 / (1.0 + np.exp(-np.clip(A @ beta, -30, 30)))))
    return m


def explore(seed: int, eps: float) -> bool:
    """exploration draw: a fixed share eps of seeds is never skipped (stable across runs and worker counts)"""
    h = int(hashlib.sha1(f"feas{seed}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < eps


GATE_DEFAULTS = {"feas_q": 0.5, "feas_eps": 0.15, "feas_min_pos": 3, "feas_min_n": 100, "feas_refit": 25,
                 "feas_l2": 1.0, "feas_loo": 0.8}


def gate(F: Sequence[Dict[str, float]], Y: Sequence[int], cfg: Optional[dict] = None) -> Optional[dict]:
    """skip threshold = the q_eff-quantile of the labelled draws' scores, q_eff = min(feas_q, feas_loo x the lowest
    leave-one-out rank of a passing draw): each pass is scored by a model fit without it, ranked among the labelled
    draws; a model that ranks unseen passes low (weak features, 12-08 grs3) skips little (feas_loo 0 = no check)"""
    c = dict(GATE_DEFAULTS, **{k: v for k, v in (cfg or {}).items() if k in GATE_DEFAULTS and v is not None})
    if len(Y) < int(c["feas_min_n"]) or sum(Y) < int(c["feas_min_pos"]):
        return None
    keys, X = _matrix(F)
    y = np.asarray(Y, int)
    l2 = float(c["feas_l2"])
    m = fit_xy(keys, X, y, l2=l2, min_pos=int(c["feas_min_pos"]))
    if m is None:
        return None
    q = float(c["feas_q"])
    loo = []
    if float(c["feas_loo"]) > 0:
        for i in np.flatnonzero(y == 1):
            keep = np.ones(len(y), bool)
            keep[i] = False
            mi = fit_xy(keys, X[keep], y[keep], l2=l2, min_pos=1)
            if mi is None:
                continue
            s = mi.score_xy(keys, X)
            loo.append(float((s < s[i]).mean()))
        if loo:
            q = min(q, float(c["feas_loo"]) * min(loo))
    thr = float(np.quantile(m.score_xy(keys, X), q)) if q > 0 else -1.0
    return {"model": m.to_dict(), "thr": thr, "q": round(q, 4), "loo": [round(v, 3) for v in loo],
            "eps": float(c["feas_eps"]), "n": len(Y), "n_pos": int(sum(Y))}


def skip(g: Optional[dict], F: Dict[str, float], seed: int):
    """(skip?, score); score None when the gate is off or the draw explores"""
    if not g or explore(seed, g["eps"]):
        return False, None
    sc = float(Model.from_dict(g["model"]).score([F])[0])
    return sc < g["thr"], sc
