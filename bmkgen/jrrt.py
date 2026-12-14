"""Joint-space RRT-Connect for one arm's free move between two valid postures (the approach to the pre-grasp).

The reference-solution planner connects two keyframes with a straight joint interpolation, then a few hand-written
detours (shoulder first, wrist first) and hover routes. When all of those fail the branch dies, although the two
postures themselves are fine. 12-14 upper bound (bmkgen_out/yl_ub, 25 hard projects): if every such move could be
connected, tasks with layouts go 22 -> 26 of 42 and s5 is 24 % faster. This module is the connecting part: a plain
bidirectional RRT in the arm's 7 joints, with the caller's own frame checks as the validity test (elbow keep-out,
posture, open gripper vs the target object, wrist vs the static scene, ...), so whatever it returns passes exactly
the checks a straight interpolation would have had to pass, frame by frame.

Deterministic: the random stream is seeded from the rounded endpoints, so s5's host replica and the oracle's
expansion draw the same samples (their frame checks differ slightly, s5's verify_expand settles disagreements).
"""
from __future__ import annotations

import zlib
from typing import Callable, List, Optional, Sequence

import numpy as np

STEP_RAD = 0.35          # tree extension per iteration (max over joints)
FRAME_DQ = 0.06          # frame spacing the checks see: Arm.interp's max_dq
ITERS = 400              # extensions per tree; a fallback, it must stay cheap when there is no path
GOAL_BIAS = 0.15         # share of samples that are the other tree's newest node
SHORTCUT_TRIES = 40      # random shortcut attempts on the found path
MAX_ROWS = 4             # callers: grasp branches rescued per block, in cost order


def seed_of(q0, q1) -> int:
    key = np.round(np.concatenate([np.asarray(q0, float), np.asarray(q1, float)]), 3).tobytes()
    return zlib.crc32(key)


def densify(path: Sequence[np.ndarray], max_dq: float = FRAME_DQ) -> List[np.ndarray]:
    """the frames between consecutive waypoints at <= max_dq per joint, without the first waypoint"""
    out = []
    for a, b in zip(path[:-1], path[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(np.ceil(np.abs(b - a).max() / max_dq)))
        out += [a + (b - a) * (k / n) for k in range(1, n + 1)]
    return out


class _Tree:
    def __init__(self, root):
        self.q = [np.asarray(root, float)]
        self.parent = [-1]

    def nearest(self, x) -> int:
        d = np.abs(np.asarray(self.q) - x).max(axis=1)
        return int(np.argmin(d))

    def add(self, q, parent) -> int:
        self.q.append(np.asarray(q, float))
        self.parent.append(parent)
        return len(self.q) - 1

    def path_to_root(self, i) -> List[np.ndarray]:
        out = []
        while i >= 0:
            out.append(self.q[i])
            i = self.parent[i]
        return out


def plan(q0, q1, lo, hi, frames_ok: Callable[[np.ndarray], bool], iters: int = ITERS,
         step: float = STEP_RAD, rng=None) -> Optional[List[np.ndarray]]:
    """waypoints q0 .. q1 (7-vectors, both ends included) whose densified frames all pass frames_ok, or None.

    frames_ok(F) takes (n, 7) arm postures and says whether every one of them is valid; it is called on the frames of
    one edge at a time (the endpoints q0 / q1 themselves are the caller's business). lo / hi: joint bounds."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    rng = rng if rng is not None else np.random.default_rng(seed_of(q0, q1))

    def edge_ok(a, b) -> bool:
        F = densify([a, b])
        return bool(F) and bool(frames_ok(np.asarray(F)))

    if edge_ok(q0, q1):
        return [q0, q1]
    ta, tb = _Tree(q0), _Tree(q1)
    for it in range(iters):
        x = tb.q[-1] if rng.random() < GOAL_BIAS else rng.uniform(lo, hi)
        i = ta.nearest(x)
        a = ta.q[i]
        d = x - a
        m = np.abs(d).max()
        if m < 1e-9:
            ta, tb = tb, ta
            continue
        new = a + d * min(1.0, step / m)
        if edge_ok(a, new):
            ni = ta.add(new, i)
            # connect: greedy steps of the other tree towards the new node
            j = tb.nearest(new)
            cur, cj = tb.q[j], j
            while True:
                d2 = new - cur
                m2 = np.abs(d2).max()
                nxt = new if m2 <= step else cur + d2 * (step / m2)
                if not edge_ok(cur, nxt):
                    break
                cj = tb.add(nxt, cj)
                cur = nxt
                if m2 <= step:
                    pa, pb = ta.path_to_root(ni), tb.path_to_root(cj)
                    if np.allclose(pa[-1], q0):
                        path = pa[::-1] + pb[1:]
                    else:
                        path = pb[::-1] + pa[1:]
                    return shortcut(path, edge_ok, rng)
        ta, tb = tb, ta
    return None


def shortcut(path: List[np.ndarray], edge_ok, rng, tries: int = SHORTCUT_TRIES) -> List[np.ndarray]:
    path = list(path)
    for _ in range(tries):
        if len(path) <= 2:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i < 2:
            continue
        if edge_ok(path[i], path[j]):
            path = path[:i + 1] + path[j:]
    return path
