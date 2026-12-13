"""keyframe IK is not enough: a reference solution drives the keyframes as straight TCP segments.

Why this module exists (12-13, ARX X5 dual arm): `plan_bimanual` solved every keyframe on its own, picked the
cheapest IK solution per keyframe and reported cost 0.0005 - a perfect plan. In the simulator the right arm did not
move at all and the episode failed at the first checkpoint. The keyframes sat on *different IK branches* (the right
wrist at its -3.08 rad limit), and the executor, which seeds every row from the row before, cannot cross a branch:
the straight segment ends 0.27 m short, exactly its own length.

So: keyframe reachable != trajectory reachable. Any reach model whose reference solution interpolates between
keyframes has to walk the chain the way the executor will, and reject the candidate when an arm cannot follow it:

    r = track_chain(lambda T, q: solver.ik(T, q), Ts, q0)        # Ts: keyframe TCP poses, q0: the first solution
    if not r["ok"]:                                              # r["worst"], r["worst_seg"]
        continue                                                 # next candidate (grasp yaw, tilt, offset, ...)

When the chain does break, the cheapest thing to try first is an equivalent grasp: a parallel jaw is symmetric, so
turning the hand 180 degrees about its approach axis is the SAME grasp with the wrist on the other side of its
range (`equivalent_grasps`). On the X5 that one change took the bimanual plan from 5/12 to 12/12 under +-5 mm /
+-2 deg of pose noise, with 1 mm tracking error.

`branch_break` names the signature for a reader (and for bmkgen.exec_doctor, which classifies failed episodes):
a residual that is a large fraction of the segment's own length means the arm never left the start of the segment -
an IK branch it cannot cross - while a small residual is ordinary tracking error near the edge of the workspace.
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence

import numpy as np

TRACK_TOL_M = 0.006          # worst position error of a straight segment an executor still tracks
STEP_M = 0.01                # IK is re-solved every centimetre along the segment, seeded from the row before
BRANCH_FRAC = 0.5            # residual >= this share of the segment length: the arm never left the start


def _T(x) -> np.ndarray:
    return np.asarray(x, float)


def interp(T_from, T_to, t: float) -> np.ndarray:
    """pose on the straight line between two TCP poses (rotation interpolated, then re-orthogonalised)"""
    A, B = _T(T_from), _T(T_to)
    T = np.eye(4)
    T[:3, 3] = A[:3, 3] + t * (B[:3, 3] - A[:3, 3])
    U, _, Vt = np.linalg.svd(A[:3, :3] * (1 - t) + B[:3, :3] * t)
    T[:3, :3] = U @ Vt
    return T


def track_segment(ik: Callable[[np.ndarray, np.ndarray], tuple], T_from, T_to, q0, step_m: float = STEP_M):
    """one straight TCP segment, IK per step seeded from the row before: (rows, worst position error)

    `ik(T, q_seed) -> (q, pos_err)` is the reach model's own single-pose IK, so the caller keeps its constraints."""
    A, B = _T(T_from), _T(T_to)
    span = float(np.linalg.norm(B[:3, 3] - A[:3, 3]))
    n = max(2, int(math.ceil(span / max(step_m, 1e-4))) + 1)
    q = np.asarray(q0, float)
    rows, worst = [], 0.0
    for t in np.linspace(0.0, 1.0, n)[1:]:
        q, pe = ik(interp(A, B, t), q)
        q = np.asarray(q, float)
        rows.append(q)
        worst = max(worst, float(pe))
    return rows, worst, span


def track_chain(ik: Callable[[np.ndarray, np.ndarray], tuple], Ts: Sequence, q0,
                tol: float = TRACK_TOL_M, step_m: float = STEP_M) -> dict:
    """walk keyframes Ts as straight segments, each seeded from the end of the one before (what an executor does)

    Returns {"ok", "worst", "worst_seg", "segs" [{"i", "span_m", "err_m", "branch_break"}], "q_end", "rows"}.
    Stops at the first segment over `tol`: a plan the executor cannot follow is not worth finishing."""
    q = np.asarray(q0, float)
    segs: List[dict] = []
    worst, worst_seg, rows = 0.0, None, []
    for i in range(len(Ts) - 1):
        r, err, span = track_segment(ik, Ts[i], Ts[i + 1], q, step_m)
        if r:
            q = r[-1]
            rows.extend(r)
        segs.append({"i": i, "span_m": round(span, 4), "err_m": round(err, 4),
                     "branch_break": branch_break(err, span)})
        if err > worst:
            worst, worst_seg = err, i
        if err > tol:
            break
    return {"ok": worst <= tol, "worst": round(worst, 4), "worst_seg": worst_seg, "segs": segs,
            "q_end": q, "rows": rows}


def branch_break(resid_m: float, span_m: float, frac: float = BRANCH_FRAC) -> bool:
    """does this residual mean the arm never left the start of the segment (an IK branch it cannot cross)?

    A segment the arm simply cannot finish ends a few millimetres short. One whose far end sits on another IK branch
    ends ~its own length short, because the first step already fails and every later step is seeded from it."""
    return bool(span_m > 0.02 and resid_m >= frac * span_m)


def equivalent_grasps(approach, closing) -> List[np.ndarray]:
    """the same parallel-jaw grasp, hand turned 180 deg about its approach axis: [closing, -closing]

    The jaws are symmetric, so both give the identical contact; they differ only in the wrist angle, which is what
    frees a wrist stuck at its limit. Try them in this order: the first is the model's own choice."""
    c = np.asarray(closing, float)
    return [c, -c]


def flip_grasp(g: dict) -> dict:
    """a grasp dict (s1 annotation: pos / approach / closing / width_m / kind) with its closing axis turned round"""
    out = dict(g)
    out["closing"] = [-float(v) for v in (g.get("closing") or [0.0, 1.0, 0.0])]
    return out


def residual_report(side: str, err_m: float, rot_deg: float = 0.0, span_m: Optional[float] = None) -> str:
    """the one line a reference solution logs when a straight segment does not track, in the shape the exec doctor
    reads back (bmkgen.exec_doctor.ik_branch_evidence): "straight <side>: IK error 0.2829 m / 0.1 deg over 0.27 m" """
    s = f"straight {side}: IK error {err_m:.4f} m / {rot_deg:.1f} deg"
    return s + (f" over {span_m:.3f} m" if span_m is not None else "")
