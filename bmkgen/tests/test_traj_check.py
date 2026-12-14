"""keyframe reachable != trajectory reachable (bmkgen/traj_check.py).

The 12-13 ARX X5 case in miniature: two IK branches, each reaching one half of the workspace. Solving keyframes one
by one picks whichever branch is cheapest per keyframe and reports a perfect plan; an executor that seeds every row
from the row before stops dead where the branches meet, one segment-length short.
"""
import numpy as np
import pytest

from bmkgen import traj_check as TC


def pose(x):
    T = np.eye(4)
    T[0, 3] = x
    return T


def ik(T, q):
    """1-dof arm with two IK branches: q = [x, branch]; branch +1 reaches x <= 0.5, branch -1 reaches x >= 0.5.

    The solver keeps the seed's branch - that is the whole point: stepping along a line cannot jump branches."""
    q = np.asarray(q, float)
    x_t, br = float(T[0, 3]), float(q[1])
    best = min(x_t, 0.5) if br > 0 else max(x_t, 0.5)
    return np.array([best, br]), abs(x_t - best)


def test_a_segment_inside_one_branch_tracks():
    r = TC.track_chain(ik, [pose(0.1), pose(0.4)], [0.1, 1.0])
    assert r["ok"] and r["worst"] == 0.0
    assert r["q_end"][0] == pytest.approx(0.4)


def test_a_segment_crossing_branches_stops_at_the_boundary():
    r = TC.track_chain(ik, [pose(0.4), pose(0.7)], [0.4, 1.0])
    assert not r["ok"]
    assert r["worst"] == pytest.approx(0.2, abs=1e-6)        # it never got past 0.5
    assert r["segs"][0]["branch_break"] is True              # 0.2 of a 0.3 m segment


def test_the_other_branch_does_the_same_segment_cleanly():
    """what equivalent_grasps buys: the same target, the wrist on the other side of its range"""
    r = TC.track_chain(ik, [pose(0.6), pose(0.9)], [0.6, -1.0])
    assert r["ok"] and r["worst"] == 0.0


def test_track_chain_stops_at_the_first_bad_segment():
    r = TC.track_chain(ik, [pose(0.4), pose(0.7), pose(0.8)], [0.4, 1.0])
    assert len(r["segs"]) == 1 and r["worst_seg"] == 0


def test_branch_break_tells_a_stuck_arm_from_ordinary_tracking_error():
    assert TC.branch_break(0.27, 0.30) is True               # the arm never left the start
    assert TC.branch_break(0.004, 0.30) is False             # ordinary tracking error
    assert TC.branch_break(0.02, 0.01) is False              # too short a segment to tell


def test_equivalent_grasps_are_the_same_jaw_grasp_turned_round():
    a, c = [0, 0, -1.0], [0, 1.0, 0]
    opts = TC.equivalent_grasps(a, c)
    assert len(opts) == 2
    assert np.allclose(opts[0], c) and np.allclose(opts[1], [-v for v in c])


def test_flip_grasp_keeps_everything_but_the_closing_axis():
    g = {"kind": "top", "pos": [0, 0, 0.01], "approach": [0, 0, -1], "closing": [0.7, 0.7, 0], "width_m": 0.06}
    f = TC.flip_grasp(g)
    assert f["closing"] == [-0.7, -0.7, -0.0] or f["closing"] == pytest.approx([-0.7, -0.7, 0.0])
    assert {k: v for k, v in f.items() if k != "closing"} == {k: v for k, v in g.items() if k != "closing"}


def test_residual_report_is_what_the_doctor_reads_back():
    from bmkgen.exec_doctor import IK_RESID_RE
    m = IK_RESID_RE.search(TC.residual_report("right", 0.2829, 0.1, 0.272))
    assert m and float(m.group(1)) == pytest.approx(0.2829) and float(m.group(2)) == pytest.approx(0.272)
