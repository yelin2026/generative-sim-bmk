"""bmkgen/pushing.py: limit-surface model and stroke planner (12-11, push / sweep BMKs)."""
import math

import numpy as np
import pytest

from bmkgen import pushing as P

T_HULL = [[-0.10, -0.05], [0.10, -0.05], [0.10, 0.0], [0.0375, 0.0], [0.0375, 0.10],
          [-0.0375, 0.10], [-0.0375, 0.0], [-0.10, 0.0]]       # T block, 0.20 x 0.15 m (not convex: the hull is used)
SQ = [[-0.05, -0.05], [0.05, -0.05], [0.05, 0.05], [-0.05, 0.05]]


def test_polygon_props_square():
    pr = P.polygon_props(SQ)
    assert pr["area"] == pytest.approx(0.01, rel=1e-6)
    assert pr["centroid"] == pytest.approx([0.0, 0.0], abs=1e-9)
    # I/A of a 0.1 m square about its centre = (a^2 + a^2)/12 = 0.001667 m^2 -> c^2 = 0.72 * that
    assert pr["c2"] == pytest.approx(0.72 * (0.1 ** 2 / 6), rel=1e-6)


def test_hull_of_t_is_convex_and_contains_points():
    h = P.hull_xy(T_HULL)
    assert len(h) >= 4
    pr = P.polygon_props(h)
    assert pr["area"] > 0.015           # 0.20 x 0.15 bounding box, hull larger than the T itself
    # counterclockwise and convex
    H = np.asarray(h)
    for i in range(len(H)):
        a, b, c = H[i], H[(i + 1) % len(H)], H[(i + 2) % len(H)]
        assert np.cross(b - a, c - b) > -1e-9


def test_centre_push_translates_without_turning():
    pr = P.polygon_props(SQ)
    pose = P.apply([0, 0, 0], [-0.05, 0.0], [1, 0], 0.10, pr["c2"], pr["centroid"])
    assert pose[0] == pytest.approx(0.10, abs=1e-6)     # a = 0: the whole travel goes into translation
    assert pose[1] == pytest.approx(0.0, abs=1e-9)
    assert pose[2] == pytest.approx(0.0, abs=1e-9)


def test_offset_push_turns_the_object():
    pr = P.polygon_props(SQ)
    left = P.apply([0, 0, 0], [-0.05, 0.04], [1, 0], 0.06, pr["c2"], pr["centroid"])
    right = P.apply([0, 0, 0], [-0.05, -0.04], [1, 0], 0.06, pr["c2"], pr["centroid"])
    assert left[2] < -1e-3 and right[2] > 1e-3          # pressing left of the axis turns it clockwise
    assert abs(left[2]) == pytest.approx(abs(right[2]), rel=1e-6)
    assert 0 < left[0] < 0.06                           # part of the travel went into the turn


def test_turn_rate_peaks_near_c():
    pr = P.polygon_props(SQ)
    c = math.sqrt(pr["c2"])
    best = max([0.2, 0.6, 1.0, 1.6, 3.0], key=lambda k: abs(P.apply([0, 0, 0], [-0.05, k * c], [1, 0], 0.02,
                                                                   pr["c2"], pr["centroid"])[2]))
    assert best == 1.0


def test_plan_translation_only():
    pr = P.polygon_props(SQ)
    st = P.plan([0, 0, 0], [0.25, 0.0, 0.0], SQ, pr["c2"], pr["centroid"], tol_m=0.02, tol_deg=8)
    assert st, "no strokes planned"
    assert len(st) <= 4
    dp, dth = P.err(st[-1]["pose_after"], [0.25, 0.0, 0.0])
    assert dp <= 0.02 and dth <= math.radians(8)


def test_plan_push_t_90_degrees():
    """PSH-2: a T block 28 cm away and turned 90 deg must be reachable within the stroke budget"""
    hull = P.hull_xy(T_HULL)
    pr = P.polygon_props(hull)
    goal = [0.28, 0.0, math.radians(-90)]
    st = P.plan([0, 0, math.radians(0)], goal, hull, pr["c2"], pr["centroid"], tol_m=0.02, tol_deg=8, max_strokes=8)
    assert st, "no strokes planned"
    dp, dth = P.err(st[-1]["pose_after"], goal)
    assert dp <= 0.02, f"position error {dp:.3f} m after {len(st)} strokes"
    assert dth <= math.radians(8), f"yaw error {math.degrees(dth):.1f} deg after {len(st)} strokes"


def test_plan_respects_region_check():
    pr = P.polygon_props(SQ)
    seen = []

    def ok(p):
        seen.append(p)
        return abs(p[1]) < 0.05
    st = P.plan([0, 0, 0], [0.2, 0.0, 0.0], SQ, pr["c2"], pr["centroid"], ok=ok)
    assert seen
    assert all(abs(s["pose_after"][1]) < 0.05 for s in st)


def test_world_frame_of_a_stroke():
    s = {"contact": [0.1, 0.0], "dir": [-1.0, 0.0], "len": 0.05}
    w = P._world(s, [1.0, 2.0, math.radians(90)])
    assert w["contact"] == pytest.approx([1.0, 2.1], abs=1e-9)
    assert w["dir"] == pytest.approx([0.0, -1.0], abs=1e-9)


def test_symmetry_in_error():
    dp, dth = P.err([0, 0, math.radians(91)], [0, 0, math.radians(1)], sym_deg=90.0)
    assert dth == pytest.approx(0.0, abs=1e-9)
