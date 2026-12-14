"""bmkgen/jrrt.py: joint-space RRT-Connect for the approach rescue"""
import numpy as np

from bmkgen import jrrt


def _wall_ok(F):
    # a wall in joints 0/1: |q0| < 0.3 forbidden unless q1 > 1.0 (go around the top)
    F = np.atleast_2d(F)
    return not np.any((np.abs(F[:, 0]) < 0.3) & (F[:, 1] <= 1.0))


LO, HI = -np.full(7, 2.0), np.full(7, 2.0)


def test_straight_line_when_free():
    q0, q1 = np.zeros(7), np.full(7, 0.5)
    p = jrrt.plan(q0, q1, LO, HI, lambda F: True)
    assert len(p) == 2 and np.allclose(p[0], q0) and np.allclose(p[-1], q1)


def test_goes_around_and_every_frame_valid():
    q0 = np.array([-1.0, 0, 0, 0, 0, 0, 0]); q1 = np.array([1.0, 0, 0, 0, 0, 0, 0])
    p = jrrt.plan(q0, q1, LO, HI, _wall_ok)
    assert p is not None and np.allclose(p[0], q0) and np.allclose(p[-1], q1)
    F = np.asarray(jrrt.densify(p))
    assert _wall_ok(F)
    assert np.abs(np.diff(np.vstack([q0, F]), axis=0)).max() <= jrrt.FRAME_DQ + 1e-9


def test_deterministic():
    q0 = np.array([-1.0, 0, 0, 0, 0, 0, 0]); q1 = np.array([1.0, 0, 0, 0, 0, 0, 0])
    a = jrrt.plan(q0, q1, LO, HI, _wall_ok); b = jrrt.plan(q0, q1, LO, HI, _wall_ok)
    assert len(a) == len(b) and all(np.allclose(x, y) for x, y in zip(a, b))


def test_none_when_blocked():
    q0 = np.array([-1.0, 0, 0, 0, 0, 0, 0]); q1 = np.array([1.0, 0, 0, 0, 0, 0, 0])
    assert jrrt.plan(q0, q1, LO, HI, lambda F: not np.any(np.abs(np.atleast_2d(F)[:, 0]) < 0.3), iters=60) is None


def test_switch(monkeypatch):
    from bmkgen import primitives as PR
    monkeypatch.setenv("BMKGEN_APPROACH_RRT", "0")
    assert not PR.approach_rrt_on()
    monkeypatch.setenv("BMKGEN_APPROACH_RRT", "1")
    assert PR.approach_rrt_on()

