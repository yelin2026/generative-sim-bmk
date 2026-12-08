"""layout.constraint_gen (bmkgen/s5_constraints.py): turn poses, seeded raw share, floor / turn constraints"""
import math
from types import SimpleNamespace

import numpy as np

from bmkgen import nav, rules
from bmkgen import s5_constraints as C
from bmkgen.stages import s5_layout as S5


class _Wall:
    """scene = the half space x >= x0 (SceneCloud.dist interface)"""

    def __init__(self, x0):
        self.x0 = x0

    def dist(self, W, cap=None):
        return np.maximum(self.x0 - np.asarray(W)[:, 0], 0.0)


def _cg(scene, pts):
    c = object.__new__(C.Constraints)
    c.w = SimpleNamespace(fp=nav.Footprint("robot", 0.382, 0.375, 0.318), cfg={})
    c.scene = scene
    c.pts_d, c.rad_d = np.asarray(pts, float), np.zeros(len(pts))
    c._turn, c.n = {}, {"floor_rej": 0, "turn_rej": 0, "turn_ok": 0}
    return c


def test_leg_poses_follow_the_planner_profiles():
    a, b = (0.0, 0.0, math.radians(350.0)), (0.1, 0.0, math.radians(10.0))
    for m in C.YAW_MODES:
        p = C.leg_poses(a, b, m)
        assert p[0][:2] == [0.0, 0.0] and abs(p[-1][0] - 0.1) < 1e-9
        assert abs(((p[-1][2] - 10.0) + 180.0) % 360.0 - 180.0) < 1e-6
        assert max(abs(((q[2] - 350.0) + 180) % 360 - 180) for q in p) <= 20.0 + 1e-6               # +20, not -340
    tf = C.leg_poses((0.0, 0.0, 0.0), (0.2, 0.0, math.radians(90.0)), "turn_first")
    assert any(q[:2] == [0.0, 0.0] and abs(q[2] - 90.0) < 1e-6 for q in tf)                         # turns at a
    tl = C.leg_poses((0.0, 0.0, 0.0), (0.2, 0.0, math.radians(90.0)), "turn_last")
    assert all(abs(q[2]) < 1e-6 for q in tl if q[0] < 0.2 - 1e-9)                                  # turns at b


def test_raw_draw_share_is_seeded():
    w = SimpleNamespace(cfg={"constraint_raw_share": 0.15})
    seeds = range(20000)
    share = sum(C.raw_draw(w, s) for s in seeds) / 20000
    assert 0.13 < share < 0.17
    assert [C.raw_draw(w, s) for s in range(50)] == [C.raw_draw(w, s) for s in range(50)]
    assert not any(C.raw_draw(SimpleNamespace(cfg={"constraint_raw_share": 0.0}), s) for s in seeds)
    assert all(C.raw_draw(SimpleNamespace(cfg={"constraint_raw_share": 1.0}), s) for s in seeds)
    assert C.raw_draw(SimpleNamespace(cfg={}), 1) in (True, False)                # default RAW_SHARE


def test_floor_ok_uses_floor_drive_threshold():
    c = _cg(_Wall(9.0), [[0.0, 0.0, 0.5]])
    fl = {"xy": [0.0, 0.0], "yaw_deg": 0.0, "lo": [-0.3, -0.2, 0.0], "hi": [0.3, 0.2, 1.0]}
    poly = C.cart_poly(fl)
    # robot box front 0.382 m ahead of its centre: centre at x = -(0.3 + 0.382 + gap)
    near = (-(0.3 + 0.382 + rules.FLOOR_OBJ_DRIVE_CLEAR_M - 0.01), 0.0, 0.0)
    far = (-(0.3 + 0.382 + rules.FLOOR_OBJ_DRIVE_CLEAR_M + 0.01), 0.0, 0.0)
    assert not c.floor_ok(near, [poly]) and c.floor_ok(far, [poly])
    assert c.n["floor_rej"] == 1
    assert c.floor_ok(near, [])


def test_turn_ok_sweeps_the_arm_through_the_turn():
    # a hand 0.6 m ahead / 0.5 m right of the base; wall 0.75 m ahead: turning left swings it to x 0.78 (hit),
    # turning right moves it away
    c = _cg(_Wall(0.75), [[0.6, -0.5, 0.8]])
    a = (0.0, 0.0, 0.0)
    assert not c.turn_ok(a, (0.05, 0.0, math.radians(90.0)))
    assert c.turn_ok(a, (0.05, 0.0, math.radians(-90.0)))
    assert c.n["turn_rej"] == 1 and c.n["turn_ok"] == 1
    # far apart: a navigation leg, not a turn in place - left to the plan check
    assert c.turn_ok(a, (C.TURN_NEAR_M + 0.01, 0.0, math.radians(90.0)))
    # the second end has room: the turn may happen there (turn_last)
    assert c.turn_ok(a, (-0.25, 0.0, math.radians(90.0)))
    # cached
    n = len(c._turn)
    c.turn_ok(a, (0.05, 0.0, math.radians(90.0)))
    assert len(c._turn) == n


def test_on_by_default_and_sampler_flag():
    assert S5.PLAN_DEFAULTS["constraint_gen"] is True
    assert 0.0 < S5.PLAN_DEFAULTS["constraint_raw_share"] < 0.5
    S = SimpleNamespace(w=SimpleNamespace(irm_map=lambda: object()))
    assert C.of_sampler(S) is None                                     # Sampler without cg_on (off / raw draw)
    S.cg_on = True
    S.w.irm_map = lambda: None
    assert C.of_sampler(S) is None                                     # no IRM: nothing to constrain with
