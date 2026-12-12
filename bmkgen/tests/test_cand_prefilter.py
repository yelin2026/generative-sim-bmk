"""layout.cand_prefilter / fit_retries (s5_layout): the candidate pre-filter keeps exactly the surfaces an articulated
object can stand on at some (stance, inset), and the in-draw local resample finds such a placement when the first
draw misses one. Both are geometry only, so the tests need no scene, robot card or planner."""
import math

import numpy as np
import pytest
from shapely.geometry import Polygon

from bmkgen.stages import s5_layout as S5


class _A:
    """the AssetInfo fields _art_pose / _art_fits read"""

    def __init__(self, w, d, h=0.3, aid="mw"):
        self.id = aid
        self.lo = np.array([-w / 2, -d / 2, 0.0])
        self.hi = np.array([w / 2, d / 2, h])
        self.front = np.array([0.0, -1.0])


class _S:
    def __init__(self, name):
        self.name = name


def _stance(edge_xy, yaw):
    return {"edge_xy": np.asarray(edge_xy, float), "xy": np.asarray(edge_xy, float), "yaw": yaw}


class _W:
    """the three World members fit_surfaces calls"""

    def __init__(self, regions, stances):
        self._regions, self._st, self._fitc = regions, stances, {}
        self.cfg = {}

    def stances(self, s):
        return self._st.get(s.name, [])

    def free_region(self, s, removed=()):
        return self._regions[s.name]

    fit_surfaces = S5.World.fit_surfaces


def test_art_pose_places_the_front_face_inset_back_from_the_edge():
    """the door face sits `inset` behind the edge and faces the stance"""
    a = _A(0.5, 0.35)
    q = _stance((0.0, 0.0), math.pi / 2)          # robot looks +y, so the edge normal is -y
    c, yaw, n = S5._art_pose(q, a.front, a, 0.10)
    assert np.allclose(n, [0.0, -1.0], atol=1e-9)
    assert c[1] == pytest.approx(0.35 / 2 + 0.10)  # half depth + inset, inward (+y)
    front_w = S5._rot(yaw) @ a.front
    assert np.allclose(front_w, n, atol=1e-9)      # the door faces out, towards the robot


def test_fit_surfaces_drops_a_surface_too_shallow_for_the_object():
    """a 0.35 m deep microwave fits the 0.60 m counter at some inset and never the 0.20 m one"""
    a = _A(0.5, 0.35)
    deep = Polygon([(-1, 0), (1, 0), (1, 0.60), (-1, 0.60)])
    shallow = Polygon([(-1, 0), (1, 0), (1, 0.20), (-1, 0.20)])
    s_deep, s_shallow = _S("deep"), _S("shallow")
    q = [_stance((0.0, 0.0), math.pi / 2)]
    w = _W({"deep": deep, "shallow": shallow}, {"deep": q, "shallow": q})
    keep = w.fit_surfaces(a, [s_deep, s_shallow], a.front)
    assert [s.name for s in keep] == ["deep"]


def test_fit_surfaces_drops_a_surface_without_a_stance():
    a = _A(0.3, 0.3)
    big = Polygon([(-2, 0), (2, 0), (2, 2), (-2, 2)])
    s = _S("big")
    w = _W({"big": big}, {"big": []})
    assert w.fit_surfaces(a, [s], a.front) == []


def test_fit_surfaces_is_cached_per_asset_and_candidate_set():
    a = _A(0.3, 0.3)
    big = Polygon([(-2, 0), (2, 0), (2, 2), (-2, 2)])
    s = _S("big")
    w = _W({"big": big}, {"big": [_stance((0.0, 0.0), math.pi / 2)]})
    first = w.fit_surfaces(a, [s], a.front)
    w._regions["big"] = Polygon([(0, 0), (0.01, 0), (0.01, 0.01), (0, 0.01)])   # would now fail
    assert w.fit_surfaces(a, [s], a.front) is first                             # cached, not retested


def _fit_share(region, a, q, rng, n=400):
    """share of one-shot inset draws whose placement fits"""
    ok = 0
    for _ in range(n):
        c, yaw, _ = S5._art_pose(q, a.front, a, float(rng.uniform(*S5.ART_INSET_M)))
        ok += bool(S5._art_fits(region, c, yaw, a))
    return ok / n


# a 0.35 m deep object on a 0.50 m deep counter fits only at inset <= ~0.15 of the drawn [0.06, 0.30]
SHALLOW = Polygon([(-1, 0), (1, 0), (1, 0.50), (-1, 0.50)])


def test_one_shot_loses_most_draws_on_a_tight_counter():
    """the failure fit_retries exists for: one inset per layout throws most draws away"""
    a = _A(0.5, 0.35)
    q = _stance((0.0, 0.0), math.pi / 2)
    share = _fit_share(SHALLOW, a, q, np.random.default_rng(1))
    assert 0.2 < share < 0.6


def test_fit_retries_recovers_nearly_every_draw():
    """redrawing the inset up to fit_retries times turns that share into almost every draw"""
    a = _A(0.5, 0.35)
    q = _stance((0.0, 0.0), math.pi / 2)
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(300):
        for _ in range(1 + 8):                      # 1 draw + fit_retries default 8
            ins = float(rng.uniform(*S5.ART_INSET_M))
            c, yaw, _ = S5._art_pose(q, a.front, a, ins)
            if S5._art_fits(SHALLOW, c, yaw, a):
                hits += 1
                break
    assert hits >= 0.95 * 300


def test_fit_retries_zero_is_the_old_one_shot_behaviour():
    """layout.fit_retries: 0 draws once, as before the change"""
    a = _A(0.5, 0.35)
    q = _stance((0.0, 0.0), math.pi / 2)
    rng = np.random.default_rng(3)
    hits = 0
    for _ in range(300):
        for _ in range(1 + 0):
            ins = float(rng.uniform(*S5.ART_INSET_M))
            c, yaw, _ = S5._art_pose(q, a.front, a, ins)
            if S5._art_fits(SHALLOW, c, yaw, a):
                hits += 1
                break
    assert 0.2 * 300 < hits < 0.6 * 300
