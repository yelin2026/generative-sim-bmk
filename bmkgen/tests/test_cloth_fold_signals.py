"""the fold signals ported from BEHAVIOR-1K (OmniGibson object_states/folded.py).

Its FoldedLevel judges a fold on three signals: projected area, the projection's diagonal, and smoothness
(the share of faces within 45 deg of flat). We had area and corner distance; what we had no signal for was
smoothness, and that is the one a crumpled towel cannot fake.
"""
import math

import numpy as np
import pytest

from bmkgen import cloth


def _flat(nx=33, ny=25, sx=0.32, sy=0.24):
    pts, _tris, _uv, nx_, ny_ = cloth.grid(sx, sy, sx / (nx - 1))
    return np.asarray(pts, float), nx_, ny_


def test_grid_dims_recovers_the_node_grid():
    P, nx, ny = _flat()
    assert cloth.grid_dims(len(P), [0.16, 0.12]) == (nx, ny)
    assert cloth.grid_dims(3, [0.16, 0.12]) is None          # not a grid: the caller leaves the signal out


def test_a_flat_towel_is_smooth_and_a_crumpled_one_is_not():
    P, nx, ny = _flat()
    assert cloth.rough_frac(P, nx, ny) == pytest.approx(0.0, abs=1e-6)
    ball = P + np.random.default_rng(0).normal(0, 0.03, P.shape)   # same nodes, no shape
    assert cloth.rough_frac(ball, nx, ny) > cloth.ROUGH_MAX


def test_the_crumple_a_towel_can_hide_from_area_and_corners():
    """a ball passes the area test we already had - this is why the port was worth it"""
    P, nx, ny = _flat()
    rng = np.random.default_rng(1)
    ball = P * 0.25 + rng.normal(0, 0.02, P.shape)           # squeezed into a quarter of the footprint
    assert cloth.cells(ball) / max(1, cloth.cells(P)) <= cloth.AREA_MAX      # ... area says folded
    assert cloth.rough_frac(ball, nx, ny) > cloth.ROUGH_MAX                  # ... roughness says otherwise


def test_folding_in_half_halves_the_area_and_shortens_the_diagonal():
    P, nx, ny = _flat()
    d0 = cloth.hull_diag(P)
    half = P.copy()                                          # fold the +x half back over the -x half
    m = half[:, 0] > 0
    half[m, 0] = -half[m, 0]
    half[m, 2] += 0.002
    assert cloth.cells(half) / max(1, cloth.cells(P)) <= cloth.AREA_MAX
    assert cloth.hull_diag(half) / d0 <= cloth.DIAG_MAX
    assert cloth.rough_frac(half, nx, ny) <= cloth.ROUGH_MAX   # the crease is a few faces, not the whole sheet


def test_the_fold_signals_are_goal_le_like_every_other_cloth_signal():
    """a missing signal reads 1.0 and never passes, so smoothness enters as its complement, cloth.rough"""
    P, _nx, _ny = _flat()
    sig = cloth.Signals({"mode": "fold", "center": [0.0, 0.0], "yaw_deg": 0.0, "half": [0.16, 0.12]})
    out = sig.compute(P, {}, pinned=0)
    assert out["cloth.area"] == pytest.approx(1.0, abs=0.05)
    assert out["cloth.diag"] == pytest.approx(1.0, abs=1e-6)
    assert out["cloth.rough"] == pytest.approx(0.0, abs=1e-6)
    assert "cloth.smooth" not in out
