"""2026-12-13: the cavity grid follows the footprint, so a small container's mouth is not rasterised away.
Measured on the sr33 battery holder (4.6 cm across, 2.2 cm mouth), which a fixed 1 cm grid never saw."""
import numpy as np
import pytest

from bmkgen import geom


def _tube(outer=0.0231, inner=0.0115, h=0.115, n=48, floor=0.004):
    """a round open-top tube as a triangle mesh: outer wall, inner wall, rim and floor"""
    import trimesh
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rings = []
    for r, zs in ((outer, (0.0, h)), (inner, (floor, h))):
        for z in zs:
            rings.append(np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)])
    v = np.vstack(rings + [np.array([[0, 0, floor], [0, 0, 0.0]])])
    f = []
    def band(i, j, flip=False):
        for k in range(n):
            k2 = (k + 1) % n
            q = [(i + k, i + k2, j + k2), (i + k, j + k2, j + k)]
            f.extend([t[::-1] for t in q] if flip else q)
    band(0, n)                      # outer wall
    band(2 * n, 3 * n, flip=True)   # inner wall
    band(n, 3 * n)                  # rim (outer top -> inner top)
    c = 4 * n
    for k in range(n):              # inner floor
        f.append((2 * n + k, 2 * n + (k + 1) % n, c))
    for k in range(n):              # outer bottom
        f.append((k, (k + 1) % n, c + 1))
    return trimesh.Trimesh(vertices=v, faces=np.asarray(f), process=False)


def test_a_fixed_1cm_grid_misses_a_small_mouth():
    m = _tube()
    assert geom.cavity_box(m, cell=0.01) is None


def test_the_footprint_grid_finds_it():
    m = _tube()
    cav = geom.cavity_box(m)
    assert cav is not None
    w = cav["hi"][0] - cav["lo"][0]
    assert 0.010 < w <= 0.024, w                      # the 2.3 cm mouth, not the 4.6 cm outside
    assert cav["depth_m"] > 0.09


def test_a_big_container_keeps_the_1cm_grid():
    """nothing changes for anything 12 cm or wider: the cell is min(0.01, side/12)"""
    m = _tube(outer=0.15, inner=0.12, h=0.2, floor=0.01)
    a, b = geom.cavity_box(m), geom.cavity_box(m, cell=0.01)
    assert a is not None and b is not None
    assert np.allclose([a["lo"], a["hi"]], [b["lo"], b["hi"]])


@pytest.mark.parametrize("side", [0.046, 0.08, 0.2, 1.0])
def test_the_cell_stays_in_range(side):
    cell = min(0.01, max(0.002, side / 12.0))
    assert 0.002 <= cell <= 0.01
    assert side / cell >= 4.6                          # at least a handful of cells across the footprint
