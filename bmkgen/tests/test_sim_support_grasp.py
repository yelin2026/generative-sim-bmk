"""layout check against the simulator's colliders (bmkgen/sim_support.py host side) and collider-aware grasps (s1)"""
import numpy as np

from bmkgen import sim_support as SS
from bmkgen.schema import Grasp
from bmkgen.stages.s1_annotate import boxes_mesh, grasp_on_colliders


def _cells(dz, n=100, nz=1.0):
    return [[i * 0.02, 0.0, dz, nz, 0] for i in range(n)]


def test_uniform_offset_is_shifted():
    cells = _cells(0.031)                              # the home_b kitchen cabinet: 3.1 cm above its mesh everywhere
    assert abs(SS.surface_shift(cells) - 0.031) < 1e-6
    assert SS.unsupported(cells, 0.02, 0.031) is None   # after the shift every cell supports
    assert SS.unsupported(cells, 0.02) is not None      # without it every cell is cut


def test_buried_sloped_and_holes_are_cut():
    buried = _cells(0.08)                              # ray started inside the collider (convex hull over the shelf)
    assert SS.surface_shift(buried) == 0.0 and SS.unsupported(buried, 0.02).area > 0
    sloped = _cells(0.0, nz=0.9)                       # chair hull: seat joined to the backrest
    assert all(SS.bad_cell(c) for c in sloped)
    mixed = _cells(0.0, 60) + [[5.0, 0.0, None, None, 0]] * 40   # holes
    assert SS.surface_shift(mixed) == 0.0
    assert sum(SS.bad_cell(c) for c in mixed) == 40
    assert not SS.bad_cell([0, 0, 0.3, 1.0, 1])         # a dynamic scene object: left to s2


def test_apply_shifts():
    class S:
        def __init__(self, n, z):
            self.name, self.top_z = n, z
    meta = type("M", (), {"surfaces": [S("counter", 0.849), S("table", 0.757)]})()
    extra = {"surfaces": {"counter": {"top_z": 0.849, "plane": [0.0, 0.0, 0.849]}, "table": {"top_z": 0.757}}}
    r = {"surfaces": {"counter": _cells(0.031), "table": _cells(0.002)}}
    sh = SS.apply_shifts(r, meta, extra)
    assert sh == {"counter": 0.031, "table": 0.0}
    assert abs(meta.surfaces[0].top_z - 0.88) < 1e-6 and meta.surfaces[1].top_z == 0.757
    assert abs(extra["surfaces"]["counter"]["plane"][2] - 0.88) < 1e-6 and r["shift"] == sh


def _box(center, size):
    M = np.eye(4)
    M[0, 0], M[1, 1], M[2, 2] = size
    M[3, :3] = center
    return M


def test_grasp_on_colliders():
    wall = _box([0.0, 0.0, 0.05], [0.015, 0.12, 0.1])     # a 1.5 cm wall of a cavity box collider
    g_wall = Grasp(pos=(0.0, 0.0, 0.08), approach=(0, 0, -1), closing=(1, 0, 0), width_m=0.015, kind="top",
                   score=1.0, source="code")
    g_handle = Grasp(pos=(-0.06, 0.0, 0.08), approach=(0, 0, -1), closing=(0, 1, 0), width_m=0.017, kind="top",
                     score=1.0, source="code")              # in the air next to the wall (handle without collider)
    g_along = Grasp(pos=(0.0, 0.0, 0.08), approach=(0, 0, -1), closing=(0, 1, 0), width_m=0.017, kind="top",
                    score=1.0, source="code")               # along the wall: 12 cm of collider between the fingers
    assert grasp_on_colliders(g_wall, [wall])
    assert not grasp_on_colliders(g_handle, [wall])
    assert not grasp_on_colliders(g_along, [wall])
    assert len(boxes_mesh([wall]).faces) == 12
