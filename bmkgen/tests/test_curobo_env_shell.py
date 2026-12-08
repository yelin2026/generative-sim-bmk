"""bmkgen/curobo_s5_env.py pieces that need only numpy (the cuRobo / pxr parts run in the cuRobo venv)"""
import numpy as np

from bmkgen import curobo_s5_env as CE


def test_occ_shell_single_voxel_is_a_closed_outward_cube():
    occ = np.zeros((1, 1, 1), bool)
    occ[0, 0, 0] = True
    V, F = CE.occ_shell(occ, [0.0, 0.0, 0.0], 0.1)
    assert F.shape == (12, 3)
    T = V[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    c = T.mean(1) - 0.05                      # face centre relative to the cube centre
    assert np.all((n * c).sum(1) > 0)         # every normal points out


def test_occ_shell_two_voxels_share_no_inner_face():
    occ = np.ones((2, 1, 1), bool)
    V, F = CE.occ_shell(occ, [0.0, 0.0, 0.0], 0.1)
    assert F.shape == (20, 3)                 # 10 outer faces x 2 triangles


def test_voxel_shell_of_a_triangle_covers_it():
    V = np.array([[0, 0, 0.5], [0.3, 0, 0.5], [0, 0.3, 0.5]], float)
    Vs, Fs = CE.voxel_shell(V, np.array([[0, 1, 2]]), 0.05)
    assert len(Fs) > 0
    lo, hi = Vs.min(0), Vs.max(0)
    assert np.all(lo <= V.min(0) + 1e-6) and np.all(hi >= V.max(0) - 1e-6)
