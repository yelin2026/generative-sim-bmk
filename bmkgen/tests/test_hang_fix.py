"""executor hang fix math (primitives.hang_hole_shift): object swinging about the pinch axis in the hand"""
import numpy as np
from scipy.spatial.transform import Rotation as R

from bmkgen import primitives as PR


def _pose(G, g, swing_deg, pivot_g, p_local, o_R_local):
    """object pose (body point p, R) for gripper (G, g) with the object swung about the gripper's y axis through
    pivot_g (gripper frame); p_local / o_R_local = body point / rotation in the gripper frame before the swing"""
    S = R.from_euler("y", swing_deg, degrees=True)
    p_g = pivot_g + S.apply(p_local - pivot_g)
    return g + G.apply(p_g), G * S * o_R_local


def test_no_motion_no_shift():
    G, g = R.from_euler("z", 30, degrees=True), np.array([0.5, -0.2, 1.0])
    p, oR = _pose(G, g, 0, np.zeros(3), np.array([-0.06, 0, -0.01]), R.identity())
    hole_b = g + G.apply([-0.02, 0, -0.005])
    d, rot = PR.hang_hole_shift((p, oR, g, G), (p, oR, g, G), hole_b)
    assert np.allclose(d, 0, atol=1e-9) and rot < 1e-6


def test_swing_about_pinch_and_hand_moved():
    G0, g0 = R.from_euler("z", 30, degrees=True), np.array([0.5, -0.2, 1.0])
    pivot, p_loc, hole_loc = np.zeros(3), np.array([-0.06, 0, -0.01]), np.array([-0.019, 0, -0.005])
    p0, R0 = _pose(G0, g0, 0, pivot, p_loc, R.identity())
    # hand carried elsewhere and turned; the object swung 40 deg about the closing (y) axis on the way
    G1, g1 = R.from_euler("zx", [-50, 10], degrees=True), np.array([0.2, 0.4, 1.1])
    p1, R1 = _pose(G1, g1, 40, pivot, p_loc, R.identity())
    d, rot = PR.hang_hole_shift((p0, R0, g0, G0), (p1, R1, g1, G1), g0 + G0.apply(hole_loc))
    want = R.from_euler("y", 40, degrees=True).apply(hole_loc) - hole_loc
    assert abs(rot - 40) < 1e-6
    assert np.allclose(d, want, atol=1e-9)
    assert abs(np.linalg.norm(d) - 2 * np.linalg.norm(hole_loc) * np.sin(np.radians(20))) < 1e-9
