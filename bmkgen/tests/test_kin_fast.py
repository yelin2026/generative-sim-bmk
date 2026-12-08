"""kin_fast (bmkgen/ik_kernel.cu) against the numpy Chain.solve_batch: the same feasibility verdict on every random
target, the same joints wherever the solve converged. The CUDA build is only tested with BMKGEN_IK_TEST_CUDA=1
(the workstation GPU is shared: day-time test runs must not open a context)."""
import os

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from bmkgen import kin, kin_fast
from bmkgen.tests.test_kin import G2_URDF, PLANAR, needs_g2

needs_cpu = pytest.mark.skipif(kin_fast._lib("cpu") is None, reason="no C++ compiler for the IK kernel")
KINDS = ["cpu"] + (["cuda"] if os.environ.get("BMKGEN_IK_TEST_CUDA") == "1" else [])


@pytest.fixture
def numpy_backend():
    old = kin_fast.backend()
    kin_fast.set_backend("numpy")
    yield
    kin_fast.set_backend(old)


def _compare(ch, p, R, Q0, act, lo, hi, mode, P, kind, q_rest=None):
    ref = kin.Chain.solve_batch(ch, p, R, Q0, act, lo, hi, mode, (), q_rest, P)       # numpy (backend numpy)
    Q, pe, re, vi, _ = kin_fast.solve(ch, p, R, Q0, act, lo, hi, mode, q_rest, P, kind=kind)
    tol = lambda e, r: (e <= P.pos_tol) & (r <= np.radians(P.rot_tol_deg))
    ok_ref, ok = tol(ref[1], ref[2]), tol(pe, re)
    assert np.array_equal(ok, ok_ref)
    conv = ref[1] <= P.done_pos
    assert np.abs(Q - ref[0])[conv].max(initial=0) < 1e-6
    assert np.abs(pe - ref[1])[conv].max(initial=0) < 1e-8
    assert not vi.any()
    return ok_ref.mean()


@needs_cpu
@pytest.mark.parametrize("kind", KINDS)
def test_planar_pos(tmp_path, numpy_backend, kind):
    f = tmp_path / "p.urdf"
    f.write_text(PLANAR)
    ch = kin.URDF(f).chain("base", "tip")
    rng = np.random.default_rng(0)
    N = 200
    Qt = rng.uniform(-2.5, 2.5, (N, 2))
    p = ch.fk_batch(Qt)[:, :3, 3]
    act, lo, hi = ch._active(None, None, 0.05)
    rate = _compare(ch, p, None, rng.uniform(-2.5, 2.5, (N, 2)), act, lo, hi, "pos", kin.IKParams(), kind)
    assert rate > 0.7


@pytest.fixture(scope="module")
def g2_tracker():
    from bmkgen.stages import s3_robot
    u = kin.URDF(G2_URDF)
    prof = s3_robot._g2_profile(None, u)
    a = next(kin.arm_ik_from_spec(str(G2_URDF), x, x["ik"], urdf=u) for x in prof["arms"] if x["name"].lower()[0] == "r")
    body = {n: v for n, v in zip(sorted(n for n in a.chain.names if "body_joint" in n), [0.3, -0.6, 0.3, 0.0, 0.0])}
    return a, kin.PoseTracker(a.chain, a.arm_joints, body, keepout=[("arm_r_link4", 1, None, -0.17)])


def _targets(T, rng, N, kind):
    a = T.arm_idx
    Qt = np.repeat(T.fixed[None], N, 0)
    Qt[:, a] = rng.uniform(T.lo[a], T.hi[a], (N, a.size))
    F = T.ch.fk_batch(Qt)
    p, R = F[:, :3, 3].copy(), F[:, :3, :3].copy()
    if kind == "near":                       # marching: warm start ~2 cm / 2 deg away
        Q0 = Qt
        p = p + rng.normal(0, 0.012, p.shape)
        R = (Rotation.from_rotvec(rng.normal(0, 0.03, (N, 3))) * Rotation.from_matrix(R)).as_matrix()
    else:                                    # branches: random seeds; "bad": out of reach
        Q0 = np.repeat(T.fixed[None], N, 0)
        Q0[:, a] = rng.uniform(T.lo[a], T.hi[a], (N, a.size))
        if kind == "bad":
            p = p + np.array([2.0, 0.0, 0.0])
    return p, R, Q0


@needs_g2
@needs_cpu
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("work", ["far", "near", "bad"])
def test_g2_pose_tracker_params(g2_tracker, numpy_backend, kind, work):
    """HostPlanner's IK (PoseTracker: pose mode, waist pinned, 200 iterations) and the reach IK (axis mode, null-space
    pull, body joints searched)"""
    a, T = g2_tracker
    rng = np.random.default_rng(7)
    p, R, Q0 = _targets(T, rng, 400, work)
    _compare(T.ch, p, R, Q0, T.active, T.lo, T.hi, "pose", T.P, kind)
    act, lo, hi = a.active_limits()
    _compare(T.ch, p, R[:, :, 2], np.clip(Q0, lo, hi), act, lo, hi, "axis", a.params, kind, q_rest=a.chain.vec(a.rest))


@needs_g2
@needs_cpu
def test_switch_and_fallbacks(g2_tracker, numpy_backend):
    a, T = g2_tracker
    rng = np.random.default_rng(3)
    p, R, Q0 = _targets(T, rng, 50, "far")
    assert kin_fast.solve(T.ch, p, R, Q0, T.active, T.lo, T.hi, "pose", None, T.P) is None        # backend numpy
    base = T.ch.solve_batch(p, R, Q0, T.active, T.lo, T.hi, "pose", (), None, T.P)
    kin_fast.set_backend("cpu")
    fast = T.ch.solve_batch(p, R, Q0, T.active, T.lo, T.hi, "pose", (), None, T.P)
    ok = lambda r: (r[1] <= T.pos_tol) & (r[2] <= T.rot_tol)
    assert np.array_equal(ok(base), ok(fast))
    # constraints stay on numpy: identical arrays
    act, lo, hi = a.active_limits()
    args = (p, R[:, :, 2], np.clip(Q0, lo, hi), act, lo, hi, "axis", a.constraints, a.chain.vec(a.rest), a.params)
    assert a.constraints
    r1 = T.ch.solve_batch(*args)
    kin_fast.set_backend("numpy")
    r2 = T.ch.solve_batch(*args)
    assert all(np.array_equal(x, y) for x, y in zip(r1, r2))
    with pytest.raises(ValueError):
        kin_fast.set_backend("gpu")
