"""robots/g1_reach.py: the s5 copy of the runner arm IK matches evaluate_sim_bmk tools/g1/arm_ik (when a checkout with
it and pxr are present), and the plan check accepts a cola-sized object in front of the right hand and rejects one
out of reach."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from bmkgen.robots import g1 as G1
from bmkgen.robots import g1_reach as R


def _plan(obj_xyz, place_xyz, stance=(0.0, 0.0, 0.0)):
    side = {"kind": "pinch", "pos": [0, 0, 0], "approach": [1, 0, 0], "closing": [0, 1, 0], "width_m": 0.066, "score": 1}
    return {"obj": "cola", "obj_prim": "/World/Objects/cola", "size_m": [0.066, 0.066, 0.12], "bottom_offset_m": 0.06,
            "grasps": [side], "sites": [{"key": "grasp", "stance": list(stance)},
                                        {"key": "place", "stance": list(stance), "xyz": list(place_xyz)}]}


def test_rotvec_matches_scipy():
    rng = np.random.default_rng(0)
    for _ in range(50):
        rv = rng.normal(size=3)
        rv *= rng.uniform(0, 3.0) / np.linalg.norm(rv)
        assert np.allclose(R._rotvec(Rot.from_rotvec(rv).as_matrix()), rv, atol=1e-6)


def test_jacobian_matches_finite_difference():
    kin = R.ArmKin.from_json()
    rng = np.random.default_rng(1)
    q = {j: float(rng.uniform(-0.6, 0.6)) for j in kin.jp}
    T, J = kin.fk_jac("right", q, 0.35)
    for k, jn in enumerate(R.arm_joints("right")):
        dq = dict(q)
        dq[jn] += 1e-6
        T2 = kin.fk("right", dq)
        assert np.allclose(J[:3, k], (T2[:3, 3] - T[:3, 3]) / 1e-6, atol=1e-4)
        assert np.allclose(J[3:, k], R._rotvec(T2[:3, :3] @ T[:3, :3].T) / 1e-6 * 0.35, atol=1e-4)


def _runner_kin():
    code = os.environ.get("EVAL_CODE", str(Path.home() / "codes/evaluate_sim_bmk_bmkgen"))
    usd = os.environ.get("G1_USD", str(Path.home() / "codes/genie_sim_assets/robot/unitree_g1/g1-29dof_wholebody_dex1/"
                                                        "g1_29dof_with_dex1_rev_1_0.usd"))
    if not (Path(code) / "tools/g1/arm_ik.py").exists() or not Path(usd).exists():
        pytest.skip("no evaluate_sim_bmk checkout with tools/g1/arm_ik.py or no G1 USD")
    pxr = pytest.importorskip("pxr")
    sys.path.insert(0, code)
    try:
        from tools.g1.arm_ik import ArmKin
    finally:
        sys.path.remove(code)
    st = pxr.Usd.Stage.Open(usd)
    return ArmKin(st, str(st.GetDefaultPrim().GetPath()))


def test_parity_with_runner_arm_ik():
    rk, kin = _runner_kin(), R.ArmKin.from_json()
    rng = np.random.default_rng(2)
    for _ in range(10):
        q = {j: float(rng.uniform(-0.8, 0.8)) for j in rk.jp}
        assert np.abs(rk.fk("right", q) - kin.fk("right", q)).max() < 1e-6
        T = rk.fk("right", {j: float(rng.uniform(-0.8, 0.8)) for j in rk.jp})
        T[:3, 3] += rng.normal(0, 0.05, 3)
        q0 = {j: 0.0 for j in rk.jp}
        q0["right_elbow_joint"] = 0.6
        a, b = rk.ik("right", T, q0, iters=60, max_step=0.6), kin.ik("right", T, q0, iters=60, max_step=0.6)
        assert abs((a[1] + a[2] / 300) - (b[1] + b[2] / 300)) < 1e-3


def test_check_reachable_and_not():
    kin = R.ArmKin.from_json()
    z = 0.80                                    # counter-height object centre, pelvis at G1.PELVIS_Z
    ok = R.check(kin, _plan([0.38, -0.22, z], [0.38, -0.12, z]), R.planar_T(0.38, -0.22, 0, z), G1.PELVIS_Z)
    assert ok["ok"], ok
    far = R.check(kin, _plan([0.85, -0.22, z], [0.38, -0.12, z]), R.planar_T(0.85, -0.22, 0, z), G1.PELVIS_Z)
    assert not far["ok"] and far["kind"] == "grasp_reach", far
    bad_place = R.check(kin, _plan([0.38, -0.22, z], [0.9, 0.3, z]), R.planar_T(0.38, -0.22, 0, z), G1.PELVIS_Z)
    assert not bad_place["ok"] and bad_place["kind"] == "place_reach", bad_place
