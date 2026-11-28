"""gpu_reach: margin URDF / capsule spheres, the host fallback (no torch in the main .venv), and - when cuRobo and a GPU
are present (the curobo venv) - cuRobo IK against the planner's PoseTracker on FK-generated poses."""
import math
from pathlib import Path

import numpy as np
import pytest

from bmkgen import gpu_reach, kin
from bmkgen import sitecfg

G2_URDF = Path(sitecfg.path("genie_sim")) / ("source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/"
                                             "G2_crsB_90D/G2_crsB_90D.urdf")   # site paths.genie_sim
needs_g2 = pytest.mark.skipif(not G2_URDF.exists(), reason="genie_sim G2 URDF not on this machine")
needs_curobo = pytest.mark.skipif(not gpu_reach.available(), reason="cuRobo / torch / GPU not available")
INIT = {"body_state": [-0.6981123166979405, 1.3523379066598955, -0.6, 0, 0],
        "init_arm": [2.326, -1.633, -1.51, -2.298, -0.147, -0.802, -0.16,
                     -2.328, -1.447, 1.601, -2.299, 0.222, -0.801, -0.001]}
RC = {"arm": "right", "init_state": INIT}


@pytest.fixture(scope="module")
def card():
    from bmkgen.schema import ArmChain, RobotCard
    from bmkgen.stages import s3_robot
    u = kin.URDF(G2_URDF)
    prof = s3_robot._g2_profile(None, u)
    c = RobotCard(robot_id="g2", usd="", urdf=str(G2_URDF))
    for a in prof["arms"]:
        c.arms.append(ArmChain(a["name"], a["base_link"], a["joints"], a["ee_link"], a["ee_offset"], a["tuck"]))
        c.reach[a["name"]] = {"ik": a["ik"]}
    return RobotCard.from_dict(c.to_dict())


@needs_g2
def test_margin_urdf(tmp_path):
    """genie's joint 6 limit (+-1.0123, URDF = HardIKFKSolver limits) shrunk by the planner's 0.05 margin"""
    j = "idx66_arm_r_joint6"
    f = gpu_reach.margin_urdf(str(G2_URDF), [j], 0.05, tmp_path)
    u = kin.URDF(f)
    assert abs(u.joints[j].hi - (1.0123 - 0.05)) < 1e-9 and abs(u.joints[j].lo + (1.0123 - 0.05)) < 1e-9
    assert abs(u.joints["idx65_arm_r_joint5"].hi - 3.0718) < 1e-9          # other joints untouched
    assert "package://" not in f.read_text()
    assert gpu_reach.margin_urdf(str(G2_URDF), [j], 0.05, tmp_path) == f    # cached by content


@needs_g2
def test_chain_spheres():
    u = kin.URDF(G2_URDF)
    sp, _ = gpu_reach.chain_spheres(u, "base_link", "gripper_r_center_link", "arm_r_link1", 0.055)
    assert list(sp)[0] == "arm_r_link1" and "arm_r_end_link" in sp
    assert all(s["radius"] == 0.055 for v in sp.values() for s in v)
    n = sum(len(v) for v in sp.values())
    assert 20 < n < 80


def _fk_poses(T, n, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = T.lo[T.arm_idx] + 0.15, T.hi[T.arm_idx] - 0.15
    Q = T.full(rng.uniform(lo, hi, (4 * n, 7)))
    Q = Q[T.ok(Q)][:n]
    F = T.fk(Q)
    return F[:, :3, 3], F[:, :3, :3]


@needs_g2
def test_host_fallback_solves_fk_poses(card):
    gr = gpu_reach.GpuReach(card, RC, force_host=True, log=lambda *_: None)
    assert gr.backend == "host"
    P, R = _fk_poses(gr.T, 40)
    r = gr.solve(P, R)
    assert r["ok"].mean() >= 0.9
    F = gr.T.fk(gr.T.full(r["q"][r["ok"]]))
    assert np.abs(F[:, :3, 3] - P[r["ok"]]).max() < 2e-3
    assert gr.T.ok(gr.T.full(r["q"][r["ok"]])).all()
    assert (r["j6"][r["ok"]] >= 0).all()


@needs_g2
def test_host_grasp_block_k02(card):
    """K02 orange (0.54 m ahead, 0.10 m right, counter height) passes the block prefilter, 1.3 m ahead does not"""
    gr = gpu_reach.GpuReach(card, RC, force_host=True, log=lambda *_: None)
    step = {"op": "grasp", "obj": "Orange", "xyz": [0.54, -0.10, 0.8455], "yaw": 0.0, "size": [0.074, 0.074, 0.064],
            "bottom_offset": 0.032, "round": True,
            "grasps": [{"pos": [0, 0, 0], "approach": [0, 0, -1], "closing": [0, 1, 0], "kind": "top"}]}
    assert gr.grasp_block(step, [0.0, 0.0, 0.0])["ok"]
    far = dict(step, xyz=[1.30, -0.10, 0.8455])
    r = gr.grasp_block(far, [0.0, 0.0, 0.0])
    assert not r["ok"] and r["n_branches"] == 0


@needs_g2
@needs_curobo
def test_curobo_matches_tracker(card, tmp_path):
    """cuRobo (margin URDF, locked body) solves FK poses of valid planner configurations; its solutions pass the
    planner's PoseTracker.ok and hit the pose within 2 mm; unreachable poses stay unreachable"""
    gr = gpu_reach.GpuReach(card, RC, cache_dir=tmp_path, log=lambda *_: None)
    assert gr.backend == "curobo"
    P, R = _fk_poses(gr.T, 200, seed=3)
    r = gr.solve(P, R)
    assert r["ok"].mean() >= 0.95
    Qf = gr.T.full(r["q"][r["ok"]])
    assert gr.T.ok(Qf).all()
    assert np.abs(gr.T.fk(Qf)[:, :3, 3] - P[r["ok"]]).max() < 2e-3
    far = P + [1.5, 0, 0]
    assert not gr.solve(far, R)["ok"].any()
    Q, alive, j6 = gr.march(r["q"][:20], P[:20], P[:20] + [0, 0, 0.04], R[:20], r["ok"][:20])
    assert alive.mean() >= 0.5 and np.isfinite(j6[alive]).all()
