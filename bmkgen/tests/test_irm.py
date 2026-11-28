"""irm: orientation classes, a small map built with the planner's model, inversion to stances (every proposed stance
really reaches the target with the pinned-body PoseTracker), nav-grid filtering and the disk cache."""
import math
from pathlib import Path

import numpy as np
import pytest

from bmkgen import irm, kin
from bmkgen import sitecfg

G2_URDF = Path(sitecfg.path("genie_sim")) / ("source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/"
                                             "G2_crsB_90D/G2_crsB_90D.urdf")   # site paths.genie_sim
needs_g2 = pytest.mark.skipif(not G2_URDF.exists(), reason="genie_sim G2 URDF not on this machine")
INIT = {"body_state": [-0.6981123166979405, 1.3523379066598955, -0.6, 0, 0],
        "init_arm": [2.326, -1.633, -1.51, -2.298, -0.147, -0.802, -0.16,
                     -2.328, -1.447, 1.601, -2.299, 0.222, -0.801, -0.001]}
RC = {"arm": "right", "init_state": INIT}


def test_classes_roundtrip():
    F = irm.class_frames()
    assert F.shape == (irm.N_CLS, 3, 3)
    assert np.allclose(np.einsum("nij,nik->njk", F, F), np.eye(3), atol=1e-9)
    assert (irm.classify(F[:, :, 2], F[:, :, 0]) == np.arange(irm.N_CLS)).all()
    # tilted beyond the tolerance -> no class
    a = np.array([[math.sin(math.radians(45)), 0, -math.cos(math.radians(45))]])
    assert irm.classify(a, [[0, 1.0, 0]])[0] == -1


def test_target_classes_follow_the_base_yaw():
    """a top grasp whose hand x-axis points along world +y is class 'yaw 0' for a base facing +y"""
    tg = irm.Target(xyz=(0, 0, 0.9), frames=[([0, 0, -1.0], [0, 1.0, 0])])
    c = tg.classes_at(np.radians([90.0, 0.0]))
    assert c[0, 0] == 0
    assert c[1, 0] == 2                     # base facing +x: hand x-axis at +90 deg = bin 2 of 8
    side = irm.Target(xyz=(0, 0, 0.9), frames=[([1.0, 0, 0], [0, 0, 1.0])])
    k = side.classes_at(np.radians([0.0]))[0, 0]
    F = irm.class_frames()[k]
    assert np.allclose(F[:, 2], [1, 0, 0], atol=1e-9) and np.allclose(F[:, 0], [0, 0, 1], atol=1e-9)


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


@pytest.fixture(scope="module")
def small(card, tmp_path_factory):
    """a 5 x 5 x 2 cell map around the K02 orange grasp (0.54 m ahead, 0.10 m right, counter height)"""
    mp = pytest.MonkeyPatch()
    mp.setattr(irm, "X_RANGE_M", (0.46, 0.62))
    mp.setattr(irm, "Y_RANGE_M", (-0.18, -0.02))
    mp.setattr(irm, "Z_RANGE_M", (0.80, 0.84))
    mp.setattr(irm, "LIB_SIZE", 20000)
    d = tmp_path_factory.mktemp("irm")
    m = irm.IRM.load_or_build(card, RC, d, procs=1, log=lambda *_: None)
    yield m, d
    mp.undo()


@needs_g2
def test_small_map_matches_the_tracker(card, small):
    """cells marked grasp_ok solve with the pinned-body PoseTracker from scratch (240 random seeds like
    HostPlanner.block); the K02 cell is grasp_ok for a top grasp"""
    m, _ = small
    assert m.d["grasp_ok"].shape == (5, 5, 2, irm.N_CLS)
    assert m.lookup(np.repeat([[0.54, -0.10, 0.82]], 4, 0), [0, 1, 2, 7], "grasp").any()   # TOP_YAWS of a round object
    T = irm.tracker(card, "right", INIT["body_state"])
    F = irm.class_frames()
    ii, jj, kk, cc = np.nonzero(m.d["grasp_ok"])
    pick = np.random.default_rng(0).choice(len(ii), 6, replace=False)
    rng = np.random.default_rng(0)
    for p in pick:
        P = np.array([[m.xs[ii[p]], m.ys[jj[p]], m.zs[kk[p]]]])
        seeds = T.full(rng.uniform(T.lo[T.arm_idx], T.hi[T.arm_idx], (240, 7)))
        Q, conv = T.solve(np.repeat(P, 240, 0), np.repeat(F[cc[p]][None], 240, 0), seeds)
        assert (conv & T.ok(Q)).any(), (P, cc[p])
    assert 0 <= m.score.min() and m.score.max() <= 1.0 + 1e-6


@needs_g2
def test_cache_roundtrip(card, small):
    m, d = small
    files = list(Path(d).glob("irm_*.npz"))
    assert len(files) == 1
    m2 = irm.IRM.load_or_build(card, RC, d, procs=1, log=lambda *_: pytest.fail("rebuilt instead of loading"))
    for k in ("grasp_ok", "place_ok", "j6", "q_carry"):
        assert np.array_equal(m.d[k], m2.d[k])


@needs_g2
def test_stances_reach_the_target(card, small):
    """inversion: every proposed stance puts the target into a grasp_ok cell of a matching class, and the exact
    target (not the cell centre) solves from that stance"""
    m, _ = small
    tg = irm.Target(xyz=(2.0, 1.0, 0.86), frames=[([0, 0, -1.0], [math.cos(a), math.sin(a), 0.0])
                                                  for a in np.radians([0, 45, 90, 135, 180, 225, 270, 315])])
    out = m.stances([tg], k=8)
    assert len(out) == 8
    T = irm.tracker(card, "right", INIT["body_state"])
    F = irm.class_frames()
    rng = np.random.default_rng(1)
    for c in out:
        x, y, yaw = c["stance"]
        th = math.radians(yaw)
        d = np.array(tg.xyz[:2]) - [x, y]
        pb = np.array([[math.cos(th) * d[0] + math.sin(th) * d[1], -math.sin(th) * d[0] + math.cos(th) * d[1],
                        tg.xyz[2] - irm.rules.BASE_LINK_Z_M]])
        assert m.lookup(pb, [c["classes"][0]], "grasp")[0]
        Q, conv = T.solve(np.repeat(pb, 120, 0), np.repeat(F[c["classes"][0]][None], 120, 0),
                          T.full(rng.uniform(T.lo[T.arm_idx], T.hi[T.arm_idx], (120, 7))))
        assert (conv & T.ok(Q)).any(), c
    # NMS: proposals are spread out
    S = np.array([c["stance"] for c in out])
    for i in range(len(S)):
        for j in range(i):
            dy = abs((S[i, 2] - S[j, 2] + 180) % 360 - 180)
            assert np.hypot(*(S[i, :2] - S[j, :2])) >= irm.NMS_XY_M - 1e-9 or dy >= irm.NMS_YAW_DEG - 1e-9


@needs_g2
def test_stances_respect_the_nav_grid(small):
    """a wall through the target's surroundings: no stance footprint may come within ROBOT_START_CLEARANCE_M"""
    from bmkgen import nav
    m, _ = small
    res = 0.05
    nx = ny = 120
    occ = np.zeros((nx, ny), bool)
    floor = np.ones((nx, ny), bool)
    wall = np.array([[1.4, y] for y in np.arange(-1.0, 4.0, 0.02)])       # x = 1.4 line, target at x = 2.0
    for p in wall:
        occ[int((p[0] + 1.0) / res), int((p[1] + 1.0) / res)] = True
    g = nav.NavGrid((-1.0, -1.0), res, occ, floor, wall, 0.0)
    tg = irm.Target(xyz=(2.0, 1.0, 0.86), frames=[([0, 0, -1.0], [1.0, 0, 0]), ([0, 0, -1.0], [0, 1.0, 0])])
    out = m.stances([tg], grid=g, fp=nav.G2, k=10)
    assert out
    for c in out:
        assert g.rect_clearance(c["stance"][:2], math.radians(c["stance"][2]), nav.G2) >= irm.rules.ROBOT_START_CLEARANCE_M
    D = nav.distance_field(g, (3.0, 1.0), 0.37)
    near = m.stances([tg], grid=g, fp=nav.G2, k=3, dfield=D)
    assert all(np.isfinite(c["nav_m"]) for c in near)
