"""kin.py: FK against an analytic chain, IK round trips and the G2 reach smoke checks (orange grasp of the
hand-made K02 G2 BMK, counter height in front of the robot)."""
from pathlib import Path

import numpy as np
import pytest

from bmkgen import kin
from bmkgen import sitecfg

G2_URDF = Path(sitecfg.path("genie_sim")) / ("source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/"
                                             "G2_crsB_90D/G2_crsB_90D.urdf")   # site paths.genie_sim
needs_g2 = pytest.mark.skipif(not G2_URDF.exists(), reason="genie_sim G2 URDF not on this machine")

PLANAR = """<robot name="planar">
 <link name="base"/><link name="l1"/><link name="l2"/><link name="tip"/>
 <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/><origin xyz="0 0 0.1" rpy="0 0 0"/>
  <axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
 <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="0.5 0 0" rpy="0 0 0"/>
  <axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
 <joint name="fix" type="fixed"><parent link="l2"/><child link="tip"/><origin xyz="0.3 0 0" rpy="0 0 1.5707963"/></joint>
</robot>"""


def test_planar_fk_ik(tmp_path):
    f = tmp_path / "p.urdf"
    f.write_text(PLANAR)
    ch = kin.URDF(f).chain("base", "tip")
    assert ch.names == ["j1", "j2"]
    a, b = 0.4, -0.9
    T = ch.fk({"j1": a, "j2": b})
    exp = [0.5 * np.cos(a) + 0.3 * np.cos(a + b), 0.5 * np.sin(a) + 0.3 * np.sin(a + b), 0.1]
    assert np.allclose(T[:3, 3], exp, atol=1e-9)
    assert np.isclose(np.arctan2(T[1, 0], T[0, 0]), a + b + np.pi / 2, atol=1e-6)
    q, pe, _ = ch.ik(T, q0={"j1": 0.0, "j2": -0.3}, mode="pos")
    assert pe < 1e-3
    assert np.allclose(ch.fk(q)[:3, 3], exp, atol=1e-3)


def test_link_transform_any_pair(tmp_path):
    f = tmp_path / "p.urdf"
    f.write_text(PLANAR)
    u = kin.URDF(f)
    q = {"j1": 0.3, "j2": 0.2}
    T = u.link_transform("l1", "tip", q)
    assert np.allclose(np.linalg.inv(u.link_transform("base", "l1", q)) @ u.link_transform("base", "tip", q), T)


@pytest.fixture(scope="module")
def g2():
    from bmkgen.stages import s3_robot
    u = kin.URDF(G2_URDF)
    prof = s3_robot._g2_profile(None, u)
    arms = {a["name"]: kin.arm_ik_from_spec(str(G2_URDF), a, a["ik"], urdf=u) for a in prof["arms"]}
    return u, prof, arms


@needs_g2
def test_g2_chain_and_ik_roundtrip(g2):
    u, prof, arms = g2
    ch = arms["right"].chain
    assert ch.n == 12 and ch.names[:5] == [f"idx0{k}_body_joint{k}" for k in range(1, 6)]
    rng = np.random.default_rng(3)
    q_t = ch.vec(prof["arms"][1]["tuck"]).copy()
    q_t[5:] += rng.uniform(-0.3, 0.3, 7)
    T = ch.fk(q_t)
    q, pe, re = ch.ik(T, q0=prof["arms"][1]["tuck"], joints=ch.names[5:], mode="pose")
    assert pe < 2e-3 and np.degrees(re) < 1.0
    assert np.allclose(ch.fk(q)[:3, 3], T[:3, 3], atol=2e-3)


@needs_g2
@pytest.mark.parametrize("z", [0.8455, 0.8055])        # as planned in orange_ik (base z = world z) / with base height 0.04
def test_g2_orange_grasp_reachable(g2, z):
    """K02 G2: orange 0.53 m ahead, 0.10 m right of the stance; grasp 1 cm further, pad -0.024; pre-grasp +0.12;
    carry pose = grasp + (-0.20, 0, +0.25) (README_move_orange.md)"""
    _, _, arms = g2
    g = np.array([0.54, -0.10, z])
    pts = np.array([g, g + [0, 0, 0.12], g + [-0.20, 0, 0.25], g + [0.02, 0, 0]])
    r = kin.solve_points(arms["right"], pts, "top")
    assert r["ok"].all(), (r["pos_err"], np.degrees(r["rot_err"]))
    elbow = [arms["right"].chain.eval_constraints(q, arms["right"].constraints)["elbow_out"] for q in r["q"]]
    assert max(elbow) <= -0.17 + 1e-3


@needs_g2
def test_g2_counter_height_and_limits(g2):
    _, _, arms = g2
    zc = 0.85 - 0.04
    for side, y in (("right", -0.2), ("left", 0.2)):
        pts = np.array([[x, y, zc] for x in (0.4, 0.5, 0.6, 0.7)])
        assert kin.solve_points(arms[side], pts, "top")["ok"].all()
    far = kin.solve_points(arms["right"], np.array([[2.5, 0.0, 0.8], [0.6, -0.2, 3.0]]), "top")
    assert not far["ok"].any()


@needs_g2
def test_reachable_from_card(g2):
    from bmkgen.schema import ArmChain, RobotCard
    _, prof, _ = g2
    card = RobotCard(robot_id="g2", usd="", urdf=str(G2_URDF))
    for a in prof["arms"]:
        card.arms.append(ArmChain(a["name"], a["base_link"], a["joints"], a["ee_link"], a["ee_offset"], a["tuck"]))
        card.reach[a["name"]] = {"ik": a["ik"]}
    card = RobotCard.from_dict(card.to_dict())           # json round trip like the stage output
    ok, res = kin.reachable(card, "right", (0.55, -0.15, 0.81), "side")
    assert ok and res < 0.02
    ok, _ = kin.reachable(card, "left", (0.0, 1.5, 0.8), "top")
    assert not ok
