"""robots other than the G2 (capability level kinematic): footprint, reach zone and IRM guard come from the robot card,
the G2 keeps its constants exactly"""
import types

from bmkgen import irm, nav, rules
from bmkgen.schema import ArmChain, RobotCard
from bmkgen.stages import s5_layout as S5

G2_ARM = [f"idx0{k}_body_joint{k}" for k in range(1, 6)] + [f"idx2{k}_arm_l_joint{k}" for k in range(1, 8)]


def _card(root="/World/Robot", radius=0.25, xmax=0.76, joints=None):
    c = RobotCard(robot_id="r", usd="", root_prim=root, footprint_radius_m=radius)
    c.arms = [ArmChain("left", "base_link", joints or [f"arm_l_joint{k}" for k in range(1, 7)], "ee", [], {})]
    c.reach = {"left": {"summary": {"top": {"counter_slice_x_range": [0.0, 0.48]},
                                     "side": {"counter_slice_x_range": [0.0, xmax]}}}}
    return c


def test_g2_keeps_its_constants():
    g2 = _card(root="/genie", radius=0.49, xmax=1.2, joints=G2_ARM)
    assert nav.footprint_from_card(g2) is nav.G2
    G2Z = (S5.ZONE_R, rules.STANCE_TO_EDGE_M, S5.ZONE_ANG_DEG)
    assert S5.reach_zone(g2) == G2Z and S5.reach_zone(None) == G2Z
    assert irm.supported(g2.arms[0])


def test_other_robot_from_its_card():
    c = _card()
    fp = nav.footprint_from_card(c)
    assert (fp.front, fp.back, fp.half_width) == (0.25, 0.25, 0.25)
    zone, stance, ang = S5.reach_zone(c, fp)                                   # top-grasp reach 0.48 m
    lo = 0.25 + rules.ROBOT_START_CLEARANCE_M
    assert zone == (round(lo + 0.05, 3), round(0.95 * 0.48, 3)) and stance == (round(lo, 3), round(0.95 * 0.48 - 0.10, 3))
    assert ang == S5.ZONE_ANG_OTHER_DEG
    z2, s2, _ = S5.reach_zone(_card(xmax=0.3), fp)                                  # short arm: ranges never inverted
    assert z2[1] >= z2[0] + 0.05 and s2[1] >= s2[0]
    assert not irm.supported(c.arms[0])
    c.spec_sheet = {"footprint_m": [0.6, 0.4]}
    assert nav.footprint_from_card(c).half_width == 0.2                         # a measured footprint wins


def test_g1_profile_reaches_a_counter():
    from bmkgen import kin
    from bmkgen.robots import g1 as G1
    from bmkgen.schema import ArmChain
    u = kin.URDF(str(G1.URDF))
    prof = G1.profile(u)
    assert [a["joints"][:3] for a in prof["arms"]] == [G1.WAIST, G1.WAIST] and all(len(a["joints"]) == 10 for a in prof["arms"])
    c = RobotCard(robot_id="g1_dex1", usd="", urdf=str(G1.URDF), base_height_m=G1.PELVIS_Z)
    for a in prof["arms"]:
        c.arms.append(ArmChain(a["name"], a["base_link"], a["joints"], a["ee_link"], a["ee_offset"], a["tuck"]))
        c.reach[a["name"]] = {"ik": a["ik"]}
    counter = 0.86 - G1.PELVIS_Z                       # a 0.86 m counter in the pelvis frame
    assert kin.reachable(c, "right", [0.40, -0.18, counter], "top")[0]
    assert kin.reachable(c, "left", [0.40, 0.18, counter], "side")[0]
    assert not kin.reachable(c, "right", [0.75, -0.18, counter], "top")[0]      # G1 arm: no 0.75 m reach (G2: 1.2 m)


def test_side_grasps_need_pad_clearance():
    from bmkgen.schema import Grasp
    from bmkgen.stages.s1_annotate import pad_floor_ok
    pinch = Grasp(pos=(0.0, 0.0, 0.009), approach=(0.0, 1.0, 0.0), closing=(1.0, 0.0, 0.0), width_m=0.018, kind="pinch", score=1.0)
    top = Grasp(pos=(0.0, 0.0, 0.009), approach=(0.0, 0.0, -1.0), closing=(1.0, 0.0, 0.0), width_m=0.018, kind="top", score=1.0)
    assert not pad_floor_ok(pinch, 0.0, 0.0284)          # flat pen lying on the table: Dex1 pads 14 mm below the grasp point
    assert pad_floor_ok(top, 0.0, 0.0284)
    tall = Grasp(pos=(0.0, 0.0, 0.02), approach=(0.0, 1.0, 0.0), closing=(1.0, 0.0, 0.0), width_m=0.04, kind="pinch", score=1.0)
    assert pad_floor_ok(tall, 0.0, 0.0284)


def test_top_grasp_needs_height_on_a_table():
    from bmkgen.schema import Grasp
    from bmkgen.stages.s1_annotate import top_height_ok
    top = Grasp(pos=(0.0, 0.0, 0.0), approach=(0.0, 0.0, -1.0), closing=(1.0, 0.0, 0.0), width_m=0.018, kind="top", score=1.0)
    assert not top_height_ok(top, -0.0055, 0.0055, 0.0025)     # 11 mm keycap
    assert top_height_ok(top, -0.01, 0.01, 0.0025)             # 20 mm pen
