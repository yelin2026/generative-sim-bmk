from bmkgen.schema import AssetMeta, Grasp, Layout, Placement, RobotCard, ArmChain, Gripper


def test_roundtrip(tmp_path):
    a = AssetMeta(asset_id="orange", src="x.usd", usd="y.usda", grasps=[Grasp((0, 0, 0), (0, 0, -1), (1, 0, 0), 0.074)])
    p = a.save(tmp_path / "a.json")
    b = AssetMeta.load(p)
    assert b.grasps[0].width_m == 0.074
    r = RobotCard(robot_id="g1", usd="g1.usd", arms=[ArmChain("right", "pelvis", ["j1"], "palm", [1.0] * 16)],
                  grippers={"right": Gripper("parallel", ["f"], 0.1)})
    r2 = RobotCard.load(r.save(tmp_path / "r.json"))
    assert r2.grippers["right"].max_width_m == 0.1 and r2.arms[0].ee_link == "palm"
    L = Layout("t", "L0", (0, 0), 0, [Placement("/World/Objects/o", "orange", (1, 2, 3), 0)])
    assert Layout.load(L.save(tmp_path / "l.json")).placements[0].xyz == [1, 2, 3]
