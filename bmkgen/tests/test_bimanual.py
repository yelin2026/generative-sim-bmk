"""BIM capability: bimanual box lift (primitives grasp2 / lift2 / place2 / release2, reach_check.HostPlanner.bimanual)
and the G2 footprint the cart start depends on"""
import math
from pathlib import Path

import numpy as np
import pytest

from bmkgen import cap_tasks as C
from bmkgen import nav, rules, sitecfg
from bmkgen import primitives as PR

G2_URDF = Path(sitecfg.path("genie_sim")) / ("source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/"
                                             "G2_crsB_90D/G2_crsB_90D.urdf")   # site paths.genie_sim
needs_g2 = pytest.mark.skipif(not G2_URDF.exists(), reason="genie_sim G2 URDF not on this machine")

# storage bin of cap_teahouse (s1: 5 box colliders, open top)
SIZE = [0.3667, 0.5625, 0.1704]
INNER = {"lo": [-0.163353, -0.25146, -0.076619], "hi": [0.166647, 0.24854, 0.085183]}


def _step(x=0.62, y=0.0, top=0.602, yaw=0.0):
    return {"op": "grasp2", "obj": "StorageBin", "xyz": [x, y, top + SIZE[2] / 2], "yaw": yaw, "size": SIZE,
            "bottom_offset": SIZE[2] / 2, "inner": INNER}


def _block(x=0.62, top=0.602, shift=0.30):
    return [_step(x, top=top), {"op": "lift2", "dz": PR.BIM_LIFT_M},
            {"op": "navigate", "site": "dst", "path": [[0.0, shift, 0.0]]},
            {"op": "place2", "obj": "storage_bin", "target": [x, shift, top], "release_dz": PR.RELEASE_DZ_M},
            {"op": "release2", "retreat": PR.BIM_RETREAT_M}]


def test_g2_footprint_is_the_real_base():
    # 12-01: front / back 0.32 and half width 0.375 had length and width swapped; the cart spawned 5 cm "ahead" overlapped
    # the base by 1.2 cm and the robot shot off spinning at t=0 (bim_cart_push L0 s7)
    (x0, y0, _), (x1, y1, _) = rules.G2_BASE_BOX_M
    assert nav.G2.front == x1 and nav.G2.back == -x0 and nav.G2.half_width == y1
    assert nav.G2.front + nav.G2.back > 2 * nav.G2.half_width          # longer than wide (spec 760 x 640 mm)


def test_wall_pair_left_right_rim():
    walls, along = PR.bim_wall_pair(_step(), [0.0, 0.0, 0.0])
    (pl, nl), (pr, nr) = walls
    assert pl[1] > 0.2 and pr[1] < -0.2                                  # long side (0.56 m) across: walls at y +-0.265
    assert abs(pl[1] - (INNER["hi"][1] + SIZE[1] / 2) / 2) < 1e-6
    assert abs(pl[2] - (0.602 + SIZE[2])) < 1e-6                         # rim = box top
    assert nl[1] > 0.99 and nr[1] < -0.99 and abs(along[0]) > 0.99       # outward normals, walls along x
    # box turned 90 deg: the short walls are now the lateral ones (hands closer together)
    w2, _ = PR.bim_wall_pair(_step(yaw=90.0), [0.0, 0.0, 0.0])
    assert abs(w2[0][0][1] - (INNER["hi"][0] + SIZE[0] / 2) / 2) < 1e-6 and w2[1][0][1] < 0


def test_grip_candidates_fingers_down_closing_across_wall():
    c = PR.bim_grip_candidates(_step(), [1.0, 2.0, 90.0])                # base turned: candidates in its frame
    assert set(c) == {"left", "right"}
    n = len(PR.BIM_TILTS_DEG) * len(PR.BIM_PAD_M) * len(PR.BIM_ALONG_M) * 2
    for side, lst in c.items():
        assert len(lst) == n
        for g, Rc, pre, gw in lst:
            M = Rc.as_matrix()
            assert M[2, 2] < -math.cos(math.radians(max(PR.BIM_TILTS_DEG))) + 1e-9    # fingers down (tilted forward)
            np.testing.assert_allclose(pre - g, -M[:, 2] * PR.BIM_PRE_M, atol=1e-9)    # pre back along the fingers
            np.testing.assert_allclose(PR._yaw_to_base([1.0, 2.0, 90.0], gw), g, atol=1e-9)
    # stance (0,0,0) facing the box: closing axis along base y, left hand left
    c0 = PR.bim_grip_candidates(_step(), [0.0, 0.0, 0.0])
    for side, lst in c0.items():
        for g, Rc, pre, gw in lst:
            assert abs(abs(Rc.as_matrix()[1, 1]) - 1.0) < 1e-9          # closing across the wall (base y)
            assert Rc.as_matrix()[0, 2] >= -1e-9                         # tilt only forward
            assert (g[1] > 0) == (side == "left")
            assert g[2] > 0.602 + SIZE[2] - PR.BASE_Z_M                  # gripper centre above the rim


def test_place_point_follows_the_strafe():
    st0, st1 = [0.0, 0.0, 0.0], [0.0, 0.30, 0.0]
    g, Rc, pre, gw = PR.bim_grip_candidates(_step(), st0)["left"][0]
    place = {"target": [0.62, 0.30, 0.612], "release_dz": 0.005}         # goal support 1 cm higher
    gp = PR.bim_place_point(gw, _step(), place, st1)
    np.testing.assert_allclose(gp, g + [0, 0, 0.010 + 0.005], atol=1e-9)


def test_block_parts_and_unsupported_ops():
    lift, place, st1 = PR.bim_block_parts(_block())
    assert lift == PR.BIM_LIFT_M and place["op"] == "place2" and st1 == [0.0, 0.30, 0.0]
    with pytest.raises(PR.PlanError):
        PR.bim_block_parts([_step(), {"op": "transit", "target": [0, 0, 0]}, {"op": "release2"}])
    with pytest.raises(PR.PlanError):
        PR.bim_block_parts([_step(), {"op": "lift2", "dz": 0.1}, {"op": "release2"}])


def test_box_points_lifted_footprint():
    P = PR.bim_box_points(_step(), [0.0, 0.0, 0.0], lift=0.10)
    assert abs(P[:, 0].min() - (0.62 - SIZE[0] / 2)) < 1e-6 and abs(P[:, 1].max() - SIZE[1] / 2) < 1e-6
    assert abs(P[:, 2].min() - (0.602 + 0.10 - PR.BASE_Z_M)) < 1e-6


def test_template_skills_expand_to_one_block():
    sk = C.CAP_TEMPLATES["bim_box_lift"]["skills"]
    ops = [p for p, _ in PR.expand_skills(sk, {"obj": "storage_bin"})]
    assert ops == ["navigate", "grasp2", "lift2", "navigate", "place2", "release2"]


def test_expand_dispatches_grasp2_block(monkeypatch):
    seen = {}

    def fake(plan, block, stance, q, home, log):
        seen["ops"] = [s["op"] for s in block]
        return [{"kind": "grip", "grip": "open", "n": 1, "both": True}], [0.0, 0.3, 0.0], q

    class _Arm:
        def __init__(self, *a, **k):
            pass
    monkeypatch.setattr(PR, "_plan_bimanual", fake)
    monkeypatch.setattr(PR, "Arm", _Arm)
    plan = {"arm": "right", "ik_cfg": "x", "start": [0.0, 0.0, 0.0], "init_state": {"init_arm": [0.0] * 14, "body_state": [0] * 5},
            "steps": [{"op": "navigate", "site": "src", "path": [[0.0, 0.0, 0.0]]}] + _block()}
    out = PR.expand(plan, log=lambda m: None)
    assert seen["ops"] == ["grasp2", "lift2", "navigate", "place2", "release2"]
    assert out[-1]["kind"] == "grip" and out[0]["kind"] == "drive"


def test_card_needs_both_hands_and_lift():
    from bmkgen.schema import TaskSpec

    class _A:
        category = "storage_bin"
    b = {"obj": "storage_bin", "card_id": "K40"}
    spec = TaskSpec(task_id="t", template="bim_box_lift", name_zh="t", instructions_zh=["x"], instructions_en=["x"],
                    bindings=b, skills=[], capabilities=["BIM"], t_max_s=60.0)
    c = C.card(spec, {"storage_bin": _A()}, C.roles_count("bim_box_lift", b))
    lifted = next(s for s in c["steps"] if s["id"] == "lifted")["expr"]
    hands = {h["holding"]["hand"] for h in lifted["all"][0]["all"]}
    assert hands == {"left", "right"} and lifted["all"][1]["lifted"]["min_cm"] >= 5
    assert "never_lifted" in c["failure_tags"]


@needs_g2
def test_host_planner_bimanual_reach():
    from bmkgen import genie_task, kin, reach_check
    from bmkgen.schema import ArmChain, RobotCard
    from bmkgen.stages import s3_robot
    prof = s3_robot._g2_profile(None, kin.URDF(G2_URDF))           # as test_reach_check's card fixture
    card = RobotCard(robot_id="g2", usd="", urdf=str(G2_URDF))
    for a in prof["arms"]:
        card.arms.append(ArmChain(a["name"], a["base_link"], a["joints"], a["ee_link"], a["ee_offset"], a["tuck"]))
        card.reach[a["name"]] = {"ik": a["ik"]}
    card = RobotCard.from_dict(card.to_dict())
    st = genie_task.G2_DEFAULTS["init_state"]
    hp = reach_check.HostPlanner(card, "right", st["body_state"], st["init_arm"])
    ok = hp.bimanual(_block(x=0.62), [0.0, 0.0, 0.0], hp.home.copy())
    assert ok["ok"], ok
    assert ok["stance"] == [0.0, 0.30, 0.0] and np.allclose(ok["q"], hp.home)
    far = hp.bimanual(_block(x=1.10), [0.0, 0.0, 0.0], hp.home.copy())
    assert not far["ok"] and far["kind"] == "ik"
    # whole plan through run(): approach drive, block
    plan = {"arm": "right", "start": [0.0, 0.0, 0.0], "init_state": st,
            "steps": [{"op": "navigate", "site": "src", "path": [[0.0, 0.0, 0.0]]}] + _block(x=0.62)}
    assert hp.run(plan)["ok"]


@needs_g2
def test_host_planner_bimanual_reach_with_the_seed_library():
    """layout.ik_seed_lib: the block's companion arrays (place point, pre-grasp) have one row per branch row, and a
    branch row is one library seed, not one of BIM_BRANCH_SEEDS - building them by seed count crashed the block"""
    from bmkgen import genie_task, kin, reach_check
    from bmkgen.schema import ArmChain, RobotCard
    from bmkgen.stages import s3_robot
    prof = s3_robot._g2_profile(None, kin.URDF(G2_URDF))
    card = RobotCard(robot_id="g2", usd="", urdf=str(G2_URDF))
    for a in prof["arms"]:
        card.arms.append(ArmChain(a["name"], a["base_link"], a["joints"], a["ee_link"], a["ee_offset"], a["tuck"]))
        card.reach[a["name"]] = {"ik": a["ik"]}
    card = RobotCard.from_dict(card.to_dict())
    st = genie_task.G2_DEFAULTS["init_state"]
    hp = reach_check.HostPlanner(card, "right", st["body_state"], st["init_arm"], seed_lib=96)
    ok = hp.bimanual(_block(x=0.62), [0.0, 0.0, 0.0], hp.home.copy())
    assert ok["ok"], ok
    far = hp.bimanual(_block(x=1.10), [0.0, 0.0, 0.0], hp.home.copy())
    assert not far["ok"] and far["kind"] == "ik"


def test_side_violation_flags_crossing_hands():
    # 12-01 cart s8: the joint-space approaches swung the right gripper to y +0.19 and the left to -0.12 (arms locked)
    class _Arm:
        def __init__(self, side, ys):
            self.side, self.ys = side, ys

        def link_points(self, q):
            y = self.ys[int(q[0])]
            return np.array([[0.1, 0.24, 1.2], [0.0, 0.25, 0.9], [0.2, y, 1.0], [0.25, y, 1.0], [0.4, y, 1.1]])
    traj = [np.array([k] + [0.0] * 13) for k in range(5)]
    assert PR.side_violation(_Arm("left", [0.25, 0.2, 0.1, 0.15, 0.13]), traj) <= 0
    assert PR.side_violation(_Arm("left", [0.25, 0.1, -0.12, 0.1, 0.13]), traj) > 0.1
    assert PR.side_violation(_Arm("right", [-0.27, -0.1, 0.19, -0.1, -0.13]), traj) > 0.2
    assert PR.side_violation(_Arm("right", [-0.27, -0.2, -0.04, -0.1, -0.13]), traj) <= 0


@needs_g2
def test_host_side_ok_rejects_mirrored_posture():
    from bmkgen import genie_task, kin, reach_check
    from bmkgen.schema import ArmChain, RobotCard
    from bmkgen.stages import s3_robot
    prof = s3_robot._g2_profile(None, kin.URDF(G2_URDF))
    card = RobotCard(robot_id="g2", usd="", urdf=str(G2_URDF))
    for a in prof["arms"]:
        card.arms.append(ArmChain(a["name"], a["base_link"], a["joints"], a["ee_link"], a["ee_offset"], a["tuck"]))
        card.reach[a["name"]] = {"ik": a["ik"]}
    card = RobotCard.from_dict(card.to_dict())
    st = genie_task.G2_DEFAULTS["init_state"]
    hp = reach_check.HostPlanner(card, "right", st["body_state"], st["init_arm"])
    _, home = hp.tracker("right")
    assert hp.side_ok("right", home[None], home[None])[0]
    L = hp.link_points("right", home[None])[0]
    assert L[4, 1] < -PR.SIDE_MARGIN_M                                   # start posture: gripper on the right
    # sweep joint 1 (shoulder) far round: the gripper passes in front of the body to the left
    q1 = home.copy()
    q1[0] = home[0] + 2.5
    Lq = hp.link_points("right", q1[None])[0]
    if Lq[4, 1] > 0:
        assert not hp.side_ok("right", home[None], q1[None])[0]


def test_box_intrusion_fingers_over_and_into_the_box():
    # 12-01 box L1: the joint-space approach dipped the right fingers into the box, the hand stalled on the rim
    st = [0.0, 0.0, 0.0]
    top = 0.602 + SIZE[2] - PR.BASE_Z_M

    def links(c, f):                       # shoulder, elbow, wrist, flange, gripper centre
        return [[0.1, -0.24, 1.2], [0.0, -0.28, 0.9], list(np.add(f, [0, 0, 0.05])), f, c]
    above = links([0.62, -0.20, top + PR.FINGER_TIP_M + 0.05], [0.62, -0.20, top + PR.FINGER_TIP_M + 0.15])
    inside = links([0.62, -0.20, top + 0.03], [0.62, -0.20, top + 0.13])        # tips 4.5 cm below the rim
    beside = links([0.62, -0.40, top - 0.02], [0.62, -0.40, top + 0.08])       # out to the side of the box
    d = PR.bim_box_intrusion([above, inside, beside], _step(), st)
    assert d[0] <= 0 and d[1] > 0.03 and d[2] <= 0


def test_executor_drive_yaw_tolerance_per_step():
    src = (Path(__file__).resolve().parents[1] / "oracle_server.py").read_text()
    assert 'w.get("yaw_tol_deg", 2.0)' in src                          # settle steps ask for 0.5 deg
    assert PR.BIM_SETTLE["yaw_tol_deg"] < 2.0 and PR.BIM_SETTLE["tol"] < 0.015


def _cart_mesh(leg_h=0.30):
    """open basket 0.6 x 0.4 x 0.25 (1 cm walls) on four 2 x 2 cm legs leg_h tall"""
    import trimesh
    T = trimesh.transformations.translation_matrix
    L, W, H, t = 0.6, 0.4, 0.25, 0.01
    z0 = leg_h
    parts = [trimesh.creation.box([L, W, t], T([0, 0, z0 + t / 2])),
             trimesh.creation.box([t, W, H], T([-L / 2 + t / 2, 0, z0 + H / 2])), trimesh.creation.box([t, W, H], T([L / 2 - t / 2, 0, z0 + H / 2])),
             trimesh.creation.box([L, t, H], T([0, -W / 2 + t / 2, z0 + H / 2])), trimesh.creation.box([L, t, H], T([0, W / 2 - t / 2, z0 + H / 2]))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(trimesh.creation.box([0.02, 0.02, leg_h], T([sx * (L / 2 - 0.02), sy * (W / 2 - 0.02), leg_h / 2])))
    return trimesh.util.concatenate(parts)


def test_cart_undercarriage_gets_sphere_casters():
    # 12-01 cap cart L1: a base box down to the floor slid flat on the scanned floor and caught on a bump
    from bmkgen import geom
    m = _cart_mesh()
    cav = geom.cavity_box(m)
    assert cav is not None
    boxes = geom.cavity_boxes(m, cav)
    cas = [b for b in boxes if b.get("shape") == "sphere"]
    assert len(cas) == 4
    r = geom.CASTER_RADIUS_M
    assert all(abs(b["center"][2] - r - m.bounds[0][2]) < 0.005 and b["radius"] == r for b in cas)    # on the floor
    base = next(b for b in boxes if b["name"] == "base")
    assert base["center"][2] - base["size"][2] / 2 >= m.bounds[0][2] + 2 * r - 1e-6                  # chassis lifted
    # a basket on a 3 cm foot ring keeps the plain base box
    low = geom.cavity_boxes(_cart_mesh(leg_h=0.03), geom.cavity_box(_cart_mesh(leg_h=0.03)))
    assert not any(b.get("shape") == "sphere" for b in low)


def test_cart_push_follows_the_cart_yaw():
    # 12-01 cap cart L1: pushed from behind the cart turned away ~1 deg per step and pried the fingers off the rim
    r0 = 0.3
    off = PR.follow_yaw_offset(r0 - math.radians(4.0), r0, gain=2.0)      # cart turned 4 deg clockwise vs the base
    assert math.isclose(off, -8.0, abs_tol=1e-9)                         # the base follows (turns clockwise too)
    assert PR.follow_yaw_offset(r0, r0, gain=2.0) == 0.0                 # aligned: no offset (no wind-up)
    assert PR.follow_yaw_offset(r0 + math.radians(30.0), r0, gain=2.0) == PR.CART_FOLLOW_MAX_DEG    # capped
    assert math.isclose(PR.follow_yaw_offset(math.pi - 0.01, -math.pi + 0.01, gain=2.0), -math.degrees(0.02) * 2.0,
                        abs_tol=1e-6)                                    # wraps at +-180 deg
    assert PR.CART_FOLLOW_GAIN == 0.0 and PR.follow_yaw_offset(r0 + 0.1, r0) == 0.0     # off by default (logging only)
    assert PR.CART_PUSH_YAW_TOL_DEG >= 3.0
    src = (Path(__file__).resolve().parents[1] / "oracle_server.py").read_text()
    assert 'w.get("follow")' in src and "follow_yaw_offset" in src


def test_push_leg_faces_along_the_path():
    # 12-01 cap cart L1: the blend profile pushed the cart ~50 deg crabwise; the s5 sweep assumed it faces the path
    from bmkgen import genie_task as G
    xy = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]                      # east 1 m, then north 1 m
    out = G._leg_path(xy, -50.0, [1.0, 1.0, 90.0], mode="push")
    assert out[-1] == [1.0, 1.0, 90.0]
    first = out[0]
    assert abs(first[1]) < 1e-6 and abs(first[2]) < 1e-6               # at 0.3 m along: facing east (look 0.6 m)
    near_corner = min(out, key=lambda w: math.dist(w[:2], (0.7, 0.0)))
    assert 0.0 < near_corner[2] < 90.0                                 # turning before the corner (looks ahead)
    assert abs(G.push_heading(xy)) < 1e-9 and math.isclose(G.push_heading([(0, 0), (0, 0.3), (0.3, 0.3)]), math.atan2(0.3, 0.3))
    assert G.push_heading([(0, 0), (0.01, 0)]) is None


def test_floor_objects_planned_at_settled_height():
    # 12-01: s5 spawns floor objects FLOOR_SPAWN_CLEAR_M up; the cart rim planned at the spawn height made the grips miss
    src = (Path(__file__).resolve().parents[1] / "primitives.py").read_text()
    # 12-05: fixed floor objects (fridge, nightstand) spawn on the scanned floor (genie_task.settle_fixed_floor): no drop
    assert 'if pl.support == "floor" and not fixed:' in src and "FLOOR_SPAWN_CLEAR_M - 0.002" in src


def test_cart_card_uses_the_asset_category():
    # 12-01: the card asked for category "shopping_cart"; the contract instance is "cart" -> s9 compile found nothing
    from bmkgen.schema import TaskSpec

    class _A:
        category = "cart"
    b = {"cart": "shopping_cart", "objs": ["cola"], "card_id": "K10"}
    spec = TaskSpec(task_id="t", template="bim_cart_push", name_zh="t", instructions_zh=["x"], instructions_en=["x"],
                    bindings=b, skills=[], capabilities=["BIM"], t_max_s=60.0)
    c = C.card(spec, {"shopping_cart": _A()}, C.roles_count("bim_cart_push", b))
    assert c["params"]["cart"]["category"] == ["cart"]
