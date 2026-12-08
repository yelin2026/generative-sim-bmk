"""layout.plan_precheck: HostPlanner.lazy_precheck rejects a carrying block only when the full host expand fails too
(object + wrist capsule per grasp candidate x carry option is a subset of every branch's carry envelope; the holding
drive check is the same one _rest runs), and the wrist capsule it uses is the one link_points gives after IK"""
import numpy as np
import pytest

from bmkgen import primitives as PR
from bmkgen import reach_check, rules
from bmkgen.tests.test_reach_check import INIT, card, needs_g2  # noqa: F401  (fixture)


def _cloud(pts):
    from scipy.spatial import cKDTree
    sc = PR.SceneCloud.__new__(PR.SceneCloud)
    sc.pts = np.asarray(pts, float)
    sc.tree = cKDTree(sc.pts)
    sc.n_tri = 0
    return sc


def _post(x, y, z0=0.0, z1=1.6, r=0.04):
    """vertical post (world) of radius r at (x, y)"""
    return [[x + r * np.cos(a), y + r * np.sin(a), z] for z in np.arange(z0, z1, 0.02)
            for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]


def _plan(dst_path):
    """navigate to the origin, grasp an orange 0.54 m ahead, lift, drive along dst_path, place, release"""
    z = 0.8455
    grasp = {"pos": [0, 0, 0], "approach": [0, 0, -1], "closing": [0, 1, 0], "kind": "top"}
    end = dst_path[-1]
    tgt = [end[0] + 0.50, end[1] - 0.15, z - 0.032 - 0.005]
    return {"task_id": "t", "layout": "L0", "template": "pick_place", "arm": "right", "ik_cfg": "G2_crsB_90d",
            "init_state": dict(INIT, head_state=[0, 0, 0.35], init_hand=[0, 0]), "start": [-2.0, 0.0, 0.0],
            "steps": [{"op": "navigate", "site": "src", "path": [[0.0, 0.0, 0.0]]},
                      {"op": "grasp", "obj": "Orange", "asset_id": "orange", "xyz": [0.54, -0.10, z], "yaw": 0.0,
                       "size": [0.074, 0.074, 0.064], "bottom_offset": 0.032, "center_z": z, "round": True,
                       "grasps": [grasp]},
                      {"op": "lift", "dz": 0.10, "carry": [-0.20, 0.0, 0.25]},
                      {"op": "navigate", "site": "dst", "path": dst_path},
                      {"op": "place", "obj": "orange", "target": tgt, "bottom_offset": 0.032, "release_dz": 0.005,
                       "drop": 0.15, "above": 0.06},
                      {"op": "release", "retreat": 0.10}]}


@needs_g2
def test_wrist_capsule_is_rigid(card):
    """end_link and the gripper centre sit at fixed offsets in the IK tool frame (what lazy_precheck assumes)"""
    hp = reach_check.HostPlanner(card, "right", INIT["body_state"], INIT["init_arm"])
    gc, el = hp.wrist_offsets()
    assert el is not None
    T = hp.T
    rng = np.random.default_rng(3)
    q = rng.uniform(T.lo[T.arm_idx] + 0.2, T.hi[T.arm_idx] - 0.2, (12, 7))
    F = T.fk(T.full(q))
    L = hp.link_points("right", q)
    assert np.allclose(L[:, -1], F[:, :3, 3] + np.einsum("nij,j->ni", F[:, :3, :3], gc), atol=1e-6)
    assert np.allclose(L[:, -2], F[:, :3, 3] + np.einsum("nij,j->ni", F[:, :3, :3], el), atol=1e-6)


# posts around the carry / drive: free, far, on the carry point, beside the drive, in the base's way
POSTS = [None, (3.0, 3.0), (0.34, -0.10), (0.30, -0.35), (0.10, -0.45), (0.55, -0.40), (-0.05, -0.75), (0.20, -0.25)]


@needs_g2
@pytest.mark.parametrize("post", POSTS)
def test_precheck_rejects_only_failing_blocks(card, post):
    """for every scene: precheck on gives the same ok as precheck off; a precheck rejection is a failure off too"""
    plan = _plan([[0.0, -0.5, 0.0]])
    pts = _post(*post) if post else _post(5.0, 5.0)
    sc = _cloud(pts)
    off = reach_check.HostPlanner(card, "right", INIT["body_state"], INIT["init_arm"], scene=sc)
    on = reach_check.HostPlanner(card, "right", INIT["body_state"], INIT["init_arm"], scene=sc, precheck=True)
    r0 = reach_check.host_check(card, plan, off)
    r1 = reach_check.host_check(card, plan, on)
    assert r0["ok"] == r1["ok"], (post, r0, r1)
    if r1.get("precheck"):
        assert not r0["ok"] and r0["kind"] in ("carry", "drive", "ik", "posture"), (post, r0)
    else:
        assert r0["ok"] == r1["ok"] and r0.get("kind") == r1.get("kind"), (post, r0, r1)


@needs_g2
def test_precheck_cuts_ik(card):
    """a free scene passes the precheck and plans; an obstacle where every carry option puts the orange is rejected
    by the precheck (kind carry, as the full check, without IK)"""
    plan = _plan([[0.0, -0.5, 0.0]])
    hp = reach_check.HostPlanner(card, "right", INIT["body_state"], INIT["init_arm"], scene=_cloud(_post(5.0, 5.0)),
                                 precheck=True)
    assert reach_check.host_check(card, plan, hp)["ok"]
    assert hp.precheck_stats == {"carry": 0, "drive": 0, "pass": 1}
    # a block beside the end of the drive at the carry heights (base_link z 0.85-1.25): every carry option of the
    # orange runs into it while the base and the idle arm pass
    z = PR.BASE_Z_M
    wall = [[x, y, zz] for x in np.arange(0.28, 0.66, 0.02) for y in np.arange(-0.95, -0.62, 0.02)
            for zz in np.arange(0.85 + z, 1.25 + z, 0.02)]
    sc = _cloud(wall)
    hp = reach_check.HostPlanner(card, "right", INIT["body_state"], INIT["init_arm"], scene=sc, precheck=True)
    r = reach_check.host_check(card, plan, hp)
    off = reach_check.host_check(card, plan, reach_check.HostPlanner(card, "right", INIT["body_state"],
                                                                     INIT["init_arm"], scene=sc))
    assert not off["ok"]
    assert not off["ok"] and off["kind"] == "carry"
    assert not r["ok"] and r.get("precheck") and r["kind"] == "carry" and hp.precheck_stats["carry"] == 1, r


def test_plan_precheck_default_off():
    from bmkgen.stages import s5_layout as S5
    assert S5.PLAN_DEFAULTS["plan_precheck"] is False
    assert rules.CARRY_SCENE_CLEAR_M > 0 and rules.DRIVE_SCENE_CLEAR_M > 0
