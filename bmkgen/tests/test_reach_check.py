"""reach_check / kin planner model: pinned-body reach, the batched pose tracker, and the host replica of
primitives.expand on hand-made G2 plans (K02 orange grasp is plannable, a far object is not)."""
from pathlib import Path

import numpy as np
import pytest

from bmkgen import kin
from bmkgen import sitecfg

G2_URDF = Path(sitecfg.path("genie_sim")) / ("source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/"
                                             "G2_crsB_90D/G2_crsB_90D.urdf")   # site paths.genie_sim
needs_g2 = pytest.mark.skipif(not G2_URDF.exists(), reason="genie_sim G2 URDF not on this machine")
INIT = {"body_state": [-0.6981123166979405, 1.3523379066598955, -0.6, 0, 0],
        "init_arm": [2.328, -1.647, -2.401, -2.299, -0.222, -0.801, 0.001,
                     -2.328, -1.447, 1.601, -2.299, 0.222, -0.801, -0.001]}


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


def body():
    return {f"idx0{k}_body_joint{k}": v for k, v in enumerate(INIT["body_state"], 1)}


@needs_g2
def test_fixed_body_is_stricter(card):
    """searching the waist reaches a low far point the planner's pinned waist cannot (root cause of the s5 / expand
    disagreement); a counter-height point in front stays reachable with the pinned body"""
    p_low = (0.85, -0.20, 0.45)
    assert kin.reachable(card, "right", p_low, "top")[0]
    assert not kin.reachable(card, "right", p_low, "top", fixed=body())[0]
    assert kin.reachable(card, "right", (0.55, -0.10, 0.85), "top", fixed=body())[0]


@needs_g2
def test_pose_tracker_roundtrip(card):
    a = kin.arm_ik_from_card(card, "right")
    T = kin.PoseTracker(a.chain, a.arm_joints, body(), keepout=[("arm_r_link4", 1, None, -0.17)])
    rng = np.random.default_rng(1)
    lo, hi = T.lo[T.arm_idx], T.hi[T.arm_idx]
    Qt = T.full(rng.uniform(lo + 0.3, hi - 0.3, (16, 7)))
    F = T.fk(Qt)
    Q0 = Qt.copy()
    Q0[:, T.arm_idx] += rng.uniform(-0.1, 0.1, (16, 7))
    Q, conv = T.solve(F[:, :3, 3], F[:, :3, :3], Q0)
    assert conv.all()
    assert np.abs(T.fk(Q)[:, :3, 3] - F[:, :3, 3]).max() < 1e-3
    assert np.allclose(Q[:, ~T.active], Qt[:, ~T.active])             # body stays pinned
    q_edge = Qt[:1].copy()
    q_edge[0, T.arm_idx[0]] = T.hi[T.arm_idx[0]] - 0.01                # inside the URDF limit, inside the margin
    assert not T.ok(q_edge)[0]


def _pick_place_plan(obj_xy, z=0.8455, place_xy=(0.50, -0.15)):
    """navigate, grasp, lift, navigate, place, release - stance at the origin facing +x (planner frame = world)"""
    grasp = {"pos": [0, 0, 0], "approach": [0, 0, -1], "closing": [0, 1, 0], "kind": "top"}
    return {"task_id": "t", "layout": "L0", "template": "pick_place", "arm": "right", "ik_cfg": "G2_crsB_90d",
            "init_state": dict(INIT, head_state=[0, 0, 0.35], init_hand=[0, 0]), "start": [-2.0, 0.0, 0.0],
            "steps": [{"op": "navigate", "site": "src", "path": [[0.0, 0.0, 0.0]]},
                      {"op": "grasp", "obj": "Orange", "asset_id": "orange", "xyz": [obj_xy[0], obj_xy[1], z], "yaw": 0.0,
                       "size": [0.074, 0.074, 0.064], "bottom_offset": 0.032, "center_z": z, "round": True,
                       "grasps": [grasp]},
                      {"op": "lift", "dz": 0.10, "carry": [-0.20, 0.0, 0.25]},
                      {"op": "navigate", "site": "dst", "path": [[0.0, 0.0, 0.0]]},
                      {"op": "place", "obj": "orange", "target": [place_xy[0], place_xy[1], z - 0.032 - 0.005],
                       "bottom_offset": 0.032, "release_dz": 0.005, "drop": 0.15, "above": 0.06},
                      {"op": "release", "retreat": 0.10}]}


@needs_g2
def test_host_planner_k02_orange(card):
    """K02 G2 orange: 0.54 m ahead, 0.10 m right, counter height (plannable by expand); 1.3 m ahead is not"""
    from bmkgen import reach_check
    hp = reach_check.HostPlanner(card, "right", INIT["body_state"], INIT["init_arm"])
    r = reach_check.host_check(card, _pick_place_plan((0.54, -0.10)), hp)
    assert r["ok"], r
    r = reach_check.host_check(card, _pick_place_plan((1.30, -0.10)), hp)
    assert not r["ok"] and r["kind"] == "ik" and "no IK branch" in r["error"]


@needs_g2
def test_host_planner_unsupported(card):
    from bmkgen import reach_check
    plan = _pick_place_plan((0.54, -0.10))
    plan["steps"].insert(0, {"op": "wave"})                         # primitive expand does not know
    r = reach_check.host_check(card, plan)
    assert not r["ok"] and r["kind"] == "unsupported"
    assert reach_check.host_check(card, {"error": "build_plan ValueError: x"})["kind"] == "build"


def test_s5_rejected_seeds(tmp_path, monkeypatch):
    """layouts rejected downstream (repair.rejected_layouts, by name) map once to the seed of that layout file and
    stay skipped across s5 reruns even after the names are reassigned"""
    import json
    from types import SimpleNamespace
    from bmkgen import repair
    from bmkgen.stages import s5_layout as S5
    art = tmp_path / "artifacts"
    (art / "s5_layout" / "t1").mkdir(parents=True)
    (art / "s5_layout" / "t1" / "L2.json").write_text(json.dumps({"seed": 1234}))
    rej = {"t1": {"L2": {"stage": "s8_oracle", "kind": "ik_failed", "round": 1}}}
    monkeypatch.setattr(repair, "rejected_layouts", lambda ctx: rej)
    ctx = SimpleNamespace(art=art)
    assert S5.rejected_seeds(ctx, art / "s5_layout") == {"t1": {"1234": "s8_oracle:ik_failed"}}
    (art / "s5_layout" / "t1" / "L2.json").write_text(json.dumps({"seed": 999}))     # next run: L2 is another layout
    assert S5.rejected_seeds(ctx, art / "s5_layout") == {"t1": {"1234": "s8_oracle:ik_failed"}}


def _cloth_in_plan(g_xy, k_xy, top=0.80, rim=0.90):
    """primitives.cloth_step("cloth_carry") shape: right hand pinches the cloth at g_xy, drops it into a basket at k_xy"""
    plan = _pick_place_plan((0.54, -0.10))
    g, zc, rel = [g_xy[0], g_xy[1], top + 0.01], rim + 0.15, rim + 0.05
    R = lambda p: {"right": [float(v) for v in p]}  # noqa: E731
    ph = [{"name": "hover", "pts": R(g[:2] + [g[2] + 0.08])}, {"name": "descend", "pts": R(g), "grip": "closed"},
          {"name": "lift", "pts": R(g[:2] + [zc])}, {"name": "carry", "pts": R(list(k_xy) + [zc])},
          {"name": "lower", "pts": R(list(k_xy) + [rel]), "grip": "closed"},
          {"name": "settle", "pts": R(list(k_xy) + [rel]), "grip": "open"}, {"name": "retreat", "pts": R(list(k_xy) + [rel + 0.12])}]
    plan["steps"] = [plan["steps"][0], {"op": "cloth", "mode": "in", "obj": "cloth", "hands": ["right"], "phases": ph,
                                        "table_z": top}]
    return plan


@needs_g2
def test_host_planner_cloth_in(card):
    """12-14: a cloth step with its own phases (cloth_carry in / cover) is host-checked like the fold, no longer
    "unsupported" (which s5 keeps, leaving the decision to the slow genie verify: 13.5 h of devbox rounds on dt_cloth_in).
    Agreement with genie expand on 43 dt_cloth_in layouts: 0 false rejects, 15 of 22 genie rejects caught on the host."""
    from bmkgen import reach_check
    hp = reach_check.HostPlanner(card, "right", INIT["body_state"], INIT["init_arm"])
    r = reach_check.host_check(card, _cloth_in_plan((0.50, -0.20), (0.50, 0.05)), hp)
    assert r["ok"], r
    r = reach_check.host_check(card, _cloth_in_plan((1.30, -0.20), (0.50, 0.05)), hp)
    assert not r["ok"] and r["kind"] == "ik" and r["error"].startswith("cloth in:"), r
