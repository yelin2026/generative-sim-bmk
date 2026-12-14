"""posture.py: human-like arm posture criteria (torso-frame FK on the G2 URDF), whole-trajectory check, recorded
joints from server_log, and the planner integration (reach_check.HostPlanner kills non-human branches, failure kind
"posture")."""
import json

import numpy as np
import pytest

from bmkgen import posture as PO
from bmkgen import rules

from test_reach_check import G2_URDF, INIT, _pick_place_plan, card, needs_g2  # noqa: F401  (card = fixture)

HOME_R = np.array(INIT["init_arm"][7:14])
HOME_L = np.array(INIT["init_arm"][0:7])


@pytest.fixture(scope="module")
def arms():
    return {sd: PO.Posture(str(G2_URDF), sd, INIT["body_state"], PO.rules_for("g2_crsb_90d")) for sd in ("left", "right")}


def test_rules_for_family():
    assert PO.rules_for("g2_crsb_90d")["torso_link"] == "body_link5"
    assert PO.rules_for("/x/G2_crsB_90D/G2_crsB_90D.urdf") == PO.rules_for("g2")
    assert PO.rules_for("g2", {"cross_m": None})["cross_m"] is None


def test_plan_rules(monkeypatch):
    monkeypatch.setenv("BMKGEN_POSTURE", "1")
    assert PO.plan_rules(False) is None                                # project robot.posture: false
    assert PO.plan_rules(None) == PO.rules_for("g2")
    assert PO.plan_rules({"cross_m": 0.3, "comfort": {}})["cross_m"] == 0.3
    monkeypatch.setenv("BMKGEN_POSTURE", "0")
    assert PO.plan_rules({"cross_m": 0.3}) is None


def test_robot_cfg_posture():
    from types import SimpleNamespace
    from bmkgen import genie_task
    assert "posture" not in genie_task.robot_cfg(SimpleNamespace(robot={}), None)
    assert genie_task.robot_cfg(SimpleNamespace(robot={"posture": False}), None)["posture"] is False


def test_enabled_env(monkeypatch):
    monkeypatch.setenv("BMKGEN_POSTURE", "0")
    assert not PO.enabled()
    monkeypatch.setenv("BMKGEN_POSTURE", "1")
    assert PO.enabled() == rules.POSTURE_CHECK


@needs_g2
def test_home_posture_is_human(arms):
    for sd, q in (("right", HOME_R), ("left", HOME_L)):
        assert arms[sd].violation(q) is None, (sd, arms[sd].margins(q))
        assert arms[sd].soft_penalty(q)[0] < 0.01
    # torso frame: shoulders level, mirrored about the midline
    assert abs(arms["right"].shoulder[1] + arms["left"].shoulder[1]) < 1e-6
    assert arms["right"].shoulder[1] < 0 < arms["left"].shoulder[1]


@needs_g2
def test_margins_match_geometry(arms):
    """every criterion is the geometric quantity it claims, on random arm postures"""
    pa, R = arms["right"], arms["right"].R
    rng = np.random.default_rng(1)
    Q = rng.uniform(pa.lo, pa.hi, (300, 7))
    P = pa.points(Q)
    S, E, W, C = P["shoulder"], P["elbow"], P["wrist"], P["hand"]
    f = pa.margins(Q)
    hu = np.maximum(W[:, 2], C[:, 2]) - S[:, 2]
    assert np.allclose(f["elbow_high"], E[:, 2] - S[:, 2] - R["elbow_up_m"] - np.maximum(0, hu))
    assert np.allclose(f["behind"], R["behind_x_m"] - np.minimum(W[:, 0], C[:, 0]))
    assert np.allclose(f["cross"], C[:, 1] - R["cross_m"])              # right hand: +y is across
    assert np.allclose(f["comfort"], np.abs(Q[:, [2, 4]]).max(axis=1) - 2.9)
    # these criteria fire somewhere on random postures (they are not dead); elbow_high needs an elbow up next to
    # the head with the hand low, over_head a low end point (test_over_head_end_point_exemption)
    for c in ("behind", "cross", "elbow_flip", "comfort"):
        assert (f[c] > 0).any(), c
    assert (pa.margins(Q, ends_up=0.0)["over_head"] > 0).any()
    ok = pa.ok(Q)
    assert np.array_equal(ok, np.all([v <= 0 for v in f.values()], axis=0))


@needs_g2
def test_over_head_end_point_exemption(arms):
    pa = arms["right"]
    rng = np.random.default_rng(2)
    Q = rng.uniform(pa.lo, pa.hi, (400, 7))
    hu = pa.hand_up(Q)
    high = Q[hu > pa.R["head_above_shoulder_m"] + 0.02][:5]
    assert len(high)
    assert np.allclose(pa.margins(high)["over_head"], -pa.R["over_head_slack_m"])   # no ends: the frame is its own end
    assert (pa.margins(high, ends_up=0.0)["over_head"] > 0).all()        # motion ends low: hand over the head = bad
    assert (pa.margins(high, ends_up=1.0)["over_head"] <= 0).all()       # a top-shelf end point allows it


def test_jump_ok():
    R = {"jump_rad": 0.7}
    a = np.zeros((2, 7))
    b = a.copy()
    b[1, 3] = 0.8
    assert PO.jump_ok(a, b, R).tolist() == [True, False]
    assert PO.jump_ok(a, b, {"jump_rad": None}).all()


@needs_g2
def test_check_segments(arms):
    home = np.array(INIT["init_arm"], float)
    good = [home + np.r_[np.zeros(7), np.linspace(0, 0.3, 7)] * k / 10 for k in range(11)]
    res = PO.check_segments([{"name": "approach", "traj": good}], arms)
    assert res["ok"], res
    assert res["n_frames"] == 11                                        # the left arm holds still: not checked
    flip = [list(good[-1]), list(good[-1] + np.r_[np.zeros(7), [0, 0, 1.0, 0, 0, 0, 0]])]
    res = PO.check_segments([{"name": "approach", "traj": good}, {"name": "descend", "traj": flip}], arms)
    assert not res["ok"] and res["violations"]["jump"]["seg"] == "descend"
    assert "jump" not in PO.check_segments([{"name": "a", "traj": good}, {"name": "d", "traj": flip}], arms,
                                           jump=False)["violations"]
    behind = home.copy()
    behind[7:14] = [-2.3, 0.2, 1.6, -0.7, 0.0, 0.0, 0.0]
    m = arms["right"].margins(behind[7:14])
    if m["behind"][0] > 0:                                              # posture puts the hand behind the back
        r = PO.check_segments([{"name": "transit", "traj": [home, behind]}], arms)
        assert not r["ok"] and "behind" in r["violations"]


def test_recorded_segments(tmp_path):
    f = tmp_path / "server_log.jsonl"
    ev = [{"event": "plan"}, {"event": "episode", "idx": 1},
          {"event": "step", "i": 0, "kind": "drive"},
          {"event": "step", "i": 1, "kind": "jt", "name": "approach", "q": [0.0] * 14},
          {"event": "step", "i": 1, "kind": "jt", "name": "approach", "q": [0.1] * 14},
          {"event": "step", "i": 2, "kind": "jt", "name": "descend", "q": [0.2] * 14},
          {"event": "step", "i": 3, "kind": "jt", "name": "lift", "jerr": 0.1},           # old log line: no q
          {"event": "episode", "idx": 2},
          {"event": "step", "i": 1, "kind": "jt", "name": "approach", "q": [9.0] * 14}]
    f.write_text("\n".join(json.dumps(e) for e in ev) + "\n")
    segs = PO.recorded_segments(f)
    assert [s["name"] for s in segs] == ["approach", "descend"]
    assert len(segs[0]["traj"]) == 2 and segs[1]["traj"][0][0] == 0.2


@needs_g2
def test_host_planner_posture(card, monkeypatch):  # noqa: F811
    """the K02 orange stays plannable with the filter on and its grasp / pre-grasp postures pass; an orange beside
    and behind the right shoulder is plannable only with a non-human reach -> kind "posture" """
    from bmkgen import reach_check
    monkeypatch.setenv("BMKGEN_POSTURE", "1")
    # the straight / hover approach only: the rrt rescue (bmkgen/jrrt.py) finds a human-posture path to this orange
    # (test_host_rrt_rescue_human_path)
    monkeypatch.setenv("BMKGEN_APPROACH_RRT", "0")
    hp = reach_check.HostPlanner(card, "right", INIT["body_state"], INIT["init_arm"])
    r = reach_check.host_check(card, _pick_place_plan((0.54, -0.10)), hp)
    assert r["ok"], r
    assert hp.posture("right").violation(hp.home[None]) is None
    r = reach_check.host_check(card, _pick_place_plan((0.20, -0.55)), hp)
    assert not r["ok"] and r["kind"] == "posture", r
    plan_off = dict(_pick_place_plan((0.20, -0.55)), posture=False)    # project robot.posture: false
    assert reach_check.host_check(card, plan_off, hp)["ok"]
    assert not reach_check.host_check(card, _pick_place_plan((0.20, -0.55)), hp)["ok"]   # rules back for the next plan
    monkeypatch.setenv("BMKGEN_POSTURE", "0")
    hp0 = reach_check.HostPlanner(card, "right", INIT["body_state"], INIT["init_arm"])
    assert reach_check.host_check(card, _pick_place_plan((0.20, -0.55)), hp0)["ok"]


@needs_g2
def test_host_rrt_rescue_human_path(card, monkeypatch):  # noqa: F811
    """the orange beside / behind the right shoulder: no straight / hover approach keeps a human posture, the rrt
    rescue (bmkgen/jrrt.py, every frame held to the posture rules) finds one"""
    from bmkgen import reach_check
    monkeypatch.setenv("BMKGEN_POSTURE", "1")
    plan = _pick_place_plan((0.20, -0.55))
    monkeypatch.setenv("BMKGEN_APPROACH_RRT", "0")
    hp = reach_check.HostPlanner(card, "right", INIT["body_state"], INIT["init_arm"])
    assert reach_check.host_check(card, plan, hp)["kind"] == "posture"
    monkeypatch.setenv("BMKGEN_APPROACH_RRT", "1")
    hp = reach_check.HostPlanner(card, "right", INIT["body_state"], INIT["init_arm"])
    assert reach_check.host_check(card, plan, hp)["ok"]
    assert getattr(hp, "_rrt_n", 0) >= 1


@needs_g2
def test_branch_cost_prefers_human(card, arms):  # noqa: F811
    """posture_cost: the soft penalty grows with the elbow above the shoulder and with the hand behind / across"""
    from bmkgen import reach_check
    hp = reach_check.HostPlanner(card, "right", INIT["body_state"], INIT["init_arm"])
    pa = arms["right"]
    rng = np.random.default_rng(3)
    Q = rng.uniform(pa.lo, pa.hi, (200, 7))
    pen = pa.soft_penalty(Q)
    assert np.allclose(hp.posture_cost(Q), rules.POSTURE_BRANCH_W * pen)
    bad = ~pa.ok(Q)
    assert pen[bad].mean() > pen[~bad].mean()
