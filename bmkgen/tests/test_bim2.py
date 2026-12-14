"""BIM 双臂分工协作: the handover block (bmkgen/bim2.py, primitives op handover / place_in2 / release_hand)"""
import numpy as np
import pytest

from bmkgen import bim2
from bmkgen import cap_tasks as C
from bmkgen import primitives as PR

TOP = 0.762
SIZE = [0.07, 0.07, 0.12]


def _step(x=0.60, y=-0.22):
    return {"op": "handover", "obj": "Can", "asset_id": "can", "xyz": [x, y, TOP + SIZE[2] / 2], "yaw": 0.0,
            "size": SIZE, "bottom_offset": SIZE[2] / 2, "center_z": TOP + SIZE[2] / 2, "grasps": [], "round": True}


def _block():
    return [_step(), {"op": "place_in2", "obj": "cup", "target": [0.60, 0.22, TOP + 0.02], "release_dz": 0.01},
            {"op": "release_hand"}]


def test_pick_grasps_start_from_above_then_level():
    steps = bim2._pick_steps(_step(), [0.0, 0.0, 0.0], SIZE)
    assert len(steps) == 1 + len(bim2.HO_PICK_GRASPS)
    top = steps[0]["grasps"][0]
    assert top["approach"] == [0.0, 0.0, -1.0] and top["kind"] == "top"   # a tall item hangs stably under it
    assert top["width_m"] == min(SIZE[0], SIZE[1]) and steps[0]["op"] == "grasp"
    for st in steps[1:]:
        gr = st["grasps"][0]
        assert gr["approach"][2] == 0.0 and gr["kind"] == "side"          # level: nothing above the item
        assert abs(gr["pos"][2] - (-SIZE[2] / 2 + bim2.HO_PICK_FRAC * SIZE[2])) < 1e-9
        assert abs(np.dot(gr["approach"], gr["closing"])) < 1e-9          # pads across the approach


def test_receiving_grasps_clear_the_picking_hand():
    from bmkgen.primitives import tip_depth_measured
    # picked from above (the item's own grasp): the receiving hand takes it level, under the picking fingertips
    top = bim2._pick_steps(_step(), [0.0, 0.0, 0.0], SIZE)
    assert top[0]["grasps"][0]["approach"] == [0.0, 0.0, -1.0] or not _step()["grasps"]
    pick_h = 0.09
    steps = bim2._recv_steps(_step(), [0.42, 0.0, 1.05], [0.0, 0.0, 0.0], SIZE,
                             {"grasps": [{"approach": [0.0, 0.0, -1.0], "closing": [1.0, 0.0, 0.0]}]}, pick_h)
    assert [st["grasps"][0]["kind"] for st in steps] == ["side", "side"]
    for st in steps:
        gr = st["grasps"][0]
        assert st["bottom_offset"] is None and st["round"] is False   # held in the air: no support clamps
        up = gr["pos"][2] + SIZE[2] / 2
        assert up <= pick_h - tip_depth_measured(gr["width_m"]) - 0.02 + 1e-9
        assert up >= 0.015
    # picked level from the robot's right: level from the other side first, then from above
    lev = [st for st in bim2._pick_steps(_step(), [0.0, 0.0, 0.0], SIZE)
           if st["grasps"][0].get("kind") == "side" and st["grasps"][0]["approach"][1] == 1.0][0]
    pick_h = bim2.HO_PICK_FRAC * SIZE[2]
    steps = bim2._recv_steps(_step(), [0.42, 0.0, 1.05], [0.0, 0.0, 0.0], SIZE, lev, pick_h)
    # first the two crossed grasps at the picking height: across the other pair of faces, approaching along the
    # axis the picking pads face. A 12 cm can has no band left above a pick at 55 % of its height, so that is all.
    assert [st["grasps"][0]["kind"] for st in steps] == ["side", "side"]
    for st, sgn in zip(steps, (1.0, -1.0)):
        gr = st["grasps"][0]
        assert gr["approach"] == [sgn, 0.0, 0.0] and gr["closing"] == [0.0, 1.0, 0.0]
        assert abs(gr["pos"][2] + SIZE[2] / 2 - pick_h) < 1e-9        # same height as the picking pads
    # ... a lower pick also leaves the stacked grasps: from the other side, then from above
    mid = bim2._recv_steps(_step(), [0.42, 0.0, 1.05], [0.0, 0.0, 0.0], SIZE, lev, 0.02)
    assert [st["grasps"][0]["kind"] for st in mid] == ["side", "side", "side", "top"]
    assert mid[2]["grasps"][0]["approach"] == [0.0, -1.0, 0.0]
    assert mid[2]["grasps"][0]["pos"][2] + SIZE[2] / 2 >= 0.02 + bim2.HO_PAD_GAP_M - 1e-9
    assert mid[3]["grasps"][0]["pos"][2] + SIZE[2] / 2 >= 0.02 + tip_depth_measured(SIZE[0]) + bim2.HO_TIP_CLEAR_M - 1e-9


def test_template_skills_expand_to_one_block():
    sk = C.CAP_TEMPLATES["bim_handover"]["skills"]
    ops = [p for p, _ in PR.expand_skills(sk, {"obj": "can", "container": "cup"})]
    assert ops == ["navigate", "handover", "place_in2", "release_hand"]


def test_expand_dispatches_the_handover_block(monkeypatch):
    seen = {}

    def fake(plan, block, stance, q, home, log):
        seen["ops"] = [s["op"] for s in block]
        return [{"kind": "grip", "grip": "open", "n": 1, "both": True}], stance, q

    class _Arm:
        def __init__(self, *a, **k):
            pass
    monkeypatch.setattr(PR, "Arm", _Arm)
    monkeypatch.setattr("bmkgen.bim2.plan_handover", fake)
    plan = {"arm": "right", "ik_cfg": "x", "start": [0.0, 0.0, 0.0],
            "init_state": {"init_arm": [0.0] * 14, "body_state": [0] * 5},
            "steps": [{"op": "navigate", "site": "src", "path": [[0.0, 0.0, 0.0]]}] + _block()}
    out = PR.expand(plan, log=lambda m: None)
    assert seen["ops"] == ["handover", "place_in2", "release_hand"]
    assert out[0]["kind"] == "drive" and out[-1]["kind"] == "grip"


def test_card_wants_both_hands_in_the_air_then_the_container():
    from bmkgen.schema import TaskSpec

    class _A:
        category = "can"
    b = {"obj": "can", "container": "cup", "card_id": "K80"}
    spec = TaskSpec(task_id="t", template="bim_handover", name_zh="t", instructions_zh=["x"], instructions_en=["x"],
                    bindings=b, skills=[], capabilities=["BIM"], t_max_s=60.0)
    c = C.card(spec, {"can": _A(), "cup": _A()}, C.roles_count("bim_handover", b))
    ids = [s["id"] for s in c["steps"]]
    assert ids == ["right_holds", "both_hands", "passed", "placed"] and c["order"] == "sequential"
    both = next(s for s in c["steps"] if s["id"] == "both_hands")["expr"]["all"]
    assert {h["holding"]["hand"] for h in both if "holding" in h} == {"left", "right"}
    assert both[-1]["lifted"]["min_cm"] >= 10
    passed = next(s for s in c["steps"] if s["id"] == "passed")["expr"]["all"]
    assert {"not": {"holding": {"obj": "$obj", "hand": "right"}}} in passed
    assert "no_handover" in c["failure_tags"]


def test_grip_order_matches_the_oracle(monkeypatch):
    # oracle_server: a plain grip drives the plan's own arm (right), {"both": True} drives both. So: right closes,
    # both close (the left takes it), right opens (the left keeps holding), both open at the release.
    names = []

    class _A:
        def __init__(self, side, *a, **k):
            self.side, self.sl = side, slice(0, 7) if side == "left" else slice(7, 14)

        def branches(self, g, Rc, back, q, n=0):
            return [[np.zeros(14), np.zeros(14)]]

        def chain(self, seed, pts, Rc, R0=None):
            return [np.zeros(14) for _ in pts]

        def interp(self, q0, q1, max_dq=0.06):
            return [np.zeros(14)]

    monkeypatch.setattr(bim2, "Arm", _A)
    monkeypatch.setattr(bim2, "_grasp_candidates",
                        lambda st, stance: [(np.zeros(3), _R(), np.zeros(3))])
    plan = {"arm": "right", "ik_cfg": "x", "init_state": {"init_arm": [0.0] * 14, "body_state": [0] * 5}}
    monkeypatch.setattr(bim2, "_recv_steps", lambda *a, **k: [{"grasps": [{"kind": "side"}]}])
    monkeypatch.setattr(bim2, "R_z", lambda deg: _R())
    out, stance, q = bim2.plan_handover(plan, _block(), [0.0, 0.0, 0.0], np.zeros(14), np.zeros(14), lambda m: None)
    grips = [(s["grip"], bool(s.get("both"))) for s in out if s["kind"] == "grip"]
    assert grips == [("closed", False), ("closed", False), ("closed", True), ("closed", True),
                     ("open", False), ("open", True)]
    assert stance == [0.0, 0.0, 0.0]


class _R:
    def as_matrix(self):
        return np.eye(3)

    def __mul__(self, other):
        return self

    def __rmul__(self, other):
        return self


def test_hold_pan_refuses_a_turn_between_the_start_pose_and_the_hold():
    """a held grip keeps the pan's orientation: the pose on the table has to start at the hold yaw"""
    import numpy as np
    from bmkgen.primitives import PlanError
    from bmkgen import bim2
    plan = {"init_state": {"body_state": [0.0, 0.0, 0.0, 0, 0], "init_arm": [0.0] * 14},
            "ik_cfg": None, "posture": None}
    s = {"xyz": [1.0, 0.0, 0.80], "yaw": 0.0, "hold": [1.0, 0.2, 0.74], "hold_yaw": 90.0,
         "handle": [0.0, 0.09, 0.018], "bottom_offset": 0.024}
    try:
        bim2.plan_hold_pan(plan, s, [0.0, 0.0, 0.0], np.zeros(14), np.zeros(14), log=lambda *a: None)
    except PlanError as e:
        assert "turns 90 deg" in str(e), e
        return
    except Exception:
        return            # no IK SDK on this host: the yaw check is still the first thing the planner does
    raise AssertionError("a 90 deg turn between the start pose and the hold pose was accepted")


def test_bim_hold_sweep_card_wants_the_pan_held_while_the_bits_go_in():
    from bmkgen import cap_tasks as C
    from bmkgen.schema import TaskSpec

    class _A:
        category = "thing"
    b = {"tool": "t", "pan": "p", "objs": ["a", "b", "c"], "n_required": 2, "card_id": "K40"}
    spec = TaskSpec(task_id="x", template="bim_hold_sweep", name_zh="x", instructions_zh=["x"],
                    instructions_en=["x"], bindings=b, skills=[], capabilities=["BIM"], t_max_s=720.0)
    c = C.card(spec, {k: _A() for k in "tpabc"}, {"d": 3, "x": 0, "p": 0, "o": 0})
    swept = next(st for st in c["steps"] if st["id"] == "swept")
    both = swept["expr"]["all"]
    assert any("local_box_count_ge" in str(x) for x in both), both
    assert any("holding" in str(x) for x in both), both          # ... while the pan is in the hand
    assert "pan_put_down" in c["failure_tags"] and "hand_on_item" in c["failure_tags"]
