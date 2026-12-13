"""2026-12-13: s4 refuses a task whose item the jaw cannot pick up in the pose the task starts it in, and warns when
an insert task's container has no cavity. Both come from sr33 BMKs that reached the simulator and timed out there."""
import types

import pytest

from bmkgen import rules
from bmkgen.stages import s4_tasks as S4


def _asset(aid, size, grasps=(), inner=None):
    g = [types.SimpleNamespace(approach=list(a), kind=k) for a, k in grasps]
    return types.SimpleNamespace(asset_id=aid, size_m=list(size), grasps=g, container_inner=inner)


TOP = ((0, 0, -1), "top")
SIDE = ((1, 0, 0), "pinch")
PUT = {"skills": ["navigate(src)", "for o in objs: grasp(o), lift(o), transit(container), place_in(o, container), release(o)"]}
LAY = dict(PUT, lie=True)


def test_a_lying_pen_is_refused():
    """FINE-1 marker: 4.4 x 1.6 x 14 cm, laid on its side by the template -> 1.6 cm of height to grip"""
    a = {"marker": _asset("marker", (0.0445, 0.0159, 0.1398), [TOP]), "organizer": _asset("organizer", (0.3, 0.17, 0.1))}
    assert S4.grasp_too_low(LAY, {"objs": ["marker"], "container": "organizer"}, a) == [("marker", 0.0159)]


def test_the_same_pen_standing_in_a_stand_is_fine():
    a = {"marker": _asset("marker", (0.0445, 0.0159, 0.1398), [TOP]), "organizer": _asset("organizer", (0.3, 0.17, 0.1))}
    b = {"objs": ["marker"], "container": "organizer", "stand": "pen_stand"}
    assert S4.grasp_too_low(LAY, b, a) == []
    assert S4.start_height_m(LAY, b, a["marker"]) == pytest.approx(0.1398)


def test_a_flat_dongle_is_refused_even_standing():
    """PLC-9: 5.9 x 19.6 x 1.27 cm lies flat whatever you do, and s1 found no grasp on it"""
    a = {"dongle": _asset("dongle", (0.0587, 0.196, 0.01274)), "spot": _asset("spot", (0.3, 0.3, 0.02))}
    assert S4.grasp_too_low(PUT, {"objs": ["dongle"], "container": "spot"}, a) == [("dongle", 0.0127)]


def test_a_level_grasp_is_left_to_the_planner():
    """the planner falls back to a side grasp before giving up, so s4 does not pre-empt it"""
    a = {"x": _asset("x", (0.06, 0.012, 0.012), [TOP, SIDE]), "c": _asset("c", (0.2, 0.2, 0.1))}
    assert S4.grasp_too_low(PUT, {"objs": ["x"], "container": "c"}, a) == []


@pytest.mark.parametrize("h", [0.019, 0.021, 0.062, 0.233])
def test_tall_enough_items_pass(h):
    a = {"x": _asset("x", (0.05, 0.05, h), [TOP]), "c": _asset("c", (0.2, 0.2, 0.1))}
    assert S4.grasp_too_low(PUT, {"objs": ["x"], "container": "c"}, a) == []
    assert h >= rules.TOP_GRASP_MIN_HEIGHT_M


def test_a_container_without_a_cavity_is_flagged():
    a = {"cup": _asset("cup", (0.06, 0.06, 0.08)), "x": _asset("x", (0.05, 0.05, 0.1))}
    assert S4.container_not_hollow("place_in", {"objs": ["x"], "container": "cup"}, a) == ["cup"]


def test_a_measured_cavity_is_not_flagged():
    a = {"cup": _asset("cup", (0.06, 0.06, 0.08), inner={"lo": [-0.02, -0.02, 0.0], "hi": [0.02, 0.02, 0.07]}),
         "x": _asset("x", (0.05, 0.05, 0.1))}
    assert S4.container_not_hollow("place_in", {"objs": ["x"], "container": "cup"}, a) == []


def test_a_task_that_does_not_insert_is_not_flagged():
    """pick_lift does not insert: its 'container' is scenery, not a target to drop into"""
    a = {"cup": _asset("cup", (0.06, 0.06, 0.08)), "x": _asset("x", (0.05, 0.05, 0.1))}
    assert S4.container_not_hollow("pick_lift", {"obj": "x", "container": "cup"}, a) == []


def test_a_lying_item_gets_no_side_grasp_credit():
    """the real FINE-1 marker carries 24 grasps, half of them level, and still dropped: a template with lie
    replaces the asset's grasps with one synthetic top grasp on the lying box, so there is no fallback"""
    a = {"marker": _asset("marker", (0.0445, 0.0159, 0.1398), [TOP, SIDE]), "c": _asset("c", (0.3, 0.17, 0.1))}
    assert S4.grasp_too_low(LAY, {"objs": ["marker"], "container": "c"}, a) == [("marker", 0.0159)]
    assert S4.grasp_too_low(PUT, {"objs": ["marker"], "container": "c"}, a) == []


def test_stacking_is_not_an_insertion():
    """phy_stack runs the same place_in primitive, but its target is meant to be flat: a block on a block.
    12-13: matching the skill string instead of the template flagged 9 such tasks of 350."""
    a = {"block": _asset("block", (0.05, 0.05, 0.05)), "x": _asset("x", (0.04, 0.04, 0.04))}
    assert S4.container_not_hollow("phy_stack", {"objs": ["x"], "container": "block"}, a) == []
    assert S4.container_not_hollow("place_in", {"objs": ["x"], "container": "block"}, a) == ["block"]


STAND = {"lo": [-0.0135, -0.0135, -0.0175], "hi": [0.0135, 0.0135, 0.0275]}   # the nine_fine pen stand


def test_a_flat_marker_does_not_fit_a_pen_stand():
    """sr33 FINE-1: a 4.45 x 1.58 cm marker in a 2.7 x 2.7 cm stand. grasp_1 at 32 s, lifted_1 never."""
    a = {"marker": _asset("marker", (0.0445, 0.0158, 0.1398), [TOP]),
         "pen_stand": _asset("pen_stand", (0.079, 0.079, 0.055), inner=STAND)}
    w = S4.stand_too_small({"objs": ["marker"], "stand": "pen_stand"}, a)
    assert [x[0] for x in w] == ["marker"]
    assert w[0][2] == [0.0158, 0.0445] and w[0][3] == [0.027, 0.027]


def test_a_round_pen_fits_it():
    """the nine_fine pen, 0.98 x 1.2 cm, is what the stand was measured with"""
    a = {"pen": _asset("pen", (0.0098, 0.012, 0.14), [TOP]),
         "pen_stand": _asset("pen_stand", (0.079, 0.079, 0.055), inner=STAND)}
    assert S4.stand_too_small({"objs": ["pen"], "stand": "pen_stand"}, a) == []


def test_no_stand_is_not_checked():
    a = {"pen": _asset("pen", (0.2, 0.2, 0.14), [TOP])}
    assert S4.stand_too_small({"objs": ["pen"]}, a) == []


def test_a_stand_without_a_measured_cavity_is_not_checked():
    """nothing to compare against: the cavity checks (container_not_hollow) cover that case"""
    a = {"pen": _asset("pen", (0.2, 0.2, 0.14), [TOP]), "s": _asset("s", (0.05, 0.05, 0.05))}
    assert S4.stand_too_small({"objs": ["pen"], "stand": "s"}, a) == []


def test_the_long_side_is_matched_against_the_long_opening():
    """a slot takes a flat item the right way round: 1.0 x 4.0 cm goes into a 1.5 x 5.0 cm mouth"""
    slot = {"lo": [-0.025, -0.0075, 0.0], "hi": [0.025, 0.0075, 0.04]}
    a = {"x": _asset("x", (0.04, 0.010, 0.12), [TOP]), "s": _asset("s", (0.08, 0.04, 0.05), inner=slot)}
    assert S4.stand_too_small({"objs": ["x"], "stand": "s"}, a) == []
    a["x"] = _asset("x", (0.04, 0.02, 0.12), [TOP])              # 2 cm thick: past the 1.5 cm slot
    assert len(S4.stand_too_small({"objs": ["x"], "stand": "s"}, a)) == 1
