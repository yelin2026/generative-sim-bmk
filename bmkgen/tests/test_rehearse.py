"""the grasp rehearsal: cut the plan after the lift, judge whether the hand kept the object"""
import pytest

from bmkgen import rehearse as R


def _jt(name, obj=None):
    return {"kind": "jt", "name": name, "traj": [[0] * 7], "fix": ({"obj": obj} if obj else None)}


def _grip(g="closed", n=4):
    return {"kind": "grip", "grip": g, "n": n}


PLAN = [_jt("approach"), _jt("descend", "orange"), _grip(), _grip(n=2), _jt("carry"),
        _jt("drive"), _jt("above"), _jt("lower"), _grip("open"), _jt("retreat")]


def test_the_cut_keeps_the_grasp_and_the_lift_and_nothing_after(self=None):
    out = R.cut(PLAN)
    assert [s.get("name") for s in out if s["kind"] == "jt"] == ["approach", "descend", "carry"]
    assert out[-1] == {"kind": "grip", "grip": "closed", "n": R.HOLD_N}
    assert len(out) == 6


def test_a_plan_with_no_grasp_is_not_rehearsable():
    assert R.cut([_jt("drive"), _jt("approach")]) is None
    assert R.cut([]) is None and R.cut(None) is None


def test_a_descend_onto_nothing_is_not_a_grasp():
    """the pour and push families descend without closing on an object"""
    assert R.cut([_jt("approach"), _jt("descend"), _grip(), _jt("carry")]) is None


def test_a_plan_that_ends_at_the_grip_has_nothing_to_cut():
    assert R.cut([_jt("approach"), _jt("descend", "pen"), _grip()]) is None


def test_the_grasp_object_is_the_first_one_closed_on():
    assert R.grasp_object(PLAN) == "orange"
    assert R.grasp_object([_jt("drive")]) is None


def test_the_verdict_is_the_height_the_object_gained():
    assert R.verdict(0.80, 0.74)["held"] is True
    v = R.verdict(0.741, 0.74)
    assert v["held"] is False and v["dz_m"] == 0.001 and "less than" in v["why"]


def test_an_abort_settles_it_without_the_height():
    v = R.verdict(None, None, aborted="hand empty after the grip closed")
    assert v["held"] is False and "hand empty" in v["why"]


def test_a_missing_height_is_not_a_verdict():
    assert R.verdict(None, 0.74)["held"] is None
