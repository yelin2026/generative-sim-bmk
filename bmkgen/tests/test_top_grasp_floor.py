"""2026-12-13 sr33: four tasks that never produced a reference solution all grasped something too low for the jaw.
A parallel jaw is lowered until the closed fingertips are TIP_SUPPORT_CLEAR_M above the support, so the pads can
never cover more than (object height - TIP_SUPPORT_CLEAR_M); under PAD_MIN_ENGAGE_M of cover the object slides out
while the arm lifts. The planner now says so instead of planning the grasp (host side, no simulator)."""
import pytest

from bmkgen import primitives as PR, rules

STANCE = [0.0, 0.0, 0.0]


def _step(h, *, side=False, sup=True, w=0.013):
    """an item h metres high resting on a table (sup) or held in the air (bottom_offset None = a handle)"""
    gs = [{"pos": [0.0, 0.0, 0.0], "approach": [0, 0, -1], "closing": [0, 1, 0], "width_m": w, "kind": "top"}]
    if side:
        gs.append({"pos": [0.0, 0.0, 0.0], "approach": [1, 0, 0], "closing": [0, 0, 1], "width_m": w,
                   "kind": "pinch", "score": 0.9})
    return {"op": "grasp", "xyz": [1.0, 0.0, 0.85], "yaw": 0.0, "size": [0.045, 0.045, h], "round": False,
            "bottom_offset": (h / 2.0) if sup else None, "grasps": gs}


def test_floor_comes_from_the_measured_numbers():
    assert rules.TOP_GRASP_MIN_HEIGHT_M == pytest.approx(rules.PAD_MIN_ENGAGE_M + rules.TIP_SUPPORT_CLEAR_M)


@pytest.mark.parametrize("name,h", [
    ("fine1 marker lying", 0.01585),
    ("fine2 battery lying", 0.0153),
    ("fine3 pen_white lying", 0.0120),
    ("plc9 dongle", 0.01274),
])
def test_too_low_to_hold_is_refused(name, h):
    """the four sr33 objects whose runs read grasp -> lost:grasp -> dropped_in_transit"""
    with pytest.raises(PR.PlanError) as e:
        PR._grasp_candidates(_step(h), STANCE)
    assert "slides out of the jaw" in str(e.value)
    assert f"{h:.3f}" in str(e.value)


@pytest.mark.parametrize("name,h", [
    ("feas3 pen standing-on-its-side", 0.0198),   # the lowering fix was measured on this one: it must still plan
    ("m8 cutter", 0.021),
    ("tea aruco cube", 0.056),
    ("hall milk carton", 0.233),
])
def test_tall_enough_still_plans(name, h):
    assert PR._grasp_candidates(_step(h), STANCE)


def test_a_side_grasp_is_used_before_giving_up():
    """the object is too low from above, but it has a level grasp -> plan that one instead of failing"""
    cands = PR._grasp_candidates(_step(0.0153, side=True), STANCE)
    assert cands


def test_an_object_in_the_air_is_not_gated():
    """no support under it (a handle): the fingertips cannot hit a table, so the floor does not apply"""
    assert PR._grasp_candidates(_step(0.0153, sup=False), STANCE)
