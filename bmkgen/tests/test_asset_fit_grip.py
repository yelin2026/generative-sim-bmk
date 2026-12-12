"""The gripper-geometry gate, against the assets that actually failed in the simulator this week (12-11/12 BIM)."""
import types

import pytest

from bmkgen import asset_fit as AF


class _A:
    def __init__(self, size):
        self.size = size


class _W:
    """s5's World, as much of it as asset_fit touches"""
    def __init__(self, sizes, jaw=0.0897):
        self._s = sizes
        self.card = types.SimpleNamespace(grippers={"right": types.SimpleNamespace(max_width_m=jaw)})

    def asset(self, aid):
        return _A(self._s[aid])


class _T:
    def __init__(self, bindings, template="t"):
        self.bindings, self.template, self.task_id = bindings, template, "t0"


def _ctx(fit_roles=None):
    return types.SimpleNamespace(p=types.SimpleNamespace(raw={"layout": {"fit_roles": fit_roles or {}}}))


def _checks(sizes, bindings, fit_roles):
    return {(b["role"], b["check"]) for b in
            AF.grip_check(_ctx(fit_roles), _W(sizes), _T(bindings), _W(sizes).card)}


# ---- the three assets BIM-4 L3 was tried with, in the handover role
def test_handover_passes_the_can_and_the_pocky_box():
    """L1 and L2, both accepted in the simulator: every horizontal side inside the jaw"""
    sizes = {"can": (0.066, 0.066, 0.1222), "pocky": (0.058, 0.023, 0.147)}
    for aid in sizes:
        assert not _checks(sizes, {"obj": aid}, {"obj": "handover"})


def test_handover_rejects_a_ten_centimetre_side():
    """benchmark_box_000: the left hand's crossed grasp closed on air and the carton fell (12-12 L3)"""
    bad = _checks({"obj": (0.055, 0.100, 0.080)}, {"obj": "obj"}, {"obj": "handover"})
    assert ("obj", "jaw_both") in bad
    assert ("obj", "jaw_any") not in bad          # one pair does fit: it is pickable, just not passable


def test_a_lying_screwdriver_is_called_out_as_rolling():
    """nvidia PH2: rolled 4.5 cm while the scene settled, so the grasp closed on air (12-12 L3)"""
    assert ("obj", "rolls") in _checks({"obj": (0.1879, 0.0339, 0.0324)}, {"obj": "obj"}, {"obj": "handover"})


# ---- the receivers BIM-1 was tried with, in the held role
@pytest.mark.parametrize("aid,size,want", [
    ("cup_holder", (0.088, 0.088, 0.09), True),   # closed past it and shoved it across the table
    ("pen_cup", (0.080, 0.080, 0.10), True),      # same
    ("paper_cup", (0.0625, 0.0625, 0.0776), False),   # held fine
])
def test_held_receiver_width(aid, size, want):
    bad = _checks({aid: size}, {"container": aid}, {"container": "held"})
    assert (("container", "jaw_held") in bad) is want


def test_a_role_nobody_declared_is_only_checked_for_rolling():
    """an undeclared role is not assumed to be gripped: a 20 cm basket is a fine container"""
    assert not _checks({"c": (0.20, 0.20, 0.12)}, {"container": "c"}, {})


def test_a_can_standing_on_the_table_does_not_roll():
    """as round as the screwdriver, but its axis is vertical (BIM-4 L1, accepted)"""
    assert not _checks({"obj": (0.066, 0.066, 0.1222)}, {"obj": "obj"}, {"obj": "handover"})
