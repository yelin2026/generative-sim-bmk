"""2026-11-29 small-object drops at the lift (feas3 fine / feas4 deformable): top grasps of low objects must put the
measured G2 fingertips below the contact point; wall grasps of round containers keep their closing axis; tall objects
keep their old grasp height (host side, no simulator)."""
import math

import pytest

from bmkgen import primitives as PR, rules

STANCE = [0.0, 0.0, 0.0]


def _step(size, bottom, grasp_w, pos=(0.0, 0.0, 0.0), closing=(0, 1, 0), round_=False, z=0.85):
    return {"op": "grasp", "xyz": [1.0, 0.0, z], "yaw": 0.0, "size": list(size), "bottom_offset": bottom, "round": round_,
            "grasps": [{"pos": list(pos), "approach": [0, 0, -1], "closing": list(closing), "width_m": grasp_w,
                        "kind": "top"}]}


def _sup(st):
    return st["xyz"][2] - rules.BASE_LINK_Z_M - st["bottom_offset"]


def test_tip_depth_table():
    """hook-measured: 44.5 mm closed, 27 mm open, monotone (wider jaws = tips higher), shallower than the old model"""
    assert PR.tip_depth_measured(0.0) == pytest.approx(0.0445)
    assert PR.tip_depth_measured(0.2) == pytest.approx(0.0271)
    ws = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.0897]
    ds = [PR.tip_depth_measured(w) for w in ws]
    assert all(a >= b for a, b in zip(ds, ds[1:]))
    for w in ws:
        assert PR.tip_depth_measured(w) < PR.finger_tip_depth(w)


@pytest.mark.parametrize("name,size,bottom,w,pos", [
    ("pen", (0.018, 0.145, 0.0198), 0.0099, 0.0178, (0.0, 0.001, -0.001)),
    ("screwdriver", (0.196, 0.028, 0.0256), 0.0128, 0.0105, (-0.004, -0.0006, -0.0012)),
    ("sponge", (0.0816, 0.0564, 0.0299), 0.0149, 0.0538, (0.0, 0.0, 0.0)),
])
def test_low_object_tips_reach_below_contact(name, size, bottom, w, pos):
    """feas3/feas4 baseline: centre 6.5 cm above the support, closed tips 2 cm up -> above the pen / screwdriver, at the
    sponge's top edge. Now the tips pass the contact point (or stop TIP_SUPPORT_CLEAR_M above the support)"""
    st = _step(size, bottom, w, pos=pos)
    sup = _sup(st)
    d = PR.tip_depth_measured(w)
    contact = st["xyz"][2] - rules.BASE_LINK_Z_M + pos[2]
    for g, Rc, pre in PR._grasp_candidates(st, STANCE):
        tip = g[2] - d
        assert tip >= sup + rules.TIP_SUPPORT_CLEAR_M - 1e-9                      # not into the table
        assert tip <= max(contact - rules.TIP_PAST_CONTACT_M, sup + rules.TIP_SUPPORT_CLEAR_M) + 1e-9
        assert (sup + size[2]) - tip >= min(rules.PAD_MIN_ENGAGE_M, size[2] - rules.TIP_SUPPORT_CLEAR_M) - 1e-9
        assert g[2] < sup + rules.FINGER_TIP_BELOW_CENTER_M + rules.GRASP_SUPPORT_CLEAR_M   # lower than the old clamp
        # the open fingertips (old, deeper model) still clear the object top on the way down
        assert pre[2] - rules.FINGER_TIP_BELOW_CENTER_M >= sup + size[2] + rules.PRE_GRASP_TOP_CLEAR_M - 1e-9


@pytest.mark.parametrize("size,bottom,w,z", [
    ((0.0647, 0.0647, 0.1151), 0.0576, 0.0646, 0.81),     # cola can (palm rule)
    ((0.0487, 0.0598, 0.1669), 0.0852, 0.0486, 0.69),     # grape juice
    ((0.065, 0.065, 0.194), 0.097, 0.0551, 0.80),         # water bottle
    ((0.10, 0.08, 0.053), 0.0265, 0.015, 0.80),           # mug (5.3 cm): pads already cover 3 cm
])
def test_tall_objects_unchanged(size, bottom, w, z):
    """objects the pads already cover by PAD_MIN_ENGAGE_M keep the support / palm clamp height"""
    st = _step(size, bottom, w, z=z)
    sup = _sup(st)
    g, _, _ = PR._grasp_candidates(st, STANCE)[0]
    old = max(st["xyz"][2] - rules.BASE_LINK_Z_M, sup + rules.FINGER_TIP_BELOW_CENTER_M + rules.GRASP_SUPPORT_CLEAR_M,
              sup + size[2] - (rules.G2_PALM_ABOVE_CENTER_M - rules.TOP_GRASP_PALM_CLEAR_M))
    assert g[2] == pytest.approx(old)


def test_orange_unchanged():
    """sphere-like centred grasp (K02 orange): still the round branch, 4 yaws, forward shift"""
    st = _step((0.0744, 0.0743, 0.0641), 0.0325, 0.072, round_=True, z=0.80)
    c = PR._grasp_candidates(st, STANCE)
    assert len(c) == len(PR.TOP_YAWS)
    centre = st["xyz"][2] - rules.BASE_LINK_Z_M
    assert c[0][0][2] - centre == pytest.approx(rules.ROUND_GRASP_ABOVE_CENTER_M, abs=2e-3)
    assert c[0][0][0] == pytest.approx(1.0 + PR.TOP_GRASP_FWD_M)


def test_pen_cup_wall_grasp_keeps_closing_axis():
    """pen cup 8 x 8 x 9.1 cm (sphere_like by aspect), s1 grasp on the wall 3.7 cm off the axis, closing radial: no
    45 / 90 deg yaw variants, no forward shift (an open finger landed on the rim, 115 N, 2026-11-29)"""
    st = _step((0.0798, 0.0798, 0.0913), 0.0456, 0.015, pos=(-0.0374, -0.0027, -0.0015), closing=(-1, 0, 0),
               round_=True, z=0.87)
    assert PR.sphere_like(st)
    assert not PR.top_grasp_centred(st["grasps"][0], st["size"])
    cands = PR._grasp_candidates(st, STANCE)
    assert len(cands) == 2                                              # yaw 0 / 180 only
    for g, Rc, pre in cands:
        assert g[0] == pytest.approx(1.0 - 0.0374) and g[1] == pytest.approx(-0.0027)
        clo = Rc.apply([0.0, 1.0, 0.0])                                 # centre-frame y = closing axis
        assert abs(clo[0]) == pytest.approx(1.0, abs=1e-6)              # still radial (base x)


def test_centred_flag():
    assert PR.top_grasp_centred({"pos": [0.005, 0.0, 0.0]}, [0.08, 0.08, 0.09])
    assert not PR.top_grasp_centred({"pos": [0.03, 0.0, 0.0]}, [0.08, 0.08, 0.09])
    assert PR.top_grasp_centred({}, [0.05, 0.05, 0.1])
    assert math.isclose(rules.TOP_GRASP_CENTRED_FRAC * 0.08, 0.016)


def test_lowered_grasp_keeps_pre_grasp_height():
    """screwdriver: the grasp is lowered, the pre-grasp stays where the old clamp put it (approach stalls 2026-11-30)"""
    st = _step((0.196, 0.028, 0.0256), 0.0128, 0.0105, pos=(-0.004, -0.0006, -0.0012))
    sup = _sup(st)
    g_old = sup + rules.FINGER_TIP_BELOW_CENTER_M + rules.GRASP_SUPPORT_CLEAR_M
    for g, Rc, pre in PR._grasp_candidates(st, STANCE):
        assert g[2] < g_old - 0.01
        assert pre[2] == pytest.approx(g_old + PR.PRE_GRASP_M)
        assert pre[0] == pytest.approx(g[0]) and pre[1] == pytest.approx(g[1])     # vertical descend


def test_descend_fix_placement_error_corrected():
    """object 8 mm from its planned centre from the start (placement error): corrected as before"""
    nom = [0.6, -0.5, 0.80]
    d, ref = PR.descend_fix_delta([0.608, -0.5, 0.79], [0.608, -0.5, 0.79], nom)
    assert ref == "nominal"
    assert d[0] == pytest.approx(0.008) and d[1] == pytest.approx(0.0) and d[2] == 0.0


def test_descend_fix_frame_offset_ignored():
    """BEHAVIOR screwdriver: hook point 3.8 cm off the layout centre from the start, object unmoved -> no correction
    (the old fix saturated at 3 cm and moved the hand off the 1 cm shaft); motion since the start is still corrected"""
    nom = [0.6, -0.5, 0.80]
    o0 = [0.577, -0.53, 0.79]
    d, ref = PR.descend_fix_delta(o0, o0, nom)
    assert ref == "start" and float(abs(d).max()) == pytest.approx(0.0)
    d, ref = PR.descend_fix_delta([0.587, -0.53, 0.79], o0, nom)        # pushed 1 cm by the approach
    assert ref == "start" and d[0] == pytest.approx(0.01) and d[1] == pytest.approx(0.0)


def test_descend_fix_clipped():
    d, _ = PR.descend_fix_delta([0.7, -0.5, 0.8], None, [0.6, -0.5, 0.8])
    assert d[0] == pytest.approx(0.03)
