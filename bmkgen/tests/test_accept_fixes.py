"""2026-11-27 acceptance-batch fixes: round-object grasp height, pre-grasp above tall objects, judge t_max calibration
(host side, no simulator)."""
import json
import math
from types import SimpleNamespace

import pytest

from bmkgen import primitives as PR, rules
from bmkgen.stages import s9_judge


def _step(size, bottom, grasp_w, round_=True, z=0.80):
    return {"op": "grasp", "xyz": [1.0, 0.0, z], "yaw": 0.0, "size": size, "bottom_offset": bottom, "round": round_,
            "grasps": [{"pos": [0, 0, 0], "approach": [0, 0, -1], "closing": [0, 1, 0], "width_m": grasp_w, "kind": "top"}]}


def test_finger_tip_depth_linkage():
    assert PR.finger_tip_depth(rules.FINGER_TIP_REF_WIDTH_M) == pytest.approx(rules.FINGER_TIP_BELOW_CENTER_M)
    d_orange, d_open = PR.finger_tip_depth(0.072), PR.finger_tip_depth(0.0896)
    assert 0.003 < rules.FINGER_TIP_BELOW_CENTER_M - d_orange < 0.008      # wider jaws: tips ~5 mm higher
    assert d_open < d_orange < rules.FINGER_TIP_BELOW_CENTER_M
    assert PR.finger_tip_depth(0.2) == pytest.approx(d_open, abs=1e-3)    # clamped at fully open


def test_sphere_like():
    assert PR.sphere_like({"round": True, "size": [0.074, 0.074, 0.064]})       # orange
    assert not PR.sphere_like({"round": True, "size": [0.065, 0.065, 0.115]})   # cola can / bottle
    assert not PR.sphere_like({"round": False, "size": [0.07, 0.07, 0.07]})


def test_orange_grasp_below_old_clamp():
    """K02 orange: gripper centre ~1.5 cm above the centre (was clamped to the top, 3.2 cm), fingertips above the table"""
    st = _step([0.0744, 0.0743, 0.0641], 0.0325, 0.072)
    stance = [0.0, 0.0, 0.0]
    g, Rc, pre = PR._grasp_candidates(st, stance)[0]
    centre = st["xyz"][2] - rules.BASE_LINK_Z_M                 # base_link z of the object centre
    sup = centre - 0.0325
    assert 0.014 <= g[2] - centre <= 0.017
    assert g[2] - PR.finger_tip_depth(0.072) >= sup + rules.ROUND_TIP_CLEAR_M - 1e-9
    assert g[0] == pytest.approx(1.0 + PR.TOP_GRASP_FWD_M)
    assert pre[2] - g[2] == pytest.approx(PR.PRE_GRASP_M)       # short object: the default pre-grasp


def test_tall_bottle_pre_grasp_clears_top():
    """grape juice 16.7 cm, centre grasp: open fingertips (FINGER_TIP_BELOW_CENTER_M) >= PRE_GRASP_TOP_CLEAR_M above the top"""
    st = _step([0.0487, 0.0598, 0.1669], 0.0852, 0.0486, round_=False, z=0.69)
    for g, Rc, pre in PR._grasp_candidates(st, [0.0, 0.0, 0.0]):
        top = st["xyz"][2] - rules.BASE_LINK_Z_M - 0.0852 + 0.1669
        assert pre[2] - rules.FINGER_TIP_BELOW_CENTER_M >= top + rules.PRE_GRASP_TOP_CLEAR_M - 1e-9
        assert pre[2] - g[2] > PR.PRE_GRASP_M
        # 2026-11-28 palm jam: the bottle top stays TOP_GRASP_PALM_CLEAR_M below the palm (was: grasp at the centre)
        assert g[2] == pytest.approx(top - rules.G2_PALM_ABOVE_CENTER_M + rules.TOP_GRASP_PALM_CLEAR_M)


def test_cola_grasp_palm_clear():
    """cylinder (not sphere-like): above the support clamp, the 11.5 cm can's top stays below the palm (2026-11-28)"""
    st = _step([0.0647, 0.0647, 0.1151], 0.0576, 0.0646, z=0.81)
    g, _, _ = PR._grasp_candidates(st, [0.0, 0.0, 0.0])[0]
    sup = st["xyz"][2] - rules.BASE_LINK_Z_M - 0.0576
    assert g[2] > sup + rules.FINGER_TIP_BELOW_CENTER_M + rules.GRASP_SUPPORT_CLEAR_M
    assert g[2] == pytest.approx(sup + 0.1151 - rules.G2_PALM_ABOVE_CENTER_M + rules.TOP_GRASP_PALM_CLEAR_M)


def test_orange_grasp_not_raised_by_palm_rule():
    """the 6.4 cm orange is far below the palm: the sphere-like rule decides as before"""
    st = _step([0.0744, 0.0743, 0.0641], 0.0325, 0.072)
    g, _, _ = PR._grasp_candidates(st, [0.0, 0.0, 0.0])[0]
    centre = st["xyz"][2] - rules.BASE_LINK_Z_M
    assert g[2] - centre == pytest.approx(rules.ROUND_GRASP_ABOVE_CENTER_M, abs=2e-3)


def _links(c, axis=(0.0, 0.0, -1.0)):
    """Arm.link_points rows (shoulder, elbow, wrist, flange, gripper centre) for a gripper centre c pointing along axis"""
    import numpy as np
    c, a = np.asarray(c, float), np.asarray(axis, float)
    return np.array([c - 0.5 * a, c - 0.4 * a, c - 0.2 * a, c - 0.1 * a, c])


def test_approach_object_intrusion():
    """2026-11-28 approach sweep (cola bar_inner L1): open gripper beside the can at its height = intrusion; above the
    top by the fingertip depth + margin, or far to the side = clear"""
    st = _step([0.0647, 0.0647, 0.1151], 0.0576, 0.0646, z=0.81)
    keep = PR.object_keepout(dict(st, center_z=0.81), [0.0, 0.0, 0.0])
    (ox, oy), r, zb, zt = keep
    assert (ox, oy) == pytest.approx((1.0, 0.0)) and r == pytest.approx(0.0647 / 2)
    assert zt - zb == pytest.approx(0.1151)
    beside = [_links([1.0, -0.09, zt - 0.01])]                       # fingers 9 cm beside the axis, below the top
    assert PR.approach_object_intrusion(beside, keep) > 0
    above = [_links([1.0, 0.0, zt + rules.FINGER_TIP_BELOW_CENTER_M + rules.APPROACH_OBJECT_CLEAR_M + 0.005])]
    assert PR.approach_object_intrusion(above, keep) <= 0
    far = [_links([1.0, -0.20, zt - 0.05])]
    assert PR.approach_object_intrusion(far, keep) <= 0
    assert PR.approach_object_intrusion(beside, None) <= 0           # handles: no resting object


CARD = "id: K10\nversion: 0.1.0\nrelated: &id002\n- $obj\ninit: []\nt_max: 120.0\nt_hold: 2.0\nsteps:\n- id: grasp\n  t_max: 5\n"


def test_card_t_max_rewrite():
    new = s9_judge.card_with_t_max(CARD, 200.0)
    assert s9_judge.card_t_max(new) == 200.0
    assert "  t_max: 5" in new                                  # nested keys untouched
    assert new.replace("t_max: 200.0", "t_max: 120.0", 1) == CARD
    with pytest.raises(ValueError):
        s9_judge.card_with_t_max("id: K1\n", 10.0)


def test_oracle_t_max():
    sm = [{"runs": [{"success": True, "steps_used": 2885}]}, {"runs": [{"success": False, "steps_used": 3601}]},
          {"runs": [{"success": True, "steps_used": 1349}]}]
    t, m = s9_judge.oracle_t_max(sm, 30.0)
    assert m == pytest.approx(96.2, abs=0.1)
    assert t == math.ceil(2885 / 30.0 * rules.T_MAX_FACTOR / rules.T_MAX_ROUND_S) * rules.T_MAX_ROUND_S
    assert s9_judge.oracle_t_max([{"runs": [{"success": False, "steps_used": 3601}]}], 30.0) == (None, None)
    assert s9_judge.oracle_t_max([{"runs": [{"success": True, "steps_used": 30}]}], 30.0)[0] == rules.T_MAX_MIN_S


def test_apply_t_max(tmp_path):
    out = tmp_path / "out"
    (out / "artifacts" / "s9_judge").mkdir(parents=True)
    card = out / "card.yaml"
    card.write_text(CARD)
    prob = tmp_path / "problems.json"
    prob.write_text(json.dumps({"problem1": {"Acts": [{"ActionList": [{"ActionSetWaitAny": [{}, {"StepOut": 900}]},
                                                                       {"StepOut": 3600}]}]}}))
    man = [{"task_id": "T", "layout": f"L{i}", "spec": str(card), "control_hz": 30.0, "t_max_steps": 3600,
            "files": [str(prob)]} for i in range(2)] + [{"task_id": "U", "spec": str(card), "t_max_steps": 3600}]
    (out / "manifest_g2m.json").write_text(json.dumps(man))
    (out / "artifacts" / "s9_judge" / "t_max.json").write_text(json.dumps(
        {"T": {"t_max_s": 200.0, "validated": True}, "U": {"t_max_s": 50.0, "validated": False}}))
    ctx = SimpleNamespace(art=out / "artifacts", out=out, local=lambda p: p, log=lambda m: None,
                          p=SimpleNamespace(path_map=[]))
    assert s9_judge.apply_t_max(ctx) == {"T": 200.0}
    assert s9_judge.card_t_max(card.read_text()) == 200.0
    m2 = json.loads((out / "manifest_g2m.json").read_text())
    assert [e["t_max_steps"] for e in m2] == [6000, 6000, 3600]
    al = json.loads(prob.read_text())["problem1"]["Acts"][0]["ActionList"]
    assert al[-1]["StepOut"] == 6000 and al[0]["ActionSetWaitAny"][1]["StepOut"] == 900
    assert s9_judge.apply_t_max(ctx) == {"T": 200.0}               # idempotent


def test_round_forward_shift_only_along_the_pads():
    """2026-11-28 night: TOP_GRASP_FWD_M along the closing axis tipped the orange (one open finger on it): for every
    top-grasp candidate the grasp point minus the object centre has no component along the closing axis"""
    import numpy as np
    for closing in ([0, 1, 0], [1, 0, 0], [0.7071, 0.7071, 0]):
        st = _step([0.0744, 0.0743, 0.0641], 0.0325, 0.072)
        st["grasps"][0]["closing"] = closing
        for g, Rc, pre in PR._grasp_candidates(st, [0.0, 0.0, 0.0]):
            y = Rc.as_matrix()[:, 1]
            off = np.asarray(g[:2]) - np.array([1.0, 0.0])
            assert abs(off @ y[:2]) < 1e-9
            assert pre[0] == pytest.approx(g[0]) and pre[1] == pytest.approx(g[1])


def test_s5_remote_out_keeps_relative_position_under_assets_root():
    """s0 assets reference their sources relative to the out dir: the remote job dir mirrors that position"""
    from bmkgen.s5_remote import _remote_out
    rout, links = _remote_out("/a/assets/bmkgen_out/proj", "/sim/tmp/job", [["/a/assets", "/sim/assets"]])
    assert rout == "/sim/tmp/job/root/bmkgen_out/proj"
    assert "ln -sfn" in links and "/sim/assets/*" in links and "bmkgen_out" in links
    assert _remote_out("/elsewhere/out", "/sim/tmp/job", [["/a/assets", "/sim/assets"]]) == ("/sim/tmp/job/out", "")
