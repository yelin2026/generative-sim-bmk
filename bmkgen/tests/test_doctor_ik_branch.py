"""the exec doctor recognises keyframes on different IK branches, and offers the equivalent grasp.

The evidence here is the real 12-13 ARX X5 BIM-1 episode (bmkgen_arx_bim1_arx_bim1_tote_l0, oracle): the planner
reported `bimanual along 0.0, cost 0.0005` - a perfect plan - and then `straight right: IK error 0.2829 m`, the
length of the carry segment. The judge saw nothing happen: first_fail both_hands, never_lifted.

Before this monitor the doctor called that `bimanual_no_hold` ("the hands are off the box faces") and went looking
for squeeze / force patches, which cannot help: the arm never moved.
"""
from bmkgen.exec_doctor import classify, ik_branch_evidence, rule_patch


def bim_evidence(**over):
    ev = {
        "task_id": "arx_bim1_tote", "layout": "L0", "plan_error": None,
        "result": {"end_reason": "episode_ended", "progress": 0.0,
                   "failure_tags": ["episode_ended", "first_fail:both_hands", "never_lifted", "goal_never_met",
                                    "goal_unmet:placed"],
                   "checkpoints": {"both_hands": None, "lifted": None, "placed": None}},
        "planner": ["bimanual along 0.0, cost 0.0005",
                    "straight right: IK error 0.2829 m / 0.1 deg",
                    "plan: 652 rows (21.7 s)"],
        "segments": [{"name": "bim_carry", "kind": "jt", "done": False, "last_jerr": 0.41,
                      "hand_start": [0.42, -0.03, 0.19], "hand_end": [0.42, -0.03, 0.19]}],
        "grasps": [{"obj": "StorageBin", "asset_id": "storage_bin", "kind": "bim", "neighbors": []}],
        "objects": {"StorageBin": {"moved_m": 0.0}},
    }
    ev.update(over)
    ev["last_segment"] = (ev.get("segments") or [None])[-1]
    return ev


def test_the_monitor_fires_on_the_planner_residual():
    brk = ik_branch_evidence(bim_evidence())
    assert brk and brk["planner_hits"][0]["err_m"] == 0.2829
    assert brk["stuck_segments"][0]["name"] == "bim_carry"


def test_it_is_classified_as_an_ik_branch_break_not_as_a_missed_grasp():
    cls = classify(bim_evidence())
    assert cls["type"] == "ik_branch_discontinuity"
    assert any("different IK branches" in f for f in cls["facts"])
    assert any("traj_check" in f for f in cls["facts"])


def test_the_rule_repair_offers_the_equivalent_grasp():
    ev = bim_evidence()
    patch = rule_patch(ev, classify(ev), [])
    assert patch["patch"] == {"objects": {"storage_bin": {"grasp_flip": True}}}
    assert patch["source"] == "rule" and "180 deg" in patch["why"]


def test_a_stuck_hand_with_a_neighbour_in_the_way_is_not_a_branch_break():
    """a hand that stands still because something blocks it is a different failure (and a different fix)"""
    ev = bim_evidence(planner=["bimanual along 0.0, cost 0.0005"])
    ev["grasps"][0]["neighbors"] = [{"obj": "Carton", "dist_m": 0.05, "r": 0.04}]
    assert ik_branch_evidence(ev) is None
    assert classify(ev)["type"] != "ik_branch_discontinuity"


def test_small_tracking_errors_are_not_a_branch_break():
    ev = bim_evidence(planner=["straight right: IK error 0.0031 m / 0.1 deg over 0.272 m"],
                      segments=[{"name": "bim_carry", "kind": "jt", "done": True, "last_jerr": 0.004,
                                 "hand_start": [0.42, -0.03, 0.19], "hand_end": [0.69, 0.0, 0.19]}])
    assert ik_branch_evidence(ev) is None


def test_a_plan_that_never_built_is_left_to_the_plan_classifier():
    ev = bim_evidence(plan_error="no bimanual plan from ground truth")
    assert ik_branch_evidence(ev) is None
    assert classify(ev)["type"] in ("plan_error", "plan_joint_limit")


def test_the_flip_knob_survives_validation():
    from bmkgen.repair import validate_knobs
    out, dropped = validate_knobs({"objects": {"storage_bin": {"grasp_flip": True}}})
    assert out == {"objects": {"storage_bin": {"grasp_flip": True}}} and not dropped
