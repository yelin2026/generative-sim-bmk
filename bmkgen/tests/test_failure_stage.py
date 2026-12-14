"""the failure stage axis ported from BEHAVIOR-1K (ActionPrimitiveError.Reason)."""
import pytest

from bmkgen import failure_stage as FS


def test_every_doctor_type_has_a_stage():
    from bmkgen import exec_doctor  # noqa: F401 - the types below are its classify()'s
    for t in ("plan_error", "plan_joint_limit", "descend_blocked", "knocked_before_grasp", "grasp_missed",
              "slip", "slip_lift", "slip_carry", "slip_place", "slip_reorient", "bimanual_no_hold",
              "fluid_container_leak", "fluid_spill", "goal_unmet", "unknown"):
        d, c, _why = FS.stage_of(t)
        assert d in FS.STAGES
        assert c is None or c in FS.STAGES


def test_a_stalled_segment_is_a_pace_the_plan_set():
    d, c, why = FS.stage_of("stalled_drive")
    assert (d, c) == ("exec", "plan") and why
    assert FS.stage_of("something_new_entirely") == ("exec", None, "")   # unknown types decide at exec


def test_the_gap_is_how_many_stages_early_it_could_have_been_refused():
    assert FS.gap("exec", "layout") == 2
    assert FS.gap("judge", "asset") == 4
    assert FS.gap("exec", "exec") == 0
    assert FS.gap("exec", None) == 0


def test_annotate_puts_the_stage_on_a_classification():
    cls = FS.annotate({"type": "knocked_before_grasp", "phase": "grasp"})
    assert cls["decided_at"] == "exec" and cls["catchable_at"] == "layout"
    assert cls["stage_gap"] == 2 and cls["catchable_why"]


def test_summarize_ranks_the_gates_by_what_they_would_save():
    s = FS.summarize(["knocked_before_grasp"] * 4 + ["fluid_container_leak"] * 2 + ["unknown"] * 3)
    assert s["n"] == 9
    assert s["by_decided_at"] == {"exec": 7, "judge": 2}
    assert s["late"] == 6                       # unknown has nowhere earlier to go
    gates = {g["type"]: g for g in s["gates"]}
    assert set(gates) == {"knocked_before_grasp", "fluid_container_leak"}
    assert gates["fluid_container_leak"]["catchable_at"] == "asset"
    # 2 judge failures at 150 s each beat 4 layout-catchable ones at 145 s of head room
    assert s["gates"][0]["type"] == "knocked_before_grasp"
    assert s["gates"][0]["saved_s"] > s["gates"][1]["saved_s"]


def test_a_gate_that_catches_nothing_is_not_proposed():
    assert FS.summarize([])["gates"] == []
    assert FS.summarize(["unknown", "unknown"])["gates"] == []
