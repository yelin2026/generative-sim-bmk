"""the exec doctor on liquid failures: the three fluid classes and the knobs that go with them (12-12 LIQ-1/LIQ-2)."""
import json
import struct
from pathlib import Path

import numpy as np

from bmkgen import exec_doctor as D


def _run(tmp: Path, water_xy, src=(0.0, 0.0, 0.76), dst=(0.3, 0.0, 0.76), z=0.74) -> str:
    """a run dir with one hook episode: n particles at `water_xy` (list of (x, y, z)) and the usual binding"""
    h = tmp / "hook" / "ep"
    h.mkdir(parents=True)
    n = len(water_xy)
    (h / "meta.json").write_text(json.dumps({"bindings": {"geo": {"fluid": {
        "src": "Cup", "dst": "Target", "count": n,
        "src_env": {"c": [0, 0], "r": 0.05, "z0": -0.04, "z1": 0.10},
        "dst_cav": {"c": [0, 0], "r": 0.09, "z0": -0.03, "z1": 0.08}}}}}))
    (h / "fluid_particles.json").write_text(json.dumps({"n": n, "origin": [0.0, 0.0, 0.0]}))
    start = [(src[0], src[1], src[2]) for _ in range(n)]
    buf = b""
    for t, pts in ((0.0, start), (10.0, water_xy)):
        buf += struct.pack("<f", t) + np.array(pts, np.float16).tobytes()
    (h / "fluid_particles.bin").write_bytes(buf)
    return str(tmp)


def _layout(src=(0.0, 0.0, 0.76), dst=(0.3, 0.0, 0.76)):
    return {"placements": [{"prim": "/World/Objects/Cup", "asset_id": "cup", "xyz": list(src)},
                           {"prim": "/World/Objects/Target", "asset_id": "target", "xyz": list(dst)}]}


def _cls(run_dir, layout, tags):
    return D.classify({"run_dir": run_dir, "layout_json": layout, "objects": {},
                       "result": {"failure_tags": tags, "checkpoints": {}}})


def test_water_resting_under_the_receiver_floor_is_a_judging_fault(tmp_path):
    """12-12 LIQ-2: the pour landed, the particles settled 5 mm under the floor the binding measured, all three
    layouts failed. No plan knob can fix that, so the doctor has to say where the fix belongs."""
    water = [(0.3, 0.0, 0.76 - 0.035)] * 40 + [(0.3, 0.0, 0.76)] * 60
    c = _cls(_run(tmp_path, water), _layout(), ["spilled", "goal_unmet:fluid_le"])
    assert c["type"] == "fluid_judge_floor"
    assert c["fluid"]["under_floor"] == 1.0
    assert "fluid_judge_floor" in D.NO_KNOB_TYPES and "CAVITY_FLOOR_PAD_M" in D.NO_KNOB_TYPES["fluid_judge_floor"]


def test_water_left_in_the_source_asks_for_more_tilt(tmp_path):
    """12-12 LIQ-2 at 105 deg: a wide shallow mug keeps a tenth of its water. That reads as too_little, not a spill."""
    water = [(0.0, 0.0, 0.76)] * 20 + [(0.3, 0.0, 0.76)] * 80
    c = _cls(_run(tmp_path, water), _layout(), ["too_little", "goal_unmet:fluid_ge"])
    assert c["type"] == "fluid_not_emptied" and c["fluid"]["in_src"] == 0.2
    p = D.rule_patch({"grasps": [{}], "repair_in_plan": {}}, c, [])
    assert p["patch"]["pour_tilt_deg"] == 135.0


def test_water_on_the_table_is_still_a_spill(tmp_path):
    water = [(0.3, 0.0, 0.76)] * 50 + [(0.55, 0.0, 0.72)] * 50
    c = _cls(_run(tmp_path, water), _layout(), ["spilled", "goal_unmet:fluid_le"])
    assert c["type"] == "fluid_spill"
    assert c["fluid"]["spilled"] == 0.5 and c["fluid"]["under_floor"] == 0.0


def test_a_layout_that_does_not_belong_to_the_run_gives_no_fractions(tmp_path):
    """style transfer rewrites the layout file; measuring an old run against it read as a huge spill"""
    run = _run(tmp_path, [(0.3, 0.0, 0.76)] * 100)
    ff = D.fluid_follow(run, _layout(src=(0.9, 0.9, 0.76)))
    assert "in_dst" not in ff and ff["pose_mismatch_m"] > 0.05


def test_the_agent_gets_the_liquid_notes_only_for_a_fluid_failure():
    assert "pour_tilt_deg" in D.agent_prompt({}, {"type": "fluid_not_emptied"}, [], 2)
    assert "Liquid tasks" not in D.agent_prompt({}, {"type": "grasp_missed"}, [], 2)


def test_the_pour_knobs_are_in_the_catalogue_and_clamped():
    from bmkgen.repair import KNOBS, validate_knobs
    assert "pour_tilt_deg" in KNOBS and "pour_hold_pts" in KNOBS
    assert validate_knobs({"pour_tilt_deg": 999, "pour_hold_pts": 3})[0] == {"pour_tilt_deg": 150.0,
                                                                            "pour_hold_pts": 20}


def test_the_live_pose_wins_over_the_layout(tmp_path):
    """12-12 LIQ-2 L0: the stream pushed the bowl 6 cm; measured against the layout the water read 0.93 inside,
    against the pose the run ended with 0.62 - and 0.62 is what the judge said."""
    water = [(0.3, 0.0, 0.76)] * 100
    run = _run(tmp_path, water)
    lay = _layout()
    assert D.fluid_follow(run, lay)["in_dst"] == 1.0
    moved = D.fluid_follow(run, lay, {"Cup": [0.0, 0.0, 0.76], "Target": [0.42, 0.0, 0.76]})
    assert moved["in_dst"] == 0.0 and moved["spilled"] == 1.0


def test_a_receiver_the_stream_pushed_away_is_its_own_failure(tmp_path):
    water = [(0.3, 0.0, 0.76)] * 60 + [(0.46, 0.0, 0.72)] * 40
    ev = {"run_dir": _run(tmp_path, water), "layout_json": _layout(), "objects": {},
          "objects_world": {"Cup": [0.0, 0.0, 0.76], "Target": [0.36, 0.0, 0.76]},
          "result": {"failure_tags": ["spilled", "goal_unmet:fluid_le"], "checkpoints": {}}}
    c = D.classify(ev)
    assert c["type"] == "fluid_receiver_pushed"
    assert D.rule_patch({"grasps": [{}]}, c, [])["patch"] == {"pour_lip_back_m": 0.03}


def test_evidence_that_cannot_reproduce_the_judge_stops_the_doctor(tmp_path):
    """12-12 LIQ-2 L0: measured against the layout the water read 0.93 inside with no spill, while the judge had
    failed the episode. A patch proposed on that would be a guess, so the doctor has to stop instead."""
    ev = {"run_dir": _run(tmp_path, [(0.3, 0.0, 0.76)] * 100), "layout_json": _layout(), "objects": {},
          "fluid_goal": {"min_in": 0.7, "max_spill": 0.1},
          "result": {"failure_tags": ["too_little", "spilled", "goal_unmet:fluid_ge"], "checkpoints": {}}}
    c = D.classify(ev)
    assert c["type"] == "evidence_disagrees"
    assert "evidence_disagrees" in D.NO_KNOB_TYPES
    # the same episode measured against the live poses: a diagnosis again
    ev["objects_world"] = {"Cup": [0.0, 0.0, 0.76], "Target": [0.42, 0.0, 0.76]}
    assert D.classify(ev)["type"] != "evidence_disagrees"


def test_the_goal_thresholds_come_from_the_card(tmp_path):
    art = tmp_path / "artifacts" / "s4_tasks" / "cards"
    art.mkdir(parents=True)
    (art / "t.yaml").write_text(
        "goal:\n  all:\n  - fluid_ge: {key: in_dst, min: 0.65}\n  - fluid_le: {key: spilled, max: 0.08}\n")
    assert D._fluid_goal(tmp_path / "artifacts", "t") == {"min_in": 0.65, "max_spill": 0.08}
    assert D._fluid_goal(tmp_path / "artifacts", "missing") == {}


def test_the_agent_is_told_to_read_end_poses_not_the_layout():
    assert "end pose" in D.AGENT_SYSTEM and "layout is only where it started" in D.AGENT_SYSTEM


def _plan_run(tmp: Path, water, pre_back: float):
    """a run dir plus the artifacts the standoff check reads: the pour step's plan and the episode's object sizes"""
    run = Path(_run(tmp / "run", water))
    (run / "targets.json").write_text(json.dumps({"objects_size": {"Cup": [0.14, 0.104, 0.10],
                                                                   "Target": [0.216, 0.216, 0.114]}}))
    art = tmp / "artifacts"
    (art / "s6_build" / "pour__t").mkdir(parents=True)
    (art / "s6_build" / "pour__t" / "L0_plan.json").write_text(json.dumps({"steps": [
        {"op": "pour", "obj": "cup", "container": "target", "pre_back": pre_back,
         "lip_local": [0.044, 0.0, 0.056], "aabb_c": [0.0, 0.0]}]}))
    return art, run


def test_a_source_parked_on_the_receiver_is_not_a_stream_push(tmp_path):
    """12-12 LIQ-2 L0: pre_back 0.1111 against a 10.8 cm bowl and a mug 7.0 cm wide from its centre leaves -2.3 cm,
    so the arm shoves the bowl before a drop is poured. Six pour-knob candidates failed on it; the doctor has to say
    the standoff is the thing to fix."""
    art, run = _plan_run(tmp_path, [(0.42, 0.0, 0.76)] * 40 + [(0.3, 0.0, 0.80)] * 60, 0.1111)
    so = D._pour_standoff(art, "pour__t", "L0", run)
    assert so["margin_m"] == -0.0229 and so["r_receiver_m"] == 0.108
    ev = {"run_dir": str(run), "layout_json": _layout(), "objects": {}, "pour_standoff": so,
          "objects_world": {"Cup": [0.0, 0.0, 0.76], "Target": [0.3, 0.06, 0.76]},
          "result": {"failure_tags": ["spilled", "goal_unmet:fluid_le"], "checkpoints": {}}}
    c = D.classify(ev)
    assert c["type"] == "fluid_standoff_short"
    assert "fluid_standoff_short" in D.NO_KNOB_TYPES and "s6" in D.NO_KNOB_TYPES["fluid_standoff_short"]


def test_a_sound_standoff_still_reads_as_a_stream_push(tmp_path):
    """the same evidence with the standoff the fixed planner gives (0.155) stays a stream push, knobs and all"""
    art, run = _plan_run(tmp_path, [(0.42, 0.0, 0.76)] * 40 + [(0.3, 0.0, 0.80)] * 60, 0.155)
    so = D._pour_standoff(art, "pour__t", "L0", run)
    assert so["margin_m"] > 0.005
    c = D.classify({"run_dir": str(run), "layout_json": _layout(), "objects": {}, "pour_standoff": so,
                    "objects_world": {"Cup": [0.0, 0.0, 0.76], "Target": [0.3, 0.06, 0.76]},
                    "result": {"failure_tags": ["spilled", "goal_unmet:fluid_le"], "checkpoints": {}}})
    assert c["type"] == "fluid_receiver_pushed"
