"""the s1b grasp gate: refuse a task whose object nothing could hold, before s5 draws"""
import json

import pytest

from bmkgen import grasp_gate as G


def _s1b(art, aid, grasps):
    d = art / "s1b_physics"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{aid}.json").write_text(json.dumps({"tests": {"grasp_hold": {"grasps": grasps}}}))


def test_an_asset_s1b_never_tested_has_no_verdict(tmp_path):
    assert G.grasp_hold(tmp_path, "never_seen") is None
    assert G.verdict(tmp_path, {"obj": "never_seen"}) is None


def test_an_asset_no_kind_held_is_refused(tmp_path):
    _s1b(tmp_path, "jar", [{"kind": "top", "pass": False}, {"kind": "pinch", "pass": False}])
    v = G.verdict(tmp_path, {"obj": "jar", "dst": "table"})
    assert v and v["asset_id"] == "jar" and v["binding"] == "obj"
    assert v["failed_kinds"] == ["pinch", "top"] and "no grasp kind held" in v["why"]


def test_a_single_failed_kind_is_not_a_verdict(tmp_path):
    """measured on disk: s1b tried only "top" on the lotion and it failed, yet five tasks holding it passed"""
    _s1b(tmp_path, "lotion", [{"kind": "top", "pass": False}])
    assert G.grasp_hold(tmp_path, "lotion") == {"held": [], "failed": ["top"]}
    assert G.verdict(tmp_path, {"obj": "lotion"}) is None


def test_one_kind_that_held_keeps_the_task(tmp_path):
    """44 of the 68 asset-level failures had a kind that held - that is the doctor's job, not the gate's"""
    _s1b(tmp_path, "pen", [{"kind": "top", "pass": False}, {"kind": "pinch", "pass": True}])
    assert G.grasp_hold(tmp_path, "pen") == {"held": ["pinch"], "failed": ["top"]}
    assert G.verdict(tmp_path, {"obj": "pen"}) is None


def test_the_kind_falls_back_to_the_candidate_grasp_at_the_same_index(tmp_path):
    d = tmp_path / "s1b_physics"
    d.mkdir(parents=True)
    (d / "mug.json").write_text(json.dumps({"grasps": [{"kind": "side"}, {"kind": "top"}],
                                            "tests": {"grasp_hold": {"grasps": [{"pass": False}, {"pass": True}]}}}))
    assert G.grasp_hold(tmp_path, "mug") == {"held": ["top"], "failed": ["side"]}


def test_results_with_no_nameable_kind_give_no_verdict(tmp_path):
    _s1b(tmp_path, "blob", [{"pass": False}, {"pass": False}])
    assert G.grasp_hold(tmp_path, "blob") is None
    assert G.verdict(tmp_path, {"obj": "blob"}) is None


def test_any_bound_object_can_trip_it_not_just_obj(tmp_path):
    _s1b(tmp_path, "tray", [{"kind": "top", "pass": False}, {"kind": "pinch", "pass": False}])
    assert G.verdict(tmp_path, {"obj_b": "tray"})["asset_id"] == "tray"
    assert G.verdict(tmp_path, {"src": "counter", "n": 3, "flag": True}) is None


def test_an_empty_grasp_hold_is_silence_not_a_verdict(tmp_path):
    _s1b(tmp_path, "box", [])
    assert G.grasp_hold(tmp_path, "box") is None
