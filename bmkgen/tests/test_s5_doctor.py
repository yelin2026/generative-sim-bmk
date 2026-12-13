"""s5 doctor: evidence clustering, knob validation / patching, the propose -> probe loop (fake LLM and probes)"""
import json
from pathlib import Path

from bmkgen import s5_doctor as D

PROJ = {"name": "p", "out": "/x", "layout": {"place_reach_max_m": 0.95},
        "robot": {"id": "g2_crsb_90d"},
        "tasks": {"capability": [{"id": "t1", "template": "cart_to_surface", "src": "shelf_a", "dst": "shelf_a",
                                  "bind": {"obj": "box", "lie": True}}]}}


def _src(tmp_path: Path) -> Path:
    src = tmp_path / "out"
    (src / "artifacts" / "s2_scene").mkdir(parents=True)
    (src / "artifacts" / "s2_scene" / "scene_meta.json").write_text(json.dumps({"surfaces": [
        {"name": "shelf_a", "kind": "shelf", "top_z": 0.4, "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]},
        {"name": "table_b", "kind": "table", "top_z": 0.75, "polygon": [[2, 0], [3, 0], [3, 1], [2, 1]]}]}))
    return src


def test_diag_clusters_mask_numbers_and_summarise_clearance():
    lines = [{"task": "t1", "ok": False, "kind": "carry", "stance": [1, 2],
              "error": f"carry: no grasp branch clears the scene (best {b} m < 0.04; 12 branches failed)",
              "replans": [["carry", "carry: x 0.01"]]} for b in (0.01, 0.02, 0.03)]
    lines.append({"task": "t1", "ok": True, "kind": None, "error": "", "stance": [3, 4]})
    ev = D.diag_evidence(lines)
    assert ev["checked"] == 4 and ev["passed"] == 1
    f = ev["failures"][0]
    assert f["n"] == 3 and f["kind"] == "carry"
    assert f["best_clearance_m"] == {"n": 3, "min": 0.01, "median": 0.02, "max": 0.03} and f["need_m"] == 0.04
    assert ev["stances_passed"] == [[3, 4]]
    assert ev["replans"][0]["n"] == 3


def test_validate_clamps_and_drops(tmp_path):
    cat = D.knob_catalogue(PROJ, "t1", allow_quality=False)
    assert cat["layout"]["place_reach_max_m"]["current"] == 0.95
    assert cat["task"]["bind.lie"]["current"] is True and "posture" not in cat
    patch, dropped = D.validate({"layout": {"place_reach_max_m": 3.0, "bogus": 1, "door_handle_x": [0.9, 0.7]},
                                 "task": {"dst": "table_b", "src": "nowhere", "bind.lie": False},
                                 "posture": {"cross_m": 0.3}}, cat, ["shelf_a", "table_b"])
    assert patch == {"layout": {"place_reach_max_m": 1.0, "door_handle_x": [0.7, 0.9]},
                     "task": {"dst": "table_b", "bind.lie": False}}
    assert any("bogus" in d for d in dropped) and any("nowhere" in d for d in dropped)
    assert any(d.startswith("posture") for d in dropped)


def test_quality_knobs_only_when_allowed():
    cat = D.knob_catalogue(PROJ, "t1", allow_quality=True)
    assert cat["posture"]["cross_m"]["current"] == 0.20 and cat["posture"]["cross_m"]["quality"]
    p, _ = D.validate({"posture": {"cross_m": 5}}, cat, [])
    assert p == {"posture": {"cross_m": 0.4}}


def test_apply_patch_does_not_touch_the_input():
    p = D.apply_patch(PROJ, "t1", {"layout": {"irm_bearing_max_deg": 70}, "task": {"dst": "table_b", "bind.lie": False},
                                   "posture": {"cross_m": 0.25}})
    cap = p["tasks"]["capability"][0]
    assert cap["dst"] == "table_b" and cap["bind"] == {"obj": "box", "lie": False}
    assert p["layout"] == {"place_reach_max_m": 0.95, "irm_bearing_max_deg": 70}
    assert p["robot"]["posture"] == {"cross_m": 0.25}
    assert PROJ["tasks"]["capability"][0]["dst"] == "shelf_a" and "irm_bearing_max_deg" not in PROJ["layout"]


def test_loop_stops_when_a_patch_reaches_the_target(tmp_path):
    src = _src(tmp_path)
    prompts = []

    def ask(system, prompt, schema):
        # the prompt is the field notes (bmkgen/field_notes.py) followed by the evidence JSON
        prompts.append(json.loads(prompt[prompt.index('{"evidence"'):]))
        r = len(prompts)
        return {"diagnosis": f"d{r}", "code_suspects": ["carry clearance rule"] if r == 1 else [],
                "experiments": [{"name": f"r{r}a", "patch": {"layout": {"irm_bearing_max_deg": 40 + 10 * r}}},
                                {"name": "dup", "patch": {"layout": {"irm_bearing_max_deg": 40 + 10 * r}}},
                                {"name": f"r{r}b", "patch": {"task": {"dst": "table_b"}}}]}

    def probe(patch, d):
        ok = 3 if patch.get("layout", {}).get("irm_bearing_max_deg") == 60 else 0
        return {"patch": patch, "accepted": ok, "tries": 50, "wall_s": 1.0, "rejected": {"plan": 50 - ok}}

    res = D.run_doctor(PROJ, tmp_path / "p.yaml", src, "t1", ask, probe, tmp_path / "doc", rounds=3, per_round=3,
                       target=2)
    assert len(prompts) == 2                       # round 2 solved it
    assert prompts[1]["probed"][0]["name"] == "baseline"     # round 2 sees the baseline and round 1 probes
    assert res["solved"] and res["best"]["patch"] == {"layout": {"irm_bearing_max_deg": 60}}
    assert json.loads((tmp_path / "doc" / "best_patch.json").read_text()) == {"layout": {"irm_bearing_max_deg": 60}}
    skipped = [h for h in json.loads((tmp_path / "doc" / "history.json").read_text())["probes"] if h.get("skipped")]
    assert [h["name"] for h in skipped] == ["dup", "dup", "r2b"]   # same patch twice in a round, r2b = r1b
    md = (tmp_path / "doc" / "report.md").read_text()
    assert "carry clearance rule" in md and "solved: True" in md


def test_loop_unsolved_without_progress(tmp_path):
    src = _src(tmp_path)
    ask = lambda s, p, sch: {"diagnosis": "x", "experiments": [{"name": "a", "patch": {"layout": {"plan_attempts_max": 11}}}]}
    probe = lambda patch, d: {"patch": patch, "accepted": 0, "tries": 50, "wall_s": 1.0}
    res = D.run_doctor(PROJ, tmp_path / "p.yaml", src, "t1", ask, probe, tmp_path / "doc", rounds=3, per_round=2,
                       target=2)
    assert not res["solved"] and not (tmp_path / "doc" / "best_patch.json").exists()
    assert len(res["diagnoses"]) == 2              # round 2 proposed only an already probed patch -> stop


def test_keep_task_removes_task_knobs_and_report_flags_task_patches(tmp_path):
    assert "task" not in D.knob_catalogue(PROJ, "t1", False, keep_task=True)
    src = _src(tmp_path)
    ask = lambda s, p, sch: {"diagnosis": "x", "code_suspects": [],
                             "experiments": [{"name": "a", "why": "", "patch": '{"task": {"dst": "table_b"}}'}]}
    probe = lambda patch, d: {"patch": patch, "accepted": 2 if patch else 0, "tries": 9, "wall_s": 1.0}
    res = D.run_doctor(PROJ, tmp_path / "p.yaml", src, "t1", ask, probe, tmp_path / "doc", rounds=1, target=2)
    assert res["solved"] and res["task_patch"]
    assert "another BMK" in (tmp_path / "doc" / "report.md").read_text()
