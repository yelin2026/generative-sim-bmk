"""genie_task / primitives / s7 analysis on the g2m_orange fixture (host side, no simulator)."""
import json
from pathlib import Path

from bmkgen import genie_task, primitives
from bmkgen.schema import AssetMeta, Layout, SceneMeta, TaskSpec
from bmkgen.stages import s7_physics

FX = Path(__file__).parent / "fixtures" / "g2m_orange" / "artifacts"
TID = "pick_place__orange__wall_counter__T11"


def _load(name="L3"):
    task = TaskSpec.from_dict(json.loads((FX / "s4_tasks" / "tasks.json").read_text())[0])
    lay = Layout.load(FX / "s5_layout" / TID / f"{name}.json")
    scene = SceneMeta.load(FX / "s2_scene" / "scene_meta.json")
    assets = {"orange": AssetMeta.load(FX / "s1_annotate" / "orange.json")}
    return task, lay, scene, assets


def test_card_bindings_follow_layout_goal():
    task, lay, scene, assets = _load("L3")
    b = genie_task.card_bindings(task, lay, scene, assets)
    assert b["obj"] == "Orange"
    assert b["geo"]["goal_top_z"] == 0.75                      # T07 from the per-layout binding override
    assert set(task.bindings["geo_keys"]) <= set(b["geo"])
    assert len(b["geo"]["furniture"]) == 2                     # goal table + wall counter, as K02


def test_plan_binds_skills():
    task, lay, scene, assets = _load("L0")
    plan = primitives.build_plan(task, lay, scene, assets, genie_task.robot_cfg(type("P", (), {"robot": {}})(), None))
    ops = [s["op"] for s in plan["steps"]]
    assert ops == ["navigate", "grasp", "lift", "navigate", "place", "release"]
    assert plan["steps"][3]["path"][-1] == [-4.28, -6.29, -90.0]
    assert plan["steps"][4]["target"] == [-4.38, -6.83, 0.723]
    assert abs(plan["steps"][1]["center_z"] - 0.869) < 1e-6


def test_expand_skills_loop():
    out = primitives.expand_skills(["navigate(src)", "for o in objs: grasp(o), place_in(o, cart)"], {"objs": ["a", "b"]})
    assert [p for p, _ in out] == ["navigate", "grasp", "place_in", "grasp", "place_in"]
    assert out[3][1][0] == ("@obj", "b", 0)


def test_init_states_block_idempotent(tmp_path):
    gs = tmp_path
    (gs / "benchmark/config").mkdir(parents=True)
    f = gs / "benchmark/config/robot_init_states.py"
    f.write_text("TASK_INFO_DICT = {}\nX = 1\n")
    rc = dict(genie_task.G2_DEFAULTS)
    genie_task.update_init_states(gs, "p", ["a", "b"], rc)
    once = f.read_text()
    genie_task.update_init_states(gs, "p", ["a", "b"], rc)
    assert f.read_text() == once and once.count("# >>> bmkgen p") == 1 and "X = 1" in once


def test_s7_analyze(tmp_path):
    fr = lambda t, x: {"t": t, "objects": {"Orange": {"pos": [x, 0, 0.87], "quat": [1, 0, 0, 0]}}, "joints": {}, "robot_contacts": []}
    p = tmp_path / "states.jsonl"
    p.write_text("\n".join(json.dumps(fr(t, x)) for t, x in [(0.1, 0.0), (0.6, 0.0), (3.0, 0.001)]))
    assert s7_physics.analyze(p)["ok"]
    p.write_text("\n".join(json.dumps(fr(t, x)) for t, x in [(0.1, 0.0), (0.6, 0.0), (3.0, 0.02)]))
    r = s7_physics.analyze(p)
    assert not r["ok"] and "Orange" in r["bad_objects"]
