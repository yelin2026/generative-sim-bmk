"""robot plugins (bmkgen/robot_api.py): core robots never touch a plugin; a plugin found through BMKGEN_ROBOT_PLUGINS
owns its preset / kind / hand, adds its digest to the stage hashes and its hooks replace the core's"""
import textwrap
from pathlib import Path

import pytest
import yaml

from bmkgen import pipeline as P
from bmkgen import robot_api, robot_presets

PKG = textwrap.dedent('''
    from bmkgen.robot_api import RobotPlugin
    class Toy(RobotPlugin):
        name = "toy"
        presets = {"toyarm": {"id": "toy_arm", "kind": "toy", "sim": "toy_isaac", "urdf": "/toy.urdf"}}
        kinds = ("toy",)
        hands = {"toyhand": {"grip_force": 3.0}}
        sim_backends = {"toy_isaac": ("s6_build",)}
        stance_geom = {"toy": {"ITEM_X": (0.3, 0.4)}}
        def finalize_project(self, d):
            d["robot"] = dict(d["robot"], finalized=True)
            return d
    PLUGIN = Toy()
''')


@pytest.fixture
def toy(tmp_path, monkeypatch):
    d = tmp_path / "toyrepo" / "bmk_robot_toy"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text(PKG)
    monkeypatch.setenv(robot_api.ENV, str(tmp_path / "toyrepo"))
    monkeypatch.setattr(robot_api, "ROBOTS_DIR", tmp_path / "no_robots_dir")
    robot_api.discover(refresh=True)
    yield robot_api.get("toy")              # monkeypatch restores env / ROBOTS_DIR: discover() rescans on the next call


def test_core_robots_need_no_plugin(monkeypatch):
    monkeypatch.setattr(robot_api, "discover", lambda refresh=False: (_ for _ in ()).throw(AssertionError("discover")))
    for r in (None, {}, {"preset": "g2"}, robot_presets.expand(None), robot_presets.expand({"preset": "g1"}),
              {"id": "my_arm", "urdf": "/r.urdf"}, {"hand": "gripper"}):
        assert robot_api.plugin_for(r) is None and robot_api.digest_for(r) == ""


def test_plugin_owns_preset_kind_hand(toy):
    r = robot_presets.expand({"preset": "toyarm"})
    assert r["kind"] == "toy" and robot_api.plugin_for(r) is toy and robot_api.stage_plugin(r) is toy
    assert robot_api.plugin_for({"hand": "toyhand"}) is toy and robot_api.plugin_for({"plugin": "toy"}) is toy
    assert robot_presets.builds_here(r, "s6_build") and not robot_presets.builds_here(r, "s8_oracle")
    assert robot_api.stance_geom("toy") == {"ITEM_X": (0.3, 0.4)} and robot_api.stance_geom("g1") is None
    assert robot_api.digest_for(r).startswith("toy:")
    with pytest.raises(LookupError):
        robot_api.get("nope")
    with pytest.raises(LookupError):
        robot_api.plugin_for({"hand": "no_such_hand"})
    with pytest.raises(ValueError):
        robot_presets.expand({"preset": "no_such_preset"})


def test_project_load_and_stage_hash(toy, tmp_path):
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump({"name": "t", "out": str(tmp_path / "out"), "scene": {}, "assets": [],
                                 "robot": {"preset": "toyarm"}, "llm": {"enabled": False}}))
    pr = P.Project.load(str(p))
    assert pr.robot["finalized"] is True and pr.robot["kind"] == "toy"
    ctx = P.Ctx(pr, llm_enabled=False)
    import importlib
    mod = importlib.import_module("bmkgen.stages.s3_robot")
    h1 = P._hash_inputs(ctx, mod, "s3_robot")
    toy._digest = "0" * 16                         # plugin code changed -> the stage reruns
    assert P._hash_inputs(ctx, mod, "s3_robot") != h1


def test_robot_api_is_not_a_stage_input():
    import importlib
    for st in ("s1b_physics", "s3_robot", "s5_layout", "s6_build", "s8_oracle"):
        m = importlib.import_module(f"bmkgen.stages.{st}")
        names = {f.name for f in P._code_closure(Path(m.__file__), getattr(m, "CODE_DEPS", []))}
        assert "robot_api.py" not in names and not any(n.startswith("r1pro") for n in names)
