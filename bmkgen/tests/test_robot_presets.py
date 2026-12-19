"""robot presets (g2 default, own robots; plugin presets such as g1 / r1pro: their repos' tests) and the capability gate: a robot no simulator backend can run
stops after s5 instead of reaching the genie_sim stages"""
import json
from pathlib import Path

import pytest
import yaml

from bmkgen import pipeline as P
from bmkgen import robot_presets as R

REPO = Path(__file__).resolve().parents[2]


def test_default_and_presets():
    d = R.expand(None)
    assert d["preset"] == "g2" and d["platform"] == "g2_crsb_90d" and R.kind(d) == "g2" and R.level(d) == "sim"
    with pytest.raises(ValueError):
        R.expand({"preset": "nope"})


def test_section_without_preset_is_unchanged():
    old = {"id": "g2_crsb_90d", "platform": "g2_crsb_90d", "robot_cfg": "G2_crsB_90d_wbc.json", "mobile": True,   # a G2 project's section
           "urdf": "{genie_sim}/source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf",
           "usd": "{assets_root}/robot/G2_crsB_90d/robot_full_body_collision.usda"}
    assert R.expand(old) == old and R.kind(old) == "g2" and R.level(old) == "sim"
    own = {"id": "my_arm", "urdf": "/r.urdf", "usd": "/r.usd"}
    assert R.expand(own) == own and R.kind(own) == "generic" and R.level(own) == "kinematic"
    assert "robot.sim" in R.why_kinematic(own)
    assert R.sim_backend(dict(own, sim="genie")) == "genie" and R.level(dict(own, sim="genie")) == "sim"
    assert R.sim_backend(dict(old, sim="none")) is None


def test_project_load_expands_the_preset(tmp_path):
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump({"name": "t", "out": str(tmp_path / "out"), "scene": {}, "assets": []}))
    assert P.Project.load(str(p)).robot["platform"] == "g2_crsb_90d"                     # no robot section = G2


def test_kinematic_robot_stops_before_the_sim_stages(tmp_path):
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump({"name": "t", "out": str(tmp_path / "out"), "scene": {}, "assets": [],
                                 "robot": {"id": "my_arm", "urdf": "/r.urdf"}, "llm": {"enabled": False}}))
    ctx = P.Ctx(P.Project.load(str(p)), llm_enabled=False)
    summary, stopped = P._run_stages(ctx, str(p), P.STAGES.index("s6_build"), None, set(), None, True)
    assert summary == {"s6_build": "skipped_kinematic"} and stopped == "kinematic_only"
    st = json.loads((tmp_path / "out" / "state.json").read_text())
    assert st["s6_build"]["status"] == "skipped_kinematic"
    assert "pipeline.kinematic_only" in {i["id"] for i in json.loads((tmp_path / "out" / "review.json").read_text())}


def test_presets_module_is_not_a_stage_input():
    import importlib
    for st in ("s3_robot", "s6_build", "s8_oracle"):
        m = importlib.import_module(f"bmkgen.stages.{st}")
        assert "robot_presets.py" not in {f.name for f in P._code_closure(Path(m.__file__), getattr(m, "CODE_DEPS", []))}
