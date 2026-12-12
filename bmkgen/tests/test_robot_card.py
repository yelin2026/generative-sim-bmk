"""artifacts/s3_robot/robot_card.json is there for any project that provides a card, even when s3 never runs
(12-12: liq1/liq2/liq3 accepted with the posture check erroring out on a missing card)."""
import json
from pathlib import Path

from bmkgen.pipeline import Ctx, Project


def _proj(tmp: Path, provided) -> Project:
    return Project(name="t", out=str(tmp / "out"), scene={}, assets=[],
                   robot={"provided": {"card": provided}} if provided is not None else {},
                   llm={"enabled": False})


def test_provided_card_lands_in_the_project_artifacts(tmp_path):
    src = tmp_path / "other" / "robot_card.json"
    src.parent.mkdir()
    src.write_text(json.dumps({"arms": [{"name": "right"}], "source": {"card": "human"}}))
    ctx = Ctx(_proj(tmp_path, str(src)), llm_enabled=False)
    got = json.loads((ctx.art / "s3_robot" / "robot_card.json").read_text())
    assert got["arms"] == [{"name": "right"}]
    assert got["source"]["card"] == "provided"


def test_an_inline_card_lands_too(tmp_path):
    ctx = Ctx(_proj(tmp_path, {"arms": [{"name": "left"}]}), llm_enabled=False)
    assert json.loads((ctx.art / "s3_robot" / "robot_card.json").read_text())["arms"] == [{"name": "left"}]


def test_an_existing_card_is_never_overwritten(tmp_path):
    src = tmp_path / "other.json"
    src.write_text(json.dumps({"arms": [{"name": "right"}]}))
    p = _proj(tmp_path, str(src))
    dst = Path(p.out) / "artifacts" / "s3_robot" / "robot_card.json"
    dst.parent.mkdir(parents=True)
    dst.write_text('{"arms": "mine"}')
    Ctx(p, llm_enabled=False)
    assert json.loads(dst.read_text())["arms"] == "mine"


def test_no_provided_card_writes_nothing(tmp_path):
    ctx = Ctx(_proj(tmp_path, None), llm_enabled=False)
    assert not (ctx.art / "s3_robot").exists()
