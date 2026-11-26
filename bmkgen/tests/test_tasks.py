"""s4 on a hand-made fixture: enumeration, mobile share, judge cards in the bmk dialect."""
import json
from pathlib import Path

from bmkgen.pipeline import Ctx, Project
from bmkgen.schema import AssetMeta, Grasp, Joint, SceneMeta, Surface
from bmkgen.stages import s4_tasks


def _sq(x, y, w, h):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def make_fixture(tmp: Path) -> Ctx:
    p = Project(name="t", out=str(tmp / "out"), scene={}, assets=[], robot={},
                tasks={"templates": ["pick_place", "put_in_container", "open_articulated", "open_then_pick", "push_then_load", "fetch_from_shelf"],
                       "max_tasks": 10, "require_mobile_share": 0.6}, llm={"enabled": False})
    ctx = Ctx(p, llm_enabled=False)
    g = Grasp((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.07)
    for aid, cat, size in [("orange", "orange", (0.074, 0.074, 0.064)), ("cola", "beverage_bottle", (0.066, 0.066, 0.12))]:
        AssetMeta(aid, "x", "y", category=cat, name_zh=aid, size_m=size, mass_kg=0.2, grasps=[g]).save(ctx.path("s1_annotate", f"{aid}.json"))
    AssetMeta("shopping_cart", "x", "y", category="shopping_cart", size_m=(0.8, 0.5, 0.9), mass_kg=12,
              container_inner={"lo": [-0.3, -0.2, 0.07], "hi": [0.3, 0.2, 0.4]}).save(ctx.path("s1_annotate", "shopping_cart.json"))
    AssetMeta("microwave", "x", "y", category="microwave", size_m=(0.5, 0.35, 0.3), mass_kg=10.5, articulated=True,
              joints=[Joint("door_hinge", "revolute", (0, 0, 1), 0, 1.85)]).save(ctx.path("s1_annotate", "microwave.json"))
    SceneMeta("kosmo", "scene.usda", surfaces=[
        Surface("wall_counter", 0.836, _sq(-3.9, -3.7, 0.4, 5.9), _sq(-3.8, -3.7, 0.25, 5.9), "counter"),
        Surface("T07", 0.75, _sq(-8.8, -2.6, 0.8, 0.8), _sq(-8.75, -2.55, 0.7, 0.7)),
        Surface("T11", 0.723, _sq(-4.6, -7.9, 0.65, 1.1), _sq(-4.55, -7.85, 0.55, 1.0)),
    ]).save(ctx.path("s2_scene", "scene_meta.json"))
    return ctx


def test_s4(tmp_path):
    ctx = make_fixture(tmp_path)
    res = s4_tasks.run(ctx)
    assert res["ok"] and res["tasks"] == 10, res
    specs = s4_tasks.load_tasks(ctx)
    assert sum(s.requires_mobile for s in specs) >= 6
    assert {s.template for s in specs} >= {"pick_place", "open_articulated", "push_then_load"}
    import yaml
    for s in specs:
        card = yaml.safe_load(Path(s.card_yaml).read_text())
        assert card["steps"] and card["goal"] and card["failure_tags"]


def test_s11_on_fixture(tmp_path):
    from bmkgen.stages import s11_freeze
    ctx = make_fixture(tmp_path)
    s4_tasks.run(ctx)
    res = s11_freeze.run(ctx)
    assert res["ok"] and Path(res["report"]).exists()
    assert "K10" in Path(res["report"]).read_text()
