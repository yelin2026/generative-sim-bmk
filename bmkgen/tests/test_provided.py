"""information the inputs ship (bmkgen/provided.py): used as given, the computing step skipped, the rest computed"""
import json
import shutil
import types
from pathlib import Path

import pytest
import yaml

from bmkgen import provided as PV
from bmkgen import sitecfg
from bmkgen.pipeline import run
from bmkgen.schema import AssetMeta

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "projects" / "kosmo_teahouse.yaml"
GRASP = {"pos": [0.0, 0.0, 0.03], "approach": [0, 0, -1], "closing": [1, 0, 0], "width_m": 0.07, "kind": "top",
         "score": 1.0, "source": "provided"}


def _ctx(tmp, assets=(), scene=None, robot=None):
    p = types.SimpleNamespace(assets=list(assets), scene=scene or {}, robot=robot or {})
    return types.SimpleNamespace(p=p, local=lambda x: x, log=lambda *_: None,
                                 path=lambda *parts: (tmp.joinpath(*parts).parent.mkdir(parents=True, exist_ok=True)
                                                      or tmp.joinpath(*parts)))


def test_load_sidecar_inline_and_digest(tmp_path):
    a = tmp_path / "mug"
    a.mkdir()
    (a / "mug.usd").write_text("#usda 1.0\n")
    (a / "phys.usda").write_text("#usda 1.0\n")
    (a / "bmk_provided.json").write_text(json.dumps({"annotation": {"category": "cup"}, "hold": {"stable": True}}))
    (a / "mug.bmk_provided.json").write_text(json.dumps({"annotation": {"category": "mug", "name_zh": "马克杯"},
                                                         "physics": {"usd": "phys.usda", "verified": True}}))
    d = PV.load(str(a / "mug.usd"))                       # the <stem> sidecar wins over the directory one
    assert d["annotation"] == {"category": "mug", "name_zh": "马克杯"} and "hold" not in d
    assert d["physics"]["usd"] == str((a / "phys.usda").resolve())          # relative to the sidecar
    assert PV.load(str(a))["annotation"]["category"] == "cup"              # input given as a directory
    d = PV.load(str(a / "mug.usd"), {"annotation": {"name_zh": "杯子"}, "hold": {"stable": True}})
    assert d["annotation"] == {"category": "mug", "name_zh": "杯子"} and d["hold"]["stable"]   # project over sidecar
    ctx = _ctx(tmp_path, [{"id": "mug", "path": str(a / "mug.usd"), "meta": {"mass_kg": 0.3}},
                          {"id": "x", "path": str(tmp_path / "none.usd")}])
    assert PV.asset(ctx, ctx.p.assets[0])["normalized"] == {"mass_kg": 0.3}  # older key assets[].meta
    assert PV.asset(ctx, ctx.p.assets[1]) == {}
    d1 = PV.digest(ctx, (("asset", "physics"),))
    (a / "phys.usda").write_text("#usda 1.0\n# changed\n")                  # a provided file's content counts
    assert d1 and PV.digest(ctx, (("asset", "physics"),)) != d1
    assert PV.digest(ctx, (("asset", "hold"), ("scene", "scene_meta"))) == ""   # nothing given: '' (old cache keys)


@pytest.fixture
def orange(tmp_path):
    if not PROJECT.exists():
        pytest.skip("the G2 Kosmo project is not part of this package")
    d = sitecfg.expand_project(yaml.safe_load(PROJECT.read_text()))
    a = next(x for x in d["assets"] if x["id"] == "orange")
    if not Path(a["path"]).exists():
        pytest.skip("Kosmo assets not on this machine")
    return d, a


def _write(tmp, d, assets):
    d = dict(d, out=str(tmp / "out"), llm={"enabled": False}, assets=assets)
    p = tmp / "p.yaml"
    p.write_text(yaml.safe_dump(d))
    return p, Path(d["out"])


def test_s0_s1_use_provided(tmp_path, orange):
    d, a = orange
    prov = {"normalized": {"usd": a["path"], "mass_kg": 0.2},
            "annotation": {"category": "fruit", "name_zh": "脐橙", "aliases": ["navel orange"], "grasps": [GRASP],
                           "stable_poses": [[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]],
                           "static_friction": 0.8, "dynamic_friction": 0.7, "restitution": 0.2}}
    p, out = _write(tmp_path, d, [{"id": "orange", "path": a["path"], "provided": prov}])
    assert run(str(p), only=["s0_ingest", "s1_annotate"], llm=False) == {"s0_ingest": "ok", "s1_annotate": "ok"}
    m0 = AssetMeta.load(out / "artifacts" / "s0_ingest" / "orange" / "meta.json")
    assert m0.src == a["path"] and m0.source["usd"] == "provided" and m0.mass_kg == 0.2   # no wrapper layer
    m = AssetMeta.load(out / "artifacts" / "s1_annotate" / "orange.json")
    assert (m.category, m.name_zh, m.aliases) == ("fruit", "脐橙", ["navel orange"])
    assert len(m.grasps) == 1 and m.grasps[0].width_m == 0.07                  # no grasp sampling
    assert m.stable_poses == prov["annotation"]["stable_poses"] and m.source["stable_poses"] == "provided"
    assert (m.static_friction, m.restitution, m.mass_kg) == (0.8, 0.2, 0.2)
    assert all(m.source[k] == "provided" for k in ("category", "grasps", "static_friction", "restitution"))
    # the same information as a sidecar next to a copy of the asset
    cp = tmp_path / "orange_copy"
    shutil.copytree(Path(a["path"]).parent, cp)
    (cp / "orange.bmk_provided.json").write_text(json.dumps({"annotation": {"category": "fruit", "name_zh": "血橙"}}))
    (tmp_path / "b").mkdir()
    p2, out2 = _write(tmp_path / "b", d, [{"id": "orange", "path": str(cp / "orange.usd")}])
    assert run(str(p2), only=["s0_ingest", "s1_annotate"], llm=False) == {"s0_ingest": "ok", "s1_annotate": "ok"}
    m2 = AssetMeta.load(out2 / "artifacts" / "s1_annotate" / "orange.json")
    assert m2.name_zh == "血橙" and m2.source["name_zh"] == "provided" and len(m2.grasps) > 1   # grasps computed


def test_s1b_apply_provided():
    from bmkgen.stages.s1b_physics import apply_provided
    m = AssetMeta(asset_id="cup", src="", usd="")
    e = {"params": {"mass_kg": {"value": 0.5, "source": "code", "range": [0.4, 0.6]}}, "wheeled": False}
    g = apply_provided(m, e, {"params": {"mass_kg": {"value": 0.3, "range": [0.28, 0.32]}, "static_friction": 0.9}})
    assert g == {"params": ["mass_kg", "static_friction"], "skip_tests": False, "usd": None}
    assert e["params"]["mass_kg"] == {"value": 0.3, "source": "provided", "range": [0.28, 0.32]}
    sf = e["params"]["static_friction"]
    assert sf["value"] == 0.9 and sf["source"] == "provided" and sf["range"][0] <= 0.9 <= sf["range"][1]
    assert sf["bounds"] == [0.9, 0.9]          # a new parameter gets bounds too (the Isaac job reads them)
    assert apply_provided(m, e, {"verified": True})["skip_tests"]
    assert apply_provided(m, e, {"usd": "/x/physics.usda"}) == {"params": [], "skip_tests": True, "usd": "/x/physics.usda"}


def test_s2_scene_meta_dict(tmp_path):
    from bmkgen.stages import s2_scene
    sm = {"scene_id": "s", "scene_usd": "/s.usda", "surfaces": [{"name": "t", "top_z": 0.75, "polygon": [[0, 0], [1, 0], [1, 1]],
                                          "free_polygon": [[0, 0], [1, 0], [1, 1]]}]}
    ctx = _ctx(tmp_path, scene={"usd": str(tmp_path / "s.usda"), "provided": {"scene_meta": sm}})
    assert s2_scene.provided(ctx) and (tmp_path / "s2_scene" / "scene_meta.json").is_file()
    assert not s2_scene.provided(_ctx(tmp_path, scene={"usd": str(tmp_path / "s.usda")}))


def test_hold_provided_s6_s7(tmp_path, monkeypatch):
    from bmkgen.stages import s6_build, s7_physics
    man = [{"task": "t_l0", "task_id": "t", "layout": "L0", "objects": [{"asset_id": "cup"}]},
           {"task": "t_l1", "task_id": "t", "layout": "L1", "objects": [{"asset_id": "cup"}, {"asset_id": "jug"}]}]
    assets = [{"id": "cup", "path": "", "provided": {"hold": {"stable": True}}}, {"id": "jug", "path": ""}]
    assert s6_build.mark_hold_provided(_ctx(tmp_path, assets, scene={"usd": ""}), man) == 0     # scene not declared
    ctx = _ctx(tmp_path, assets, scene={"usd": "", "provided": {"hold": {"stable": True}}})
    assert s6_build.mark_hold_provided(ctx, man) == 1
    assert man[0]["hold_provided"] and "hold_provided" not in man[1]
    # s7: the marked layout writes a provided report and starts no episode
    ctx.art, ctx.out = tmp_path / "art", tmp_path
    ctx.path = lambda *parts: ((ctx.art.joinpath(*parts)).parent.mkdir(parents=True, exist_ok=True) or ctx.art.joinpath(*parts))
    started = []
    monkeypatch.setattr(s7_physics, "selected", lambda c, m: m)
    monkeypatch.setattr(s7_physics.genie_task, "load_manifest", lambda c: [dict(e) for e in man[:1]])
    monkeypatch.setattr(s7_physics, "layout_key", lambda c, s, e: "k")
    monkeypatch.setattr(s7_physics, "reusable", lambda f, k: None)
    monkeypatch.setattr(s7_physics.episode_plan, "enabled", lambda cfg: False)
    monkeypatch.setattr(s7_physics.S8, "ocfg", lambda c: {})
    monkeypatch.setattr(s7_physics, "run_episode", lambda *a, **k: started.append(a))
    import bmkgen.stages.s1b_physics as S1B
    monkeypatch.setattr(S1B, "sim_rate", lambda c, card=None: (60, "free_base"))
    r = s7_physics.run(ctx)
    assert r["ok"] and r["layouts"] == {"t/L0": True} and not started
    rep = json.loads((ctx.art / "s7_physics" / "t" / "L0.json").read_text())
    assert rep["provided"] and rep["run_dir"] is None
