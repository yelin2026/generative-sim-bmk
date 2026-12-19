"""s0_ingest + s1_annotate on the real Kosmo assets of projects/kosmo_teahouse.yaml (LLM off, temp out dir),
plus synthetic checks of the geometry helpers and the bare-mesh ingest path."""
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh
import yaml

from bmkgen import geom
from bmkgen import sitecfg
from bmkgen.pipeline import run
from bmkgen.schema import AssetMeta

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "projects" / "kosmo_teahouse.yaml"
pytestmark = pytest.mark.skipif(not PROJECT.exists(), reason="the G2 Kosmo project is not part of this package")


def _project(tmp, assets=None):
    d = sitecfg.expand_project(yaml.safe_load(PROJECT.read_text()))
    d["out"] = str(tmp / "out")
    d["llm"] = {"enabled": False}
    if assets is not None:
        d["assets"] = assets
    p = tmp / "p.yaml"
    p.write_text(yaml.safe_dump(d))
    return p, Path(d["out"])


@pytest.fixture(scope="module")
def kosmo(tmp_path_factory):
    d = sitecfg.expand_project(yaml.safe_load(PROJECT.read_text()))
    missing = [a["path"] for a in d["assets"] if not Path(a["path"]).exists()]
    if missing:
        pytest.skip(f"assets not on this machine: {missing}")
    p, out = _project(tmp_path_factory.mktemp("kosmo"))
    res = run(str(p), only=["s0_ingest", "s1_annotate"], llm=False)
    assert res == {"s0_ingest": "ok", "s1_annotate": "ok"}
    metas = {f.stem: AssetMeta.load(f) for f in (out / "artifacts" / "s1_annotate").glob("*.json")}
    review = {it["id"]: it for it in json.loads((out / "review.json").read_text())}
    return metas, review, out


def test_all_assets_annotated(kosmo):
    metas, review, _ = kosmo
    assert set(metas) == {"orange", "apple", "grape_juice", "orange_juice", "cola", "shopping_cart", "microwave"}
    assert not [k for k, v in review.items() if v["blocking"] and k.startswith(("s0.", "s1."))]
    for m in metas.values():
        assert Path(m.usd).exists() and m.category != "unknown" and m.name_zh
        assert all(v in ("provided", "code", "llm", "human", "default") for v in m.source.values()), m.source


def test_orange(kosmo):
    m = kosmo[0]["orange"]
    assert np.allclose(m.size_m, (0.0744, 0.0743, 0.0641), atol=0.002)
    assert m.category == "fruit" and m.name_zh == "橙子" and m.source["category"] == "provided"
    assert abs(m.mass_kg - 0.174) < 0.002 and m.source["mass_kg"] == "provided"
    assert m.grasps and all(g.width_m <= 0.09 for g in m.grasps)
    assert m.stable_poses and len(m.stable_poses[0]) == 16


@pytest.mark.parametrize("aid", ["grape_juice", "orange_juice", "cola"])
def test_drinks_graspable(kosmo, aid):
    m = kosmo[0][aid]
    assert m.category in ("bottle", "can") and 0.1 < m.size_m[2] < 0.2   # upright, Z-up
    assert len(m.grasps) >= 5 and all(0.03 < g.width_m <= 0.09 for g in m.grasps)
    assert any(g.kind == "pinch" and abs(g.approach[2]) < 0.3 for g in m.grasps)   # a side grasp exists


def test_cart(kosmo):
    metas, review, _ = kosmo
    m = metas["shopping_cart"]
    assert m.category == "cart" and m.collider == "boxes" and 0 < m.mass_kg <= 30
    assert "s1.shopping_cart.mass" in review and "s0.shopping_cart.mass_too_high" in review
    lo, hi = np.array(m.container_inner["lo"]), np.array(m.container_inner["hi"])
    assert np.all(hi - lo > [0.3, 0.2, 0.15]) and m.size_m[2] > 0.7
    from pxr import Usd, UsdPhysics
    st = Usd.Stage.Open(m.usd)
    bodies = [p for p in st.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    assert [str(b.GetPath()) for b in bodies] == ["/shopping_cart"]
    cols = [p for p in st.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI) and p.GetAttribute("physics:collisionEnabled").Get() is not False]
    assert len(cols) >= 5 and all(p.GetTypeName() in ("Cube", "Sphere") for p in cols)
    assert sum(p.GetTypeName() == "Sphere" for p in cols) == 4                 # casters under the chassis (12-01)
    assert abs(st.GetDefaultPrim().GetAttribute("physics:mass").Get() - m.mass_kg) < 1e-3


def test_microwave(kosmo):
    metas, review, _ = kosmo
    m = metas["microwave"]
    assert m.articulated and m.category == "appliance"
    j = {x.name: x for x in m.joints}["door_hinge"]
    assert j.kind == "revolute" and abs(abs(j.axis[2]) - 1) < 1e-3 and abs(j.hi - np.radians(106)) < 0.01
    assert j.handle_prim and "pull" in j.handle_prim
    assert j.friction >= 1.5 and "s0.microwave.door_hinge.static_friction" in review
    h = [g for g in m.grasps if g.kind == "handle"]
    assert h and h[0].width_m <= 0.09
    from pxr import Usd
    assert Usd.Stage.Open(m.usd).GetPrimAtPath(j.handle_prim).IsValid()


# ----------------------------------------------------------------------------- synthetic
def _open_box(w=0.3, d=0.2, h=0.15, t=0.01):
    parts = [trimesh.creation.box([w, d, t], trimesh.transformations.translation_matrix([0, 0, t / 2]))]
    for c, e in [((w / 2 - t / 2, 0), (t, d)), ((-w / 2 + t / 2, 0), (t, d)), ((0, d / 2 - t / 2), (w, t)), ((0, -d / 2 + t / 2), (w, t))]:
        parts.append(trimesh.creation.box([e[0], e[1], h], trimesh.transformations.translation_matrix([c[0], c[1], h / 2])))
    return trimesh.util.concatenate(parts)


def test_cavity_and_boxes():
    m = _open_box()
    cav = geom.cavity_box(m)
    assert cav and abs(cav["hi"][2] - 0.15) < 0.02 and cav["lo"][2] < 0.03
    assert cav["hi"][0] - cav["lo"][0] > 0.25
    boxes = geom.cavity_boxes(m, cav)
    assert geom.box_coverage(m, boxes) > 0.9
    assert geom.cavity_box(trimesh.creation.icosphere(radius=0.05)) is None


def test_grasps_cylinder():
    m = trimesh.creation.cylinder(radius=0.03, height=0.12, sections=48)
    gs = geom.antipodal_grasps(m, 0.10)
    assert gs and all(abs(g["width_m"] - 0.06) < 0.005 for g in gs)
    assert not geom.antipodal_grasps(trimesh.creation.cylinder(radius=0.08, height=0.1), 0.10)


def test_render(tmp_path):
    ps = geom.render_views(trimesh.creation.box([0.1, 0.2, 0.3]), tmp_path, "b", px=64)
    from PIL import Image
    assert len(ps) == 3 and all(np.asarray(Image.open(p)).min() < 200 for p in ps)


def test_mesh_file_ingest(tmp_path):
    """bare STL in millimetres -> Z-up metres USD + convex hull / box colliders, s1 fills mass and friction"""
    b = trimesh.creation.box([60, 60, 120])
    b.export(tmp_path / "block.stl")
    m = _open_box()
    m.apply_scale(1000)
    m.export(tmp_path / "tray.stl")
    p, out = _project(tmp_path, [{"id": "block", "path": str(tmp_path / "block.stl")},
                                 {"id": "tray", "path": str(tmp_path / "tray.stl")}])
    assert run(str(p), only=["s0_ingest", "s1_annotate"], llm=False) == {"s0_ingest": "ok", "s1_annotate": "ok"}
    a = AssetMeta.load(out / "artifacts" / "s1_annotate" / "block.json")
    assert np.allclose(sorted(a.size_m), [0.06, 0.06, 0.12], atol=1e-3) and a.collider == "convex_hull"
    assert a.mass_kg > 0 and a.static_friction > 0 and a.source["mass_kg"] == "code"
    t = AssetMeta.load(out / "artifacts" / "s0_ingest" / "tray" / "meta.json")
    assert t.collider == "boxes" and t.container_inner is not None


OG_MUG = Path(sitecfg.get("paths.assets_root") or "/nonexistent") / "objects/behavior1k_dec/mug/dhnxww/usd/dhnxww.usd"


@pytest.mark.skipif(not OG_MUG.exists(), reason="decrypted BEHAVIOR-1K mug not on this machine")
def test_omnigibson_ingest(tmp_path):
    """BEHAVIOR-1K mug: meta__fillable link + fixed joint under an articulation root -> one rigid body, flagged mass"""
    p, out = _project(tmp_path, [{"id": "mug", "path": str(OG_MUG)}])
    assert run(str(p), only=["s0_ingest"], llm=False) == {"s0_ingest": "ok"}
    m = AssetMeta.load(out / "artifacts" / "s0_ingest" / "mug" / "meta.json")
    assert not m.articulated and m.source["mass_kg"] == "provided_flagged"
    from pxr import Usd, UsdPhysics
    st = Usd.Stage.Open(str(out / "artifacts" / "s0_ingest" / "mug" / "asset.usda"))
    bodies = [x for x in st.Traverse() if x.HasAPI(UsdPhysics.RigidBodyAPI)]
    assert [str(b.GetPath()) for b in bodies] == ["/mug"]
    assert not any(x.HasAPI(UsdPhysics.ArticulationRootAPI) for x in st.Traverse())


def test_grasps_ignore_internal_faces():
    # 12-01: a 5.7 cm Rubik's cube modelled as 27 cubelets got only 1.9 cm grasps (rays stopped at inner faces)
    import trimesh
    from bmkgen import geom as G
    s = 0.019
    cubes = [trimesh.creation.box(extents=(s, s, s), transform=trimesh.transformations.translation_matrix(
        [i * s, j * s, k * s])) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    mesh = trimesh.util.concatenate(cubes)
    gs = G.antipodal_grasps(mesh, 0.10, margin=0.01, n_samples=800, clear=0.015)
    assert gs and min(g["width_m"] for g in gs) > 0.05
    raw = G.antipodal_grasps(mesh, 0.10, margin=0.01, n_samples=800, clear=0)
    assert min(g["width_m"] for g in raw) < 0.03                                 # the old behaviour
    cup = trimesh.creation.annulus(r_min=0.035, r_max=0.038, height=0.09)        # thin wall: outer-to-outer grasps stay
    assert G.antipodal_grasps(cup, 0.10, margin=0.01, n_samples=800, clear=0.015)

    inside_out = trimesh.creation.icosphere(radius=0.025)
    inside_out.invert()                                                          # tissue: 0 grasps before 12-01
    assert G.antipodal_grasps(inside_out, 0.10, margin=0.01, n_samples=400)


def test_grasps_keep_the_lower_jaw_above_the_table():
    # 12-01: the plate's only grasps pinched its rim with a near-vertical closing axis, the lower finger 8 mm in the table
    import numpy as np
    import trimesh
    from bmkgen import geom as G, rules
    plate = trimesh.creation.cylinder(radius=0.073, height=0.008, sections=48)
    plate.apply_translation([0, 0, 0.004])                     # resting on z = 0
    rim = trimesh.creation.annulus(r_min=0.064, r_max=0.073, height=0.014, sections=48)
    rim.apply_translation([0, 0, 0.015])
    m = trimesh.util.concatenate([plate, rim])
    gs = G.antipodal_grasps(m, 0.0896, n_samples=1500, clear=rules.GRASP_FINGER_CLEAR_M, support_z=0.0,
                            support_clear=rules.GRASP_SUPPORT_CLEAR_M)
    for g in gs:
        c, w, cl = np.array(g["pos"]), g["width_m"], np.array(g["closing"])
        low = min(c[2] - cl[2] * (w / 2 + rules.GRASP_FINGER_CLEAR_M), c[2] + cl[2] * (w / 2 + rules.GRASP_FINGER_CLEAR_M))
        assert low >= rules.GRASP_SUPPORT_CLEAR_M - 1e-6, g
    box = trimesh.creation.box([0.05, 0.05, 0.05])
    box.apply_translation([0, 0, 0.025])
    a = G.antipodal_grasps(box, 0.0896, n_samples=800, clear=rules.GRASP_FINGER_CLEAR_M)
    b = G.antipodal_grasps(box, 0.0896, n_samples=800, clear=rules.GRASP_FINGER_CLEAR_M, support_z=0.0)
    assert len(b) == len(a) > 0                                  # horizontal closings are unaffected


def test_container_grasp_tests_report_only(monkeypatch):
    # 12-01: s1b never tested the bowl tool_carry lifts (containers were skipped)
    from types import SimpleNamespace
    from bmkgen.stages import s1b_physics as S
    from bmkgen.schema import Grasp
    g = Grasp(pos=(0.07, 0, 0), approach=(0, 0, -1.0), closing=(1.0, 0, 0), width_m=0.015, kind="top", score=0.8,
              source="code")
    m = SimpleNamespace(joints=[], articulated=False, grasps=[g], container_inner={"lo": [0, 0, 0], "hi": [1, 1, 1]},
                        mass_kg=1.06, size_m=(0.156, 0.157, 0.083), category="bowl", asset_id="bowl")
    monkeypatch.setattr(S, "_wheeled", lambda m: False)
    tests, grasps = S.select_tests(m, 0.0896)
    assert "grasp_hold" in tests and grasps
