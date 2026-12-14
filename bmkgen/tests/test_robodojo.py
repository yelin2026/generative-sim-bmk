"""bmkgen/robodojo.py: RoboDojo object library -> bmkgen entries (metadata facts, wrapper USD, index)"""
import json

import pytest

from bmkgen import robodojo as rd

META = {"uuid": "u1", "physics": {"mass": 0.19, "friction": 0.32},
        "geometry": {"aligned_bbox": {"vertices": [[-0.03, -0.03, -0.12], [0.03, 0.03, 0.12]]}}}
DESC = {"caption": {"name": ["Coca-Cola", "Coke", "可乐"]}}


def test_provided_of_names_category_physics():
    p = rd.provided_of("Rigid", "bottle", "00000", META, DESC)
    a = p["annotation"]
    assert a["aliases"] == ["coca-cola", "coke", "bottle"]          # library names first, Chinese dropped, folder last
    assert a["category"] == "bottle" and a["mass_kg"] == 0.19
    assert a["static_friction"] == a["dynamic_friction"] == 0.32
    assert p["physics"]["params"]["mass_kg"] == 0.19 and p["robodojo"]["instance"] == "00000"


def test_zero_physics_is_not_provided():
    p = rd.provided_of("Geometry", "test_tube_slot", "00000", {"physics": {"mass": 0.0, "friction": 0.0}}, None)
    assert "mass_kg" not in p["annotation"] and "physics" not in p
    assert p["annotation"]["category"] == "test_tube_slot"          # no rule matches -> the folder name


def test_size_check():
    assert rd.size_check([0.06, 0.06, 0.24], [0.06, 0.06, 0.245]) == "ok"
    assert rd.size_check([0.04, 0.0045, 0.08], [0.04, 0.08, 0.0045]) == "axes"
    assert rd.size_check([0.2, 0.1, 0.06], [20.0, 9.6, 6.0]) == "scale"
    assert rd.size_check(None, [1, 1, 1]) == "no_meta"


def test_import_writes_wrapper_sidecar_index(tmp_path):
    pxr = pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    src = tmp_path / "RoboDojo" / "Rigid" / "bottle" / "00000"
    src.mkdir(parents=True)
    st = Usd.Stage.CreateNew(str(src / "object.usda"))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(st, "/root").GetPrim()
    st.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    cube = UsdGeom.Cube.Define(st, "/root/collision")
    cube.CreateSizeAttr(1.0)
    cube.AddScaleOp().Set((0.06, 0.06, 0.24))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    st.GetRootLayer().Save()
    (src / "metadata.json").write_text(json.dumps(META))
    (src / "description.json").write_text(json.dumps(DESC))

    dest = tmp_path / "out"
    rows = rd.import_library(tmp_path / "RoboDojo", dest, kinds=["Rigid"], log=lambda *a: None)
    assert len(rows) == 1 and "error" not in rows[0]
    r = rows[0]
    assert r["rigid_bodies"] == 1 and r["colliders"] == 1 and r["check"] == "ok"
    entry = dest / "rigid" / "bottle" / "robodojo_bottle_00000"
    w = Usd.Stage.Open(str(entry / "Aligned.usda"))
    ent = w.GetPrimAtPath("/World/entity")
    assert w.GetDefaultPrim().GetPath() == "/World" and ent.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdPhysics.MassAPI(ent).GetMassAttr().Get() == pytest.approx(0.19)
    side = json.loads((entry / "bmk_provided.json").read_text())
    assert side["annotation"]["aliases"][0] == "coca-cola"
    idx = json.loads((dest / "index.json").read_text())
    assert [x["path"] for x in idx] == ["rigid/bottle/robodojo_bottle_00000/Aligned.usda"]
