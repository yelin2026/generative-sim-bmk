"""genie scene fixes of the 2026-11-29 feasibility run: enable_collisions wrapper, s7 start-drop check"""
import json
from types import SimpleNamespace

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from bmkgen import genie_task
from bmkgen.stages.s7_physics import analyze


def test_enable_collisions(tmp_path):
    root = tmp_path / "assets"
    (root / "bg").mkdir(parents=True)
    st = Usd.Stage.CreateNew(str(root / "bg" / "background.usda"))
    UsdGeom.Xform.Define(st, "/World")
    m = UsdGeom.Mesh.Define(st, "/World/background/table/visual").GetPrim()
    UsdPhysics.CollisionAPI.Apply(m).CreateCollisionEnabledAttr(False)
    ok = UsdGeom.Mesh.Define(st, "/World/background/floor").GetPrim()
    UsdPhysics.CollisionAPI.Apply(ok)
    st.SetDefaultPrim(st.GetPrimAtPath("/World"))
    st.Save()
    out = tmp_path / "out"
    ctx = SimpleNamespace(p=SimpleNamespace(path_map=[(str(root), "/geniesim_assets"), (str(out), "/out")]), out=out)
    genie_task._OFF.clear()
    off = genie_task.disabled_colliders(ctx, "bg/background.usda")
    assert off == ["/World/background/table/visual"]
    genie_task.write_wrapper(ctx, "t", "bg/background.usda", [], [], off)
    lay = Sdf.Layer.FindOrOpen(str(out / "scenes" / "t.usda"))
    assert lay.GetAttributeAtPath("/World/background/table/visual.physics:collisionEnabled").default is True
    comp = Usd.Stage.Open(str(out / "scenes" / "t.usda").replace("/geniesim_assets", str(root)))
    assert comp is not None


def test_s7_start_drop(tmp_path):
    up = [1, 0, 0, 0]
    fr = [{"t": t, "objects": {"Cola": {"pos": [0, 0, 0.058], "quat": up}}, "joints": {}, "robot_contacts": []}
          for t in (0.0, 0.5, 3.0)]
    p = tmp_path / "states.jsonl"
    p.write_text("\n".join(json.dumps(f) for f in fr))
    assert analyze(p, {"Cola"})["ok"]                                     # drift only: the old blind spot
    r = analyze(p, {"Cola"}, {"Cola": [0, 0, 0.817]})
    assert not r["ok"] and r["bad_objects"]["Cola"]["start_dz_m"] < -0.7
    assert analyze(p, {"Cola"}, {"Cola": [0, 0, 0.06]})["ok"]
