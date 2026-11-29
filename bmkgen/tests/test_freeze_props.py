"""scene.freeze_props: the s6 scene wrapper makes the background dynamic props kinematic, static furniture untouched"""
from types import SimpleNamespace

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from bmkgen import genie_task


def test_freeze_props(tmp_path):
    root = tmp_path / "assets"
    (root / "bg").mkdir(parents=True)
    st = Usd.Stage.CreateNew(str(root / "bg" / "background.usda"))
    UsdGeom.Xform.Define(st, "/World")
    t = UsdGeom.Xform.Define(st, "/World/background/table").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(t).CreateRigidBodyEnabledAttr(False)
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(st, "/World/objects/box/entity").GetPrim())
    st.SetDefaultPrim(st.GetPrimAtPath("/World"))
    st.Save()
    out = tmp_path / "out"
    ctx = SimpleNamespace(p=SimpleNamespace(path_map=[(str(root), "/geniesim_assets"), (str(out), "/out")]), out=out)
    genie_task._PROPS.clear()
    props = genie_task.scene_props(ctx, "bg/background.usda")
    assert props == ["/World/objects/box/entity"]
    genie_task.write_wrapper(ctx, "t", "bg/background.usda", [], props)
    lay = Sdf.Layer.FindOrOpen(str(out / "scenes" / "t.usda"))
    assert lay.GetAttributeAtPath("/World/objects/box/entity.physics:kinematicEnabled").default is True
    assert lay.GetPrimAtPath("/World/background/table") is None
