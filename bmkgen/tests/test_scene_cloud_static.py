"""SceneCloud keeps static furniture authored as RigidBodyAPI + rigidBodyEnabled=false (genie_sim scenes)"""
from pxr import Usd, UsdGeom, UsdPhysics

from bmkgen.primitives import SceneCloud


def _box(st, path, z):
    c = UsdGeom.Cube.Define(st, path + "/geo")   # Cube is not a Mesh: build a mesh
    st.RemovePrim(c.GetPath())
    m = UsdGeom.Mesh.Define(st, path + "/geo")
    pts = [(x, y, zz) for zz in (z, z + 0.5) for y in (0, 0.5) for x in (0, 0.5)]
    m.CreatePointsAttr(pts)
    m.CreateFaceVertexCountsAttr([4] * 6)
    m.CreateFaceVertexIndicesAttr([0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3])
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    return st.GetPrimAtPath(path)


def test_static_rigid_kept(tmp_path):
    f = tmp_path / "s.usda"
    st = Usd.Stage.CreateNew(str(f))
    UsdGeom.SetStageUpAxis(st, "Z")
    UsdGeom.Xform.Define(st, "/World")
    table = _box(st, "/World/table", 0.3)
    rb = UsdPhysics.RigidBodyAPI.Apply(table)
    rb.CreateRigidBodyEnabledAttr(False)
    cup = _box(st, "/World/cup", 1.0)
    UsdPhysics.RigidBodyAPI.Apply(cup)
    st.Save()
    sc = SceneCloud(str(f))
    assert len(sc.pts) and sc.pts[:, 2].max() < 0.81          # the table is in, the dynamic cup (z 1.0-1.5) is not
