"""s0 wrapper keeps the visual materials of a source whose materials sit outside the referenced body prim
(BEHAVIOR-1K layout: <model>/base_link/visuals/<mesh> bound to <model>/Looks/<mat>)."""
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from bmkgen.stages.s0_ingest import carry_materials


def _source(path):
    st = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(st, "/model").GetPrim()
    st.SetDefaultPrim(root)
    bl = UsdGeom.Xform.Define(st, "/model/base_link").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(bl)
    mesh = UsdGeom.Mesh.Define(st, "/model/base_link/visuals/body").GetPrim()
    UsdGeom.Mesh.Define(st, "/model/base_link/collisions/c0")
    mat = UsdShade.Material.Define(st, "/model/Looks/Glass")
    sh = UsdShade.Shader.Define(st, "/model/Looks/Glass/Shader")
    sh.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(mat)
    phys = UsdShade.Material.Define(st, "/model/Looks/Phys")
    UsdShade.MaterialBindingAPI(mesh).Bind(phys, materialPurpose="physics")
    st.GetRootLayer().Save()
    return st


def test_carry_materials(tmp_path):
    src = tmp_path / "src.usda"
    sst = _source(src)
    st = Usd.Stage.CreateNew(str(tmp_path / "asset.usda"))
    root = UsdGeom.Xform.Define(st, "/cup").GetPrim()
    child = st.DefinePrim("/cup/src")
    child.GetReferences().AddReference("./src.usda", Sdf.Path("/model/base_link"))
    mesh = st.GetPrimAtPath("/cup/src/visuals/body")
    assert UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0].GetPrim().IsValid() is False   # the bug
    n = carry_materials(st, child, sst, sst.GetPrimAtPath("/model/base_link"), "./src.usda")
    assert n == 1                                          # the visual binding only; the physics one is left alone
    m = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
    assert m.GetPath() == Sdf.Path("/cup/SrcLooks/Glass")
    sh = st.GetPrimAtPath("/cup/SrcLooks/Glass/Shader")
    assert UsdShade.Shader(sh).GetSourceAsset("mdl").path == "OmniGlass.mdl"
    out = m.GetSurfaceOutput("mdl").GetConnectedSources()[0][0].source.GetPrim()
    assert out.GetPath() == Sdf.Path("/cup/SrcLooks/Glass/Shader")       # connection remapped into the reference
    assert not st.GetPrimAtPath("/cup/src/collisions/c0").HasRelationship("material:binding")
    assert root.IsValid()
