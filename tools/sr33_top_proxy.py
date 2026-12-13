"""sr33: scene variant whose listed /World/Objects instances (washers, dryers) get an invisible static box Mesh under
their top face, so s2 / the nav grid see the appliance tops as task surfaces (s2 reads static collision meshes only,
scene objects are not furniture).
python tools/sr33_top_proxy.py <scene entry dir> <tag> <prim name> [...]
-> <entry>/bmk_<tag>/scene.usda (sub-layers ../bmk/scene.usda) + bmk_<tag>/genie_g2/background.usda"""
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

GAP_M = 0.002          # box top this far below the appliance top: the object still rests on the appliance itself
SHRINK_M = 0.01        # footprint inset


def boxes(stage, prims):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    out = []
    for name in prims:
        p = stage.GetPrimAtPath("/World/Objects/" + name)
        r = cache.ComputeWorldBound(p).ComputeAlignedRange()
        lo, hi = r.GetMin(), r.GetMax()
        out.append((name, (lo[0] + SHRINK_M, lo[1] + SHRINK_M, lo[2]), (hi[0] - SHRINK_M, hi[1] - SHRINK_M, hi[2] - GAP_M)))
    return out


def write(path: Path, sub: str, bx, inv):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    lay = Sdf.Layer.CreateNew(str(path))
    lay.subLayerPaths.append(sub)
    lay.defaultPrim = "World"
    for k, v in (("metersPerUnit", 1.0), ("kilogramsPerUnit", 1.0), ("upAxis", "Z")):
        lay.pseudoRoot.SetInfo(k, v)
    st = Usd.Stage.Open(lay)
    st.SetEditTarget(lay)
    root = UsdGeom.Xform.Define(st, "/World/BmkTopProxy")
    root.GetPrim().GetPrimStack()
    st.GetPrimAtPath("/World").SetSpecifier(Sdf.SpecifierOver)
    idx = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
    for name, lo, hi in bx:
        pts = [(lo[0], lo[1], lo[2]), (hi[0], lo[1], lo[2]), (hi[0], hi[1], lo[2]), (lo[0], hi[1], lo[2]),
               (lo[0], lo[1], hi[2]), (hi[0], lo[1], hi[2]), (hi[0], hi[1], hi[2]), (lo[0], hi[1], hi[2])]
        pts = [inv.Transform(Gf.Vec3d(*q)) for q in pts]
        m = UsdGeom.Mesh.Define(st, f"/World/BmkTopProxy/{name}_top")
        m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*q) for q in pts]))
        m.CreateFaceVertexCountsAttr([4] * 6)
        m.CreateFaceVertexIndicesAttr(idx)
        m.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
        print(f"  {name}: top z {hi[2]:.3f}, {hi[0] - lo[0]:.2f} x {hi[1] - lo[1]:.2f} m")
    lay.Save()


entry, tag, prims = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
base = Usd.Stage.Open(str(entry / "bmk" / "scene.usda"))
bx = boxes(base, prims)
w = base.GetPrimAtPath("/World")
inv = UsdGeom.Xformable(w).ComputeLocalToWorldTransform(0).GetInverse()     # boxes authored under /World (dz shift)
d = entry / f"bmk_{tag}"
write(d / "scene.usda", "../bmk/scene.usda", bx, inv)
write(d / "genie_g2" / "background.usda", "../../bmk/genie_g2/background.usda", bx, inv)
print(d)
