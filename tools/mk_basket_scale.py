"""Rescale a SimReady prop by its stage units, so bmkgen's ingest sees an ordinary single-body asset.

The obvious way to shrink a prop -- wrap it in a layer that references it under an Xform carrying xformOp:scale --
does not survive s0_ingest: ingest re-references the source at the rigid body's own prim path, the scale sits on an
ancestor of that path, and the referenced subtree comes through empty ("no visible geometry under the root prim",
12-11). s0_ingest then logs the asset as FAILED but still returns ok, leaving an 11-byte asset.usda and the previous
meta.json, so every later stage reads a -6.8e38 bounding box: the basket fell through the table in s1b and s5 rejected
934 of 1500 draws for "no spot".

Flattening the asset and scaling its metersPerUnit instead changes no prim structure at all. Ingest already normalizes
units to metres, so it does the scaling, on geometry and colliders alike.

    python mk_basket_scale.py <src.usdz> <out.usda> <target_short_m> <doc> [target_height_m]
"""
import os
import sys

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

src, out, target_short, doc = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
target_h = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0

st0 = Usd.Stage.Open(src)
mpu = UsdGeom.GetStageMetersPerUnit(st0) or 1.0
r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
    st0.GetDefaultPrim()).ComputeAlignedRange()
size = [(r.GetMax()[i] - r.GetMin()[i]) * mpu for i in range(3)]

k = target_short / min(size[0], size[1])
if target_h:
    k = min(k, target_h / size[2])
k = min(k, 1.0)

os.makedirs(os.path.dirname(out), exist_ok=True)
st0.Flatten().Export(out)

st = Usd.Stage.Open(out)
UsdGeom.SetStageMetersPerUnit(st, mpu * k)
for p in st.Traverse():
    if p.HasAPI(UsdPhysics.ArticulationRootAPI):
        p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        p.RemoveAppliedSchema("PhysxArticulationAPI")
    if p.IsA(UsdPhysics.Joint):
        p.SetActive(False)
# Flatten writes every texture reference as an absolute path into the source .usdz. That resolves here and nowhere
# else: the devboxes mount the assets under another root, so the flattened prop would render untextured there.
# Re-anchor anything under this file's own assets root to a path relative to the file (12-11).
root = os.path.abspath(out)
for _ in range(6):
    root = os.path.dirname(root)
    if os.path.isdir(os.path.join(root, "simready")):
        break
for pr in st.Traverse():
    for at in pr.GetAuthoredAttributes():
        if at.GetTypeName() != Sdf.ValueTypeNames.Asset:
            continue
        v = at.Get()
        if v is None or not str(v.path).startswith(root + os.sep):
            continue
        at.Set(Sdf.AssetPath(os.path.relpath(str(v.path), os.path.dirname(os.path.abspath(out)))))

st.SetMetadata("customLayerData", {"doc": "%s Scaled %.3f through the stage's metersPerUnit, never an xformOp on a "
                                          "wrapper prim (s0_ingest re-references the rigid body's own path, so an "
                                          "ancestor scale is lost and the subtree ingests empty): short side "
                                          "%.3f -> %.3f m, height %.3f -> %.3f m (12-11)."
                                  % (doc, k, min(size[0], size[1]), min(size[0], size[1]) * k, size[2], size[2] * k)})
st.Save()
print("%s: %.3f x %.3f x %.3f m (k %.3f)" % (os.path.basename(out), size[0] * k, size[1] * k, size[2] * k, k))
