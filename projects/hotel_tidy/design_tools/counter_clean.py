"""Hotel room of 2026-12-16 (real2sim_f2b7..._20261216): the new flat counter top keeps the scanned triangles under the kettle
(a ring 2-15 mm high, "protected" in the asset's collision_plan.json). The BMK moves the kettle, so they would be an invisible bump:
write bmk/counter_clean.usdc, which drops those faces from the scan mesh, and put it on top of bmk/scene.usda. The asset stays as it is.

    python counter_clean.py <scene dir>"""
import sys
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, Vt

MESH, TOP = "/World/Aligned/Collision/Mesh", "/World/PlanarCollision/KettleCabinetSurface"
BELOW_M, ABOVE_M = 0.005, 0.025


def world(mesh):
    P = np.asarray(mesh.GetPointsAttr().Get(), float)
    M = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
    return (np.c_[P, np.ones(len(P))] @ M)[:, :3]


def main(d: Path):
    from shapely.geometry import MultiPoint
    import shapely
    wrap, out = d / "bmk" / "scene.usda", d / "bmk" / "counter_clean.usdc"
    L = Sdf.Layer.FindOrOpen(str(wrap))
    if out.name in L.subLayerPaths:
        L.subLayerPaths.remove(out.name)
    st = Usd.Stage.Open(str(wrap))
    top, m = world(UsdGeom.Mesh(st.GetPrimAtPath(TOP))), UsdGeom.Mesh(st.GetPrimAtPath(MESH))
    z, outline = float(top[:, 2].mean()), MultiPoint(top[:, :2]).convex_hull
    P, cnt, idx = world(m), np.asarray(m.GetFaceVertexCountsAttr().Get()), np.asarray(m.GetFaceVertexIndicesAttr().Get())
    inside = shapely.contains_xy(outline, P[:, 0], P[:, 1]) & (P[:, 2] > z - BELOW_M) & (P[:, 2] < z + ABOVE_M)
    face = np.repeat(np.arange(len(cnt)), cnt)
    drop = np.bincount(face, weights=inside[idx], minlength=len(cnt)) == cnt
    if out.exists():
        out.unlink()
    layer = Sdf.Layer.CreateNew(str(out))
    ps = Sdf.CreatePrimInLayer(layer, MESH)
    for n, v in (("faceVertexCounts", cnt[~drop]), ("faceVertexIndices", idx[~drop[face]])):
        Sdf.AttributeSpec(ps, n, Sdf.ValueTypeNames.IntArray).default = Vt.IntArray.FromNumpy(v.astype(np.int32))
    layer.Save()
    L.subLayerPaths.insert(0, out.name)
    L.Save()
    print(f"counter top z {z:.4f}: dropped {int(drop.sum())} of {len(cnt)} scan faces -> {out}")


main(Path(sys.argv[1]))
