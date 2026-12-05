"""Make a BEHAVIOR-1K container usable as a bmkgen fluid container (bmkgen/fluid.py) and bake a fluid template in it.

    python tools/fluid_prep.py <asset.usd> [--scale 0.8] [--fill-h 0.04] [--color water|coffee] [--walls-only]

Writes next to the asset USD:
  <id>_fluid.usda   a layer over the asset: its own colliders off, the OmniGibson fillable meta link deactivated,
                    Wall_* box rings (FLUID_WALL_T thick, FLUID_SEGS around, one ring per FLUID_LAYER_H slab, radius
                    from the asset's fillable mesh at that height, up to the visual rim) + a Bottom box under base_link,
                    base_link scaled by --scale, root customData bmkgen_cavity {r_in} (the rim's inner radius: the
                    rings follow the profile, fluid.cavity's smallest-ring radius would be the bottom's)
  <id>_fluid_tpl.usda  (unless --walls-only) a fluid template scene for tasks.pour.template / bind.fluid.template:
                    /World/Objects/jug = the container frame (identity), /World/Objects/liquid = genie's pour_50ml
                    PBD liquid (copied) with particles on a FLUID_SPACING_M grid filling the cavity up to --fill-h,
                    mass 8 mg each (genie's 0.18 kg / 22500), the colour set
Why: BEHAVIOR containers ship convex-decomposition colliders (gaps for 1 mm PBD particles, 12-04) and genie's baked
fluid exists only for its measuring jug; the jug's 1.5 cm handle bar was the 11-30 pour's failure (G2 side pinch).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

GENIE_TPL = ("/home/yelin/codes/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark/benchmark/config/llm_task/"
             "pour_50ml_into_graduated_cylinder_g2_omnipicker/0/scene.usda")
FLUID_WALL_T = 0.004        # wall box radial thickness (m)
FLUID_WALL_GAP = 0.0005     # wall inner face this far outside the fillable radius
FLUID_SEGS = 24
FLUID_LAYER_H = 0.012
FLUID_SPACING_M = 0.002     # genie's fluidRestOffset 1 mm -> 2 mm rest spacing (22500 x 8e-6 kg = 0.18 kg)
FLUID_EDGE_M = 0.0025       # particles this far inside the wall / above the floor
PARTICLE_KG = 8e-6
COLORS = {"water": (0.55, 0.75, 0.95), "coffee": (0.26, 0.1, 0.035)}


def _meshes(root, pred):
    from pxr import Usd, UsdGeom
    V = []
    for p in Usd.PrimRange(root):
        if p.IsA(UsdGeom.Mesh) and pred(p):
            pts = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
            if len(pts):
                M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0), float)
                V.append(pts @ M[:3, :3] + M[3, :3])
    return np.concatenate(V) if V else np.zeros((0, 3))


def _half_ext(D) -> float:
    return float((np.abs(D[:, 0]).max() + np.abs(D[:, 1]).max()) / 2)


def profile(usd: str):
    """unscaled fillable profile: centre xy, [(z0, z1, r)] slabs, floor z, visual top z"""
    from pxr import Usd, UsdPhysics
    st = Usd.Stage.Open(usd)
    root = st.GetDefaultPrim()
    F = _meshes(root, lambda p: "fillable" in p.GetName())
    vis = _meshes(root, lambda p: "fillable" not in p.GetName() and not p.HasAPI(UsdPhysics.CollisionAPI)
                  and "visuals" in str(p.GetPath()))
    if not len(F):
        raise SystemExit(f"{usd}: no OmniGibson fillable mesh")
    lo, hi = F.min(0), F.max(0)
    c = (lo[:2] + hi[:2]) / 2
    top = float(vis[:, 2].max())
    zs = np.arange(lo[2], top + 1e-6, FLUID_LAYER_H)
    if top - zs[-1] > 0.002:
        zs = np.append(zs, top)
    slabs = []
    r_last = None
    for z0, z1 in zip(zs[:-1], zs[1:]):
        m = (F[:, 2] >= z0 - 0.004) & (F[:, 2] <= z1 + 0.004)
        # half the extents (mean of x and y): some fillable meshes are square-ish, their corner radius is 1.4x
        r = _half_ext(F[m, :2] - c) if m.sum() >= 3 else r_last
        if r is None:
            r = _half_ext(F[:, :2] - c)
        slabs.append((float(z0), float(z1), r))
        r_last = r
    return st, root, c, slabs, float(lo[2]), top


def write_walls(usd: str, scale: float, bottom_t: float = 0.005, bottom_up: float = 0.0) -> Path:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    st, root, c, slabs, floor, top = profile(usd)
    src = Path(usd)
    out = src.with_name(src.stem + "_fluid.usda")
    lay = Sdf.Layer.CreateNew(str(out))
    lay.subLayerPaths.append(src.name)
    lay.defaultPrim = root.GetName()
    ost = Usd.Stage.Open(lay)
    ost.SetEditTarget(lay)
    UsdGeom.SetStageMetersPerUnit(ost, UsdGeom.GetStageMetersPerUnit(st))
    UsdGeom.SetStageUpAxis(ost, UsdGeom.GetStageUpAxis(st))
    r = ost.GetDefaultPrim()
    bl = r.GetChild("base_link")
    for p in Usd.PrimRange(r):                    # own colliders off, fillable meta link / its joint inactive
        if p.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
    for p in list(r.GetChildren()):
        if p.GetName().startswith("meta__"):
            p.SetActive(False)
    j = r.GetChild("joints")
    if j:
        for p in list(j.GetChildren()):
            if "meta__" in p.GetName():
                p.SetActive(False)
    if abs(scale - 1.0) > 1e-6:
        bl.GetAttribute("xformOp:scale").Set(Gf.Vec3f(scale, scale, scale))
    g = UsdGeom.Xform.Define(ost, bl.GetPath().AppendChild("fluid_walls"))
    k = 0
    for li, (z0, z1, rr) in enumerate(slabs):
        rc = rr + FLUID_WALL_GAP + FLUID_WALL_T / 2
        L = 2 * math.pi * (rr + FLUID_WALL_GAP + FLUID_WALL_T) / FLUID_SEGS * 1.15
        h = (z1 - z0) + 0.003
        for s in range(FLUID_SEGS):
            a = 2 * math.pi * s / FLUID_SEGS
            cube = UsdGeom.Cube.Define(ost, g.GetPath().AppendChild(f"Wall_{li}_{s}"))
            cube.CreateSizeAttr(1.0)
            cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
            cube.AddTranslateOp().Set(Gf.Vec3d(c[0] + rc * math.cos(a), c[1] + rc * math.sin(a), (z0 + z1) / 2))
            cube.AddRotateZOp().Set(math.degrees(a))
            cube.AddScaleOp().Set(Gf.Vec3f(FLUID_WALL_T, L, h))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            k += 1
    rb = slabs[0][2] + FLUID_WALL_GAP + FLUID_WALL_T
    cube = UsdGeom.Cube.Define(ost, g.GetPath().AppendChild("Bottom"))
    cube.CreateSizeAttr(1.0)
    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
    # bottom box: bottom_t thick, its top bottom_up above the fillable floor (12-05 coffee cup: the 5 mm plate under a
    # fast pour let ~1/4 of the water through: --bottom-t 0.012 --bottom-up 0.005)
    cube.AddTranslateOp().Set(Gf.Vec3d(c[0], c[1], floor + bottom_up - bottom_t / 2))
    cube.AddScaleOp().Set(Gf.Vec3f(2 * rb, 2 * rb, bottom_t))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    r_rim = max(x[2] for x in slabs[-3:]) * scale
    r.SetCustomDataByKey("bmkgen_cavity", {"r_in": round(r_rim, 4)})
    lay.Save()
    print(f"walls: {out} ({k} ring boxes, {len(slabs)} slabs, floor {floor:.3f} top {top:.3f}, rim r {r_rim:.3f}, scale {scale})")
    return out


def write_template(usd: str, scale: float, fill_h: float, color: str, wall_usd: Path) -> Path:
    from pxr import Gf, Sdf, Vt
    st, root, c, slabs, floor, top = profile(usd)
    pts = []
    sp = FLUID_SPACING_M / scale            # grid in the unscaled frame, scaled below
    z = floor + FLUID_EDGE_M / scale
    while z <= floor + fill_h / scale:
        rr = next((r for z0, z1, r in slabs if z0 <= z <= z1), slabs[-1][2]) - FLUID_EDGE_M / scale
        n = int(rr / sp)
        for i in range(-n, n + 1):
            for jj in range(-n, n + 1):
                x, y = i * sp, jj * sp
                if x * x + y * y <= rr * rr:
                    pts.append((c[0] + x, c[1] + y, z))
        z += sp
    P = np.array(pts) * scale
    src = Sdf.Layer.FindOrOpen(GENIE_TPL)
    out = Path(usd).with_name(Path(usd).stem + "_fluid_tpl.usda")
    lay = Sdf.Layer.CreateNew(str(out))
    for q in ("/World", "/World/Objects", "/World/Objects/jug"):
        sp_ = Sdf.CreatePrimInLayer(lay, q)
        sp_.specifier, sp_.typeName = Sdf.SpecifierDef, "Xform"
    lay.defaultPrim = "World"
    Sdf.CopySpec(src, Sdf.Path("/World/Objects/liquid"), lay, Sdf.Path("/World/Objects/liquid"))
    pp = lay.GetPrimAtPath("/World/Objects/liquid/entity/Particles")
    pp.attributes["positions"].default = Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in P])
    pp.attributes["velocities"].default = Vt.Vec3fArray([Gf.Vec3f(0, 0, 0)] * len(P))
    pp.attributes["protoIndices"].default = Vt.IntArray([0] * len(P))
    pp.attributes["physics:mass"].default = float(len(P) * PARTICLE_KG)
    iso = lay.GetPrimAtPath("/World/Objects/liquid/entity/System/Isosurface")
    for k in ("points", "normals", "faceVertexCounts", "faceVertexIndices"):     # stale blob at genie's jug pose
        if k in iso.attributes:
            iso.RemoveProperty(iso.attributes[k])
    sh = lay.GetPrimAtPath("/World/Objects/liquid/entity/Looks/OpaqueLiquid/Shader")
    sh.attributes["inputs:diffuseColor"].default = Gf.Vec3f(*COLORS[color])
    lay.customLayerData = {"bmkgen_fluid": {"asset": str(wall_usd), "count": int(len(P)), "fill_h": fill_h,
                                            "scale": scale, "color": color, "ml": round(len(P) * PARTICLE_KG * 1000, 1)}}
    lay.Save()
    print(f"template: {out} ({len(P)} particles, {len(P) * PARTICLE_KG * 1000:.0f} ml, fill {fill_h} m, {color})")
    return out


OMNIGIBSON_MDL_DIR = "/home/yelin/codes/rax/BEHAVIOR-1K/OmniGibson/omnigibson/materials"   # MIT (Stanford SVL)
OMNIGIBSON_MDL = ("omnigibson_vray_mtl.mdl", "vray_maps.mdl", "vray_materials.mdl")


def copy_mdl(usd: str) -> int:
    """BEHAVIOR-1K materials use OmniGibson's own MDL module (omnigibson_vray_mtl.mdl, not shipped with Isaac Sim):
    without it the shader fails and the object renders untextured grey. The module resolves next to the asset layer,
    so copy it (and the vray_* modules it imports) into the asset's usd/ directory. Returns the files copied."""
    import shutil
    d = Path(usd).parent
    txt = Path(usd).read_bytes() if Path(usd).suffix == ".usda" else b""
    if b"omnigibson_vray_mtl.mdl" not in txt:
        try:
            from pxr import Usd, UsdShade
            st = Usd.Stage.Open(usd)
            if not any(UsdShade.Shader(p).GetSourceAsset("mdl").path == "omnigibson_vray_mtl.mdl"
                       for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()) if p.IsA(UsdShade.Shader)):
                return 0
        except Exception:  # noqa: BLE001
            return 0
    n = 0
    for f in OMNIGIBSON_MDL:
        if not (d / f).exists():
            shutil.copy2(Path(OMNIGIBSON_MDL_DIR) / f, d / f)
            n += 1
    if n:
        (d / "OMNIGIBSON_MDL_LICENSE.txt").write_text("omnigibson_vray_mtl.mdl, vray_maps.mdl, vray_materials.mdl: copied from "
                                                      "BEHAVIOR-1K OmniGibson (omnigibson/materials), MIT License, "
                                                      "Copyright (c) 2023 Stanford Vision and Learning Group\n")
    print(f"mdl: {n} OmniGibson MDL file(s) copied next to {usd}")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("usd")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--fill-h", type=float, default=0.04)
    ap.add_argument("--color", default="water", choices=sorted(COLORS))
    ap.add_argument("--walls-only", action="store_true")
    ap.add_argument("--bottom-t", type=float, default=0.005, help="bottom box thickness (unscaled m)")
    ap.add_argument("--bottom-up", type=float, default=0.0, help="bottom box top this far above the fillable floor")
    a = ap.parse_args()
    copy_mdl(a.usd)
    w = write_walls(a.usd, a.scale, a.bottom_t, a.bottom_up)
    if not a.walls_only:
        write_template(a.usd, a.scale, a.fill_h, a.color, w)


if __name__ == "__main__":
    main()
