"""Assets of the push / sweep BMKs (12-11): scaled wrappers of library objects + the procedural blocks.

The library pieces are the right shape but the wrong size for a G2 fingertip push (the RoboDojo T block is 8 cm
long, the BEHAVIOR set square 2 mm thin), and bmkgen has no per-asset scale on main, so each entry gets a copy of
its own with the size BAKED INTO THE GEOMETRY: mesh points, gprim sizes and every translation multiplied by the
scale, no xformOp:scale left anywhere. A wrapper with a scale op above the colliders composes correctly in USD
(s0 even reports the scaled size) but Isaac moves the body by its unscaled PhysX shapes: 12-11 PSH-1 ran with an
8 cm T block, the fingertips hit its top edge and tipped it over. Mass goes in the sidecar (bmk_provided.json),
because scaling a 60 g block by 2.5 does not make a 60 g block.

  python3 tools/push_assets.py --dest <assets_root>/objects/push_sweep [--only t_red,...]

Entries (see projects/push/*.yaml):
  t_red / t_blue      RoboDojo T block x2.5  -> 0.20 x 0.15 x 0.0375 m, 0.25 kg
  t_mark              RoboDojo T target pad x2.5 (flat marker, sunk flush into the table)
  tri_be              BEHAVIOR set square x1.7, 6 mm thick (2 mm has no face for the fingertip)
  wood_t              procedural T block (walnut), same size as t_red
  tri_green/tri_wood  procedural 30-60-90 set squares, 0.225 x 0.13 x 0.006 m
"""
from __future__ import annotations

import argparse
import os
import json
import math
import shutil
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ASSETS = Path("/geniesim_assets") if Path("/geniesim_assets").exists() else Path.home() / "codes/genie_sim_assets"
RD = ASSETS / "objects/robodojo"
BH = ASSETS / "objects/behavior1k_dec"

# id -> (source usd, scale (x, y, z), mass kg, category, zh name, aliases[, rotation xyz deg])
SCALED = {
    "t_red": (RD / "rigid/t/robodojo_t_00000/Aligned.usda", (2.5, 2.5, 2.5), 0.25, "block", "红色 T 形块", ["red t block", "t block"]),
    "t_blue": (RD / "rigid/t/robodojo_t_00001/Aligned.usda", (2.5, 2.5, 2.5), 0.25, "block", "蓝色 T 形块", ["blue t block", "t block"]),
    # PSH-2 uses a smaller T: a 20 cm one drifts out of the arm's band while it turns (12-12)
    "t_s_red": (RD / "rigid/t/robodojo_t_00000/Aligned.usda", (1.875, 1.875, 3.0), 0.14, "block", "红色 T 形块",
                ["red t block", "t block"]),
    "t_s_blue": (RD / "rigid/t/robodojo_t_00001/Aligned.usda", (1.875, 1.875, 3.0), 0.14, "block", "蓝色 T 形块",
                 ["blue t block", "t block"]),
    "t_s_mark": (RD / "geometry/t_cushion/robodojo_t_cushion_00000/Aligned.usda", (1.875, 1.875, 1.0), 0.40, "mat",
                 "T 形目标标记", ["t outline", "target mark"]),
    "t_mark": (RD / "geometry/t_cushion/robodojo_t_cushion_00000/Aligned.usda", (2.5, 2.5, 1.0), 0.40, "mat", "T 形目标标记", ["t outline", "target mark"]),
    "tri_be": (BH / "set_triangle/swlgkg/usd/swlgkg.usd", (1.7, 1.7, 3.0), 0.12, "block", "三角尺", ["set triangle", "set square"]),
    "ruler_long": (BH / "ruler/rutqab/usd/rutqab.usd", (1.0, 1.0, 1.0), 0.30, "block", "三棱尺", ["triangular ruler", "ruler"]),
    "ruler_short": (BH / "ruler/gajhql/usd/gajhql.usd", (1.0, 1.0, 1.0), 0.25, "block", "三棱尺", ["triangular ruler", "ruler"]),
    # SimReady 玩具路 T 形块：1.3 cm 太薄，z 方向拉高一倍
    "toy_t": (Path("/home/yelin/codes/genie_sim_assets/simready/robowild_toy_rd_t_junction/asset.usdz"), (0.62, 0.62, 3.0), 0.15, "block",
              "玩具路 T 形块", ["toy road t junction", "road piece"], (180, 0, 0)),   # the SimReady piece is modelled z-down
    # BEHAVIOR 三角尺缩到和程序化小三角尺差不多大，并加厚
    "tri_be_xs": (BH / "set_triangle/swlgkg/usd/swlgkg.usd", (1.03, 1.03, 3.0), 0.05, "block", "三角尺",
                  ["set triangle", "set square"]),
    "ruler_tiny": (BH / "ruler/gajhql/usd/gajhql.usd", (1.0, 0.65, 1.0), 0.18, "block", "三棱尺", ["triangular ruler", "ruler"]),
    # the hand broom and the dustpan are modelled standing up; lay them down on the table
    "broom_flat": (RD / "rigid/broom/robodojo_broom_00000/Aligned.usda", (1.0, 1.0, 1.0), 0.25, "tool", "扫帚",
                   ["broom", "hand brush", "brush"], (0, 90, 0)),
}

WALNUT = ASSETS / "simready/rw_scene16_wooden_plate/x/1/f42abfecb0d6_walnut_basecolor.png"
T_POLY = [(-0.10, 0.05), (-0.0375, 0.05), (-0.0375, -0.05), (0.0375, -0.05), (0.0375, 0.05), (0.10, 0.05),
          (0.10, 0.10), (-0.10, 0.10)]          # T block footprint, 0.20 x 0.15 m, origin at the bbox centre
T_POLY_S = [(-0.075, 0.0375), (-0.028, 0.0375), (-0.028, -0.0375), (0.028, -0.0375), (0.028, 0.0375),
            (0.075, 0.0375), (0.075, 0.075), (-0.075, 0.075)]      # 0.15 x 0.1125 m T (PSH-2)
BAR_L = [(-0.165, -0.010), (0.165, -0.010), (0.165, 0.010), (-0.165, 0.010)]   # 0.33 x 0.02 m wall bar
BAR_S = [(-0.055, -0.010), (0.055, -0.010), (0.055, 0.010), (-0.055, 0.010)]   # 0.11 x 0.02 m wall bar
TRI_3060 = [(-0.1125, -0.065), (0.1125, -0.065), (-0.1125, 0.065)]      # 30-60-90 set square, 0.225 x 0.13 m
TRI_SMALL = [(-0.08, -0.0465), (0.08, -0.0465), (-0.08, 0.0465)]        # ... and a 0.16 x 0.093 m one
TRI_XS = [(-0.06, -0.035), (0.06, -0.035), (-0.06, 0.035)]              # ... and the 0.12 x 0.07 m one (PSH-3)
# id -> (polygon, height, mass, rgb or texture, category, zh, aliases)
PROC = {
    "wall_bar_l": (BAR_L, 0.025, 0.30, (0.25, 0.25, 0.28), "block", "挡条", ["bar", "rail"]),
    "wall_bar_s": (BAR_S, 0.025, 0.12, (0.25, 0.25, 0.28), "block", "挡条", ["bar", "rail"]),
    "wood_t_s": (T_POLY_S, 0.045, 0.14, "walnut", "block", "木纹 T 形块", ["wooden t block", "t block"]),
    "wood_t": (T_POLY, 0.0375, 0.25, "walnut", "block", "木纹 T 形块", ["wooden t block", "t block"]),
    "tri_green": (TRI_3060, 0.006, 0.12, (0.21, 0.58, 0.33), "block", "绿色三角尺", ["green set square", "set square"]),
    "tri_wood": (TRI_3060, 0.006, 0.12, "walnut", "block", "木纹三角尺", ["wooden set square", "set square"]),
    "tri_xs_green": (TRI_XS, 0.006, 0.05, (0.21, 0.58, 0.33), "block", "绿色三角尺", ["green set square", "set square"]),
    "tri_xs_wood": (TRI_XS, 0.006, 0.05, "walnut", "block", "木纹三角尺", ["wooden set square", "set square"]),
    "tri_s_green": (TRI_SMALL, 0.006, 0.08, (0.21, 0.58, 0.33), "block", "绿色三角尺", ["green set square", "set square"]),
    "tri_s_wood": (TRI_SMALL, 0.006, 0.08, "walnut", "block", "木纹三角尺", ["wooden set square", "set square"]),
}


def sidecar(d: Path, mass, category, zh, aliases, friction=(0.6, 0.5)):
    (d / "bmk_provided.json").write_text(json.dumps({
        "annotation": {"category": category, "name_zh": zh, "aliases": list(aliases), "mass_kg": float(mass),
                       "static_friction": friction[0], "dynamic_friction": friction[1], "restitution": 0.02},
        "physics": {"params": {"mass_kg": float(mass), "static_friction": friction[0],
                               "dynamic_friction": friction[1], "restitution": 0.02}},
    }, ensure_ascii=False, indent=1), encoding="utf-8")


def _scale_xform(prim, s):
    """multiply the translations of a prim's transform ops by s (component-wise); scale ops are left alone"""
    x = UsdGeom.Xformable(prim)
    if not x:
        return
    for op in x.GetOrderedXformOps():
        n = op.GetOpName()
        v = op.Get()
        if v is None:
            continue
        if "translate" in n:
            op.Set(type(v)(v[0] * s[0], v[1] * s[1], v[2] * s[2]))
        elif "transform" in n:
            m = Gf.Matrix4d(v)
            t = m.ExtractTranslation()
            m.SetTranslateOnly(Gf.Vec3d(t[0] * s[0], t[1] * s[1], t[2] * s[2]))
            op.Set(m)


def _scale_geom(prim, s):
    """bake the scale into the geometry itself: mesh points, and the size / radius / height of the gprims"""
    t = prim.GetTypeName()
    if t == "Mesh":
        m = UsdGeom.Mesh(prim)
        pts = m.GetPointsAttr().Get()
        if pts:
            m.GetPointsAttr().Set([Gf.Vec3f(p[0] * s[0], p[1] * s[1], p[2] * s[2]) for p in pts])
        ext = m.GetExtentAttr().Get()
        if ext:
            m.GetExtentAttr().Set([Gf.Vec3f(e[0] * s[0], e[1] * s[1], e[2] * s[2]) for e in ext])
    elif t in ("Cube", "Sphere", "Cylinder", "Capsule", "Cone"):
        x = UsdGeom.Xformable(prim)
        op = next((o for o in (x.GetOrderedXformOps() if x else []) if "scale" in o.GetOpName()), None)
        if op is not None and op.Get() is not None:
            v = op.Get()                 # the gprim carries its own scale: bake into it (non-uniform is fine here)
            op.Set(type(v)(v[0] * s[0], v[1] * s[1], v[2] * s[2]))
            return
        if max(s) - min(s) > 1e-9:
            raise ValueError(f"{prim.GetPath()}: {t} without a scale op needs a uniform scale, got {s}")
        for attr in ("size", "radius", "height"):
            a = prim.GetAttribute(attr)
            if a and a.Get() is not None:
                a.Set(a.Get() * float(s[0]))
        ext = prim.GetAttribute("extent")
        if ext and ext.Get():
            ext.Set([Gf.Vec3f(e[0] * s[0], e[1] * s[1], e[2] * s[2]) for e in ext.Get()])


def _apply_rot(st, rot):
    """rotate the whole asset once: the rotation is composed into the transforms of the default prim's children
    (deeper prims follow their parent, so it must not be applied again down the tree)"""
    R = Gf.Rotation(Gf.Vec3d(1, 0, 0), float(rot[0])) * Gf.Rotation(Gf.Vec3d(0, 1, 0), float(rot[1])) \
        * Gf.Rotation(Gf.Vec3d(0, 0, 1), float(rot[2]))
    M = Gf.Matrix4d().SetRotate(R)
    for prim in st.GetDefaultPrim().GetChildren():
        x = UsdGeom.Xformable(prim)
        if not x:
            continue
        ops = x.GetOrderedXformOps()
        if not ops:
            x.AddTransformOp().Set(M)
            continue
        local = x.GetLocalTransformation(Usd.TimeCode.Default())
        x.ClearXformOpOrder()
        UsdGeom.Xformable(prim).AddTransformOp().Set(local * M)


def scaled_wrapper(dest: Path, aid: str, src: Path, scale, mass, category, zh, aliases, rot=None):
    """a flattened copy of the source with the scale baked into every point / size / translation"""
    d = dest / aid
    d.mkdir(parents=True, exist_ok=True)
    s = [float(v) for v in scale]
    out = d / "asset.usda"
    if out.exists():
        out.unlink()
    flat = Usd.Stage.Open(str(src)).Flatten()         # one layer: no references to the library entry left
    st = Usd.Stage.Open(flat)
    has_rot = False            # (not the `rot` argument: a rotated prim plus a non-uniform scale would shear)
    for prim in st.Traverse():
        x = UsdGeom.Xformable(prim)
        if x and max(s) - min(s) > 1e-9:
            has_rot = has_rot or any("orient" in o.GetOpName() or "rotate" in o.GetOpName()
                                     for o in x.GetOrderedXformOps()
                                     if o.Get() is not None and str(o.Get()) not in ("(1, 0, 0, 0)", "(0, 0, 0)"))
        _scale_xform(prim, s)
        _scale_geom(prim, s)
    if has_rot:
        raise ValueError(f"{aid}: a non-uniform scale under a rotated prim would shear the asset")
    if rot:
        _apply_rot(st, rot)
    st.GetRootLayer().Export(str(out))
    # Flatten() resolves texture / mdl paths to absolute HOST paths; the container and the devboxes mount the asset
    # library elsewhere, so rewrite everything under the library as a path relative to this file
    txt = out.read_text()
    rel = os.path.relpath(str(ASSETS), str(d)) + "/"
    out.write_text(txt.replace("@" + str(ASSETS) + "/", "@" + rel))
    sidecar(d, mass, category, zh, aliases)
    return d


def _mat(st, path, colour, tex=None):
    mat = UsdShade.Material.Define(st, path)
    sh = UsdShade.Shader.Define(st, path + "/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    if tex:
        t = UsdShade.Shader.Define(st, path + "/tex")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex)
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(0, 0))
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(t.ConnectableAPI(), "rgb")
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def prism(st, path, poly, h, uv_scale=6.0):
    """closed prism of a simple polygon, origin at the centre of its bounding box, triangulated with uvs"""
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    P = [(x - cx, y - cy) for x, y in poly]
    n = len(P)
    pts = [Gf.Vec3f(x, y, -h / 2) for x, y in P] + [Gf.Vec3f(x, y, h / 2) for x, y in P]
    faces = [list(range(n))[::-1], [i + n for i in range(n)]]
    faces += [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]
    counts, idx = [], []
    for f in faces:                      # fan triangulation (convex faces; a T is split by the caller if needed)
        for k in range(1, len(f) - 1):
            counts.append(3)
            idx += [f[0], f[k], f[k + 1]]
    m = UsdGeom.Mesh.Define(st, path)
    m.CreatePointsAttr(pts)
    m.CreateFaceVertexCountsAttr(counts)
    m.CreateFaceVertexIndicesAttr(idx)
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    uv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    uv.Set([Gf.Vec2f((pts[i][0] + pts[i][2]) * uv_scale, pts[i][1] * uv_scale) for i in idx])
    m.CreateExtentAttr([Gf.Vec3f(min(x for x, _ in P), min(y for _, y in P), -h / 2),
                        Gf.Vec3f(max(x for x, _ in P), max(y for _, y in P), h / 2)])
    return m


def convex_parts(poly):
    """a T footprint as two rectangles (PhysX convex hulls): the bar and the stem, so the colliders are not the hull"""
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    if len(poly) == 3:
        return [poly]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    ymid = sorted({y for _, y in poly})[1]
    bar = [(x0, ymid), (x1, ymid), (x1, y1), (x0, y1)]
    stem_x = sorted({x for x, y in poly if y < ymid})
    stem = [(stem_x[0], y0), (stem_x[-1], y0), (stem_x[-1], ymid), (stem_x[0], ymid)]
    return [bar, stem]


def proc_asset(dest: Path, aid: str, poly, h, mass, colour, category, zh, aliases):
    d = dest / aid
    d.mkdir(parents=True, exist_ok=True)
    tex = None
    if colour == "walnut":
        if WALNUT.exists():
            shutil.copy(WALNUT, d / "walnut.png")
            tex = "./walnut.png"
        colour = (0.35, 0.22, 0.13)
    st = Usd.Stage.CreateNew(str(d / "asset.usda"))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    w = UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(w.GetPrim())
    e = UsdGeom.Xform.Define(st, "/World/entity")
    UsdPhysics.RigidBodyAPI.Apply(e.GetPrim())
    UsdPhysics.MassAPI.Apply(e.GetPrim()).CreateMassAttr(float(mass))
    vis = prism(st, "/World/entity/visual", poly, h)
    mat = _mat(st, "/World/entity/material", colour, tex)
    UsdShade.MaterialBindingAPI.Apply(vis.GetPrim()).Bind(mat)
    for i, part in enumerate(convex_parts(poly)):
        c = prism(st, f"/World/entity/collision_{i}", part, h)
        # the collider parts keep the visual's frame: prism() centres each part on its own bbox, so shift it back
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        pxs = [p[0] for p in part]
        pys = [p[1] for p in part]
        dx = (min(pxs) + max(pxs)) / 2 - (min(xs) + max(xs)) / 2
        dy = (min(pys) + max(pys)) / 2 - (min(ys) + max(ys)) / 2
        c.AddTranslateOp().Set(Gf.Vec3f(float(dx), float(dy), 0.0))
        UsdGeom.Imageable(c.GetPrim()).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(c.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    st.Save()
    sidecar(d, mass, category, zh, aliases)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(ASSETS / "objects/push_sweep"))
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    dest = Path(a.dest)
    only = {x for x in a.only.split(",") if x}
    for aid, entry in SCALED.items():
        src, scale, mass, cat, zh, al = entry[:6]
        rot = entry[6] if len(entry) > 6 else None
        if only and aid not in only:
            continue
        if not Path(src).exists():
            print(f"!! {aid}: no source {src}")
            continue
        print("scaled ", scaled_wrapper(dest, aid, Path(src), scale, mass, cat, zh, al, rot=rot))
    for aid, (poly, h, mass, col, cat, zh, al) in PROC.items():
        if only and aid not in only:
            continue
        print("proc   ", proc_asset(dest, aid, poly, h, mass, col, cat, zh, al))


if __name__ == "__main__":
    main()
