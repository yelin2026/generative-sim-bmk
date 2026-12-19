"""Make a BEHAVIOR-1K container usable as a bmkgen fluid container (bmkgen/fluid.py) and bake a fluid template in it.

    python tools/fluid_prep.py <asset.usd> [--scale 0.8] [--fill-h 0.04] [--color water|coffee] [--walls-only]
        [--spacing 0.0014] [--overfill 1.08] [--tpl-out <path>]

Writes next to the asset USD:
  <id>_fluid.usda   a layer over the asset: its own colliders off, the OmniGibson fillable meta link deactivated,
                    Wall_* box rings (FLUID_WALL_T thick, FLUID_SEGS around, one ring per FLUID_LAYER_H slab, radius
                    from the asset's fillable mesh at that height, up to the visual rim) + a Bottom box under base_link,
                    base_link scaled by --scale, root customData bmkgen_cavity {r_in} (the rim's inner radius: the
                    rings follow the profile, fluid.cavity's smallest-ring radius would be the bottom's)
  <id>_fluid_tpl.usda  (unless --walls-only) a fluid template scene for tasks.pour.template / bind.fluid.template:
                    /World/Objects/jug = the container frame (identity), /World/Objects/liquid = genie's pour_50ml
                    PBD liquid (copied) with particles on a FLUID_SPACING_M grid filling the cavity up to
                    FLUID_OVERFILL x --fill-h, mass 1000 kg/m^3 x the cavity volume to --fill-h, the colour set.
                    Then settle it: tools/run_in_isaac.sh tools/fluid_settle.py <id>_fluid_tpl.usda (trims to
                    --fill-h, writes the settled particles back: the liquid starts at rest)
Why: BEHAVIOR containers ship convex-decomposition colliders (gaps for 1 mm PBD particles, 12-04) and genie's baked
fluid exists only for its measuring jug; the jug's 1.5 cm handle bar was the 11-30 pour's failure (G2 side pinch).
"""
from __future__ import annotations

import argparse
import os
import sys
import math
from pathlib import Path

import numpy as np

_GENIE_POUR = ("source/geniesim_benchmark/src/geniesim_benchmark/benchmark/config/llm_task/"
               "pour_50ml_into_graduated_cylinder_g2_omnipicker/0/scene.usda")
# genie's pour scene: yelin's workstation checkout, else this repo's genie copy, else the geniesim image (/workspace);
# BMKGEN_GENIE_POUR_TPL overrides (12-15: on a Merlin job only the repo copy exists)
GENIE_TPL = os.environ.get("BMKGEN_GENIE_POUR_TPL") or next(
    (str(q) for q in (Path("/home/yelin/codes/genie_sim") / _GENIE_POUR,
                      Path(__file__).resolve().parents[1] / "evaluate_sim_bmk/genie_sim_maxinsights" / _GENIE_POUR,
                      Path("/workspace") / _GENIE_POUR) if q.exists()),
    str(Path("/home/yelin/codes/genie_sim") / _GENIE_POUR))
FLUID_WALL_T = 0.004        # wall box radial thickness (m)
FLUID_WALL_GAP = 0.0005     # wall inner face this far outside the fillable radius
FLUID_SEGS = 24
FLUID_LAYER_H = 0.012
# grid spacing. Not 2 x fluidRestOffset (2 mm): genie's PBD liquid rests at ~1.2 mm nearest neighbour, and a 2 mm
# grid collapsed from 76 to 28 mm in the first 0.25 s (12-15 cola_bottle/oyqdtz, tools/fluid_settle.py). On 1.4 mm an
# 8 cm column still settles ~7 % (77 -> 72 mm), which FLUID_OVERFILL makes up for an unsettled template.
FLUID_SPACING_M = 0.0014
FLUID_OVERFILL = 1.08
FLUID_EDGE_M = 0.0025       # particles this far inside the wall / above the floor
COLORS = {"water": (0.55, 0.75, 0.95), "coffee": (0.26, 0.1, 0.035), "orange": (0.98, 0.55, 0.08), "tea": (0.55, 0.3, 0.08)}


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
        # no OmniGibson fillable mesh (SimReady library assets, 12-09): the cavity from the container's own mesh
        return (st, root) + mesh_profile(root)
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



def body_prim(root):
    """the container's rigid body prim (BEHAVIOR: base_link; SimReady: the default prim or Links/<body>)"""
    from pxr import Usd, UsdPhysics
    bl = root.GetChild("base_link")
    if bl:
        return bl
    for p in Usd.PrimRange(root):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            return p
    return root


def mesh_profile(root):
    """cavity of an open container from its mesh (no fillable meta mesh): centre = bbox centre, inner floor = the highest
    mesh point near the axis in the lower half, slab radius = the smallest radius of the mesh points in the slab outside
    the axis core (the inner wall), up to the rim. Collision proxies are left out (thick-base boxes)."""
    V = _meshes(root, lambda p: "CollisionProx" not in str(p.GetPath()) and "/Collisions" not in str(p.GetPath())
                and "Collider" not in str(p.GetPath()))
    if not len(V):
        V = _meshes(root, lambda p: True)
    lo, hi = V.min(0), V.max(0)
    base = V[V[:, 2] <= lo[2] + 0.004]                  # the round foot: a handle does not reach down to it
    c = (base[:, :2].min(0) + base[:, :2].max(0)) / 2 if len(base) >= 3 else (lo[:2] + hi[:2]) / 2
    r = np.hypot(V[:, 0] - c[0], V[:, 1] - c[1])
    R = float(np.percentile(r, 95))
    top = float(hi[2])
    core = r < 0.3 * R
    low = V[:, 2] < (lo[2] + top) / 2
    TB = _meshes(root, lambda p: "ThickBase" in p.GetName())
    if (core & low).any():
        floor = float(V[core & low, 2].max())
    elif len(TB):                                       # RoboWild dishes: the floor is one big polygon -> its collision base box
        floor = float(TB[:, 2].max())
    else:
        raise SystemExit("no inner floor found (not an open container?)")
    if (core & (V[:, 2] > floor + 0.01)).any():
        raise SystemExit(f"closed container: mesh points on the axis above the floor (lid?) at z {V[core & (V[:, 2] > floor + 0.01), 2].min():.3f}")
    zs = np.arange(floor, top + 1e-6, FLUID_LAYER_H)
    if top - zs[-1] > 0.002:
        zs = np.append(zs, top)
    slabs, r_last = [], None
    for z0, z1 in zip(zs[:-1], zs[1:]):
        m = (V[:, 2] >= z0 - 0.002) & (V[:, 2] <= z1 + 0.002) & (r > 0.3 * R)
        rr = float(r[m].min()) - 0.001 if m.sum() >= 3 else r_last
        if rr is None:
            rr = 0.8 * R
        slabs.append((float(z0), float(z1), rr))
        r_last = rr
    return (c,) + lift_floor(slabs, floor) + (top,)


NARROW_FRAC = 0.6       # a bottom slab narrower than this x the widest slab is the solid base / a dimple, not cavity


def lift_floor(slabs, floor):
    """a thick-base glass (12-10 sr33 LIQ-3 fluted tumbler): the near-axis floor point is a dimple, the bottom slabs
    are 1.2 cm wide and the cavity 3.4 cm; the Bottom box (sized from slab 0) and the first wide ring left an annular
    hole, 72 % of the water started in it and stayed on the table. The floor goes up to the top of the last narrow
    bottom slab: the Bottom box then spans the first wide slab, the water starts above it. Returns (slabs, floor)."""
    rmax = max(r for _, _, r in slabs)
    k = 0
    while k < len(slabs) - 1 and slabs[k][2] < NARROW_FRAC * rmax:
        k += 1
    if k:
        print(f"lift_floor: {k} narrow bottom slab(s) (r {slabs[0][2]:.4f} < {NARROW_FRAC} x {rmax:.4f}): floor "
              f"{floor:.4f} -> {slabs[k][0]:.4f}")
    return slabs[k:], (slabs[k][0] if k else floor)


def write_walls(usd: str, scale: float, bottom_t: float = 0.005, bottom_up: float = 0.0,
                wall_t: float = FLUID_WALL_T, out: str = None) -> Path:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    st, root, c, slabs, floor, top = profile(usd)
    src = Path(usd)
    out = Path(out) if out else src.with_name(src.stem + "_fluid.usda")
    if out.exists():
        out.unlink()
    lay = Sdf.Layer.CreateNew(str(out))
    lay.subLayerPaths.append(src.name if out.parent.resolve() == src.parent.resolve() else str(src.resolve()))
    lay.defaultPrim = root.GetName()
    ost = Usd.Stage.Open(lay)
    ost.SetEditTarget(lay)
    UsdGeom.SetStageMetersPerUnit(ost, UsdGeom.GetStageMetersPerUnit(st))
    UsdGeom.SetStageUpAxis(ost, UsdGeom.GetStageUpAxis(st))
    r = ost.GetDefaultPrim()
    bl = body_prim(r)
    W = np.array(UsdGeom.Xformable(bl).ComputeLocalToWorldTransform(0), float)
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
        if not bl.GetAttribute("xformOp:scale"):
            raise SystemExit("--scale needs an xformOp:scale on the body (BEHAVIOR base_link)")
        bl.GetAttribute("xformOp:scale").Set(Gf.Vec3f(scale, scale, scale))
    g = UsdGeom.Xform.Define(ost, bl.GetPath().AppendChild("fluid_walls"))
    if not np.allclose(W, np.eye(4), atol=1e-6):        # body transformed (RoboWild: scale 0.0095): walls in the root frame
        g.AddTransformOp().Set(Gf.Matrix4d(np.linalg.inv(W).tolist()))
    k = 0
    for li, (z0, z1, rr) in enumerate(slabs):
        rc = rr + FLUID_WALL_GAP + wall_t / 2
        L = 2 * math.pi * (rr + FLUID_WALL_GAP + wall_t) / FLUID_SEGS * 1.15
        h = (z1 - z0) + 0.003
        for s in range(FLUID_SEGS):
            a = 2 * math.pi * s / FLUID_SEGS
            cube = UsdGeom.Cube.Define(ost, g.GetPath().AppendChild(f"Wall_{li}_{s}"))
            cube.CreateSizeAttr(1.0)
            cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
            cube.AddTranslateOp().Set(Gf.Vec3d(c[0] + rc * math.cos(a), c[1] + rc * math.sin(a), (z0 + z1) / 2))
            cube.AddRotateZOp().Set(math.degrees(a))
            cube.AddScaleOp().Set(Gf.Vec3f(wall_t, L, h))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            k += 1
    # a step in the profile (a bottle's shoulder, a cup that widens) leaves an open annulus between the wider ring's
    # inner face and the narrower ring's outer face: the rings only overlap in height. 12-15 cola_bottle/oyqdtz: 1.5 and
    # 4.2 mm annuli at the shoulder, the liquid ran out through them as soon as the tilt brought it there (pour_sim_test:
    # a second stream from under the shoulder, ~5 % on the table). A flat ring of boxes caps every such step. Named
    # Cap_*, not Wall_*: fluid.cavity reads the Wall_* rings only, so the cavity it measures is unchanged.
    n_cap = 0
    for li in range(1, len(slabs)):
        ra, rb_ = slabs[li - 1][2], slabs[li][2]
        r_lo, r_hi = min(ra, rb_), max(ra, rb_)
        inner = r_lo + FLUID_WALL_GAP                      # cap from the narrow ring's inner face ...
        outer = r_hi + FLUID_WALL_GAP + wall_t       # ... to the wide ring's outer face
        if r_hi + FLUID_WALL_GAP <= r_lo + FLUID_WALL_GAP + wall_t:
            continue                                       # the two rings overlap radially: no hole
        rc = (inner + outer) / 2
        L = 2 * math.pi * outer / FLUID_SEGS * 1.15
        zb = slabs[li][0]                                  # the boundary between the two slabs
        for s in range(FLUID_SEGS):
            a = 2 * math.pi * s / FLUID_SEGS
            cube = UsdGeom.Cube.Define(ost, g.GetPath().AppendChild(f"Cap_{li}_{s}"))
            cube.CreateSizeAttr(1.0)
            cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
            cube.AddTranslateOp().Set(Gf.Vec3d(c[0] + rc * math.cos(a), c[1] + rc * math.sin(a), zb))
            cube.AddRotateZOp().Set(math.degrees(a))
            cube.AddScaleOp().Set(Gf.Vec3f(outer - inner, L, wall_t))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            n_cap += 1
    if n_cap:
        print(f"caps: {n_cap // FLUID_SEGS} profile step(s) closed")
    rb = slabs[0][2] + FLUID_WALL_GAP + wall_t
    cube = UsdGeom.Cube.Define(ost, g.GetPath().AppendChild("Bottom"))
    cube.CreateSizeAttr(1.0)
    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
    # bottom box: bottom_t thick, its top bottom_up above the fillable floor (12-05 coffee cup: the 5 mm plate under a
    # fast pour let ~1/4 of the water through: --bottom-t 0.012 --bottom-up 0.005)
    cube.AddTranslateOp().Set(Gf.Vec3d(c[0], c[1], floor + bottom_up - bottom_t / 2))
    cube.AddScaleOp().Set(Gf.Vec3f(2 * rb, 2 * rb, bottom_t))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    # the container's own colliders are off: a foot ring / thick glass base below the fillable floor had no collider,
    # the body stood on the Bottom box sunk into the table (12-10 LIQ-3: bowl 5.3 cm, glass 1.8 cm; s7 start drop).
    # A solid base box from the lowest visual point up to the Bottom box (square inscribed in the base outline)
    vis = _meshes(r, lambda p: "fillable" not in p.GetName() and not p.HasAPI(UsdPhysics.CollisionAPI)
                  and "visuals" in str(p.GetPath()) and "fluid_walls" not in str(p.GetPath()))
    b_top = floor + bottom_up - bottom_t
    if len(vis):
        z_lo = float(vis[:, 2].min())
        if b_top - z_lo > 0.002:
            near = vis[vis[:, 2] <= z_lo + 0.005, :2] - c
            rf = float(np.hypot(near[:, 0], near[:, 1]).max()) if len(near) >= 3 else slabs[0][2]
            side = max(0.02, min(2 * rf, 2 * rb) / math.sqrt(2))
            base = UsdGeom.Cube.Define(ost, g.GetPath().AppendChild("Base"))
            base.CreateSizeAttr(1.0)
            base.CreatePurposeAttr(UsdGeom.Tokens.guide)
            base.AddTranslateOp().Set(Gf.Vec3d(c[0], c[1], (z_lo + b_top) / 2))
            base.AddScaleOp().Set(Gf.Vec3f(side, side, b_top - z_lo))
            UsdPhysics.CollisionAPI.Apply(base.GetPrim())
            print(f"base: {b_top - z_lo:.3f} m solid base under the floor (bottom z {z_lo:.3f}, side {side:.3f})")
    r_rim = max(x[2] for x in slabs[-3:]) * scale
    r.SetCustomDataByKey("bmkgen_cavity", {"r_in": round(r_rim, 4)})
    lay.Save()
    print(f"walls: {out} ({k} ring boxes, {len(slabs)} slabs, floor {floor:.3f} top {top:.3f}, rim r {r_rim:.3f}, scale {scale})")
    return out


def keep_outside(wall_usd: str) -> int:
    """the asset's own collider pieces that lie wholly outside the wall rings' inner face stay on: a cup's handle. All of
    them are off in write_walls, so a gripper closed through the handle (12-16 coffee_cup/ckkwmj: a handle grasp with
    nothing to hold)"""
    from pxr import Usd, UsdPhysics
    from bmkgen import fluid
    cav = fluid.cavity(wall_usd)
    st = Usd.Stage.Open(wall_usd)
    r = st.GetDefaultPrim()
    n = 0
    for p in Usd.PrimRange(r):
        api = UsdPhysics.CollisionAPI(p) if p.HasAPI(UsdPhysics.CollisionAPI) else None
        if api is None or api.GetCollisionEnabledAttr().Get() is not False:
            continue
        V = _meshes(r, lambda q, _p=p: q == _p)
        if len(V) and float(np.hypot(V[:, 0] - cav["c"][0], V[:, 1] - cav["c"][1]).min()) > cav["r_in"] + FLUID_WALL_GAP:
            api.GetCollisionEnabledAttr().Set(True)
            n += 1
    st.GetRootLayer().Save()
    print(f"handle: {n} own collider pieces outside the cavity kept")
    return n


def write_template(usd: str, scale: float, fill_h: float, color: str, wall_usd: Path,
                   spacing: float = FLUID_SPACING_M, overfill: float = FLUID_OVERFILL, out: str = None) -> Path:
    """spacing / overfill: the defaults suit genie's liquid (a syrup). Water (fluid.PBD_PRESETS["water"]) rests
    looser, ~4.3 mm^3 a particle: from 1.4 mm it bursts out of the container (12-15: column 4.4 m after 1.5 s), so
    lay it looser than rest and let it fall: --spacing 0.0018 --overfill 1.45, then fluid_settle --pbd water."""
    from pxr import Gf, Sdf, Vt
    st, root, c, slabs, floor, top = profile(usd)
    pts = []
    sp = spacing / scale                    # grid in the unscaled frame, scaled below
    z = floor + FLUID_EDGE_M / scale
    while z <= floor + overfill * fill_h / scale:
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
    out = Path(out) if out else Path(usd).with_name(Path(usd).stem + "_fluid_tpl.usda")
    if out.exists():
        out.unlink()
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
    # water's mass for the cavity volume up to fill_h (the wall rings' inner faces), not per particle: the particles'
    # volume depends on how far the column settles
    zs = np.linspace(floor, floor + fill_h / scale, 200)
    vol = sum(math.pi * (next((r for z0, z1, r in slabs if z0 <= zz <= z1), slabs[-1][2]) + FLUID_WALL_GAP) ** 2
              for zz in zs) * (zs[1] - zs[0]) * scale ** 3
    pp.attributes["physics:mass"].default = float(1000.0 * vol)
    iso = lay.GetPrimAtPath("/World/Objects/liquid/entity/System/Isosurface")
    for k in ("points", "normals", "faceVertexCounts", "faceVertexIndices"):     # stale blob at genie's jug pose
        if k in iso.attributes:
            iso.RemoveProperty(iso.attributes[k])
    sh = lay.GetPrimAtPath("/World/Objects/liquid/entity/Looks/OpaqueLiquid/Shader")
    sh.attributes["inputs:diffuseColor"].default = Gf.Vec3f(*COLORS[color])
    lay.customLayerData = {"bmkgen_fluid": {"asset": str(wall_usd), "count": int(len(P)), "fill_h": fill_h,
                                            "scale": scale, "color": color, "ml": round(vol * 1e6, 1)}}
    lay.Save()
    print(f"template: {out} ({len(P)} particles, {vol * 1e6:.0f} ml, fill {fill_h} m, {color}); settle it: "
          f"tools/run_in_isaac.sh tools/fluid_settle.py {out}")
    return out


def copy_mdl(usd: str) -> int:
    """OmniGibson's MDL modules next to the asset (bmkgen/omnigibson_mdl.py)"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from bmkgen import omnigibson_mdl
    n = omnigibson_mdl.ensure(usd)
    if n:
        print(f"mdl: {n} OmniGibson MDL file(s) copied next to {usd}")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("usd")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--fill-h", type=float, default=0.04)
    ap.add_argument("--color", default="water", choices=sorted(COLORS))
    ap.add_argument("--walls-only", action="store_true")
    ap.add_argument("--spacing", type=float, default=FLUID_SPACING_M, help="particle grid (m)")
    ap.add_argument("--overfill", type=float, default=FLUID_OVERFILL, help="grid up to this x --fill-h")
    ap.add_argument("--tpl-out", default=None, help="template path (default <id>_fluid_tpl.usda)")
    ap.add_argument("--wall-t", type=float, default=FLUID_WALL_T, help="wall ring thickness (unscaled m)")
    ap.add_argument("--walls-out", default=None, help="walls layer path (default <id>_fluid.usda)")
    ap.add_argument("--keep-outside", action="store_true", help="own colliders outside the cavity (a handle) stay on")
    ap.add_argument("--bottom-t", type=float, default=0.005, help="bottom box thickness (unscaled m)")
    ap.add_argument("--bottom-up", type=float, default=0.0, help="bottom box top this far above the fillable floor")
    a = ap.parse_args()
    copy_mdl(a.usd)
    w = write_walls(a.usd, a.scale, a.bottom_t, a.bottom_up, a.wall_t, a.walls_out)
    if a.keep_outside:
        keep_outside(str(w))
    if not a.walls_only:
        write_template(a.usd, a.scale, a.fill_h, a.color, w, a.spacing, a.overfill, a.tpl_out)


if __name__ == "__main__":
    main()
