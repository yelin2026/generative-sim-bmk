"""Bake a granular "fluid" template: rigid grains in a container's cavity (GRN BMKs, 2026-12-13).

    python tools/grain_prep.py <container.usd> --grain <grain.usd> [--scale 1.0] [--fill-h 0.04] [--max 400]

The container side is tools/fluid_prep.py's: run that first (it writes <id>_fluid.usda with the wall rings and
the cavity profile the grid fills). This writes next to the container USD

  <id>_grain_tpl.usda   the same shape of template fluid_prep.write_template writes, so bmkgen/fluid.py loads it
                        unchanged: /World/Objects/jug is the container frame (identity) and
                        /World/Objects/liquid/entity/Particles is the PointInstancer the judge counts.

What differs is what the instancer instances: not PBD fluid particles but ONE rigid-body prototype, the grain mesh
inlined into the layer (no reference, so the template survives being copied into a scene layer whose relative paths
differ). genie_sim already runs rigid-body point instancers - the scoop_popcorn task is 1200 of them - and the
judge (evaluate_sim_bmk bmk/fluid.py) only ever reads the instancer's positions, which PhysX writes back for a
rigid instancer exactly as it does for a particle set. The grains therefore need no new predicate: in_dst / in_src /
spilled are the same fractions of the same count.

The prototype is authored with an identity transform, which is what lets the positions array be read as world
points. A prototype with its own transform would need the bind matrix taken off every instance first (that is why
geniesim_benchmark/plugins/ader/action/custom/popcorn.py keeps _rigid_instancer_prototypes).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fluid_prep                                     # noqa: E402  (profile(), the cavity the grid fills)

GRAIN_GAP = 1.08          # grid cell = grain bounding box x this
GRAIN_EDGE_M = 0.004      # grains start this far inside the wall and above the floor
GRAINS = {                # mass and colour per grain category (kg, linear sRGB); density ~ 1.2 g/cm3
    "coffee_bean": (1.2e-4, (0.21, 0.09, 0.04)),
    "chickpea": (6.0e-4, (0.80, 0.68, 0.44)),
}


def grain_mesh(usd: str):
    """the grain's collision mesh in its own frame, recentred on its bounding box: points, counts, indices, size"""
    from pxr import Usd, UsdGeom, UsdPhysics
    st = Usd.Stage.Open(usd)
    root = st.GetDefaultPrim()
    best = None
    for p in Usd.PrimRange(root):
        if not p.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(p)
        pts = np.array(m.GetPointsAttr().Get() or [], float)
        if not len(pts):
            continue
        M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0), float)
        w = pts @ M[:3, :3] + M[3, :3]
        cand = (p.HasAPI(UsdPhysics.CollisionAPI), -len(pts), w, m)
        if best is None or cand[:2] > best[:2]:
            best = cand
    if best is None:
        raise SystemExit(f"{usd}: no mesh")
    _, _, w, m = best
    c = (w.max(0) + w.min(0)) / 2
    return w - c, list(m.GetFaceVertexCountsAttr().Get() or []), list(m.GetFaceVertexIndicesAttr().Get() or []), \
        w.max(0) - w.min(0)


def grid(usd: str, scale: float, fill_h: float, cell: np.ndarray, cap: int):
    """grain centres in the scaled container frame, bottom layer first, at most cap of them"""
    st, root, c, slabs, floor, top = fluid_prep.profile(usd)
    out = []
    z = floor + (GRAIN_EDGE_M + cell[2] / 2) / scale
    while z <= floor + fill_h / scale:
        rr = next((r for z0, z1, r in slabs if z0 <= z <= z1), slabs[-1][2]) - (GRAIN_EDGE_M / scale)
        n = int(rr / (cell[0] / scale)) + 1
        layer = []
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                x, y = i * cell[0] / scale, j * cell[1] / scale
                if np.hypot(x, y) <= rr - max(cell[0], cell[1]) / scale / 2:
                    layer.append((c[0] + x, c[1] + y, z))
        out.extend(layer)
        z += cell[2] / scale
    P = np.array(out[:cap] if cap else out, float) * scale
    return P, floor, top


def write_template(usd: str, grain_usd: str, scale: float, fill_h: float, cap: int) -> Path:
    from pxr import Gf, Sdf, Vt
    V, counts, idx, size = grain_mesh(grain_usd)
    cell = np.array(size, float) * GRAIN_GAP
    P, floor, top = grid(usd, scale, fill_h, cell, cap)
    if not len(P):
        raise SystemExit("no grain fits in the cavity")
    cat = Path(grain_usd).parents[1].parent.name
    mass, color = GRAINS.get(cat, (3e-4, (0.5, 0.4, 0.3)))
    out = Path(usd).with_name(Path(usd).stem + "_grain_tpl.usda")
    lay = Sdf.Layer.CreateNew(str(out))
    for q, t in (("/World", "Xform"), ("/World/Objects", "Xform"), ("/World/Objects/jug", "Xform"),
                 ("/World/Objects/liquid", "Xform"), ("/World/Objects/liquid/entity", "Xform")):
        s = Sdf.CreatePrimInLayer(lay, q)
        s.specifier, s.typeName = Sdf.SpecifierDef, t
    lay.defaultPrim = "World"

    PROTO = "/World/Objects/liquid/entity/Particles/Prototypes/grain"
    pi = Sdf.CreatePrimInLayer(lay, "/World/Objects/liquid/entity/Particles")
    pi.specifier, pi.typeName = Sdf.SpecifierDef, "PointInstancer"
    sc = Sdf.CreatePrimInLayer(lay, "/World/Objects/liquid/entity/Particles/Prototypes")
    sc.specifier, sc.typeName = Sdf.SpecifierDef, "Scope"
    g = Sdf.CreatePrimInLayer(lay, PROTO)
    g.specifier, g.typeName = Sdf.SpecifierDef, "Mesh"
    def attr(spec, name, typ, value):
        a = spec.attributes.get(name) or Sdf.AttributeSpec(spec, name, typ)
        a.default = value
        return a
    attr(g, "points", Sdf.ValueTypeNames.Point3fArray, Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in V]))
    attr(g, "faceVertexCounts", Sdf.ValueTypeNames.IntArray, Vt.IntArray(counts))
    attr(g, "faceVertexIndices", Sdf.ValueTypeNames.IntArray, Vt.IntArray(idx))
    attr(g, "primvars:displayColor", Sdf.ValueTypeNames.Color3fArray, Vt.Vec3fArray([Gf.Vec3f(*color)]))
    attr(g, "physics:rigidBodyEnabled", Sdf.ValueTypeNames.Bool, True)
    attr(g, "physics:collisionEnabled", Sdf.ValueTypeNames.Bool, True)
    attr(g, "physics:approximation", Sdf.ValueTypeNames.Token, "convexHull")
    attr(g, "physics:mass", Sdf.ValueTypeNames.Float, float(mass))
    g.SetInfo("apiSchemas", Sdf.TokenListOp.CreateExplicit(
        ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysicsMassAPI"]))

    attr(pi, "positions", Sdf.ValueTypeNames.Point3fArray, Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in P]))
    attr(pi, "velocities", Sdf.ValueTypeNames.Vector3fArray, Vt.Vec3fArray([Gf.Vec3f(0, 0, 0)] * len(P)))
    attr(pi, "angularVelocities", Sdf.ValueTypeNames.Vector3fArray, Vt.Vec3fArray([Gf.Vec3f(0, 0, 0)] * len(P)))
    attr(pi, "orientations", Sdf.ValueTypeNames.QuathArray, Vt.QuathArray([Gf.Quath(1, 0, 0, 0)] * len(P)))
    attr(pi, "protoIndices", Sdf.ValueTypeNames.IntArray, Vt.IntArray([0] * len(P)))
    rel = Sdf.RelationshipSpec(pi, "prototypes")
    rel.targetPathList.explicitItems.append(Sdf.Path(PROTO))

    lay.customLayerData = {"bmkgen_fluid": {"asset": usd, "count": int(len(P)), "fill_h": fill_h, "scale": scale,
                                            "grain": grain_usd, "kind": "grain", "cat": cat,
                                            "cell_mm": "x".join(f"{float(v) * 1000:.1f}" for v in cell),
                                            "g": round(len(P) * mass * 1000, 1)}}
    lay.Save()
    print(f"grain template: {out} ({len(P)} x {cat}, cell {np.round(cell * 1000, 1)} mm, "
          f"{len(P) * mass * 1000:.0f} g, fill {fill_h} m, scale {scale})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("usd", help="the container USD (run tools/fluid_prep.py --walls-only on it first)")
    ap.add_argument("--grain", required=True, help="the grain USD (behavior1k_dec systems asset)")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--fill-h", type=float, default=0.04)
    ap.add_argument("--max", type=int, default=400, help="cap the grain count (0 = no cap)")
    a = ap.parse_args()
    write_template(a.usd, a.grain, a.scale, a.fill_h, a.max)


if __name__ == "__main__":
    main()
