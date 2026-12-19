"""Settle a baked fluid template in its own container and write the settled particles back: the liquid starts at rest.

    tools/run_in_isaac.sh tools/fluid_settle.py <id>_fluid_tpl.usda [--fill-h <m>] [--seconds 1.5] [--trim-seconds 0.5]
        [--pbd water|viscous] [--pbd-set k=v] [--out <id>_fluid_tpl_water.usda]

The container (<id>_fluid.usda, from the template's customLayerData bmkgen_fluid.asset) stands kinematic at the
origin, the template's particles in it. After --seconds the particles above the liquid floor + fill_h are dropped, the
rest settle --trim-seconds more, and their positions (container frame) replace the template's, velocities zero. The
liquid's mass becomes 1000 kg/m^3 x the settled column's cavity volume. The template's customLayerData gets count, ml
and settled {top_mm, drift_mm, seconds}. --pbd / --pbd-set settle under that liquid material (bmkgen/fluid.py
PBD_PRESETS) and write the material into the template too: positions and material belong together (a template
settled as the syrup bursts under water). --out writes a copy instead of the template itself.

Why: 12-15 cola_bottle/oyqdtz. tools/fluid_prep.py laid the particles on a 2 mm grid (2 x fluidRestOffset), but
genie's PBD liquid comes to rest far denser: nearest neighbour ~1.2 mm, about 3.4 mm^3 a particle instead of 8. The
column fell from 76 to 28 mm in the first 0.25 s of every episode, the "cola shrinks in the bottle" the user saw.
Material does not move it (cohesion 0.01: 34 mm, viscosity 1.7e-6: 25 mm, pour-liq3 water preset: 32.5 mm), and no
single grid spacing is right: the rest density depends on the column height (1.4 mm grid: 77 -> 72 mm, 1.5 mm: 76.5 ->
59.5 mm). genie's own template is a settled state (nearest neighbour 1.24-1.32 mm), which is what this writes.
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

ap = argparse.ArgumentParser()
ap.add_argument("tpl", help="<id>_fluid_tpl.usda (tools/fluid_prep.py)")
ap.add_argument("--fill-h", type=float, default=None, help="liquid depth after settling (m); default the template's")
ap.add_argument("--seconds", type=float, default=1.5, help="settle before the trim")
ap.add_argument("--trim-seconds", type=float, default=0.5, help="settle after the trim")
ap.add_argument("--hz", type=int, default=120)
ap.add_argument("--pbd", default=None, help="liquid material preset (water | viscous); default the template's")
ap.add_argument("--pbd-set", action="append", default=[], help="physxPBDMaterial key=value, after --pbd")
ap.add_argument("--out", default=None, help="write the settled template here (default: over the input)")
ESCAPE_OK = 0.001                                           # fraction of particles that may splash out
ap.add_argument("--dry-run", action="store_true", help="settle and report, do not write the template")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, PhysxSchema, Vt  # noqa: E402

from bmkgen import fluid  # noqa: E402


def log(m):
    print(f"[fluid_settle] {m}", flush=True)


tpl_layer = Sdf.Layer.FindOrOpen(args.tpl)
meta = dict(tpl_layer.customLayerData.get("bmkgen_fluid") or {})
wall_usd = meta.get("asset") or str(Path(args.tpl).with_name(Path(args.tpl).name.replace("_fluid_tpl.usda", "_fluid.usda")))
fill_h = float(args.fill_h or meta.get("fill_h") or 0.04)
scale = float(meta.get("scale") or 1.0)
log(f"template {args.tpl}, container {wall_usd}, fill {fill_h} m, scale {scale}")

st = carb.settings.get_settings()
st.set("/physics/updateToUsd", True)
st.set("/physics/updateParticlesToUsd", True)
st.set("/physics/updateVelocitiesToUsd", False)
ctx = omni.usd.get_context()
ctx.new_stage()
for _ in range(5):
    app.update()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.Xform.Define(stage, "/World")
scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr(9.81)
px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
px.CreateEnableGPUDynamicsAttr(True)
px.CreateBroadphaseTypeAttr("GPU")
px.CreateEnableCCDAttr(True)
px.CreateTimeStepsPerSecondAttr(args.hz)
px.CreateGpuMaxParticleContactsAttr(1048576)
px.CreateGpuFoundLostPairsCapacityAttr(262144)
px.CreateGpuMaxRigidContactCountAttr(524288)
px.CreateGpuMaxRigidPatchCountAttr(81920)
px.CreateGpuHeapCapacityAttr(67108864)
px.CreateGpuTempBufferCapacityAttr(16777216)
px.CreateGpuCollisionStackSizeAttr(67108864)

# the container at the origin = the template's container frame; kinematic, no articulation
box = stage.DefinePrim("/World/src", "Xform")
box.GetReferences().AddReference(wall_usd)
for _ in range(3):
    app.update()
for p in Usd.PrimRange(box):
    if p.HasAPI(UsdPhysics.ArticulationRootAPI):
        p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI(p).CreateKinematicEnabledAttr(True)

tpl = fluid.load_template(args.tpl)
pp = fluid.write_fluid(stage.GetRootLayer(), tpl, "/World/Fluid/liquid", np.eye(4))
pi = UsdGeom.PointInstancer(stage.GetPrimAtPath(pp))
P0 = np.array(pi.GetPositionsAttr().Get(), float)

MAT = dict(fluid.PBD_PRESETS[args.pbd] or {}) if args.pbd else {}
for kv in args.pbd_set:
    k, v = kv.split("=")
    MAT[k] = float(v)
for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Fluid/liquid")):
    if any(a.GetName().startswith("physxPBDMaterial:") for a in p.GetAttributes()):
        for k, v in MAT.items():
            (p.GetAttribute("physxPBDMaterial:" + k)
             or p.CreateAttribute("physxPBDMaterial:" + k, Sdf.ValueTypeNames.Float)).Set(float(v))
        log(f"liquid material: {({a.GetName().split(':')[1]: a.Get() for a in p.GetAttributes() if a.GetName().startswith('physxPBDMaterial:')})}")

# the container's wall rings (z0, z1, inner r, outer r), for the cavity volume and the escape check
wst = Usd.Stage.Open(wall_usd)                              # held: a temporary stage expires mid-Traverse
rings = []
for p in wst.Traverse():
    if p.GetName().startswith("Wall_") and p.IsA(UsdGeom.Cube):
        M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0), float)
        sx = float(np.linalg.norm(M[0, :3]))                 # radial thickness (the box's x scale)
        sz = float(np.linalg.norm(M[2, :3]))
        rc = float(np.hypot(M[3, 0], M[3, 1]))
        rings.append((M[3, 2] - sz / 2, M[3, 2] + sz / 2, rc - sx / 2, rc + sx / 2))
R_OUT = max(r[3] for r in rings) if rings else 1.0
Z_BOT = min(r[0] for r in rings) if rings else -1.0
CX, CY = P0[:, 0].mean(), P0[:, 1].mean()


def escaped(P):
    """particles outside the wall rings' outer radius or under the lowest ring (m margins: 2 mm)"""
    return (np.hypot(P[:, 0] - CX, P[:, 1] - CY) > R_OUT + 0.002) | (P[:, 2] < Z_BOT - 0.002)

from isaacsim.core.api import SimulationContext  # noqa: E402

# same physics setup as tools/pour_sim_test.py: device "cpu" (else /physics/suppressReadback: no particles back in
# USD), and GPU dynamics + GPU broadphase set again after the context, else "Particles feature is only supported on
# GPU" and nothing moves (12-15)
sim = SimulationContext(physics_dt=1.0 / args.hz, rendering_dt=1.0 / args.hz, stage_units_in_meters=1.0,
                        backend="numpy", device="cpu")
px.GetTimeStepsPerSecondAttr().Set(args.hz)
px.GetEnableGPUDynamicsAttr().Set(True)
px.GetBroadphaseTypeAttr().Set("GPU")
st.set("/physics/suppressReadback", False)


def run(P, seconds):
    """simulate the particles from P for `seconds`; returns the positions before stop (stop resets the stage)"""
    pi.GetPositionsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, q)) for q in P]))
    pi.GetVelocitiesAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0, 0, 0)] * len(P)))
    pi.GetProtoIndicesAttr().Set(Vt.IntArray([0] * len(P)))
    sim.initialize_physics()
    sim.play()
    for _ in range(int(round(seconds * args.hz))):
        sim.step(render=False)
    Q = np.array(pi.GetPositionsAttr().Get(), float)
    sim.stop()
    return Q


def top(P):
    """the liquid's surface: 99th percentile height of the particles still inside the walls"""
    Q = P[~escaped(P)]
    return float(np.percentile((Q if len(Q) else P)[:, 2], 99))


def floor_z(P):
    """the liquid's floor (inside the walls: a leaked particle falls without end and would set it)"""
    Q = P[~escaped(P)]
    return float((Q if len(Q) else P)[:, 2].min())


z0 = float(P0[:, 2].min())
log(f"{len(P0)} particles, column {1000 * (top(P0) - z0):.1f} mm before settling")
P1 = run(P0, args.seconds)
zb = floor_z(P1)                                             # the settled liquid's floor
keep = (P1[:, 2] <= zb + fill_h) & ~escaped(P1)
log(f"settled {args.seconds} s: column {1000 * (top(P1) - zb):.1f} mm; {int((~keep).sum())} particles above "
    f"{1000 * fill_h:.0f} mm dropped")
if keep.sum() == len(P1) and top(P1) - zb < fill_h - 0.004:
    log(f"WARNING: the settled column is {1000 * (fill_h - (top(P1) - zb)):.0f} mm short of the fill: "
        "fluid_prep laid too few particles (an old 2 mm template? re-run fluid_prep first)")
P2 = P1[keep]
P3 = run(P2, args.trim_seconds)
drift = float(np.linalg.norm(P3 - P2, axis=1).mean())
col = top(P3) - floor_z(P3)
n_out = int(escaped(P1).sum() + escaped(P3).sum())
log(f"after the trim, {args.trim_seconds} s more: column {1000 * col:.1f} mm, mean drift {1000 * drift:.2f} mm, "
    f"{n_out} particles outside the walls")
# a looser-than-rest grid falls, and its front can splash a few particles over the walls (12-15 water from 1.7 mm:
# 2 of 34394): those are dropped. More is a leak or a burst (water from 1.4 mm: 27792), and fails.
P3 = P3[~escaped(P3)]
if n_out > ESCAPE_OK * len(P1):
    raise SystemExit(f"{n_out} particles left the container while settling: the walls leak (re-bake them with "
                     "fluid_prep, a thicker --bottom-t) or the start was far from rest under this material "
                     "(settle from fluid_prep's grid, not from a template settled as another liquid)")

# mass: water density x the cavity volume the settled column fills (the rings' inner radius per height)
zf, zt = floor_z(P3), top(P3)
vol = 0.0
if rings:
    zs = np.linspace(zf, zt, 200)
    for zz in zs:
        r = min((ri for a, b, ri, _ in rings if a <= zz <= b), default=None)
        if r is None:
            r = min(ri for _, _, ri, _ in rings)
        vol += math.pi * r * r * (zs[1] - zs[0])
else:
    vol = len(P3) * 3.4e-9                                    # 12-15 measured: ~3.4 mm^3 a settled particle
mass = 1000.0 * vol
log(f"{len(P3)} particles, {vol * 1e6:.1f} ml, {mass * 1000:.0f} g ({vol / len(P3) * 1e9:.2f} mm^3 a particle)")

if args.dry_run:
    log("dry run: template not written")
else:
    if args.out:
        tpl_layer.Export(args.out)
        tpl_layer = Sdf.Layer.FindOrOpen(args.out)
        tpl_layer.Reload()
    lp = Sdf.Path(tpl["liquid_prim"]).AppendPath(fluid.PARTICLES_REL)
    ps = tpl_layer.GetPrimAtPath(lp)

    def put_mat(spec):
        if any(k.startswith("physxPBDMaterial:") for k in spec.attributes.keys()):
            for k, v in MAT.items():
                a = spec.attributes.get("physxPBDMaterial:" + k) or Sdf.AttributeSpec(
                    spec, "physxPBDMaterial:" + k, Sdf.ValueTypeNames.Float)
                a.default = float(v)
        for ch in spec.nameChildren:
            put_mat(ch)
    put_mat(tpl_layer.GetPrimAtPath(tpl["liquid_prim"]))
    # back into the particle prim's own frame (identity for fluid_prep templates, genie's world frame otherwise)
    tst = Usd.Stage.Open(tpl_layer)
    W = np.array(UsdGeom.Xformable(tst.GetPrimAtPath(lp)).ComputeLocalToWorldTransform(0), float)
    S = np.array(UsdGeom.Xformable(tst.GetPrimAtPath(tpl["source_prim"])).ComputeLocalToWorldTransform(0), float)
    Pl = (np.c_[P3, np.ones(len(P3))] @ S @ np.linalg.inv(W))[:, :3]
    ps.attributes["positions"].default = Vt.Vec3fArray([Gf.Vec3f(*map(float, q)) for q in Pl])
    ps.attributes["velocities"].default = Vt.Vec3fArray([Gf.Vec3f(0, 0, 0)] * len(Pl))
    ps.attributes["protoIndices"].default = Vt.IntArray([0] * len(Pl))
    ps.attributes["physics:mass"].default = float(mass)
    if args.pbd or MAT:
        meta["pbd"] = {"preset": args.pbd or "template", **MAT}
    meta.update({"count": int(len(Pl)), "ml": round(vol * 1e6, 1), "fill_h": fill_h,
                 "settled": {"top_mm": round(1000 * col, 1), "drift_mm": round(1000 * drift, 2),
                             "seconds": args.seconds + args.trim_seconds}})
    d = dict(tpl_layer.customLayerData)
    d["bmkgen_fluid"] = meta
    tpl_layer.customLayerData = d
    tpl_layer.Save()
    log(f"written: {args.out or args.tpl} {json.dumps(meta['settled'])}")
app.close()
