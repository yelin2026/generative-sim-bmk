"""Does a filled container hold its liquid while it just stands there, as the task scene builds it? No robot.

    tools/run_in_isaac.sh tools/fluid_leak_test.py <out dir> --src <asset usd> --tpl <id>_fluid_tpl.usda --cases cases.json
        [--seconds 5] [--hz 120]

Each case stands the container on a floor with the template's particles in it and reports the fraction outside it
every 0.1 s (bmkgen.fluid.geo_fluid's source envelope, the judge's own cylinder) and where the lost ones are.
A case: {"name", "usd" (default --src), "dynamic" (default true: a free body, as in the task; false: kinematic, as in
pour_sim_test / fluid_settle), "contact" / "rest" (m, on every enabled collider; "auto" = PhysX's own default),
"ccd" (bool), "drop" (m, start this far above the floor), "iters" (particle system position iterations), "hz",
"other" (n: a free 10 cm box 0.5 m away with n position iterations: the GPU solver runs the whole scene at the largest
count of any body, so a robot or an articulated cup changes the liquid), "scene_max" (physxScene
maxPositionIterationCount), "with" (usd of another asset stood 0.5 m away), "grip" (N: two box fingers on a kinematic
palm close on the container from +-y at t = 0.5 s with this force each), "weld" (true: a fixed joint to the palm instead
of fingers), "lift" (m, the palm rises this far from t = 1.5 s at "lift_v" m/s, default 0.11), "grip_z" (m above the
container's bottom, default half its height)}; a key left out keeps what the asset has.
Writes <out>/leak.json.
Why: 12-16 hotel lobby. pour_sim_test / fluid_settle use the baked <id>_fluid.usda on a kinematic body and the cola
bottle held; the task scene loads artifacts/s1b_physics/<id>/physics.usda on a free body and lost 59 % of it standing.
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--src", required=True)
ap.add_argument("--tpl", required=True)
ap.add_argument("--cases", required=True)
ap.add_argument("--seconds", type=float, default=5.0)
ap.add_argument("--hz", type=int, default=120)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402
from isaacsim.core.api import SimulationContext  # noqa: E402

from bmkgen import fluid  # noqa: E402

S = carb.settings.get_settings()
S.set("/physics/updateToUsd", True)
S.set("/physics/updateParticlesToUsd", True)
tpl = fluid.load_template(args.tpl)


def log(m):
    print(f"[leak] {m}", flush=True)


def run(c):
    hz = int(c.get("hz") or args.hz)
    ctx = omni.usd.get_context()
    ctx.new_stage()
    for _ in range(5):
        app.update()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    sc = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
    px = PhysxSchema.PhysxSceneAPI.Apply(sc.GetPrim())
    px.CreateEnableGPUDynamicsAttr(True)
    px.CreateBroadphaseTypeAttr("GPU")
    px.CreateEnableCCDAttr(True)
    px.CreateTimeStepsPerSecondAttr(hz)
    px.CreateGpuMaxParticleContactsAttr(4194304)
    floor = UsdGeom.Cube.Define(stage, "/World/floor")
    floor.CreateSizeAttr(1.0)
    UsdGeom.Xformable(floor).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    UsdGeom.Xformable(floor).AddScaleOp().Set(Gf.Vec3f(2, 2, 0.1))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())

    grips = []
    usd = c.get("usd") or args.src
    cav = fluid.cavity(usd)
    z = -cav["lo"][2] + float(c.get("drop", 0.0005))
    root = stage.DefinePrim("/World/src", "Xform")
    root.GetReferences().AddReference(usd)
    x = UsdGeom.Xformable(root)
    x.ClearXformOpOrder()
    x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "leak").Set(Gf.Vec3d(0, 0, z))
    for _ in range(3):
        app.update()
    bodies = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    for p in bodies:
        UsdPhysics.RigidBodyAPI(p).CreateKinematicEnabledAttr(not c.get("dynamic", True))
        if c.get("dynamic", True) and not (UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0) > 0:
            UsdPhysics.MassAPI.Apply(p).CreateMassAttr(0.5877)      # the s1b value; s0's asset has none
        if "ccd" in c:
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateEnableCCDAttr(bool(c["ccd"]))
    n_col = 0
    for p in Usd.PrimRange(root):
        if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False:
            n_col += 1
            api = PhysxSchema.PhysxCollisionAPI.Apply(p)
            for k, at in (("contact", api.CreateContactOffsetAttr), ("rest", api.CreateRestOffsetAttr)):
                if k in c:
                    at().Set(float("-inf") if c[k] == "auto" else float(c[k]))
    if c.get("scene_max"):
        px.CreateMaxPositionIterationCountAttr(int(c["scene_max"]))
    if c.get("other"):
        bx = UsdGeom.Cube.Define(stage, "/World/other")
        bx.CreateSizeAttr(0.1)
        UsdGeom.Xformable(bx).AddTranslateOp().Set(Gf.Vec3d(0.5, 0, 0.05))
        UsdPhysics.CollisionAPI.Apply(bx.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(bx.GetPrim())
        PhysxSchema.PhysxRigidBodyAPI.Apply(bx.GetPrim()).CreateSolverPositionIterationCountAttr(int(c["other"]))
    if c.get("with"):
        w_ = stage.DefinePrim("/World/with", "Xform")
        w_.GetReferences().AddReference(c["with"])
        UsdGeom.Xformable(w_).AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "leak").Set(Gf.Vec3d(0.5, 0, 0.04))
    M = fluid.pose_matrix([0, 0, z], 0.0)
    pp = fluid.write_fluid(stage.GetRootLayer(), tpl, "/World/Fluid/liquid", M)
    if "iters" in c:
        stage.GetPrimAtPath("/World/Fluid/liquid/entity/System").GetAttribute("solverPositionIterationCount").Set(int(c["iters"]))
    palm = None
    if c.get("grip") or c.get("weld"):
        gz = float(c.get("grip_z") or (cav["hi"][2] - cav["lo"][2]) / 2) + float(c.get("drop", 0.0005))
        r_w = (cav["hi"][1] - cav["lo"][1]) / 2
        palm = UsdGeom.Xform.Define(stage, "/World/palm")
        palm_op = palm.AddTranslateOp()
        palm_op.Set(Gf.Vec3d(0, 0, gz))
        UsdPhysics.RigidBodyAPI.Apply(palm.GetPrim()).CreateKinematicEnabledAttr(True)
        if c.get("weld"):
            j = UsdPhysics.FixedJoint.Define(stage, "/World/weld")
            j.CreateBody0Rel().SetTargets(["/World/palm"])
            j.CreateBody1Rel().SetTargets([bodies[0].GetPath()])
            rel = UsdGeom.XformCache().GetLocalToWorldTransform(bodies[0])
            j.CreateLocalPos0Attr(Gf.Vec3f(rel.ExtractTranslation() - Gf.Vec3d(0, 0, gz)))
            j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        else:
            mat = stage.DefinePrim("/World/fmat", "Material")
            m_ = UsdPhysics.MaterialAPI.Apply(mat)
            m_.CreateStaticFrictionAttr(1.0)
            m_.CreateDynamicFrictionAttr(1.0)
        for k, sg in (() if c.get("weld") else (("l", 1.0), ("r", -1.0))):
            y0 = sg * (r_w + 0.02 + 0.005)
            b = UsdGeom.Cube.Define(stage, f"/World/finger_{k}")
            b.CreateSizeAttr(1.0)
            b.AddTranslateOp().Set(Gf.Vec3d(0, y0, gz))
            b.AddScaleOp().Set(Gf.Vec3f(0.025, 0.01, 0.04))
            UsdPhysics.CollisionAPI.Apply(b.GetPrim())
            UsdPhysics.RigidBodyAPI.Apply(b.GetPrim())
            UsdPhysics.MassAPI.Apply(b.GetPrim()).CreateMassAttr(0.1)
            UsdShade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(UsdShade.Material(mat), materialPurpose="physics")
            j = UsdPhysics.PrismaticJoint.Define(stage, f"/World/fj_{k}")
            j.CreateBody0Rel().SetTargets(["/World/palm"])
            j.CreateBody1Rel().SetTargets([b.GetPath()])
            j.CreateAxisAttr("Y")
            j.CreateLocalPos0Attr(Gf.Vec3f(0, y0, 0))
            d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
            d.CreateStiffnessAttr(1.0e4)
            d.CreateDampingAttr(1.0e2)
            d.CreateMaxForceAttr(float(c["grip"]))
            d.CreateTargetPositionAttr(0.0)
            grips.append((d, -sg * 0.05))
    geo = fluid.geo_fluid({}, "src", None, cav, None, tpl["count"])
    attr = UsdGeom.PointInstancer(stage.GetPrimAtPath(pp)).GetPositionsAttr()

    sim = SimulationContext(physics_dt=1.0 / hz, rendering_dt=1.0 / hz, stage_units_in_meters=1.0,
                            backend="numpy", device="cpu", physics_prim_path="/World/physicsScene")
    px.GetEnableGPUDynamicsAttr().Set(True)
    px.GetBroadphaseTypeAttr().Set("GPU")
    S.set("/physics/suppressReadback", False)
    sim.initialize_physics()
    sim.play()
    series, t0 = [], time.time()

    def frame():
        G = UsdGeom.Xformable(bodies[0]).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        q = G.ExtractRotationQuat()
        return np.array(G.ExtractTranslation()), (q.GetReal(), *q.GetImaginary())

    b0 = frame()
    for i in range(int(args.seconds * hz) + 1):
        if i % max(1, hz // 10) == 0:
            P = np.array(attr.Get(), float)
            pos, q = frame()
            obj = (np.array([0, 0, z]) + pos - b0[0], q)
            m = fluid.measure(P, geo, {"src": obj})
            L = fluid._inv_rotate(q, P - obj[0])
            ins = fluid.inside_cyl(P, *obj, geo["src_env"])
            series.append({"t": round(i / hz, 2), "out": m["fluid.spilled"],
                           "level_mm": round(1000 * float(np.percentile(L[ins, 2], 99) - cav["floor"]), 1) if ins.any() else None,
                           "moved_mm": round(1000 * float(np.linalg.norm(pos - b0[0])), 2)})
        t_ = i / hz
        if grips and t_ >= 0.5:
            for d_, y_ in grips:
                d_.GetTargetPositionAttr().Set(y_)
            grips = []
        if palm is not None and c.get("lift"):
            palm_op.Set(Gf.Vec3d(0, 0, gz + min(float(c["lift"]), max(0.0, t_ - 1.5) * float(c.get("lift_v", 0.11)))))
        sim.step(render=False)
    sim.stop()
    SimulationContext.clear_instance()
    r = {"case": c, "colliders": n_col, "out_0.5s": next(s["out"] for s in series if s["t"] >= 0.5),
         "out_2s": next((s["out"] for s in series if s["t"] >= 2.0), None), "out_end": series[-1]["out"],
         "level_end_mm": series[-1]["level_mm"], "moved_mm": series[-1]["moved_mm"], "wall_s": round(time.time() - t0, 1),
         "series": series}
    log("RESULT " + json.dumps({k: v for k, v in r.items() if k != "series"}))
    return r


res = []
for case in json.loads(Path(args.cases).read_text()):
    res.append(run(case))
    (out / "leak.json").write_text(json.dumps(res, indent=1))
app.close()
