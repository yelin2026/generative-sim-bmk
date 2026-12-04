"""FRC sub-test T9: load-independent resistance = angular drive damping (stiffness 0), joint friction efforts 0.
 T9a screw: D6 rig screwdriver, torque tau about -z, axial F -> screw turn in 1.5 s, for damping D (N*m*s/rad).
 T9b cap  : bottle on ground (mu 0.9); on the cap link a radial clamp imbalance force Fr (+x) and a torque tau about -z
            -> cap turn and bottle yaw in 1.5 s (the 150 N finger clamp loads the cap joint radially).
 T9c hold : no load 3 s -> joints still.
"""
import json
import math
import sys

A = sys.argv[1]
gpu = int(sys.argv[sys.argv.index("--gpu") + 1]) if "--gpu" in sys.argv else 0
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "width": 64, "height": 64,
                     "active_gpu": gpu, "physics_gpu": gpu, "multi_gpu": False})
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import RigidPrim, SingleArticulation  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

HZ = 60


def res(**kw):
    print("RESULT " + json.dumps(kw), flush=True)


def run(w, n, cb=None):
    for k in range(n):
        if cb:
            cb(k)
        w.step(render=False)


def damp(jp, D):
    for k in ("staticFrictionEffort", "dynamicFrictionEffort", "viscousFrictionCoefficient"):
        a = jp.GetAttribute(f"physxJointAxis:angular:{k}")
        if a:
            a.Set(0.0)
    d = UsdPhysics.DriveAPI.Apply(jp, "angular")
    d.CreateStiffnessAttr(0.0); d.CreateDampingAttr(D * math.pi / 180.0); d.CreateTargetVelocityAttr(0.0)
    d.CreateMaxForceAttr(1e6)


def stage(items, D, jpaths, rig=None):
    omni.usd.get_context().new_stage()
    w = World(physics_dt=1.0 / HZ, rendering_dt=1.0 / HZ, stage_units_in_meters=1.0)
    w.scene.add_default_ground_plane(static_friction=0.9, dynamic_friction=0.8)
    st = omni.usd.get_context().get_stage()
    m = UsdShade.Material.Define(st, "/World/M")
    api = UsdPhysics.MaterialAPI.Apply(m.GetPrim()); api.CreateStaticFrictionAttr(0.9); api.CreateDynamicFrictionAttr(0.8)
    for name, path, xyz in items:
        p = st.DefinePrim(f"/World/{name}", "Xform")
        p.GetReferences().AddReference(f"{A}/{path}/asset.usda")
        x = UsdGeom.Xformable(p); x.ClearXformOpOrder(); x.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        UsdShade.MaterialBindingAPI.Apply(p).Bind(m, UsdShade.Tokens.strongerThanDescendants, "physics")
    for jp in jpaths:
        damp(st.GetPrimAtPath(jp), D)
    if rig:
        j = UsdPhysics.Joint.Define(st, "/World/rig")
        j.CreateBody1Rel().SetTargets([Sdf.Path(rig)])
        j.CreateLocalPos0Attr(Gf.Vec3f(-0.05, 0.0, 0.0365))
        for dof in ("transX", "transY", "rotX", "rotY"):
            L = UsdPhysics.LimitAPI.Apply(j.GetPrim(), dof)
            L.CreateLowAttr(1.0); L.CreateHighAttr(-1.0)
    w.reset()
    return w


def yaw(q):
    w_, x, y, z = q
    return math.degrees(math.atan2(2 * (w_ * z + x * y), 1 - 2 * (y * y + z * z)))


for D in (0.005, 0.02):
    for tau in (0.03, 0.1):
        for F in (0.0, 2.0, 5.0, 20.0, 50.0, 100.0):
            w = stage([("board", "screw_board", (0, 0, 0.001)), ("sd", "screwdriver", (-0.05, 0, 0.0365))], D,
                      ["/World/board/screw_joint"], rig="/World/sd")
            S = SingleArticulation("/World/board"); S.initialize()
            RV = RigidPrim("/World/sd"); RV.initialize()
            run(w, 20)
            q0 = math.degrees(float(S.get_joint_positions()[0]))
            run(w, int(1.5 * HZ), lambda k: RV.apply_forces_and_torques_at_pos(
                forces=np.array([[0.0, 0.0, -F]]), torques=np.array([[0.0, 0.0, -tau]]), is_global=True))
            res(test="T9a_screw", damping=D, torque_nm=tau, force_n=F,
                screw_deg=round(math.degrees(float(S.get_joint_positions()[0])) - q0, 1))
            w.stop(); w.clear_instance()

for D in (0.02, 0.05):
    w = stage([("bottle", "twist_bottle", (0, 0, 0.001)), ("jar", "jam_jar", (0.4, 0, 0.001))], D,
              ["/World/bottle/cap_joint", "/World/jar/lid_turn_joint"])
    B = SingleArticulation("/World/bottle"); B.initialize()
    J = SingleArticulation("/World/jar"); J.initialize()
    run(w, 3 * HZ)
    res(test="T9c_hold", damping=D, cap=round(math.degrees(float(B.get_joint_positions()[0])), 3),
        lid=round(math.degrees(float(J.get_joint_positions()[0])), 3), lift=round(float(J.get_joint_positions()[1]), 4))
    w.stop(); w.clear_instance()
    for Fr in (0.0, 20.0, 80.0):
        for tau in (0.1, 0.3):
            w = stage([("bottle", "twist_bottle", (0, 0, 0.001))], D, ["/World/bottle/cap_joint"])
            B = SingleArticulation("/World/bottle"); B.initialize()
            C = RigidPrim("/World/bottle/cap"); C.initialize()
            BB = RigidPrim("/World/bottle/body"); BB.initialize()
            run(w, 20)
            q0 = math.degrees(float(B.get_joint_positions()[0])); y0 = yaw(BB.get_world_poses()[1][0])
            # clamp: +Fr at +x side and -Fr at -x side cancel; imbalance modelled as a net radial Fr / 4
            run(w, int(1.5 * HZ), lambda k: C.apply_forces_and_torques_at_pos(
                forces=np.array([[Fr / 4.0, 0.0, -Fr / 10.0]]), torques=np.array([[0.0, 0.0, -tau]]), is_global=True))
            res(test="T9b_cap", damping=D, radial_n=Fr / 4.0, torque_nm=tau,
                cap_deg=round(math.degrees(float(B.get_joint_positions()[0])) - q0, 1),
                bottle_yaw=round(yaw(BB.get_world_poses()[1][0]) - y0, 1))
            w.stop(); w.clear_instance()
app.close()
