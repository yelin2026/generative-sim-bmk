"""FRC sub-test T8: which screw-joint setting makes the friction grow with the axial load (T6: 5 N turns, >= 10 N locks).
Variants are applied as USD overrides on the referenced screw_joint:
  base      : as authored (static 0.015, dynamic 0.012, viscous 0.002)
  jf0       : + physxJoint:jointFriction = 0 explicitly
  nofric    : static / dynamic / viscous = 0 (no joint friction at all)
  damp      : no friction efforts, angular drive damping 0.02 (stiffness 0)
  selfoff   : base, and a collision filter screw head <-> board plate
F in {5, 20, 50} N, torque 0.1 N*m on the screwdriver (D6 rig) -> screw turn in 1.5 s; plus F=0 for 'damp' (no press).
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


def setup(variant):
    omni.usd.get_context().new_stage()
    w = World(physics_dt=1.0 / HZ, rendering_dt=1.0 / HZ, stage_units_in_meters=1.0)
    w.scene.add_default_ground_plane(static_friction=0.9, dynamic_friction=0.8)
    st = omni.usd.get_context().get_stage()
    m = UsdShade.Material.Define(st, "/World/M")
    api = UsdPhysics.MaterialAPI.Apply(m.GetPrim()); api.CreateStaticFrictionAttr(0.9); api.CreateDynamicFrictionAttr(0.8)
    for name, path, xyz in (("board", "screw_board", (0, 0, 0.001)), ("sd", "screwdriver", (-0.05, 0, 0.0365))):
        p = st.DefinePrim(f"/World/{name}", "Xform")
        p.GetReferences().AddReference(f"{A}/{path}/asset.usda")
        x = UsdGeom.Xformable(p); x.ClearXformOpOrder(); x.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        UsdShade.MaterialBindingAPI.Apply(p).Bind(m, UsdShade.Tokens.strongerThanDescendants, "physics")
    jp = st.GetPrimAtPath("/World/board/screw_joint")
    if variant == "jf0":
        jp.CreateAttribute("physxJoint:jointFriction", Sdf.ValueTypeNames.Float).Set(0.0)
    if variant in ("nofric", "damp"):
        for k in ("staticFrictionEffort", "dynamicFrictionEffort", "viscousFrictionCoefficient"):
            jp.GetAttribute(f"physxJointAxis:angular:{k}").Set(0.0)
    if variant == "damp":
        d = UsdPhysics.DriveAPI.Apply(jp, "angular")
        d.CreateStiffnessAttr(0.0); d.CreateDampingAttr(0.02 * 180.0 / math.pi); d.CreateTargetVelocityAttr(0.0)
        d.CreateMaxForceAttr(1e6)
    if variant == "selfoff":
        fp = UsdPhysics.FilteredPairsAPI.Apply(st.GetPrimAtPath("/World/board/screw"))
        fp.CreateFilteredPairsRel().AddTarget(Sdf.Path("/World/board/board"))
    j = UsdPhysics.Joint.Define(st, "/World/rig")
    j.CreateBody1Rel().SetTargets([Sdf.Path("/World/sd")])
    j.CreateLocalPos0Attr(Gf.Vec3f(-0.05, 0.0, 0.0365))
    for dof in ("transX", "transY", "rotX", "rotY"):
        L = UsdPhysics.LimitAPI.Apply(j.GetPrim(), dof)
        L.CreateLowAttr(1.0); L.CreateHighAttr(-1.0)
    w.reset()
    S = SingleArticulation("/World/board"); S.initialize()
    RV = RigidPrim("/World/sd"); RV.initialize()
    return w, S, RV


for variant in ("base", "jf0", "nofric", "damp", "selfoff"):
    for F in ((0.0, 5.0, 20.0, 50.0) if variant == "damp" else (5.0, 20.0, 50.0)):
        w, S, RV = setup(variant)
        run(w, 20)
        q0 = math.degrees(float(S.get_joint_positions()[0]))
        run(w, int(1.5 * HZ), lambda k: RV.apply_forces_and_torques_at_pos(
            forces=np.array([[0.0, 0.0, -F]]), torques=np.array([[0.0, 0.0, -0.1]]), is_global=True))
        res(test="T8", variant=variant, force_n=F, screw_deg=round(math.degrees(float(S.get_joint_positions()[0])) - q0, 1))
        w.stop(); w.clear_instance()
app.close()
