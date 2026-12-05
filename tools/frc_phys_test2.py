"""FRC sub-tests round 2 (headless Isaac, no robot). RESULT lines.

T6 press sweep : screwdriver on the screw head in a D6 rig (z rotation + z translation free), torque 0.3 N*m about -z,
                 axial force F in {3, 5, 10, 20, 50, 100} N, material 0.9 (s1b overlay value) -> screw turn in 1.5 s.
                 Does a large axial load lock the screw (load-dependent joint friction)?
T7 base torque : bottle / jar on a 0.9-friction ground, torque about +z on the body (rigid prim), sweep -> body yaw turn
                 in 1 s: the torque at which it starts spinning on the table (must exceed the cap / lid friction).
usage: python3 frc_phys_test2.py <assets_dir> [--gpu i]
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


def world():
    omni.usd.get_context().new_stage()
    w = World(physics_dt=1.0 / HZ, rendering_dt=1.0 / HZ, stage_units_in_meters=1.0)
    w.scene.add_default_ground_plane(static_friction=0.9, dynamic_friction=0.8)
    return w, omni.usd.get_context().get_stage()


def mat(st, mu):
    m = UsdShade.Material.Define(st, "/World/M")
    api = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    api.CreateStaticFrictionAttr(mu); api.CreateDynamicFrictionAttr(mu * 0.9)
    return m


def add(st, name, path, xyz, m=None):
    p = st.DefinePrim(f"/World/{name}", "Xform")
    p.GetReferences().AddReference(path)
    x = UsdGeom.Xformable(p); x.ClearXformOpOrder(); x.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    if m is not None:
        UsdShade.MaterialBindingAPI.Apply(p).Bind(m, UsdShade.Tokens.strongerThanDescendants, "physics")
    return f"/World/{name}"


def run(w, n, cb=None):
    for k in range(n):
        if cb:
            cb(k)
        w.step(render=False)


def yaw(q):
    w_, x, y, z = q
    return math.degrees(math.atan2(2 * (w_ * z + x * y), 1 - 2 * (y * y + z * z)))


for F in (3.0, 5.0, 10.0, 20.0, 50.0, 100.0):
    for tau in (0.1, 0.3):
        w, st = world()
        m = mat(st, 0.9)
        ps = add(st, "board", f"{A}/screw_board/asset.usda", (0.0, 0.0, 0.001), m)
        pd = add(st, "sd", f"{A}/screwdriver/asset.usda", (-0.05, 0.0, 0.0385), m)
        j = UsdPhysics.Joint.Define(st, "/World/rig")
        j.CreateBody1Rel().SetTargets([Sdf.Path(pd)])
        j.CreateLocalPos0Attr(Gf.Vec3f(-0.05, 0.0, 0.0385))
        for dof in ("transX", "transY", "rotX", "rotY"):
            L = UsdPhysics.LimitAPI.Apply(j.GetPrim(), dof)
            L.CreateLowAttr(1.0); L.CreateHighAttr(-1.0)
        w.reset()
        S = SingleArticulation(ps); S.initialize()
        RV = RigidPrim(pd); RV.initialize()
        run(w, 20)
        q0 = math.degrees(float(S.get_joint_positions()[0]))
        run(w, int(1.5 * HZ), lambda k: RV.apply_forces_and_torques_at_pos(
            forces=np.array([[0.0, 0.0, -F]]), torques=np.array([[0.0, 0.0, -tau]]), is_global=True))
        res(test="T6_press", force_n=F, torque_nm=tau, screw_deg=round(math.degrees(float(S.get_joint_positions()[0])) - q0, 1),
            board_z=round(float(S.get_world_pose()[0][2]), 4))
        w.stop(); w.clear_instance()

for name, path, link in (("bottle", "twist_bottle", "body"), ("jar", "jam_jar", "jar")):
    for tau in (0.05, 0.1, 0.2, 0.4, 0.8):
        w, st = world()
        m = mat(st, 0.9)
        pb = add(st, name, f"{A}/{path}/asset.usda", (0.0, 0.0, 0.001), m)
        w.reset()
        B = RigidPrim(f"{pb}/{link}"); B.initialize()
        run(w, 20)
        y0 = yaw(B.get_world_poses()[1][0])
        run(w, HZ, lambda k: B.apply_forces_and_torques_at_pos(torques=np.array([[0.0, 0.0, tau]]), is_global=True))
        res(test="T7_base_torque", obj=name, torque_nm=tau, yaw_deg=round(yaw(B.get_world_poses()[1][0]) - y0, 2))
        w.stop(); w.clear_instance()
app.close()
