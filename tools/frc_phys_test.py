"""FRC physics sub-tests (headless Isaac, no robot). Each test prints one JSON line 'RESULT {...}'.

T1 hold    : bottle / jar / board on the ground, 3 s, no load -> twist joints move < 0.5 deg, prismatic < 1 mm.
T2 torque  : joint effort below / above the static friction effort -> still / turns (each asset).
T3 bayonet : jar lid lift effort 3 N at turn 0 deg -> blocked (< 3 mm); at turn 180 deg -> lifts (> 3 cm).
T4 limits  : bottle cap driven to -370 deg / screw to -800 deg: does the reported angle go past -360 (unwrapped)?
T5 press   : screwdriver tip on the screw head, D6 rig (z rotation + z translation free), torque 0.1 N*m about -z on
             the screwdriver, axial force F in {0, 2, 5, 10, 20} N -> screw angle after 1.5 s.
usage: python3 frc_phys_test.py <assets_dir> [--gpu i]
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
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdPhysics  # noqa: E402

HZ = 120


def res(**kw):
    print("RESULT " + json.dumps(kw), flush=True)


def make_world():
    w = World(physics_dt=1.0 / HZ, rendering_dt=1.0 / HZ, stage_units_in_meters=1.0)
    w.scene.add_default_ground_plane()
    return w


def add(stage, name, path, xyz):
    p = stage.DefinePrim(f"/World/{name}", "Xform")
    p.GetReferences().AddReference(path)
    x = UsdGeom.Xformable(p)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    return f"/World/{name}"


def run(w, n, cb=None):
    for k in range(n):
        if cb:
            cb(k)
        w.step(render=False)


def deg(a, i):
    return math.degrees(float(a.get_joint_positions()[i]))


# ------------------------------------------------------------------ T1 / T2 / T3 / T4 on the articulations
w = make_world()
st = omni.usd.get_context().get_stage()
pb = add(st, "bottle", f"{A}/twist_bottle/asset.usda", (0.0, 0.0, 0.001))
pj = add(st, "jar", f"{A}/jam_jar/asset.usda", (0.4, 0.0, 0.001))
ps = add(st, "board", f"{A}/screw_board/asset.usda", (0.0, 0.5, 0.001))
w.reset()
B, J, S = SingleArticulation(pb), SingleArticulation(pj), SingleArticulation(ps)
for a in (B, J, S):
    a.initialize()
res(test="dof_names", bottle=B.dof_names, jar=J.dof_names, board=S.dof_names)
run(w, 3 * HZ)
res(test="T1_hold", bottle_cap=deg(B, 0), jar=[deg(J, 0), float(J.get_joint_positions()[1])], screw=deg(S, 0),
    bottle_z=float(B.get_world_pose()[0][2]))
_eff = np.zeros(J.num_dof); _eff[1] = 3.0
_z0 = float(J.get_joint_positions()[1])
run(w, HZ, lambda k: J.set_joint_efforts(_eff))
res(test="T3_bayonet_closed_fresh", turn=deg(J, 0), lifted_m=round(float(J.get_joint_positions()[1]) - _z0, 4))
_eff[1] = 30.0
run(w, HZ, lambda k: J.set_joint_efforts(_eff))
res(test="T3_bayonet_closed_30N", turn=deg(J, 0), lifted_m=round(float(J.get_joint_positions()[1]) - _z0, 4), jar_z=float(J.get_world_pose()[0][2]))


def effort_test(art, i, tau, secs=1.0, sign=1.0):
    q0 = deg(art, i)
    eff = np.zeros(art.num_dof)
    eff[i] = sign * tau
    run(w, int(secs * HZ), lambda k: art.set_joint_efforts(eff))
    return deg(art, i) - q0


for name, art, i, ts in (("bottle", B, 0, 0.10), ("jar", J, 0, 0.10), ("screw", S, 0, 0.02)):
    for f in (0.5, 0.8, 1.5, 3.0):
        res(test="T2_torque", obj=name, effort=round(f * ts, 4), turned_deg=round(effort_test(art, i, f * ts, sign=-1.0 if name != "jar" else 1.0), 2))

# T3e: turn the lid by joint effort to its 190 deg limit (damping drive), then lift
_e = np.zeros(J.num_dof); _e[0] = 0.5
run(w, 3 * HZ, lambda k: J.set_joint_efforts(_e))
_t = deg(J, 0); _z0 = float(J.get_joint_positions()[1]); _e[:] = 0; _e[1] = 3.0
run(w, HZ, lambda k: J.set_joint_efforts(_e))
res(test="T3e_bayonet_turned_by_effort", turn=round(_t, 1), lifted_m=round(float(J.get_joint_positions()[1]) - _z0, 4))
# T3 bayonet: lift effort at the current turn (small) then at 180 deg
i_lift = 1


def lift(art, secs=1.0, f=3.0):
    eff = np.zeros(art.num_dof)
    eff[i_lift] = f
    z0 = float(art.get_joint_positions()[i_lift])
    run(w, int(secs * HZ), lambda k: art.set_joint_efforts(eff))
    return float(art.get_joint_positions()[i_lift]) - z0


q = J.get_joint_positions().copy(); q[0] = 0.0; q[1] = 0.0
J.set_joint_positions(q); J.set_joint_velocities(np.zeros(J.num_dof))
run(w, 30)
res(test="T3_bayonet_closed", turn=deg(J, 0), lifted_m=round(lift(J), 4))
q = J.get_joint_positions().copy(); q[0] = math.radians(180.0); q[1] = 0.0
J.set_joint_positions(q); J.set_joint_velocities(np.zeros(J.num_dof))
run(w, 30)
res(test="T3_bayonet_open", turn=deg(J, 0), lifted_m=round(lift(J), 4))
for t in (100.0, 140.0, 160.0):
    q = J.get_joint_positions().copy(); q[0] = math.radians(t); q[1] = 0.0
    J.set_joint_positions(q); J.set_joint_velocities(np.zeros(J.num_dof))
    run(w, 30)
    res(test="T3_bayonet_at", turn=round(deg(J, 0), 1), lifted_m=round(lift(J), 4))

# T4 unwrapped angles: strong effort for 3 s
res(test="T4_cap_drive", turned_deg=round(effort_test(B, 0, 0.5, secs=3.0, sign=-1.0), 1), final=round(deg(B, 0), 1))
res(test="T4_screw_drive", turned_deg=round(effort_test(S, 0, 0.2, secs=4.0, sign=-1.0), 1), final=round(deg(S, 0), 1))
w.stop()
w.clear_instance()

# ------------------------------------------------------------------ T5 press + twist through the tip
for F in (0.0, 2.0, 5.0, 10.0, 20.0):
    omni.usd.get_context().new_stage()
    w = make_world()
    st = omni.usd.get_context().get_stage()
    ps = add(st, "board", f"{A}/screw_board/asset.usda", (0.0, 0.0, 0.001))
    # screw head top at z = 0.001 + 0.03 + 0.005; screwdriver tip origin there (+0.5 mm)
    pd = add(st, "sd", f"{A}/screwdriver/asset.usda", (-0.05, 0.0, 0.0385))
    j = UsdPhysics.Joint.Define(st, "/World/rig")
    j.CreateBody1Rel().SetTargets([Sdf.Path(pd)])
    j.CreateLocalPos0Attr(Gf.Vec3f(-0.05, 0.0, 0.0385))
    for dof in ("transX", "transY", "rotX", "rotY"):
        L = UsdPhysics.LimitAPI.Apply(j.GetPrim(), dof)
        L.CreateLowAttr(1.0); L.CreateHighAttr(-1.0)     # low > high = locked
    w.reset()
    S = SingleArticulation(ps); S.initialize()
    D = SingleRigidPrim(pd); D.initialize()
    from isaacsim.core.prims import RigidPrim
    RV = RigidPrim(pd); RV.initialize()
    run(w, 30)
    q0 = deg(S, 0)

    def push(k, F=F):
        RV.apply_forces_and_torques_at_pos(forces=np.array([[0.0, 0.0, -F]]), torques=np.array([[0.0, 0.0, -0.1]]),
                                           is_global=True)
    run(w, int(1.5 * HZ), push)
    res(test="T5_press", force_n=F, torque_nm=0.1, screw_deg=round(deg(S, 0) - q0, 1))
    w.stop()
    w.clear_instance()
app.close()
