"""load a robot USD in Isaac on a ground plane: articulation roots, joints (type, limits, drives), bodies, colliders,
then 2 s of physics with zero commands: does it stay put (root pose drift)."""
import argparse, json, math
ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True)
ap.add_argument("--z", type=float, default=0.0)
ap.add_argument("--steps", type=int, default=240)
ap.add_argument("--fix_root", action="store_true")
ap.add_argument("--kp", type=float, default=0.0, help="set stiffness on every drive (angular per deg: kp*pi/180)")
a = ap.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import numpy as np
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf
from isaacsim.core.api import World
world = World(physics_dt=1 / 120, rendering_dt=1 / 60, stage_units_in_meters=1.0)
st = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
world.scene.add_default_ground_plane()
r = st.DefinePrim("/World/Robot", "Xform")
r.GetReferences().AddReference(a.usd)
rx = UsdGeom.Xformable(r); rx.ClearXformOpOrder(); rx.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "inspect").Set(Gf.Vec3d(0, 0, a.z))
roots, joints, bodies, cols = [], [], 0, 0
for p in Usd.PrimRange(r):
    if p.HasAPI(UsdPhysics.ArticulationRootAPI): roots.append(str(p.GetPath()))
    if p.HasAPI(UsdPhysics.RigidBodyAPI): bodies += 1
    if p.HasAPI(UsdPhysics.CollisionAPI): cols += 1
    if p.IsA(UsdPhysics.Joint):
        t = p.GetTypeName(); row = {"name": p.GetName(), "type": t}
        for at in ("physics:lowerLimit", "physics:upperLimit"):
            v = p.GetAttribute(at)
            if v and v.Get() is not None: row[at.split(":")[1]] = round(float(v.Get()), 4)
        for kind in ("angular", "linear"):
            d = UsdPhysics.DriveAPI.Get(p, kind)
            if d and d.GetStiffnessAttr().Get() is not None:
                row["drive"] = (kind, d.GetStiffnessAttr().Get(), d.GetDampingAttr().Get(), d.GetMaxForceAttr().Get())
        if p.HasAttribute("physics:excludeFromArticulation") and p.GetAttribute("physics:excludeFromArticulation").Get():
            row["excluded"] = True
        joints.append(row)
print("[inspect] articulation roots:", roots, "bodies", bodies, "colliders", cols, "joints", len(joints), flush=True)
for j in joints:
    if j["type"] != "PhysicsFixedJoint": print("[inspect]  ", j, flush=True)
print("[inspect] fixed joints:", [j["name"] for j in joints if j["type"] == "PhysicsFixedJoint"], flush=True)
if a.fix_root and roots:
    fj = UsdPhysics.FixedJoint.Define(st, "/World/RootFix"); fj.CreateBody1Rel().SetTargets([roots[0]])
    print("[inspect] root fixed to world", flush=True)
if a.kp > 0:
    import math as _m
    for p in Usd.PrimRange(r):
        if not p.IsA(UsdPhysics.Joint): continue
        for kind in ("angular", "linear"):
            d = UsdPhysics.DriveAPI.Get(p, kind)
            if d and d.GetStiffnessAttr().Get() is not None:
                k = a.kp * (_m.pi / 180 if kind == "angular" else 1.0)
                d.GetStiffnessAttr().Set(k); d.GetDampingAttr().Set(k * 0.1)
                if d.GetMaxForceAttr().Get() in (None, float("inf")): d.GetMaxForceAttr().Set(1e6)
        n = p.GetName()
        if n in ("base_footprint_z_joint", "base_footprint_rx_joint", "base_footprint_ry_joint"):
            kind = "linear" if n.endswith("z_joint") else "angular"
            d = UsdPhysics.DriveAPI.Apply(p, kind); d.CreateTypeAttr("force"); d.CreateStiffnessAttr(1e7); d.CreateDampingAttr(1e5); d.CreateMaxForceAttr(1e9); d.CreateTargetPositionAttr(0.0)
    print("[inspect] drives stiffened kp", a.kp, flush=True)
world.reset()
from isaacsim.core.prims import SingleArticulation
art = SingleArticulation(prim_path=roots[0]) if roots else None
if art is not None:
    art.initialize()
    print("[inspect] dof names:", art.dof_names, flush=True)
    q0 = np.array(art.get_joint_positions())
x0 = None
for i in range(a.steps):
    world.step(render=False)
    if art is not None and i in (0, a.steps // 2, a.steps - 1):
        p, q = art.get_world_pose()
        if x0 is None: x0 = np.array(p)
        dq = np.abs(np.array(art.get_joint_positions()) - q0).max()
        print(f"[inspect] step {i}: root {np.round(p, 4).tolist()} drift {np.linalg.norm(np.array(p) - x0) * 1000:.1f} mm, max joint move {dq:.4f}", flush=True)
app.close()
