"""Sub-test T2 (nine_dfm): physics rate of the real genie scene with / without the deformable mode and the cloth.

  python3 scene_probe.py --gpu 3 --bg <background.usda> --fg <task scene.usda> [--deformable] [--no-cloth] [--robot <usd>]

Pass: physics steps >= 30 per wall second with the cloth (60 Hz task), cloth nodes readable, cloth at rest on the table.
"""
import argparse
import json
import time

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--bg", required=True)
ap.add_argument("--fg", required=True)
ap.add_argument("--robot", default="")
ap.add_argument("--deformable", action="store_true")
ap.add_argument("--no-cloth", action="store_true")
ap.add_argument("--steps", type=int, default=240)
ap.add_argument("--hz", type=float, default=60)
ap.add_argument("--out", default="")
ap.add_argument("--world-cpu", action="store_true", help="deformable mode but World(device=None) (numpy backend)")
ap.add_argument("--toggle", action="store_true", help="release the robot world anchor at step 60 (genie WBC reset)")
a = ap.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "width": 64, "height": 64,
                     "active_gpu": a.gpu, "physics_gpu": a.gpu, "multi_gpu": False})
import carb
if a.deformable:
    carb.settings.get_settings().set_bool("/persistent/physics/enableDeformableBeta", True)
import numpy as np
import omni.usd
from pxr import Usd, Sdf, PhysxSchema
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage

world = World(stage_units_in_meters=1, physics_dt=1.0 / a.hz, rendering_dt=1.0 / a.hz,
              device="cuda:0" if a.deformable and not a.world_cpu else None)
if a.deformable:
    world._physics_context.set_broadphase_type("GPU")
    world._physics_context.enable_gpu_dynamics(True)
stage = omni.usd.get_context().get_stage()
add_reference_to_stage(a.bg, "/World")
if a.robot:
    add_reference_to_stage(a.robot, "/genie")
add_reference_to_stage(a.fg, "/Workspace")
if a.no_cloth:
    for p in Usd.PrimRange(stage.GetPrimAtPath("/Workspace")):
        if any("SurfaceDeformableBody" in s for s in p.GetAppliedSchemas()):
            p.GetParent().SetActive(False)
            print("[probe] cloth deactivated", p.GetPath(), flush=True)
            break
if a.deformable:
    ps = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath(world._physics_context.prim_path))
    ps.CreateGpuMaxDeformableSurfaceContactsAttr(4 * 1048576)
for _ in range(10):
    app.update()
world.reset()
cloth = None
for p in Usd.PrimRange(stage.GetPrimAtPath("/Workspace")):
    if any("SurfaceDeformableBody" in s for s in p.GetAppliedSchemas()) and p.IsActive():
        cloth = str(p.GetPath())
print("[probe] cloth prim", cloth, flush=True)
view = sv = None
res = {"args": vars(a), "rates": []}
t0 = time.time()
tb = t0
for k in range(a.steps):
    world.step(render=False)
    if a.deformable and cloth and view is None and k >= 2:
        from omni.physics.tensors import create_simulation_view
        sv = sv or create_simulation_view("torch", omni.usd.get_context().get_stage_id())
        sv.set_subspace_roots("/")
        v = sv.create_surface_deformable_body_view(cloth)
        if v is not None and v.count and v.max_simulation_nodes_per_body:
            view = v
            P = v.get_simulation_nodal_positions()[0].cpu().numpy()
            res["view_step"] = k
            res["z0"] = [float(P[:, 2].min()), float(P[:, 2].max())]
    if a.toggle and k == 60:
        from pxr import UsdPhysics
        n = 0
        for p in Usd.PrimRange(stage.GetPrimAtPath("/genie")):
            if p.IsA(UsdPhysics.FixedJoint) and not UsdPhysics.Joint(p).GetBody0Rel().GetTargets():
                UsdPhysics.Joint(p).CreateJointEnabledAttr().Set(False)
                n += 1
        print(f"[probe] released {n} world anchor(s) at step {k}", flush=True)
        t1 = time.time()
        world.step(render=False)
        print(f"[probe] first step after release {time.time() - t1:.2f} s", flush=True)
    if k == 5 and a.robot:
        from isaacsim.core.prims import SingleArticulation
        try:
            art = SingleArticulation("/genie")
            art.initialize()
            q = art.get_joint_positions()
            print(f"[probe] robot joints type {type(q).__name__} n={len(q)}", flush=True)
        except Exception as e:
            print(f"[probe] articulation read failed {type(e).__name__}: {e}", flush=True)
    if (k + 1) % 30 == 0:
        now = time.time()
        res["rates"].append(round(30 / (now - tb), 1))
        print(f"[probe] step {k + 1}: {res['rates'][-1]} steps/s", flush=True)
        tb = now
if view is not None:
    P = view.get_simulation_nodal_positions()[0].cpu().numpy()
    res["z_end"] = [float(P[:, 2].min()), float(P[:, 2].max())]
    res["nan"] = bool(np.isnan(P).any())
res["wall_s"] = round(time.time() - t0, 1)
print("[probe] result", json.dumps({k: v for k, v in res.items() if k != "args"}), flush=True)
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
app.close()
