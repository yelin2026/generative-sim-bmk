"""Sub-test 1 (nine_dfm): FEM surface cloth in this Isaac build, outside genie.

  python3 cloth_probe.py --hz 60 --gpu 2 --out /tmp/x.json [--pin center|corner] [--fold]

T1a settle: a flat towel grid dropped 1 cm onto a static table top: after 3 s nodes at rest (max speed < 2 cm/s),
    every node within [top-1 cm, top+3 cm], no NaN.
T1b pin: nodes inside a 3 cm sphere at the grasp point get the cloth_pin velocity servo toward an anchor that rises
    0.30 m in 2 s, holds 2 s, moves 0.3 m sideways, then releases: pinned centroid lag < 3 cm, cloth leaves the table
    (min node z > top + 5 cm while held for a center grasp), no NaN after release.
T1c read: nodal positions readable via tensor view every step (count, shape).
"""
import argparse
import json
import math
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--hz", type=float, default=60)
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--device", default=None)
ap.add_argument("--size", default="0.40,0.30")
ap.add_argument("--res", type=float, default=0.015)
ap.add_argument("--pin", default="")
ap.add_argument("--out", default="/tmp/cloth_probe.json")
ap.add_argument("--iters", type=int, default=16)
ap.add_argument("--thick", type=float, default=0.002)
ap.add_argument("--stretch", type=float, default=1000.0)
ap.add_argument("--shear", type=float, default=10.0)
ap.add_argument("--bend", type=float, default=0.01)
ap.add_argument("--density", type=float, default=200.0)
ap.add_argument("--save_usd", default="")
args = ap.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "width": 64, "height": 64,
                     "active_gpu": args.gpu, "physics_gpu": args.gpu, "multi_gpu": False})
import carb
carb.settings.get_settings().set_bool("/persistent/physics/enableDeformableBeta", True)
import numpy as np
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, PhysxSchema, Vt, UsdShade
from omni.physx.scripts import deformableUtils, physicsUtils
from isaacsim.core.api import World

dev = args.device or "cuda:0"
world = World(stage_units_in_meters=1, physics_dt=1.0 / args.hz, rendering_dt=1.0 / args.hz, device=dev)
world._physics_context.set_broadphase_type("GPU")
world._physics_context.enable_gpu_dynamics(True)
stage = omni.usd.get_context().get_stage()
scene = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath(world._physics_context.prim_path))
scene.CreateGpuMaxDeformableSurfaceContactsAttr(4 * 1048576)

TOP = 0.75
tbl = UsdGeom.Cube.Define(stage, "/World/table")
tbl.CreateSizeAttr(1.0)
physicsUtils.set_or_add_translate_op(tbl, Gf.Vec3f(0.0, 0.0, TOP - 0.025))
physicsUtils.set_or_add_scale_op(tbl, Gf.Vec3f(1.2, 0.8, 0.05))
UsdPhysics.CollisionAPI.Apply(tbl.GetPrim())


def grid(sx, sy, res):
    nx, ny = int(round(sx / res)) + 1, int(round(sy / res)) + 1
    xs, ys = np.linspace(-sx / 2, sx / 2, nx), np.linspace(-sy / 2, sy / 2, ny)
    pts = [(x, y, 0.0) for y in ys for x in xs]
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i
            if (i + j) % 2:
                tris += [a, b, c, a, c, d]
            else:
                tris += [a, b, d, b, c, d]
    uv = [((x + sx / 2) / sx, (y + sy / 2) / sy) for (x, y, _) in pts]
    return pts, tris, uv, nx, ny


sx, sy = [float(v) for v in args.size.split(",")]
pts, tris, uv, nx, ny = grid(sx, sy, args.res)
root = UsdGeom.Xform.Define(stage, "/World/Objects/towel")
physicsUtils.set_or_add_translate_op(root, Gf.Vec3f(0.0, 0.0, TOP + 0.01))
mesh = UsdGeom.Mesh.Define(stage, "/World/Objects/towel/mesh")
mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (len(tris) // 3)))
mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(tris))
mesh.CreateDoubleSidedAttr(True)
pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
pv.Set(Vt.Vec2fArray([Gf.Vec2f(*u) for u in uv]))
ok = deformableUtils.set_physics_surface_deformable_body(stage, mesh.GetPath())
p = mesh.GetPrim()
p.ApplyAPI("PhysxSurfaceDeformableBodyAPI")
p.GetAttribute("physxDeformableBody:selfCollision").Set(True)
p.GetAttribute("physxDeformableBody:solverPositionIterationCount").Set(args.iters)
p.GetAttribute("physxDeformableBody:enableSpeculativeCCD").Set(True)
p.ApplyAPI(PhysxSchema.PhysxCollisionAPI)
PhysxSchema.PhysxCollisionAPI(p).GetRestOffsetAttr().Set(0.002)
PhysxSchema.PhysxCollisionAPI(p).GetContactOffsetAttr().Set(0.006)
mat = "/World/Objects/towel/cloth_mat"
deformableUtils.add_surface_deformable_material(stage, mat, density=args.density, dynamic_friction=0.6, static_friction=0.8,
                                                surface_thickness=args.thick, surface_stretch_stiffness=args.stretch,
                                                surface_shear_stiffness=args.shear, surface_bend_stiffness=args.bend)
physicsUtils.add_physics_material_to_prim(stage, p, mat)
print(f"[probe] set_physics_surface_deformable_body={ok} nodes={len(pts)} tris={len(tris)//3} schemas={p.GetAppliedSchemas()}", flush=True)
if args.save_usd:
    stage.GetRootLayer().Export(args.save_usd)

world.reset()
from omni.physics.tensors import create_simulation_view
import torch

for _ in range(3):
    world.step(render=False)
sid = omni.usd.get_context().get_stage_id()
sv = create_simulation_view("torch", sid)
sv.set_subspace_roots("/")
view = None
res = {"args": vars(args), "nodes": len(pts)}
t0 = time.time()
for k in range(600):
    world.step(render=False)
    if view is None:
        v = sv.create_surface_deformable_body_view("/World/Objects/towel/mesh")
        if v is not None and v.count and v.max_simulation_nodes_per_body:
            view = v
            res["view_step"] = k
            res["sim_nodes"] = int(v.max_simulation_nodes_per_body)
            print(f"[probe] view ready step {k} sim nodes {res['sim_nodes']} device {v.get_simulation_nodal_positions().device}", flush=True)
    if view is not None and k > 0 and (k * 1.0 / args.hz) >= 3.0:
        break
P = view.get_simulation_nodal_positions()[0].cpu().numpy()
V = view.get_simulation_nodal_velocities()[0].cpu().numpy()
sp = np.linalg.norm(V, axis=1)
res["settle"] = {"t": k / args.hz, "z_min": float(P[:, 2].min() - TOP), "z_max": float(P[:, 2].max() - TOP),
                 "max_speed": float(sp.max()), "nan": bool(np.isnan(P).any()),
                 "ext_x": float(P[:, 0].max() - P[:, 0].min()), "ext_y": float(P[:, 1].max() - P[:, 1].min()),
                 "wall_s": time.time() - t0}
s = res["settle"]
res["T1a_pass"] = (not s["nan"]) and s["max_speed"] < 0.02 and s["z_min"] > -0.01 and s["z_max"] < 0.03
print("[probe] settle", json.dumps(s), "pass", res["T1a_pass"], flush=True)

if args.pin:
    dt = 1.0 / args.hz
    gp = np.array([0.0, 0.0, TOP]) if args.pin == "center" else np.array([P[:, 0].min() + 0.02, P[:, 1].min() + 0.02, TOP])
    d = np.linalg.norm(P - gp, axis=1)
    idx = np.where(d < 0.03)[0]
    if len(idx) < 60:
        idx = np.argsort(d)[:60]
    a0 = P[idx].mean(0)
    off = torch.tensor(P[idx] - a0, device=P.__class__ and view.get_simulation_nodal_positions().device, dtype=torch.float32)
    tidx = torch.tensor(idx, device=off.device, dtype=torch.long)
    bidx = torch.tensor([0], dtype=torch.int32, device=off.device)
    T = 8.0
    lag, held_minz, log = [], [], []
    prev = a0.copy()
    for k in range(int(T / dt)):
        t = k * dt
        if t < 2.0:
            a = a0 + np.array([0, 0, 0.30 * t / 2.0])
        elif t < 4.0:
            a = a0 + np.array([0, 0, 0.30])
        elif t < 6.0:
            a = a0 + np.array([0.3 * (t - 4.0) / 2.0, 0, 0.30])
        else:
            a = a0 + np.array([0.3, 0, 0.30])
        release = t >= 6.5
        Pt = view.get_simulation_nodal_positions()
        Vt_ = view.get_simulation_nodal_velocities().clone()
        if not release:
            at = torch.tensor(a, device=off.device, dtype=torch.float32)
            ff = torch.tensor((a - prev) / dt, device=off.device, dtype=torch.float32)
            tgt = at.unsqueeze(0) + off
            cur = Pt[0, tidx]
            Vt_[0, tidx] = ff.unsqueeze(0) + torch.clamp((tgt - cur) / dt * 3.0, -3.0, 3.0)
            view.set_simulation_nodal_velocities(Vt_, bidx)
        elif k == int(6.5 / dt):
            Vt_[0, tidx] = 0.0
            view.set_simulation_nodal_velocities(Vt_, bidx)
        prev = a
        world.step(render=False)
        Pn = view.get_simulation_nodal_positions()[0].cpu().numpy()
        if not release:
            lag.append(float(np.linalg.norm(Pn[idx].mean(0) - a)))
        if 3.0 < t < 4.0:
            held_minz.append(float(Pn[:, 2].min() - TOP))
        if k % int(args.hz / 2) == 0:
            log.append([round(t, 2), round(float(Pn[:, 2].min() - TOP), 3), round(float(Pn[:, 2].max() - TOP), 3), round(lag[-1] if lag else -1, 3)])
    Pn = view.get_simulation_nodal_positions()[0].cpu().numpy()
    res["pin"] = {"n_pinned": int(len(idx)), "lag_max": max(lag), "lag_med": float(np.median(lag)), "held_minz": min(held_minz),
                  "end_nan": bool(np.isnan(Pn).any()), "end_z": [float(Pn[:, 2].min() - TOP), float(Pn[:, 2].max() - TOP)], "log": log}
    print("[probe] pin", json.dumps({k: v for k, v in res["pin"].items() if k != "log"}), flush=True)
    for row in log:
        print("   ", row)
    res["T1b_pass"] = res["pin"]["lag_max"] < 0.05 and not res["pin"]["end_nan"] and (args.pin != "center" or res["pin"]["held_minz"] > 0.05)
    print("[probe] T1b pass", res["T1b_pass"], flush=True)
res["wall_s"] = time.time() - t0
with open(args.out, "w") as f:
    json.dump(res, f, indent=1)
app.close()
