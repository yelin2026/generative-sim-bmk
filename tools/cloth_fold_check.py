"""Fold pre-check: does a half-fold of THIS cloth hold after the hands let go?

No robot, no renderer, no genie: the cloth lies on a table, two pinned corners carry the far half over the fold line
by `over` metres past the near corner, release, settle. What comes out is the judge's own number -- the distance
between each folded corner pair (bmkgen/cloth.corner_pairs, goal cloth.corner_d <= 0.05).

Why this exists: 12-12 dt_pants spent a 10 min accept, a hand-written trace script and a day of rounds to learn that
the trouser cuff springs back 6 cm after release while the waist holds (the legs hang from the crotch, so the cuff end
is a free flap). That is a property of the CLOTH, not of the robot or the layout, and it is answerable in a minute.

  tools/run_in_isaac.sh tools/cloth_fold_check.py --shape pants --size 0.38,0.21 --over 0.01,0.03,0.05,0.07
  tools/run_in_isaac.sh tools/cloth_fold_check.py --shape rect --size 0.40,0.30 --over 0.01,0.03

Exit 0 when some overshoot holds (its value is `min_over_hold` in the json), 1 when none does: then the task is not
reachable by laying the corner further over, and the BMK needs another idea (a second press, a different cloth).
"""
import argparse
import json
import math
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--shape", default="rect", choices=["rect", "pants"])
ap.add_argument("--size", default="0.40,0.30", help="sx,sy in m (pants: overall width,length)")
ap.add_argument("--res", type=float, default=0.015)
ap.add_argument("--crotch", type=float, default=0.58, help="pants: crotch height as a fraction of the length")
ap.add_argument("--gap", type=float, default=0.16, help="pants: gap between the legs as a fraction of the width")
# default None: resolved below to the axis the judge uses for this shape. Hard-coding "x" here cost 12-13 a day --
# CL.pants_grid lays the legs along local -x, so leg-onto-leg is a fold across y (cap_tasks._cloth_cfg writes
# fold_axis "y"), and the x default silently measured waist-onto-cuffs instead.
ap.add_argument("--axis", default=None, help="fold axis (the corners pair across it); default: y for pants, x for rect")
ap.add_argument("--over", default="0.01,0.03,0.05", help="overshoots to try (m, comma list)")
ap.add_argument("--goal", type=float, default=0.05, help="corner pair distance that counts as folded (m)")
ap.add_argument("--inset", type=float, default=0.02, help="grasp inset from the corner (m)")
ap.add_argument("--lift", type=float, default=0.08)
ap.add_argument("--arc", type=float, default=0.14)
ap.add_argument("--rel", type=float, default=0.025, help="release height above the table (m)")
ap.add_argument("--hz", type=float, default=60.0)
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--settle", type=float, default=1.5)
ap.add_argument("--after", type=float, default=4.0, help="settle after the release (s) -- springback needs it")
ap.add_argument("--thick", type=float, default=0.002)
ap.add_argument("--stretch", type=float, default=1000.0)
ap.add_argument("--shear", type=float, default=10.0)
ap.add_argument("--bend", type=float, default=0.01)
ap.add_argument("--density", type=float, default=200.0)
ap.add_argument("--iters", type=int, default=16)
ap.add_argument("--out", default="/tmp/cloth_fold_check.json")
# tools/sim_host_run.sh works out what to sync by looking for "run <project>" in the args and refuses
# without it, so a remote call ends with  ... run <project.used.json>  and we ignore the pair here.
ap.add_argument("rest", nargs="*", help=argparse.SUPPRESS)
args = ap.parse_args()
if args.axis is None:
    args.axis = "y" if args.shape == "pants" else "x"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "width": 64, "height": 64,
                     "active_gpu": args.gpu, "physics_gpu": args.gpu, "multi_gpu": False})
import carb  # noqa: E402

carb.settings.get_settings().set_bool("/persistent/physics/enableDeformableBeta", True)
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import torch  # noqa: E402
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, Vt  # noqa: E402
from omni.physx.scripts import deformableUtils, physicsUtils  # noqa: E402
from isaacsim.core.api import World  # noqa: E402

from bmkgen import cloth as CL  # noqa: E402

HZ, DT, TOP = args.hz, 1.0 / args.hz, 0.75
sx, sy = [float(v) for v in args.size.split(",")]
overs = [float(v) for v in args.over.split(",") if v.strip()]

world = World(stage_units_in_meters=1, physics_dt=DT, rendering_dt=DT, device="cuda:0")
world._physics_context.set_broadphase_type("GPU")
world._physics_context.enable_gpu_dynamics(True)
stage = omni.usd.get_context().get_stage()
sc = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath(world._physics_context.prim_path))
sc.CreateGpuMaxDeformableSurfaceContactsAttr(4 * 1048576)

tbl = UsdGeom.Cube.Define(stage, "/World/table")
tbl.CreateSizeAttr(1.0)
physicsUtils.set_or_add_translate_op(tbl, Gf.Vec3f(0.0, 0.0, TOP - 0.025))
physicsUtils.set_or_add_scale_op(tbl, Gf.Vec3f(1.6, 1.2, 0.05))
UsdPhysics.CollisionAPI.Apply(tbl.GetPrim())

if args.shape == "pants":
    pts, tris, _uv, _nx, _ny = CL.pants_grid(sx, sy, args.res, args.crotch, args.gap)
else:
    pts, tris, _uv, _nx, _ny = CL.grid(sx, sy, args.res)
P0 = np.asarray(pts, dtype=np.float64)
P0[:, 2] = TOP + 0.005

m = UsdGeom.Mesh.Define(stage, "/World/Objects/cloth/mesh")
m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in P0]))
m.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for t in tris for i in t]))
m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(tris)))
m.CreateSubdivisionSchemeAttr("none")
m.CreateDoubleSidedAttr(True)
# Isaac 6.2 has no deformableUtils.add_physx_deformable_surface; the call that works here is the one
# tools/cloth_probe.py uses (verified on the 4-GPU devbox 12-13), plus the schema applied by hand.
ok = deformableUtils.set_physics_surface_deformable_body(stage, m.GetPath())
_p = m.GetPrim()
_p.ApplyAPI("PhysxSurfaceDeformableBodyAPI")
_p.GetAttribute("physxDeformableBody:selfCollision").Set(True)
_p.GetAttribute("physxDeformableBody:solverPositionIterationCount").Set(args.iters)
_p.GetAttribute("physxDeformableBody:enableSpeculativeCCD").Set(True)
_p.ApplyAPI(PhysxSchema.PhysxCollisionAPI)
PhysxSchema.PhysxCollisionAPI(_p).GetRestOffsetAttr().Set(0.002)
PhysxSchema.PhysxCollisionAPI(_p).GetContactOffsetAttr().Set(0.006)
print(f"[fold] surface deformable={ok} nodes={len(P0)} tris={len(tris)}", flush=True)
mat = "/World/Looks/clothmat"
deformableUtils.add_surface_deformable_material(stage, mat, density=args.density, dynamic_friction=0.6,
                                                static_friction=0.8, surface_thickness=args.thick,
                                                surface_stretch_stiffness=args.stretch,
                                                surface_shear_stiffness=args.shear,
                                                surface_bend_stiffness=args.bend)
physicsUtils.add_physics_material_to_prim(stage, m.GetPrim(), mat)

world.reset()
from omni.physics.tensors import create_simulation_view  # noqa: E402

for _ in range(3):
    world.step(render=False)
sv = create_simulation_view("torch", omni.usd.get_context().get_stage_id())
sv.set_subspace_roots("/")
view = None
for _ in range(600):
    world.step(render=False)
    v = sv.create_surface_deformable_body_view("/World/Objects/cloth/mesh")
    if v is not None and v.count and v.max_simulation_nodes_per_body:
        view = v
        break
if view is None:
    json.dump({"error": "no deformable view"}, open(args.out, "w"))
    print("[fold] no deformable view", flush=True)
    app.close()
    sys.exit(2)
DEV = view.get_simulation_nodal_positions().device
BIDX = torch.tensor([0], dtype=torch.int32, device=DEV)
FLAT = view.get_simulation_nodal_positions()[0].clone()


def settle(seconds):
    for _ in range(int(seconds / DT)):
        world.step(render=False)
    return view.get_simulation_nodal_positions()[0].cpu().numpy()


def reflatten():
    """put every node back on the flat grid and let it come to rest -- one trial must not inherit the last one"""
    Pt = view.get_simulation_nodal_positions().clone()
    Pt[0] = FLAT
    view.set_simulation_nodal_positions(Pt, BIDX)
    Vt_ = view.get_simulation_nodal_velocities().clone()
    Vt_[0] = 0.0
    view.set_simulation_nodal_velocities(Vt_, BIDX)
    return settle(args.settle)


def pin_set(P, p, r=0.035, nmin=40):
    d = np.linalg.norm(P[:, :2] - np.asarray(p)[:2], axis=1)
    idx = np.where(d < r)[0]
    return idx if len(idx) >= nmin else np.argsort(d)[:nmin]


def trial(P, over):
    """carry the two far corners over the fold line, `over` past the near corner, release, settle"""
    ax = 0 if args.axis == "x" else 1          # corners pair ACROSS this axis
    lo, hi = P[:, :2].min(0), P[:, :2].max(0)
    ins = args.inset
    # cloth.corner_pairs(axis="x") pairs the corners ACROSS x, so an axis-x fold carries the two
    # high-x corners over to low x. Getting this backwards folds along y while measuring across x,
    # and every overshoot then reads "springs back" at roughly the flat distance (12-13: 0.33-0.36 m
    # on a 0.38 m sheet, which is the width, not a springback).
    if ax == 0:
        far = [(hi[0] - ins, lo[1] + ins), (hi[0] - ins, hi[1] - ins)]
        tgt = [(lo[0] + ins - over, y) for _, y in far]
    else:
        far = [(lo[0] + ins, hi[1] - ins), (hi[0] - ins, hi[1] - ins)]
        tgt = [(x, lo[1] + ins - over) for x, _ in far]
    idx = np.concatenate([pin_set(P, f) for f in far])
    a0 = P[idx].mean(0)
    off = torch.tensor(P[idx] - a0, device=DEV, dtype=torch.float32)
    tix = torch.tensor(idx, device=DEV, dtype=torch.long)
    gt = np.array([np.mean([t[0] for t in tgt]), np.mean([t[1] for t in tgt]), TOP + args.rel])
    up = np.array([a0[0], a0[1], TOP + args.lift + args.arc])
    legs = [(0.0, 1.0, a0, np.array([a0[0], a0[1], TOP + args.lift])),     # lift
            (1.0, 2.6, np.array([a0[0], a0[1], TOP + args.lift]), up),     # arc up
            (2.6, 4.2, up, np.array([gt[0], gt[1], up[2]])),               # across
            (4.2, 5.4, np.array([gt[0], gt[1], up[2]]), gt)]               # down to the release height
    T_REL = 5.4
    prev, lag = a0.copy(), []
    for k in range(int((T_REL + 0.4) / DT)):
        t = k * DT
        a = gt
        for t0_, t1_, p0, p1 in legs:
            if t0_ <= t < t1_:
                a = p0 + (p1 - p0) * ((t - t0_) / (t1_ - t0_))
                break
        Vt_ = view.get_simulation_nodal_velocities().clone()
        cur = view.get_simulation_nodal_positions()[0, tix]
        at = torch.tensor(a, device=DEV, dtype=torch.float32)
        ff = torch.tensor((a - prev) / DT, device=DEV, dtype=torch.float32)
        Vt_[0, tix] = ff.unsqueeze(0) + torch.clamp((at.unsqueeze(0) + off - cur) / DT * 3.0, -3.0, 3.0)
        view.set_simulation_nodal_velocities(Vt_, BIDX)
        prev = a
        world.step(render=False)
        Pn = view.get_simulation_nodal_positions()[0, tix].cpu().numpy()
        lag.append(float(np.linalg.norm(Pn.mean(0) - a)))
    Vt_ = view.get_simulation_nodal_velocities().clone()                   # let go
    Vt_[0, tix] = 0.0
    view.set_simulation_nodal_velocities(Vt_, BIDX)
    at_release = pair_d(view.get_simulation_nodal_positions()[0].cpu().numpy())
    trace = []
    for s in range(int(args.after / 0.5)):
        Pn = settle(0.5)
        trace.append([round((s + 1) * 0.5, 1)] + [round(d, 4) for d in pair_d(Pn)])
    Pn = view.get_simulation_nodal_positions()[0].cpu().numpy()
    ds = pair_d(Pn)
    print(f"[fold]   at release {[round(d, 4) for d in at_release]} -> after {args.after}s "
          f"{[round(d, 4) for d in ds]}", flush=True)
    return {"over": over, "pair_d": [round(d, 4) for d in ds], "max_d": round(max(ds), 4),
            "hold": bool(max(ds) <= args.goal), "pin_lag_max": round(max(lag), 4),
            "n_pinned": int(len(idx)), "trace": trace}


PAIRS = CL.corner_pairs(P0, P0[:, :2].mean(0), 0.0, axis=args.axis)


def pair_d(P):
    return [float(np.linalg.norm(P[i] - P[j])) for i, j in PAIRS]


res = {"args": vars(args), "nodes": int(len(P0)), "pairs": [[int(i), int(j)] for i, j in PAIRS], "trials": []}
t0 = time.time()
for over in overs:
    P = reflatten()
    r = trial(P, over)
    res["trials"].append(r)
    print(f"[fold] over {over:.3f} -> pair {r['pair_d']} max {r['max_d']} "
          f"{'HOLD' if r['hold'] else 'springs back'} (pin lag {r['pin_lag_max']})", flush=True)
    for row in r["trace"]:
        print("       t+%.1f %s" % (row[0], row[1:]), flush=True)
hold = [r["over"] for r in res["trials"] if r["hold"]]
res["min_over_hold"] = min(hold) if hold else None
res["wall_s"] = round(time.time() - t0, 1)
json.dump(res, open(args.out, "w"), indent=1)
print(f"[fold] min overshoot that holds: {res['min_over_hold']}  ({res['wall_s']} s, goal {args.goal} m)", flush=True)
app.close()
sys.exit(0 if hold else 1)
