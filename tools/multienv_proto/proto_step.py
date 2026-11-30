"""Multi-env stepping prototype (tools/multienv_proto): N copies of genie's G2 scene + robot in ONE Isaac stage,
offset in space, stepped together with a scripted arm motion; prints wall time per Kit update and sim-s per wall-s.
Run under the geniesim4 env (devbox host mode):
  tools/devbox_isaac.sh tools/multienv_proto/proto_step.py --n 4 --gpu 3 [--render 1] [--steps 1200] [--out f.json]
Compare with N separate processes of --n 1 started at the same time (run_compare.sh)."""
import argparse, json, math, os, time

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1)
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--hz", type=float, default=60.0)
ap.add_argument("--steps", type=int, default=1200)
ap.add_argument("--warmup", type=int, default=120)
ap.add_argument("--render", type=int, default=1, help="world.step(render=1) like genie (no render products)")
ap.add_argument("--scene", default="/geniesim_assets/background/kosmo_appliances/genie_g2/background.usda")
ap.add_argument("--robot", default="/geniesim_assets/robot/G2_crsB_90d/robot_full_body_collision.usda")
ap.add_argument("--spacing", type=float, default=0.0, help="0 = scene extent + 10 m")
ap.add_argument("--no-scene", action="store_true")
ap.add_argument("--batched", type=int, default=1, help="1 = one Articulation view over all envs, 0 = one per env")
ap.add_argument("--out", default="")
a = ap.parse_args()

t_start = time.time()
from isaacsim import SimulationApp  # noqa: E402
app = SimulationApp({"headless": True, "active_gpu": a.gpu, "physics_gpu": a.gpu, "multi_gpu": False})
t_app = time.time()
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402
from isaacsim.core.api import World  # noqa: E402

world = World(stage_units_in_meters=1.0, physics_dt=1.0 / a.hz, rendering_dt=1.0 / a.hz)
stage = omni.usd.get_context().get_stage()
ROBOT_XY = (-6.719, -2.2323)          # genie task robot_init_pose (cola l4 / orange l4 layouts use similar)
ROBOT_YAW = -32.7


def add_ref(path, usd, xyz=(0, 0, 0), yaw=0.0):
    p = stage.DefinePrim(path, "Xform")
    p.GetReferences().AddReference(usd)
    x = UsdGeom.Xformable(p)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    x.AddRotateZOp().Set(yaw)
    return p


spacing = a.spacing
if not spacing and not a.no_scene:
    probe = add_ref("/World/_probe", a.scene)
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(probe).ComputeAlignedRange()
    spacing = float(bb.GetSize()[0]) + 10.0
    stage.RemovePrim("/World/_probe")
spacing = spacing or 20.0
for i in range(a.n):
    root = f"/World/envs/env_{i}"
    stage.DefinePrim(root, "Xform")
    UsdGeom.Xformable(stage.GetPrimAtPath(root)).AddTranslateOp().Set(Gf.Vec3d(i * spacing, 0, 0))
    if not a.no_scene:
        add_ref(root + "/Scene", a.scene)
    else:
        from isaacsim.core.api.objects import GroundPlane
        GroundPlane(root + "/Ground", z_position=0.0)
    add_ref(root + "/Robot", a.robot, (ROBOT_XY[0], ROBOT_XY[1], 0.0), ROBOT_YAW)
# only World's /physicsScene may simulate: deactivate scenes brought in by references
extra = [p.GetPath() for p in stage.Traverse() if p.IsA(UsdPhysics.Scene) and str(p.GetPath()) != "/physicsScene"]
for path in extra:
    stage.GetPrimAtPath(path).SetActive(False)
t_build = time.time()

from isaacsim.core.prims import Articulation  # noqa: E402
world.reset()
roots = []
for p in stage.Traverse():
    s = str(p.GetPath())
    if s.startswith("/World/envs/") and "/Robot" in s and p.HasAPI(UsdPhysics.ArticulationRootAPI):
        roots.append(s)
roots = [r for r in roots if not any(r != o and r.startswith(o + "/") for o in roots)]
n_art_total = sum(1 for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))
if a.batched:
    views = [Articulation(prim_paths_expr=roots, name="robots")]
else:
    views = [Articulation(prim_paths_expr=[r], name=f"robot_{i}") for i, r in enumerate(roots)]
for v in views:
    v.initialize()
world.reset()
names = views[0].dof_names
arm = [k for k, nm in enumerate(names) if "arm" in nm.lower()][:14]
q0 = [v.get_joint_positions() for v in views]
t_init = time.time()
print(f"[proto] n={a.n} roots={len(roots)} dofs={len(names)} arm_dofs={len(arm)} spacing={spacing:.1f} "
      f"articulations_in_stage={n_art_total} physics_scenes_disabled={len(extra)} app {t_app - t_start:.1f}s build {t_build - t_app:.1f}s init {t_init - t_build:.1f}s",
      flush=True)

dt = 1.0 / a.hz
ctrl_every = max(1, int(round(a.hz / 30.0)))
step_ms, ctrl_ms = [], []
for k in range(a.warmup + a.steps):
    if k % ctrl_every == 0:
        tc = time.perf_counter()
        ph = 2 * math.pi * (k * dt) / 4.0
        for v, q in zip(views, q0):
            tgt = q.copy() if hasattr(q, "copy") else np.array(q)
            tgt[:, arm] = tgt[:, arm] + 0.3 * math.sin(ph)
            v.set_joint_position_targets(tgt[:, arm], joint_indices=arm)
        if k >= a.warmup:
            ctrl_ms.append(1e3 * (time.perf_counter() - tc))
    t = time.perf_counter()
    world.step(render=bool(a.render))
    if k >= a.warmup:
        step_ms.append(1e3 * (time.perf_counter() - t))
wall = sum(step_ms) / 1e3 + sum(ctrl_ms) / 1e3
qe = [v.get_joint_positions() for v in views]
moved = float(np.max(np.abs(np.concatenate([e[:, arm] - q[:, arm] for e, q in zip(qe, q0)]))))
base_z = [float(z) for v in views for z in v.get_world_poses()[0][:, 2]]
res = {"n": a.n, "render": a.render, "batched": a.batched, "gpu": a.gpu, "steps": a.steps, "hz": a.hz,
       "step_ms_mean": round(float(np.mean(step_ms)), 3), "step_ms_p50": round(float(np.median(step_ms)), 3),
       "step_ms_p90": round(float(np.percentile(step_ms, 90)), 3), "ctrl_ms_mean": round(float(np.mean(ctrl_ms)), 3),
       "wall_s": round(wall, 2), "sim_s_per_env": round(a.steps * dt, 2),
       "agg_sim_per_wall": round(a.n * a.steps * dt / wall, 3), "arm_moved_rad": round(moved, 3),
       "base_z": [round(z, 3) for z in base_z], "startup_s": round(t_init - t_start, 1), "pid": os.getpid()}
print("[proto] RESULT " + json.dumps(res), flush=True)
if a.out:
    with open(a.out, "w") as f:
        json.dump(res, f)
app.close()
