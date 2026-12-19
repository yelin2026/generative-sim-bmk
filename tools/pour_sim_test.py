"""Pour a baked source container into a receiver in Isaac, no robot: does the liquid stay in, come out, land in the cup?

    /isaac-sim/python.sh tools/pour_sim_test.py <out dir> --src <src>_fluid.usda+<src>_fluid_tpl.usda --dst <dst>_fluid.usda
        [--tilt 105] [--clear auto] [--hold 10] [--settle 2] [--render]
        [--pbd template|water|viscous] [--pbd-set k=v] [--lower <m> --lower-from <deg>] [--sweep cases.json]

The source is a kinematic body moved along the geometry the body-grasp pour plans (bmkgen/primitives.py pour_step /
pour_clearance): pre-pour pose beside and above the receiver, descend while the lip walks to the mouth centre (to
POUR_BODY_DESCEND_DEG), tilt on about the fixed lip to --tilt at the planner's flow rate, hold, then back out the same
way upright. The receiver is a free rigid body on a floor. Phases:
  settle   source upright at the pre-pour pose: what leaks out of a container standing still (wall bake)
  descend / tilt / hold   the pour
  back     the source back to the pre-pour pose upright: drips
Fractions every 0.1 s with bmkgen.fluid.measure (the same cylinders the judge uses): fluid.in_src / in_dst / spilled.
Writes <out>/pour_test.json (per-phase fractions, time series, the receiver's shove), <out>/series.csv and with
--render PNG frames from a side camera.
--pbd: the liquid's PBD material from a preset (water / viscous = pour-liq3's PBD_PRESETS, template = as baked);
--pbd-set overrides single keys. --lower: past --lower-from deg of tilt the lip also drops, linearly, by this much
until the full tilt (the body is above the lip by then, so the rim clearance the descend needed no longer binds).
--sweep: a JSON list of cases ({"name", and any of tilt, lip_back, clear, hold, lower, lower_from, pbd, pbd_set,
visc_scale, cohesion_scale}), all run in this one process (Isaac starts once, ~2.5 min), each into <out>/<name>/;
<out>/sweep.json collects the results.
Why: 12-15 the hotel pour candidates had only static checks (pour_feasible); one pour run costs a full pipeline.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--src", required=True, help="<container>_fluid.usda+<container>_fluid_tpl.usda")
ap.add_argument("--dst", required=True, help="receiver <container>_fluid.usda (Wall_* colliders)")
ap.add_argument("--tilt", type=float, default=105.0)
ap.add_argument("--clear", type=float, default=None, help="lip height over the receiver mouth (m); default pour_clearance")
ap.add_argument("--lip-back", type=float, default=0.0, help="final lip this far back from the mouth centre (m)")
ap.add_argument("--hold", type=float, default=10.0, help="s at full tilt (planner: 100 pts x 0.1 s)")
ap.add_argument("--settle", type=float, default=2.0)
ap.add_argument("--hz", type=int, default=120)
ap.add_argument("--visc-scale", type=float, default=1.0, help="liquid viscosity x this (template's PBD material)")
ap.add_argument("--cohesion-scale", type=float, default=1.0, help="liquid cohesion x this")
ap.add_argument("--pbd", default="template", help="template | water | viscous")
ap.add_argument("--pbd-set", action="append", default=[], help="physxPBDMaterial key=value, after --pbd")
ap.add_argument("--lower", type=float, default=0.0, help="lip drop (m) from --lower-from deg to the full tilt")
ap.add_argument("--lower-from", type=float, default=90.0)
ap.add_argument("--sweep", default=None, help="JSON list of cases, run in this process")
ap.add_argument("--render", action="store_true")
ap.add_argument("--frame-every", type=float, default=0.25)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
src_usd, _, tpl_usd = args.src.partition("+")
dst_usd = args.dst

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": 960, "height": 720})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, PhysxSchema, Vt  # noqa: E402

from bmkgen import fluid  # noqa: E402
from bmkgen.primitives import (POUR_BODY_DESCEND_DEG, POUR_FLOW_DEG, POUR_FLOW_STEP_DEG,  # noqa: E402
                               POUR_STEP_DEG, pour_clearance)


def log(m):
    print(f"[pour_test] {m}", flush=True)


st_settings = carb.settings.get_settings()
st_settings.set("/physics/updateToUsd", True)
st_settings.set("/physics/updateParticlesToUsd", True)
st_settings.set("/physics/updateVelocitiesToUsd", False)

ctx = omni.usd.get_context()
ctx.new_stage()
for _ in range(5):
    app.update()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.Xform.Define(stage, "/World")

# physics scene: genie's pour scene (GPU dynamics, particle contact buffers), the project's 120 Hz
scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr(9.81)
px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
px.CreateEnableGPUDynamicsAttr(True)
px.CreateBroadphaseTypeAttr("GPU")
px.CreateEnableCCDAttr(True)
px.CreateTimeStepsPerSecondAttr(args.hz)
px.CreateMaxPositionIterationCountAttr(fluid.FLUID_MAX_POS_ITERS)     # an articulated receiver (32) leaks the source
px.CreateGpuMaxParticleContactsAttr(1048576)
px.CreateGpuFoundLostPairsCapacityAttr(262144)
px.CreateGpuMaxRigidContactCountAttr(524288)
px.CreateGpuMaxRigidPatchCountAttr(81920)
px.CreateGpuHeapCapacityAttr(67108864)
px.CreateGpuTempBufferCapacityAttr(16777216)
px.CreateGpuCollisionStackSizeAttr(67108864)

floor = UsdGeom.Cube.Define(stage, "/World/floor")
floor.CreateSizeAttr(1.0)
UsdGeom.Xformable(floor).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.01))
UsdGeom.Xformable(floor).AddScaleOp().Set(Gf.Vec3f(2, 2, 0.02))
floor.CreateDisplayColorAttr([Gf.Vec3f(0.45, 0.45, 0.43)])
UsdPhysics.CollisionAPI.Apply(floor.GetPrim())

# ------------------------------------------------------------------ geometry (asset root frames, metres, Z up)
sc, dc = fluid.cavity(src_usd), fluid.cavity(dst_usd)
H = sc["top"] - sc["lo"][2]                                 # source height
r_src = max(sc["hi"][0] - sc["lo"][0], sc["hi"][1] - sc["lo"][1]) / 2
r_dst = max(dc["hi"][0] - dc["lo"][0], dc["hi"][1] - dc["lo"][1]) / 2
mouth_h = dc["mouth"] - dc["lo"][2]
clear, pre_up, pre_back, desc = pour_clearance(H, mouth_h, r_dst, r_src, sc["r_in"], dc["r_in"])
CLEAR_AUTO = clear
if args.clear is not None:
    clear = args.clear
geom = {"src": sc, "dst": dc, "H": round(H, 4), "r_src": round(r_src, 4), "r_dst": round(r_dst, 4),
        "mouth_h": round(mouth_h, 4), "clear": clear, "pre_up": pre_up, "pre_back": pre_back, "descend_deg": desc,
        "tilt_deg": args.tilt, "rim_ratio": round(dc["r_in"] / sc["r_in"], 2)}
log(f"geometry {json.dumps({k: v for k, v in geom.items() if k not in ('src', 'dst')})}")

# receiver at the origin, standing on the floor
dst = stage.DefinePrim("/World/dst", "Xform")
UsdGeom.Xformable(dst).AddTranslateOp().Set(Gf.Vec3d(0, 0, -dc["lo"][2] + 0.0005))
dst_a = stage.DefinePrim("/World/dst/asset", "Xform")
dst_a.GetReferences().AddReference(dst_usd)

# source: our pose op on /World/src, the asset below; kinematic, no articulation (its label link is fixed-jointed)
# PhysX moves a kinematic body only when ITS OWN xform changes (12-15: moving a parent Xform moved the meshes, not the
# bodies, and the liquid stayed behind), so every rigid link gets its world pose written each step
src = stage.DefinePrim("/World/src", "Xform")
src_a = stage.DefinePrim("/World/src/asset", "Xform")
src_a.GetReferences().AddReference(src_usd)
for _ in range(3):
    app.update()
for p in Usd.PrimRange(src_a):
    if p.HasAPI(UsdPhysics.ArticulationRootAPI):
        p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI(p).CreateKinematicEnabledAttr(True)

lip_local = np.array([sc["c"][0] + sc["r_in"], sc["c"][1], sc["mouth"]])     # spout side = +x of the source


def targets(c):
    """(T, pre): the lip over the mouth centre (world) and the pre-pour lip, for case c"""
    T = np.array([dc["c"][0] - c["lip_back"], dc["c"][1], mouth_h + c["clear"]])
    return T, T + np.array([-pre_back, 0.0, pre_up])


def rot_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def src_matrix(tilt, lip):
    """row-vector 4x4 of the source root for a tilt about +y (top towards +x) with its lip at `lip` (world)"""
    R = rot_y(tilt)
    M = np.eye(4)
    M[:3, :3] = R.T                                 # row-vector convention: world = local @ M
    M[3, :3] = lip - R @ lip_local
    return M


def _np4(G):
    return np.array([[G[i][j] for j in range(4)] for i in range(4)], float)


xc0 = UsdGeom.XformCache()
links = []                                          # (xformable, rest world (root at identity), inverse parent world)
for p in Usd.PrimRange(src_a):
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        W0 = _np4(xc0.GetLocalToWorldTransform(p))
        Pinv = np.linalg.inv(_np4(xc0.GetLocalToWorldTransform(p.GetParent())))
        xf = UsdGeom.Xformable(p)
        xf.ClearXformOpOrder()
        links.append((xf, W0, Pinv, xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, "bmkpose")))
log(f"source rigid links driven: {[str(l[0].GetPath()) for l in links]}")
SRC_M = np.eye(4)


def set_src(M):
    global SRC_M
    SRC_M = M
    for _, W0, Pinv, op in links:
        L = W0 @ M @ Pinv
        op.Set(Gf.Matrix4d(*[float(v) for v in L.flatten()]))


def src_frame():
    G = Gf.Matrix4d(*[float(v) for v in SRC_M.flatten()])
    q = G.ExtractRotationQuat()
    return np.array(G.ExtractTranslation()), (q.GetReal(), *q.GetImaginary())


# ------------------------------------------------------------------ trajectory: (t, tilt, lip) knots, 0.1 s a point
def trajectory(c):
    """knots [(t, tilt, lip)] and phase times for case c"""
    T, pre = targets(c)
    low = np.array([0.0, 0.0, c["lower"]])

    def drop(th):
        if c["lower"] <= 0 or th <= c["lower_from"]:
            return 0.0
        return min(1.0, (th - c["lower_from"]) / max(1e-6, c["tilt"] - c["lower_from"]))

    knots = [(0.0, 0.0, pre)]
    t, th = args.settle, 0.0
    knots.append((t, 0.0, pre))
    while th < c["tilt"] - 1e-6:
        step = POUR_FLOW_STEP_DEG if POUR_FLOW_DEG[0] <= th < POUR_FLOW_DEG[1] + 50 else POUR_STEP_DEG
        th = min(c["tilt"], th + step)
        t += 0.1
        f = min(1.0, th / desc)
        knots.append((t, th, pre + (T - pre) * f - low * drop(th)))
    t_tilted = t
    t += c["hold"]
    knots.append((t, c["tilt"], T - low * drop(c["tilt"])))
    t_held = t
    for k in reversed(knots[1:-1]):                 # back out the way it came, at the same rate
        t += 0.1
        knots.append((t, k[1], k[2]))
    t_back = t
    t += 2.0
    knots.append((t, 0.0, pre))
    return knots, {"settle": args.settle, "tilt": t_tilted, "hold": t_held, "back": t_back, "end": t}


def pose_at(knots, tq):
    for (t0, a0, l0), (t1, a1, l1) in zip(knots, knots[1:]):
        if tq <= t1:
            f = 0.0 if t1 <= t0 else (tq - t0) / (t1 - t0)
            return a0 + (a1 - a0) * f, l0 + (l1 - l0) * f
    return knots[-1][1], knots[-1][2]


BASE = {"tilt": args.tilt, "lip_back": args.lip_back, "clear": clear, "hold": args.hold, "lower": args.lower,
        "lower_from": args.lower_from, "pbd": args.pbd, "pbd_set": args.pbd_set, "visc_scale": args.visc_scale,
        "cohesion_scale": args.cohesion_scale}
CASES = [dict(BASE, name=".")]
if args.sweep:
    CASES = [dict(BASE, **c) for c in json.loads(Path(args.sweep).read_text())]
_, pre = targets(CASES[0])
set_src(src_matrix(0.0, pre))

# liquid at the source's start pose (the template's particles are in the container frame)
tpl = fluid.load_template(tpl_usd)
M0 = src_matrix(0.0, pre)
pp = fluid.write_fluid(stage.GetRootLayer(), tpl, "/World/Fluid/liquid", M0)
log(f"{tpl['count']} particles -> {pp}")
PBD_PRESETS = dict(fluid.PBD_PRESETS, template={})
MAT_PRIMS = [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Fluid/liquid"))
             if any(a.GetName().startswith("physxPBDMaterial:") for a in p.GetAttributes())]
MAT0 = {a.GetName(): a.Get() for p in MAT_PRIMS for a in p.GetAttributes()
        if a.GetName().startswith("physxPBDMaterial:") and a.HasAuthoredValue()}


def set_material(c):
    """the liquid's PBD material for case c (from the baked values each time); returns what it is now"""
    vals = {k.split(":")[1]: v for k, v in MAT0.items()}
    vals.update(PBD_PRESETS[c["pbd"]])
    for kv in c["pbd_set"]:
        k, v = kv.split("=")
        vals[k] = float(v)
    vals["viscosity"] = float(vals.get("viscosity", 0.0)) * c["visc_scale"]
    vals["cohesion"] = float(vals.get("cohesion", 0.0)) * c["cohesion_scale"]
    for p in MAT_PRIMS:
        for k, v in vals.items():
            a = p.GetAttribute("physxPBDMaterial:" + k) or p.CreateAttribute("physxPBDMaterial:" + k, Sdf.ValueTypeNames.Float)
            a.Set(float(v))
    return {k: vals[k] for k in ("viscosity", "cohesion", "surfaceTension", "adhesion", "friction") if k in vals}


dome = UsdLux.DomeLight.Define(stage, "/World/dome")
dome.CreateIntensityAttr(800.0)
sun = UsdLux.DistantLight.Define(stage, "/World/sun")
sun.CreateIntensityAttr(1500.0)
UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(40, 0, 30))

geo = fluid.geo_fluid({}, "src", "dst", sc, dc, tpl["count"])
geo["particles"] = pp


def frame_of(prim, ref_prim=None):
    """(pos, quat wxyz) of an asset root, from the USD world matrix"""
    M = Gf.Matrix4d(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    q = M.ExtractRotationQuat()
    return np.array(M.ExtractTranslation()), (q.GetReal(), *q.GetImaginary())


# the receiver's rigid body is a link below its root: track the link, map back to the root by its rest offset
dst_body = next(p for p in Usd.PrimRange(dst_a) if p.HasAPI(UsdPhysics.RigidBodyAPI))
for _ in range(5):
    app.update()
xc = UsdGeom.XformCache()
rest_rel = xc.GetLocalToWorldTransform(dst_a) * xc.GetLocalToWorldTransform(dst_body).GetInverse()   # root = rel @ body
dst0 = np.array(xc.GetLocalToWorldTransform(dst_a).ExtractTranslation())


def dst_frame():
    M = rest_rel * UsdGeom.Xformable(dst_body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    q = M.ExtractRotationQuat()
    return np.array(M.ExtractTranslation()), (q.GetReal(), *q.GetImaginary())


# ------------------------------------------------------------------ camera
rgb = None
if args.render:
    import omni.replicator.core as rep
    cam = UsdGeom.Camera.Define(stage, "/World/cam")
    cam.CreateFocalLengthAttr(24.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50))
    eye, tgt = Gf.Vec3d(0.05, -0.62, 0.30), Gf.Vec3d(-0.03, 0.0, 0.17)
    UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, tgt, Gf.Vec3d(0, 0, 1)).GetInverse())
    rp = rep.create.render_product("/World/cam", (960, 720))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([rp])
    tw = time.time()                                # RTX gives empty frames until its shaders compile (render_assets.py)
    while time.time() - tw < 600:
        rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=True)
        g = rgb.get_data()
        if g is not None and getattr(g, "size", 0):
            break
    log(f"renderer warm after {time.time() - tw:.0f} s")

# ------------------------------------------------------------------ run
from isaacsim.core.api import SimulationContext  # noqa: E402

# device "cpu" = no direct-GPU pipeline: with "cuda:0" the context sets /physics/suppressReadback, so PhysX neither
# takes the kinematic poses written to USD nor writes the particles back (12-15: the bottle stayed put, 18 cm off its
# target, and the liquid never moved). GPU dynamics stay on in the scene (PBD particles need them), as in genie's scenes.
sim = SimulationContext(physics_dt=1.0 / args.hz, rendering_dt=1.0 / args.hz, stage_units_in_meters=1.0,
                        backend="numpy", device="cpu")
px.GetTimeStepsPerSecondAttr().Set(args.hz)
px.GetEnableGPUDynamicsAttr().Set(True)
px.GetBroadphaseTypeAttr().Set("GPU")
st_settings.set("/physics/suppressReadback", False)
from omni.physx import get_physx_interface  # noqa: E402


def src_lag():
    """how far PhysX's base link is from where it was told to be (m): 0 = the kinematic drive works"""
    xf, W0, _, _ = links[0]
    want = (W0 @ SRC_M)[3, :3]
    got = get_physx_interface().get_rigidbody_transformation(str(xf.GetPath()))
    if not got or not got.get("ret_val"):
        return None
    return round(float(np.linalg.norm(np.array(got["position"], float) - want)), 4)


pi_liq = UsdGeom.PointInstancer(stage.GetPrimAtPath(pp))
pts_attr = pi_liq.GetPositionsAttr()
L_tpl = np.asarray(tpl["local"], float)
dt = 1.0 / args.hz
from PIL import Image  # noqa: E402


def run_case(c, cout):
    """one pour; the stage is back at its authored state after (stop resets it), so cases do not leak"""
    cout.mkdir(parents=True, exist_ok=True)
    fmat = set_material(c)
    knots, phases = trajectory(c)
    _, pre_c = targets(c)
    M0c = src_matrix(0.0, pre_c)
    set_src(M0c)                                    # source and liquid at this case's pre-pour pose
    W = (np.c_[L_tpl, np.ones(len(L_tpl))] @ M0c)[:, :3]
    pts_attr.Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, q)) for q in W]))
    pi_liq.GetVelocitiesAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0, 0, 0)] * len(W)))
    dst_start = dst_frame()[0]
    sim.initialize_physics()
    sim.play()
    log(f"case {c['name']}: tilt {c['tilt']} lip_back {c['lip_back']} clear {c['clear']:.3f} lower {c['lower']} "
        f"from {c['lower_from']} hold {c['hold']} liquid {fmat}")
    series, frames = [], []
    n = int(round(phases["end"] / dt))
    next_meas, next_frame = 0.0, 0.0
    t0 = time.time()
    xc_dst = float(dst_start[0])
    for i in range(n + 1):
        tq = i * dt
        th, lip = pose_at(knots, tq)
        set_src(src_matrix(th, lip))
        want_frame = args.render and tq >= next_frame - 1e-9
        sim.step(render=bool(want_frame))
        if tq >= next_meas - 1e-9:
            next_meas += 0.1
            P = np.array(pts_attr.Get(), float)
            objs = {"src": src_frame(), "dst": dst_frame()}
            m = fluid.measure(P, geo, objs)
            ind = fluid.inside_cyl(P, *objs["dst"], geo["dst_cav"])
            sp = ~ind & ~fluid.inside_cyl(P, *objs["src"], geo["src_env"])
            low = sp & (P[:, 2] < 0.01)                # spilled and down on the floor (not the cup's own floor)
            row = {"t": round(tq, 2), "tilt": round(th, 1), "lip_z": round(float(lip[2]), 4),
                   "in_src": m["fluid.in_src"], "in_dst": m["fluid.in_dst"],
                   "spilled": m["fluid.spilled"], "total": m["fluid.total"],
                   "dst_shift": round(float(np.linalg.norm((objs["dst"][0] - dst_start)[:2])), 4),
                   "low": round(float(low.sum()) / len(P), 4),
                   # spilled on the floor past the receiver's centre (the side the stream flies to, +x)
                   "low_far": round(float((low & (P[:, 0] > xc_dst)).sum()) / len(P), 4),
                   # spilled outside the source and still above the floor + 1 cm (in the air, on the cup's rim)
                   "sp_air": round(float((sp & (P[:, 2] >= 0.01)).sum()) / len(P), 4),
                   "src_lag": src_lag()}
            series.append(row)
            if len(series) % 20 == 1:
                log(f"t {row['t']:5.1f} tilt {row['tilt']:5.1f} src {row['in_src']:.3f} dst {row['in_dst']:.3f} "
                    f"spill {row['spilled']:.3f} floor {row['low']:.3f} (far {row['low_far']:.3f}) cup moved "
                    f"{row['dst_shift'] * 100:.1f} cm lag {row['src_lag']} ({time.time() - t0:.0f} s wall)")
        if want_frame:
            next_frame += args.frame_every
            for _ in range(2):
                app.update()
            g = rgb.get_data()
            if g is not None and getattr(g, "size", 0):
                fn = cout / f"frame_{len(frames):04d}.png"
                Image.fromarray(np.asarray(g)[..., :3].astype(np.uint8)).save(fn)
                frames.append(fn.name)
    sim.stop()

    def at(t):
        return min(series, key=lambda r: abs(r["t"] - t))

    res = {"case": c, "src": args.src, "dst": args.dst, "geometry": dict(geom, clear=c["clear"], tilt_deg=c["tilt"]),
           "liquid": fmat, "phases": phases,
           "after_settle": at(phases["settle"]), "after_tilt": at(phases["tilt"]), "after_hold": at(phases["hold"]),
           "end": series[-1], "max_dst_shift_m": max(r["dst_shift"] for r in series),
           "first_flow_tilt_deg": next((r["tilt"] for r in series if r["in_dst"] >= 0.01), None),
           "first_out_tilt_deg": next((r["tilt"] for r in series if r["in_src"] <= 0.99), None),
           "frames": len(frames), "wall_s": round(time.time() - t0, 1)}
    (cout / "pour_test.json").write_text(json.dumps(res, indent=1))
    with open(cout / "series.csv", "w") as f:
        f.write(",".join(series[0]) + "\n")
        for r in series:
            f.write(",".join(str(v) for v in r.values()) + "\n")
    keys = ('after_settle', 'after_tilt', 'after_hold', 'end', 'max_dst_shift_m', 'first_flow_tilt_deg',
            'first_out_tilt_deg')
    log(f"RESULT {c['name']} {json.dumps({k: res[k] for k in keys})}")
    return res


summary = []
for c in CASES:
    r = run_case(c, out / c["name"])
    e = r["end"]
    summary.append({"name": c["name"], "tilt": c["tilt"], "lip_back": c["lip_back"], "clear": round(c["clear"], 4),
                    "lower": c["lower"], "lower_from": c["lower_from"], "pbd": c["pbd"], "in_dst": e["in_dst"],
                    "spilled": e["spilled"], "in_src": e["in_src"], "low_far": e["low_far"],
                    "max_dst_shift_m": r["max_dst_shift_m"], "first_out_tilt_deg": r["first_out_tilt_deg"]})
    if args.sweep:
        (out / "sweep.json").write_text(json.dumps(summary, indent=1))
app.close()
