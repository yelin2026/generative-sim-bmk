"""Isaac Sim test scenes of stage s1b_physics (verify + calibrate the physics parameters of one asset).

    tools/run_in_isaac.sh -m bmkgen.physics_tests <job.json>      # what s1b_physics runs (job / result paths are
                                                                  # container paths)

The job (written by s1b_physics on the host) lists, per asset, the s1 asset USD, the parameters with bounds and
the tests to run; the gripper rig comes from the robot card. Every test is one isolated, headless, physics-only scene
(new stage, CPU PhysX, PHYSICS_HZ, no rendering), so it is deterministic and takes a few seconds:
  settle      object dropped 1 cm onto a support: at rest after SETTLE_S, no jitter, no penetration
  incline     the support is tilted (by turning gravity) until the object slides: slide angle vs atan(static mu);
              rolling / tipping before sliding is reported (place_roll covers round objects)
  grasp_hold  G2 gripper (whole robot pinned, gravity off, arm at zero) closes on a grasp with the drive maxForce
              of the benchmark (rules.GRIPPER_FORCE_DEFAULT) with the object weightless (gravity is switched on
              once the jaws are shut), lift 10 cm (pedestal drops), hold 3 s, shake:
              a one-time sag into the grip (lift + 0.5 s) < PHYS_GRASP_SAG_MM, then slip < PHYS_GRASP_SLIP_MM and
              rotation < PHYS_GRASP_ROT_DEG from that settled pose
  carry       while held, a base-like acceleration of PHYS_CARRY_ACC (+-x, +-y, as a gravity change): no drop
  place_roll  released 3 cm above a flat and a 1 deg tilted support: displacement < PHYS_PLACE_ROLL_M in 2 s
  door_force  articulated: smallest handle force that opens the door to 60 deg within 3 s in PHYS_DOOR_FORCE_N; the
              closed door does not drift by itself (> PHYS_DOOR_DRIFT_DEG in 2 s) with the support tilted 1 deg
  push        wheeled container: breakaway force at the handle < PHYS_PUSH_MAX_N (and >= PHYS_PUSH_MIN_N), reaches
              0.5 m/s with that force budget, tilt < PHYS_PUSH_TIP_DEG
  warmup_hold articulated: free on a table, settle rules.PHYS_WARMUP_S + hold PHYS_WARMUP_HOLD_S: the handle joints
              stay within PHYS_WARMUP_JOINT_DEG and the body does not twist (microwave 32.7 deg incident, 200 Hz)
A failing test adjusts its responsible parameter inside its bounds (calibrate()) and is rerun together with every
test that depends on a changed parameter, at most job["max_rounds"] times.
Then (job["ranges"]) the tests in a["range_tests"] run at the lower and the upper corner of the parameter ranges
(range_corners); a failing corner is pulled halfway to the nominal values, at most rules.PHYS_RANGE_NARROW_ROUNDS
times, then fixed to the nominal values.
Rate: job["physics_hz"] (the project's genie physics_step; s1b passes it) replaces rules.PHYSICS_HZ; the asset's
solver settings (a["solver"], phys_ranges.author_solver) are authored in every test scene.

Regression (microwave incident, needs Isaac):
    tools/run_in_isaac.sh -m bmkgen.physics_tests --warmup <scene usd> --obj /World/Objects/Microwave --hz 200 \
        --vel-iters 1                                    # PhysX default: reproduces the incident on the wall counter
    tools/run_in_isaac.sh -m bmkgen.physics_tests --warmup <scene usd> --obj /World/Objects/Microwave --hz 200
                                                         # articulated solver class (rules.SOLVER_BY_CLASS)
    (--warmup <asset usd> without --obj: the asset alone on a flat table, like the s1b warmup_hold test)

The parameter authoring (author_params) and the calibration rule are plain pxr / python and are shared with the host
side (the physics.usda override layer) and the unit tests; everything Isaac is imported inside the functions.
Generalized from evaluate_sim_bmk kosmo/physics (grasp_test, g2_gripper_test, place_test, cart_test,
microwave_test).
"""
from __future__ import annotations

import json
import os
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import phys_ranges as PR
from . import rules

PHYSICS_HZ = rules.PHYSICS_HZ
DT = 1.0 / PHYSICS_HZ
TESTS = ("settle", "incline", "grasp_hold", "carry", "place_roll", "door_force", "push", "warmup_hold")


GPU_DYNAMICS = False                 # test scenes: CPU PhysX (deterministic); --gpu-dynamics for the regression


def set_rate(hz: float):
    """physics rate of every following test scene (the project's genie physics_step)"""
    global PHYSICS_HZ, DT
    PHYSICS_HZ, DT = float(hz), 1.0 / float(hz)
# parameters each test depends on (a change reruns the test); "hinge." matches every hinge parameter
TEST_PARAMS = {
    "settle": ("mass_kg", "restitution"),
    "incline": ("static_friction", "dynamic_friction"),
    "grasp_hold": ("static_friction", "dynamic_friction", "mass_kg"),
    "carry": ("static_friction", "dynamic_friction", "mass_kg"),
    "place_roll": ("restitution", "angular_damping", "static_friction", "dynamic_friction"),
    "door_force": ("hinge.",),
    "push": ("static_friction", "dynamic_friction", "mass_kg"),
    "warmup_hold": ("hinge.",),
}
DOOR_FORCES_N = (2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 40)
DOOR_OPEN_DEG = 60.0
DOOR_FORCE_TARGET_N = 8.0           # calibration aims the opening force here
MATERIAL_NAME = "bmkgen_s1b_material"


def depends(test: str, changed) -> bool:
    return any(c == p or (p.endswith(".") and c.startswith(p)) for c in changed for p in TEST_PARAMS.get(test, ()))


# ============================================================================ parameters -> USD (pxr only)
def find_joint(stage, root_path: str, name: str):
    """joint prim called `name` below root_path (asset joints keep their names through s0/s1)"""
    from pxr import Usd, UsdPhysics
    root = stage.GetPrimAtPath(root_path)
    for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if p.GetName() == name and p.IsA(UsdPhysics.Joint):
            return p
    return None


def _api(prim, schema: str):
    prim.AddAppliedSchema(schema)      # idempotent; the host pxr has no PhysxSchema plugin, so no typed API here


def author_params(stage, root_path: str, values: Dict[str, float], opts: Optional[dict] = None) -> List[str]:
    """write the parameter values as opinions on root_path (the asset root) in the stage's edit target.
    opts: articulated (no mass on the root), material (author a physics material: values not provided by the asset
    or changed by calibration), combine (physxMaterial frictionCombineMode, e.g. "min" for the wheeled-cart floor
    approximation). Returns what was written (for the log / tests)."""
    from pxr import Gf, Sdf, UsdPhysics, UsdShade
    opts = opts or {}
    root = stage.GetPrimAtPath(root_path)
    done = []
    if not opts.get("articulated") and "mass_kg" in values:
        ma = UsdPhysics.MassAPI.Apply(root)
        ma.CreateMassAttr().Set(float(values["mass_kg"]))
        done.append("mass")
        if opts.get("com") is not None:
            ma.CreateCenterOfMassAttr().Set(Gf.Vec3f(*[float(x) for x in opts["com"]]))
    if opts.get("material") and "static_friction" in values:
        mat = UsdShade.Material.Define(stage, root.GetPath().AppendChild(MATERIAL_NAME))
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        sf = float(values["static_friction"])
        pm.CreateStaticFrictionAttr().Set(sf)
        pm.CreateDynamicFrictionAttr().Set(float(min(values.get("dynamic_friction", sf), sf)))
        pm.CreateRestitutionAttr().Set(float(values.get("restitution", rules.RESTITUTION_DEFAULT)))
        if opts.get("combine"):
            _api(mat.GetPrim(), "PhysxMaterialAPI")
            mat.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set(opts["combine"])
        # stronger than descendants: an asset's own collider binding must not hide a value s1b estimated / calibrated
        UsdShade.MaterialBindingAPI.Apply(root).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
        done.append("material")
    if "angular_damping" in values and not opts.get("articulated"):
        _api(root, "PhysxRigidBodyAPI")
        root.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(float(values["angular_damping"]))
        done.append("angular_damping")
    for k, v in values.items():
        if not k.startswith("hinge."):
            continue
        _, jname, what = k.split(".")
        jp = find_joint(stage, root_path, jname)
        if jp is None:
            continue
        jp = stage.OverridePrim(jp.GetPath())
        _api(jp, "PhysxJointAxisAPI:angular")
        attr = "staticFrictionEffort" if what == "static_friction" else "dynamicFrictionEffort"
        jp.CreateAttribute(f"physxJointAxis:angular:{attr}", Sdf.ValueTypeNames.Float).Set(float(v))
        done.append(k)
    return done


# ============================================================================ calibration rule (pure)
def calibrate(test: str, res: dict, values: Dict[str, float], bounds: Dict[str, list]) -> Dict[str, float]:
    """parameter changes for one failing test (empty: nothing left to adjust inside the bounds)"""
    new: Dict[str, float] = {}

    def scale(name, f) -> bool:
        if name not in values or name not in bounds:
            return False
        lo, hi = bounds[name]
        v = float(values[name])
        nv = float(min(max(v * f, lo), hi))
        if abs(nv - v) <= 1e-4 * max(abs(v), 1e-3):
            return False
        new[name] = round(nv, 5)
        return True

    def friction(f) -> bool:
        if not scale("static_friction", f):
            return False
        if "dynamic_friction" in values:
            d = float(values["dynamic_friction"]) * new["static_friction"] / float(values["static_friction"])
            new["dynamic_friction"] = round(min(d, new["static_friction"]), 5)
        return True

    if test in ("grasp_hold", "carry"):
        if not friction(1.3):
            scale("mass_kg", 0.75)
    elif test == "place_roll":
        if res.get("bounced") and scale("restitution", 0.5):
            pass
        elif not scale("angular_damping", 3.0):
            friction(1.3)
    elif test == "door_force":
        hinges = [k for k in values if k.startswith("hinge.") and k.endswith(".static_friction")]
        F = res.get("open_force_n")
        if res.get("drift_fail") or res.get("too_light"):
            f = max(1.3, DOOR_FORCE_TARGET_N / F) if F else 1.3
        elif res.get("too_stiff"):
            f = min(0.7, DOOR_FORCE_TARGET_N / F) if F else 0.5
        else:
            f = 1.0
        for h in hinges:
            scale(h, f)
    elif test == "push":
        if res.get("too_stiff"):     # floor friction and mass both down (with an average combine the floor's own
            friction(0.6)              # friction bounds what the cart's friction alone can do)
            scale("mass_kg", 0.8)
        elif res.get("too_easy"):
            friction(1.5)
    # settle (collider / penetration) and incline (consistency of the authored friction) have no parameter to turn:
    # a failure goes to the review queue
    return new


# ============================================================================ Isaac helpers
_APP = None


def log(msg):
    print(f"[s1b] {msg}", flush=True)


def start_app():
    global _APP
    from isaacsim import SimulationApp
    app_cfg = {"headless": True, "renderer": "RayTracedLighting", "width": 64, "height": 64}
    if os.environ.get("BMKGEN_GPU", "").isdigit():      # one GPU of a shared multi-GPU host (s1b_remote picks it)
        g = int(os.environ["BMKGEN_GPU"])
        app_cfg.update(active_gpu=g, physics_gpu=g, multi_gpu=False)
    _APP = SimulationApp(app_cfg)
    return _APP


def _update(n=3):
    for _ in range(n):
        _APP.update()


def quat_mat(q):
    w, x, y, z = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def tilt_deg(q):
    return math.degrees(math.acos(max(-1.0, min(1.0, quat_mat(q)[2, 2]))))


class Scene:
    """one isolated test scene: fresh stage, z-up metres, physics scene with gravity -Z, CPU PhysX"""

    def __init__(self):
        import omni.usd
        from isaacsim.core.api import SimulationContext
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
        SimulationContext.clear_instance()
        uc = omni.usd.get_context()
        # a fresh, empty stage: on a loaded machine the previous stage may still be closing ("Stage opening or closing
        # already in progress": new_stage() fails and the next test built on top of the old stage, 4-GPU devbox load 160,
        # 2026-11-28), so retry until new_stage() succeeds and no /World is left
        for _ in range(300):
            if uc.new_stage() is not False:
                _update(3)
                if not uc.get_stage().GetPrimAtPath("/World").IsValid():
                    break
            _update(2)
        else:
            raise RuntimeError("could not open a fresh stage (previous stage still open / closing)")
        st = uc.get_stage()
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())
        sc = UsdPhysics.Scene.Define(st, "/World/PhysicsScene")
        sc.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        sc.CreateGravityMagnitudeAttr(9.81)
        px = PhysxSchema.PhysxSceneAPI.Apply(sc.GetPrim())
        px.CreateEnableGPUDynamicsAttr(bool(GPU_DYNAMICS))
        px.CreateBroadphaseTypeAttr("GPU" if GPU_DYNAMICS else "MBP")
        px.CreateEnableCCDAttr(True)
        self.stage, self.sim, self.t = st, None, 0.0

    def box(self, path, center, size, kinematic=False, mu=None):
        from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
        c = UsdGeom.Cube.Define(self.stage, path)
        c.CreateSizeAttr(1.0)
        c.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in center]))
        c.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in size]))
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        if kinematic:
            UsdPhysics.RigidBodyAPI.Apply(c.GetPrim()).CreateKinematicEnabledAttr(True)
        if mu is not None:       # support material (default: PhysX default material, like the scanned scene mesh)
            mat = UsdShade.Material.Define(self.stage, path + "_mat")
            pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            pm.CreateStaticFrictionAttr(float(mu[0]))
            pm.CreateDynamicFrictionAttr(float(mu[1]))
            pm.CreateRestitutionAttr(0.0)
            UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
        return path

    def add_asset(self, usd, path="/World/Obj", xyz=(0, 0, 0), R=None):
        from pxr import Gf, UsdGeom
        o = UsdGeom.Xform.Define(self.stage, path)
        o.GetPrim().GetReferences().AddReference(str(usd))
        set_xform(o.GetPrim(), xyz, R)
        _update(2)
        return path

    def start(self):
        from isaacsim.core.api import SimulationContext
        self.sim = SimulationContext(physics_dt=DT, rendering_dt=DT, stage_units_in_meters=1.0)
        self.sim.initialize_physics()
        self.sim.play()
        self.t = 0.0

    def step(self, n=1, fn=None):
        for _ in range(int(n)):
            if fn is not None:
                fn()
            for g in getattr(self, "guards", ()):     # per-step gripper rules (Dex1 empty close)
                g()
            self.sim.step(render=False)
            self.t += DT

    def gravity(self, g):
        import carb
        self.sim.physics_sim_view.set_gravity(carb.Float3(*[float(v) for v in g]))

    def stop(self):
        try:
            self.sim.stop()
        except Exception:
            pass


def set_xform(prim, xyz, R=None):
    from pxr import Gf, UsdGeom
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = R
    M[:3, 3] = xyz
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTransformOp(opSuffix="pose").Set(Gf.Matrix4d(M.T.tolist()))


def collision_points(stage, root, rel_to=None):
    """collision mesh / cube vertices below root (enabled colliders only), in the frame of rel_to (default world)"""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    T_rel = (UsdGeom.Xformable(stage.GetPrimAtPath(rel_to)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
             if rel_to else Gf.Matrix4d(1.0))
    pts = []
    for p in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Gprim):
            continue
        q, coll = p, False
        while q and q.IsValid():
            if q.HasAPI(UsdPhysics.CollisionAPI):
                en = q.GetAttribute("physics:collisionEnabled")
                coll = not (en and en.HasAuthoredValue() and not en.Get())
                break
            if str(q.GetPath()) == root:
                break
            q = q.GetParent()
        if not coll:
            continue
        M = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * T_rel
        if p.IsA(UsdGeom.Mesh):
            vs = p.GetAttribute("points").Get() or []
        elif p.IsA(UsdGeom.Cube):
            s = (p.GetAttribute("size").Get() or 2.0) / 2
            vs = [Gf.Vec3f(a, b, c) for a in (-s, s) for b in (-s, s) for c in (-s, s)]
        elif p.IsA(UsdGeom.Cylinder) or p.IsA(UsdGeom.Capsule) or p.IsA(UsdGeom.Sphere):   # 12-09 battery: guide-purpose
            r = float(p.GetAttribute("radius").Get() or 1.0)                                   # primitives have no default bound
            h = 0.0 if p.IsA(UsdGeom.Sphere) else float(p.GetAttribute("height").Get() or 2.0) / 2 + (r if p.IsA(UsdGeom.Capsule) else 0.0)
            if p.IsA(UsdGeom.Sphere):
                h = r
            ax = "XYZ".index(str(p.GetAttribute("axis").Get() or "Z")) if not p.IsA(UsdGeom.Sphere) else 2
            vs = []
            for k in range(16):
                c, sn = r * np.cos(k * np.pi / 8), r * np.sin(k * np.pi / 8)
                for z in (-h, 0.0, h):
                    v = [0.0, 0.0, 0.0]
                    v[ax], v[(ax + 1) % 3], v[(ax + 2) % 3] = z, c, sn
                    vs.append(Gf.Vec3f(*v))
        else:
            b = UsdGeom.Boundable(p).ComputeLocalBound(Usd.TimeCode.Default(), UsdGeom.Tokens.default_, UsdGeom.Tokens.guide).GetRange()
            if b.IsEmpty():
                continue
            lo, hi = b.GetMin(), b.GetMax()
            vs = [Gf.Vec3f(a, b_, c) for a in (lo[0], hi[0]) for b_ in (lo[1], hi[1]) for c in (lo[2], hi[2])]
        pts += [list(M.Transform(Gf.Vec3d(*v))) for v in vs]
    return np.asarray(pts, dtype=float).reshape(-1, 3)


def mesh_points(stage, root):
    """all mesh vertices (visual included) below root, world frame"""
    from pxr import Gf, Usd, UsdGeom
    pts = []
    for p in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Mesh):
            M = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            pts += [list(M.Transform(Gf.Vec3d(*v))) for v in (p.GetAttribute("points").Get() or [])]
    return np.asarray(pts, dtype=float).reshape(-1, 3)


class Body:
    """the asset's moving root: a rigid body view, or the articulation (pose of its root link)"""

    def __init__(self, stage, path):
        from pxr import Usd, UsdPhysics
        self.art_path = None
        for p in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
            if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                self.art_path = str(p.GetPath())
                break
        self.path = self.art_path or path

    def no_sleep(self, stage):
        from pxr import PhysxSchema, Usd, UsdPhysics
        prim = stage.GetPrimAtPath(self.path)
        if self.art_path:
            PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateSleepThresholdAttr(0.0)
            for p in Usd.PrimRange(prim):
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateSleepThresholdAttr(0.0)
        else:
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.0)

    def init(self):
        if self.art_path:
            from isaacsim.core.prims import SingleArticulation
            self.v = SingleArticulation(self.art_path)
        else:
            from isaacsim.core.prims import RigidPrim
            self.v = RigidPrim(self.path)
        self.v.initialize()

    def pose(self):
        if self.art_path:
            p, q = self.v.get_world_pose()
        else:
            p, q = self.v.get_world_poses()
        return np.asarray(p, dtype=float).reshape(3), np.asarray(q, dtype=float).reshape(4)

    def vel(self):
        if self.art_path:
            return np.asarray(self.v.get_linear_velocity(), float).reshape(3), np.asarray(self.v.get_angular_velocity(), float).reshape(3)
        v = np.asarray(self.v.get_velocities(), float).reshape(6)
        return v[:3], v[3:]

    def set_pose(self, p, q):
        if self.art_path:
            self.v.set_world_pose(np.asarray(p, float), np.asarray(q, float))
            self.v.set_linear_velocity(np.zeros(3))
            self.v.set_angular_velocity(np.zeros(3))
        else:
            self.v.set_world_poses(positions=np.asarray([p], float), orientations=np.asarray([q], float))
            self.v.set_velocities(np.zeros((1, 6)))

    def wrench(self, force, at, torque=(0, 0, 0)):
        """rigid body only: force (world) applied at world point `at` plus a pure torque"""
        p, _ = self.pose()
        tau = np.cross(np.asarray(at) - p, force) + np.asarray(torque, float)
        self.v.apply_forces_and_torques_at_pos(forces=np.asarray([force], float), torques=np.asarray([tau], float),
                                               positions=np.asarray([p], float), is_global=True)


def _object_scene(a, values, support="table", support_mu=None, drop=0.01, xy=(0.0, 0.0)):
    """scene with the asset (as delivered orientation) standing `drop` above a support; returns scene, body, info"""
    sc = Scene()
    floor = support == "floor"
    top = 0.0 if floor else 0.5
    if floor:
        sc.box("/World/Support", (0, 0, -0.05), (20, 20, 0.1), mu=support_mu)
    else:
        w = max(1.0, 3 * max(a["size_m"][:2]))
        sc.box("/World/Support", (0, 0, top - 0.025), (w, w, 0.05), mu=support_mu)
    sc.add_asset(a["usd"], "/World/Obj", (xy[0], xy[1], 0.0))
    author_params(sc.stage, "/World/Obj", values, a.get("author"))
    if a.get("solver"):
        PR.author_solver(sc.stage, "/World/Obj", a["solver"])
    body = Body(sc.stage, "/World/Obj")
    pts = collision_points(sc.stage, "/World/Obj")
    zmin = float(pts[:, 2].min()) if len(pts) else -a.get("bottom_offset_m", 0.0)
    set_xform(sc.stage.GetPrimAtPath("/World/Obj"), (xy[0], xy[1], top - zmin + drop))
    body.no_sleep(sc.stage)
    _update(2)
    local = collision_points(sc.stage, "/World/Obj", rel_to=body.path)
    return sc, body, {"top": top, "local_pts": local}


def _bottom(body, local):
    p, q = body.pose()
    return float(((quat_mat(q) @ local.T).T + p)[:, 2].min()) if len(local) else p[2]


# ---------------------------------------------------------------------------- settle
def test_settle(a, values):
    support = "floor" if a.get("wheeled") or a["size_m"][2] > 0.6 else "table"
    sc, body, info = _object_scene(a, values, support, drop=0.01)
    sc.start()
    body.init()
    trace = []
    sc.step(int(rules.SETTLE_S / DT), lambda: trace.append(body.pose()[0]))
    v, w = body.vel()
    tail = np.asarray(trace[-int(0.5 / DT):])
    jitter = float(np.linalg.norm(tail.std(0)) * 1000)
    pen = float((info["top"] - _bottom(body, info["local_pts"])) * 1000)
    _, q = body.pose()
    r = {"speed_end": round(float(np.linalg.norm(v)), 4), "ang_speed_end": round(float(np.linalg.norm(w)), 4),
         "jitter_mm": round(jitter, 2), "penetration_mm": round(pen, 2), "tilt_deg": round(tilt_deg(q), 2),
         "support": support}
    r["pass"] = bool(r["speed_end"] < 0.02 and r["ang_speed_end"] < 0.2 and jitter < 1.0 and pen < rules.PEN_MM)
    sc.stop()
    return r


# ---------------------------------------------------------------------------- incline
def test_incline(a, values):
    mu_s = float(values.get("static_friction", 0.5))
    mu_d = float(values.get("dynamic_friction", mu_s))
    support = "floor" if a.get("wheeled") or a["size_m"][2] > 0.6 else "table"
    # support material = the object's own pair, so every combine mode gives the object's coefficient
    sc, body, info = _object_scene(a, values, support, support_mu=(mu_s, mu_d), drop=0.002)
    sc.start()
    body.init()
    sc.step(int(0.5 / DT))
    p0, q0 = body.pose()
    R0 = quat_mat(q0)
    rate, amax = 3.0, 45.0       # deg/s, max tilt
    ev = None
    ang = 0.0
    while ang < amax:
        ang += rate * DT
        th = math.radians(ang)
        sc.gravity((9.81 * math.sin(th), 0.0, -9.81 * math.cos(th)))
        sc.step(1)
        p, q = body.pose()
        disp = float(np.linalg.norm(p - p0))
        if disp > 0.01:
            rd = rot_deg(quat_mat(q) @ R0.T)
            ev = {"angle_deg": round(ang, 2), "rot_deg": round(rd, 1), "mode": "roll_or_tip" if rd > 8.0 else "slide"}
            break
    expected = math.degrees(math.atan(mu_s))
    r = {"mu_static": mu_s, "expected_deg": round(expected, 2), "event": ev}
    if ev is None:
        r["pass"] = bool(expected >= amax - 2)
        r["note"] = f"no motion up to {amax} deg"
    elif ev["mode"] == "slide":
        mu_eff = math.tan(math.radians(ev["angle_deg"]))
        r["mu_effective"] = round(mu_eff, 3)
        # PhysX: once the body creeps it slides at about the dynamic coefficient -> accept [mu_d, mu_s] +- tolerance
        tol = rules.PHYS_INCLINE_MU_TOL
        r["mu_dynamic"] = mu_d
        r["pass"] = bool(min(mu_d, mu_s) * (1 - tol) - 0.02 <= mu_eff <= mu_s * (1 + tol) + 0.02)
    else:
        r["pass"] = True
        r["note"] = "rolls / tips before it slides (friction not observable; see place_roll)"
    sc.stop()
    return r


# ---------------------------------------------------------------------------- place_roll
def test_place_roll(a, values):
    cases = {}
    for name, tilt in (("flat", 0.0), ("tilt1", 1.0)):
        sc, body, info = _object_scene(a, values, "table", drop=0.03)
        sc.start()
        body.init()
        th = math.radians(tilt)
        sc.gravity((9.81 * math.sin(th), 0.0, -9.81 * math.cos(th)))
        p0, _ = body.pose()
        zs = []
        sc.step(int(2.0 / DT), lambda: zs.append(body.pose()[0][2]))
        p, _ = body.pose()
        zs = np.asarray(zs)
        i_land = int(np.argmin(zs[: int(0.5 / DT)]))            # first contact ~ lowest point of the drop
        bounce = float((zs[i_land:].max() - zs[i_land]) * 1000)
        disp = float(np.linalg.norm((p - p0)[:2]))
        cases[name] = {"disp_cm": round(disp * 100, 2), "bounce_mm": round(bounce, 1),
                       "pass": bool(disp < rules.PHYS_PLACE_ROLL_M)}
        sc.stop()
    return {"cases": cases, "bounced": any(c["bounce_mm"] > 5 for c in cases.values()),
            "pass": all(c["pass"] for c in cases.values())}


# ---------------------------------------------------------------------------- door_force
def test_door_force(a, values):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    sc, body, info = _object_scene(a, values, "table", drop=0.002)
    st = sc.stage
    out = {"joints": {}}
    doors = [j for j in a["joints"] if j.get("handle_prim") and j["kind"] == "revolute"]
    root_name = doors[0]["handle_prim"].split("/")[1]
    geo = {}
    for j in doors:
        jp = find_joint(st, "/World/Obj", j["name"])
        rj = UsdPhysics.RevoluteJoint(jp)
        b0, b1 = str(rj.GetBody0Rel().GetTargets()[0]), str(rj.GetBody1Rel().GetTargets()[0])
        T0 = np.array(UsdGeom.Xformable(st.GetPrimAtPath(b0)).ComputeLocalToWorldTransform(0)).T
        T1 = np.array(UsdGeom.Xformable(st.GetPrimAtPath(b1)).ComputeLocalToWorldTransform(0)).T
        r0 = rj.GetLocalRot0Attr().Get()
        Rj = quat_mat([r0.GetReal(), *r0.GetImaginary()])
        ax = {"X": 0, "Y": 1, "Z": 2}[rj.GetAxisAttr().Get() or "X"]   # unauthored axis = X (USD default; BEHAVIOR fridges)
        piv_w = T0[:3, :3] @ np.array(rj.GetLocalPos0Attr().Get(), float) + T0[:3, 3]
        axis_w = T0[:3, :3] @ Rj[:, ax]
        hpath = "/World/Obj" + j["handle_prim"][len("/" + root_name):]
        hp = collision_points(st, hpath)
        if not len(hp):
            hp = mesh_points(st, hpath)
        if not len(hp):             # no geometry at the handle path: report the joint, test the others
            out["joints"][j["name"]] = {"pass": False, "error": f"no handle geometry at {hpath}", "open_force_n": None,
                                        "too_light": False, "too_stiff": False, "drift_fail": False}
            continue
        h_w = (hp.min(0) + hp.max(0)) / 2
        h_local = np.linalg.inv(T1) @ np.r_[h_w, 1.0]
        lever = float(np.linalg.norm(np.cross(axis_w, h_w - piv_w)))
        attrs = {n: jp.GetAttribute(f"physxJointAxis:angular:{n}").Get() for n in ("staticFrictionEffort", "dynamicFrictionEffort")}
        geo[j["name"]] = dict(b0=b0, b1=b1, piv_b0=np.linalg.inv(T0) @ np.r_[piv_w, 1.0], axis_b0=Rj[:, ax],
                              h_local=h_local[:3], lever=lever, hi=float(j["hi"]), attrs=attrs)
    sc.start()
    body.init()
    from isaacsim.core.prims import RigidPrim
    views = {}
    for n, g in geo.items():
        views[n] = RigidPrim(g["b1"])
        views[n].initialize()
    art = body.v
    sc.step(int(0.5 / DT))
    cab_p0, cab_q0 = body.pose()

    def T_of(path_view):
        p, q = path_view.get_world_poses()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = quat_mat(np.asarray(q).reshape(4)), np.asarray(p).reshape(3)
        return T

    def cab_T():
        p, q = body.pose()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = quat_mat(q), p
        return T

    # body0 of the door joint is the cabinet = articulation root link (pose from the articulation)
    for n, g in geo.items():
        idx = art.get_dof_index(n)

        def angle():
            return math.degrees(float(art.get_joint_positions()[idx]))

        def reset():
            body.set_pose(cab_p0, cab_q0)
            qj = np.zeros_like(art.get_joint_positions())
            art.set_joint_positions(qj)
            art.set_joint_velocities(np.zeros_like(qj))
            sc.gravity((0, 0, -9.81))
            sc.step(int(0.3 / DT))

        def open_dir(sign=1.0):
            Tc = cab_T()
            piv = (Tc @ g["piv_b0"])[:3]
            axis = Tc[:3, :3] @ g["axis_b0"]
            h = (T_of(views[n]) @ np.r_[g["h_local"], 1.0])[:3]
            t = np.cross(axis, h - piv) * sign
            return t / max(np.linalg.norm(t), 1e-9), h

        def pull(F, sign, max_s=3.0, target=DOOR_OPEN_DEG):
            reset()
            slide = 0.0
            for i in range(int(max_s / DT)):
                d, h = open_dir(sign)
                views[n].apply_forces_and_torques_at_pos(forces=np.asarray([d * F]), positions=np.asarray([h]), is_global=True)
                sc.step(1)
                slide = max(slide, float(np.linalg.norm((body.pose()[0] - cab_p0)[:2])))
                if angle() >= target:
                    return (i + 1) * DT, slide
            return None, slide

        # sign check with the largest force: the door must open (joint coordinate grows)
        sign = 1.0
        t_max_f, _ = pull(DOOR_FORCES_N[-1], sign, 1.5)
        if t_max_f is None:
            sign = -1.0
            t2, _ = pull(DOOR_FORCES_N[-1], sign, 1.5)
            sign = sign if t2 is not None else 1.0
        F_open, t_open, slide = None, None, 0.0
        for F in DOOR_FORCES_N:
            t60, sl = pull(float(F), sign)
            if t60 is not None:
                F_open, t_open, slide = float(F), t60, sl
                break
        # self drift: closed door, support tilted 1 deg towards the opening direction (gravity turned), 2 s
        reset()
        d, _ = open_dir(sign)
        dh = d - np.array([0, 0, 1.0]) * d[2]
        dh /= max(np.linalg.norm(dh), 1e-9)
        th = math.radians(1.0)
        sc.gravity(9.81 * (math.sin(th) * dh - math.cos(th) * np.array([0, 0, 1.0])))
        a0 = angle()
        sc.step(int(2.0 / DT))
        drift = abs(angle() - a0)
        sc.gravity((0, 0, -9.81))
        lo_F, hi_F = rules.PHYS_DOOR_FORCE_N
        r = {"lever_m": round(g["lever"], 3), "hinge_attrs": g["attrs"], "open_force_n": F_open,
             "t_to_60deg_s": round(t_open, 2) if t_open else None, "drift_deg": round(drift, 3),
             "cabinet_slide_mm": round(slide * 1000, 1), "sign": sign,
             "breakaway_theory_n": round(float(values.get(f"hinge.{n}.static_friction", g["attrs"]["staticFrictionEffort"] or 0)) / g["lever"], 2)}
        r["too_light"] = bool(F_open is not None and F_open < lo_F)
        r["too_stiff"] = bool(F_open is None or F_open > hi_F)
        r["drift_fail"] = bool(drift > rules.PHYS_DOOR_DRIFT_DEG)
        r["pass"] = bool(not (r["too_light"] or r["too_stiff"] or r["drift_fail"]) and slide < 0.01)
        out["joints"][n] = r
    sc.stop()
    js = list(out["joints"].values())
    out["pass"] = all(r["pass"] for r in js)
    for k in ("too_light", "too_stiff", "drift_fail"):
        out[k] = any(r[k] for r in js)
    out["open_force_n"] = js[0]["open_force_n"] if js else None
    return out


# ---------------------------------------------------------------------------- warmup_hold
def test_warmup_hold(a, values):
    """articulated asset free on a table at the project rate: settle + hold, the handle joints must not move (the
    microwave door swung to 32.7 deg in genie's 0.5 s warm-up at 200 Hz with PhysX's default 1 velocity iteration)"""
    sc, body, info = _object_scene(a, values, "table", drop=0.002)
    return _warmup_measure(sc, body, a)


def _warmup_measure(sc, body, a):
    sc.start()
    body.init()
    if not body.art_path:
        sc.stop()
        return {"pass": True, "note": "not an articulation"}
    art = body.v
    names = list(art.dof_names)
    watch = [j["name"] for j in a.get("joints") or [] if j.get("handle_prim") and j["name"] in names] or names
    q0 = np.asarray(art.get_joint_positions(), float).reshape(-1)
    _, quat0 = body.pose()
    R0 = quat_mat(quat0)
    dq = np.zeros_like(q0)
    rot = 0.0
    t_warm = None
    n = int((rules.PHYS_WARMUP_S + rules.PHYS_WARMUP_HOLD_S) / DT)
    for i in range(n):
        sc.step(1)
        q = np.asarray(art.get_joint_positions(), float).reshape(-1)
        dq = np.maximum(dq, np.abs(q - q0))
        _, qq = body.pose()
        rot = max(rot, rot_deg(quat_mat(qq) @ R0.T))
        if t_warm is None and (i + 1) * DT >= rules.PHYS_WARMUP_S:
            t_warm = {nm: round(math.degrees(float(dq[k])), 3) for k, nm in enumerate(names)}
    deg = {nm: round(math.degrees(float(dq[k])), 3) for k, nm in enumerate(names)}
    r = {"hz": PHYSICS_HZ, "joints_max_deg": deg, "after_warmup_deg": t_warm, "watched": watch,
         "body_rot_deg": round(rot, 2), "solver": a.get("solver")}
    r["pass"] = bool(all(deg[w] <= rules.PHYS_WARMUP_JOINT_DEG for w in watch) and rot <= rules.TILT_DEG)
    sc.stop()
    return r


def warmup_regression(usd: str, hz: float, solver: Optional[dict], joints: Optional[list] = None,
                      obj: Optional[str] = None) -> dict:
    """one warm-up hold of an articulated asset (no calibration): the microwave incident regression.
    obj = None: the asset alone on a table. obj = prim path inside `usd`: `usd` is a whole scene (e.g. the genie
    background, where the microwave stands free on the wall counter: the incident's condition); every other dynamic
    object of the scene is deactivated, the solver settings go on obj, the scene's own physics scene is replaced."""
    set_rate(hz)
    a = {"asset_id": Path(usd).stem, "usd": usd, "size_m": [0.5, 0.5, 0.3], "joints": joints or [],
         "author": {"articulated": True}, "solver": solver}
    if not obj:
        return test_warmup_hold(a, {})
    from pxr import Sdf, Usd, UsdPhysics
    sc = Scene()
    st = sc.stage
    bg = "/World/Bg"
    sc.add_asset(usd, bg)
    target = bg + obj[len("/World"):] if obj.startswith("/World/") else bg + obj
    off = []
    for p in list(Usd.PrimRange(st.GetPrimAtPath(bg))):
        if not p.IsValid():
            continue
        if p.IsA(UsdPhysics.Scene):
            p.SetActive(False)
            off.append(str(p.GetPath()))
        elif p.HasAPI(UsdPhysics.RigidBodyAPI) and not str(p.GetPath()).startswith(target):
            q = p                                  # deactivate the whole object (its top prim below Objects)
            while q.GetParent() and q.GetParent().GetName() != "Objects" and str(q.GetParent().GetPath()) != bg:
                q = q.GetParent()
            if q.IsActive():
                q.SetActive(False)
                off.append(str(q.GetPath()))
    _update(2)
    if solver:
        PR.author_solver(st, target, solver)
    body = Body(st, target)
    body.no_sleep(st)
    r = _warmup_measure(sc, body, a)
    r["scene"], r["object"], r["deactivated"] = usd, target, off
    return r


# ---------------------------------------------------------------------------- push
def test_push(a, values):
    sc, body, info = _object_scene(a, values, "floor", drop=0.003)
    st = sc.stage
    pts = mesh_points(st, "/World/Obj")
    if not len(pts):
        pts = collision_points(st, "/World/Obj")
    lo, hi = pts.min(0), pts.max(0)
    k = 0 if (hi - lo)[0] >= (hi - lo)[1] else 1          # long horizontal axis
    top = pts[pts[:, 2] > hi[2] - 0.1 * (hi[2] - lo[2])]
    c = (lo + hi) / 2
    side = 1.0 if top[:, k].mean() >= c[k] else -1.0       # the handle end is the end with more top-band geometry
    h_w = c.copy()
    h_w[k] = top[:, k].max() if side > 0 else top[:, k].min()
    h_w[2] = float(top[:, 2].mean())
    fwd_w = np.zeros(3)
    fwd_w[k] = -side
    sc.start()
    body.init()
    sc.step(int(1.0 / DT))
    p0, q0 = body.pose()
    R0 = quat_mat(q0)
    # handle point / forward axis in the body frame (the body is at its rest pose; the scene placed it at h_w's frame)
    T_obj0 = np.eye(4)
    T_obj0[:3, :3], T_obj0[:3, 3] = R0, p0
    h_loc = R0.T @ (h_w - p0)
    f_loc = R0.T @ fwd_w
    lat_loc = np.cross([0, 0, 1.0], f_loc)
    yaw0 = math.atan2((R0 @ f_loc)[1], (R0 @ f_loc)[0])
    st_ = {"F": 0.0, "lat_max": 0.0, "tilt_max": 0.0}

    def frame():
        p, q = body.pose()
        R = quat_mat(q)
        return p, q, R, R @ f_loc, R @ lat_loc, (R @ h_loc) + p

    def stabilizer(p, R, f, lat):
        """two hands on the bar: keep the line and the heading (spring-damper), report the corrective force"""
        v, w = body.vel()
        lat_err = float((p - p0) @ (R0 @ lat_loc))
        yaw = math.atan2(f[1], f[0])
        dyaw = (yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi
        F_lat = (-600.0 * lat_err - 80.0 * float(v @ lat)) * lat
        F_lat[2] = 0.0
        tau = np.array([0.0, 0.0, -300.0 * dyaw - 40.0 * float(w[2])])
        st_["lat_max"] = max(st_["lat_max"], float(np.linalg.norm(F_lat)))
        return F_lat, tau

    def push_step():
        p, q, R, f, lat, h = frame()
        fh = f - np.array([0, 0, 1.0]) * f[2]
        fh /= max(np.linalg.norm(fh), 1e-9)
        F_lat, tau = stabilizer(p, R, fh, lat)
        body.wrench(fh * st_["F"], h, tau)
        body.wrench(F_lat, p)
        st_["tilt_max"] = max(st_["tilt_max"], tilt_deg(q))

    # breakaway: ramp 10 N/s up to the limit until the cart has moved 2 cm
    F_move = None
    Fmax = float(rules.PHYS_PUSH_MAX_N)
    while st_["F"] <= Fmax:
        st_["F"] += 10.0 * DT
        sc.step(1, push_step)
        if float(np.linalg.norm((body.pose()[0] - p0)[:2])) > 0.02:
            F_move = round(st_["F"], 2)
            break
    v_max, F_used = 0.0, 0.0
    if F_move is not None:
        # speed phase: force (<= limit) that brings it to 0.5 m/s, 3 s
        for _ in range(int(3.0 / DT)):
            v, _w = body.vel()
            vf = float(v @ (frame()[3]))
            st_["F"] = float(np.clip(F_move + 40.0 * (0.5 - vf), 0.0, Fmax))
            F_used = max(F_used, st_["F"])
            sc.step(1, push_step)
            v_max = max(v_max, vf)
    lo_F = float(rules.PHYS_PUSH_MIN_N)
    r = {"handle_height_m": round(float(h_w[2] - 0.0), 3), "breakaway_n": F_move, "v_max": round(v_max, 3),
         "max_force_n": round(F_used, 1), "tilt_max_deg": round(st_["tilt_max"], 2),
         "lateral_hand_force_max_n": round(st_["lat_max"], 1), "mass_kg": values.get("mass_kg")}
    r["too_stiff"] = bool(F_move is None or v_max < 0.45)
    r["too_easy"] = bool(F_move is not None and F_move < lo_F)
    r["tipped"] = bool(st_["tilt_max"] > rules.PHYS_PUSH_TIP_DEG)
    r["pass"] = not (r["too_stiff"] or r["too_easy"] or r["tipped"])
    sc.stop()
    return r


# ---------------------------------------------------------------------------- gripper rig + grasp tests
_RIG_CACHE: dict = {}


def _robot(sc, rig, R_des, p_des):
    """whole robot pinned to the world, gravity off, placed so the gripper centre frame is (R_des, p_des)"""
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
    st = sc.stage
    R = "/World/Robot"
    g = UsdGeom.Xform.Define(st, R)
    g.GetPrim().GetReferences().AddReference(rig["usd"])
    if rig.get("physics_layer"):          # robot physics opinions the robot USD lacks (Dex1: mimic, pads), strongest
        from .kin import resolve
        st.GetSessionLayer().subLayerPaths.append(resolve(rig["physics_layer"]))
    if rig.get("articulation"):           # robot solver settings of its own runner (G1: sonic.configure_usd 8 / 4, no self collision)
        from pxr import PhysxSchema
        ar = rig["articulation"]
        api = PhysxSchema.PhysxArticulationAPI.Apply(st.GetPrimAtPath(f"{R}/{ar['root']}"))
        api.CreateSolverPositionIterationCountAttr().Set(int(ar["iters"][0]))
        api.CreateSolverVelocityIterationCountAttr().Set(int(ar["iters"][1]))
        api.CreateEnabledSelfCollisionsAttr().Set(bool(ar.get("self_collision", False)))
    _update(3)

    def centre_T():
        """gripper centre frame in the world: the centre link (G2) or base link x rig centre_offset (Dex1: TCP 0.12 m
        along the fingers from the hand base link, no prim there)"""
        if rig.get("center_offset") is not None:
            T_b = np.array(UsdGeom.Xformable(st.GetPrimAtPath(f"{R}/{rig['base_link']}")).ComputeLocalToWorldTransform(0)).T
            return T_b @ np.asarray(rig["center_offset"], float).reshape(4, 4)
        return np.array(UsdGeom.Xformable(st.GetPrimAtPath(f"{R}/{rig['center_link']}")).ComputeLocalToWorldTransform(0)).T
    T_des = np.eye(4)
    T_des[:3, :3], T_des[:3, 3] = R_des, p_des
    M = np.eye(4)
    for _ in range(2):   # the referenced robot root may carry its own transform: correct with the measured frame
        set_xform(g.GetPrim(), M[:3, 3], M[:3, :3])
        _update(1)
        Tc = centre_T()
        M = T_des @ np.linalg.inv(Tc) @ M
    set_xform(g.GetPrim(), M[:3, 3], M[:3, :3])
    _update(2)
    for p in Usd.PrimRange(st.GetPrimAtPath(R)):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
    base = st.GetPrimAtPath(f"{R}/{rig['robot_base_link']}")
    Tb = UsdGeom.Xformable(base).ComputeLocalToWorldTransform(0)
    fj = UsdPhysics.FixedJoint.Define(st, "/World/RobotPin")
    fj.CreateBody1Rel().SetTargets([base.GetPath()])
    fj.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in Tb.ExtractTranslation()]))
    qb = Tb.ExtractRotationQuat()
    fj.CreateLocalRot0Attr(Gf.Quatf(float(qb.GetReal()), *[float(v) for v in qb.GetImaginary()]))
    fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    fj.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    for k, jn in enumerate(rig.get("drive_joints") or [rig["drive_joint"]]):   # Dex1: both fingers (no mimic in the USD)
        drv = st.GetPrimAtPath(f"{R}/joints/{jn}")
        if not drv.IsValid():
            drv = find_joint(st, R, jn)
        lo = drv.GetAttribute("physics:lowerLimit").Get()
        if drv.GetTypeName() == "PhysicsPrismaticJoint":       # metres; open at the lower limit (Dex1, run_episode --grip-open)
            drv.GetAttribute("drive:linear:physics:maxForce").Set(float(rig["drive_max_force"]))
            hi = drv.GetAttribute("physics:upperLimit").Get()
            if k == 0:
                rig.setdefault("q_open", float(lo))
                rig.setdefault("q_closed", min(float(hi), float(rig.get("q_closed_max", hi))))
        else:
            drv.GetAttribute("drive:angular:physics:maxForce").Set(float(rig["drive_max_force"]))
            if k == 0:
                rig.setdefault("q_closed", math.radians(float(lo)) if lo is not None else -0.91)
    rig.setdefault("q_open", 0.0)
    T_gb = np.array(UsdGeom.Xformable(st.GetPrimAtPath(f"{R}/{rig['base_link']}")).ComputeLocalToWorldTransform(0)).T
    Tc = centre_T()
    pads = {k: collision_points(st, f"{R}/{n}", rel_to=f"{R}/{n}") for k, n in enumerate(rig["pad_links"])}
    return R, np.linalg.inv(T_gb) @ Tc, pads


class _Gripper:
    def __init__(self, sc, rig, R, T_cen_in_gb, pads):
        from isaacsim.core.prims import RigidPrim, SingleArticulation
        from isaacsim.core.utils.types import ArticulationAction
        self.AA = ArticulationAction
        self.robot = SingleArticulation(R)
        self.robot.initialize()
        # driven joints + joints coupled to them (Dex1 finger 2: PhysX mimic of finger 1, q2 = q1): all start at the
        # open position and get the same target, a coupled joint left at 0 is snapped 2 cm by the mimic -> PhysX blow-up
        self.jds = [self.robot.get_dof_index(j) for j in (rig.get("drive_joints") or [rig["drive_joint"]]) + list(rig.get("mimic_joints") or [])]
        self.jd = self.jds[0]
        self.gb = RigidPrim(f"{R}/{rig['base_link']}")
        self.gb.initialize()
        self.padv = {k: RigidPrim(f"{R}/{n}") for k, n in enumerate(rig["pad_links"])}
        for v in self.padv.values():
            v.initialize()
        self.T_cen_in_gb, self.pads = T_cen_in_gb, pads
        # empty-close guard (Dex1, the G1 runner's rule): the target stays the joint's other limit (full clamp force on
        # thin parts), but once finger 1 is past the pads' meeting point (nothing in the hand) it is pulled back there
        self.ec = rig.get("empty_close_q")
        self.ec_hyst = float(rig.get("empty_close_hyst", 0.001))
        # finger speed limit (run_episode FINGER_V): the target ramps at this rate; without it 60 N on the light Dex1
        # fingers crosses the 1 mm guard band in one 5 ms step and hits the 0.05 limit (sub-test T6: blow-up)
        self.fv = rig.get("finger_v")
        self.cmd, self.ec_on, self.cur = None, False, None
        if self.ec is not None or self.fv:
            sc.guards = list(getattr(sc, "guards", [])) + [self.guard]
        q0 = np.zeros_like(self.robot.get_joint_positions())
        q0[self.jds] = float(rig.get("q_open", 0.0))
        self.robot.set_joint_positions(q0)
        self.target = q0.copy()
        self.robot.apply_action(self.AA(joint_positions=self.target))

    def set_finger(self, q):
        self.cmd, self.ec_on = float(q), False
        if self.cur is None:
            self.cur = float(self.target[self.jd])
        if not self.fv:
            self.target[self.jds] = q
            self.robot.apply_action(self.AA(joint_positions=self.target))

    def guard(self):
        if self.cmd is None:
            return
        want = self.cmd
        if self.ec is not None and self.cmd > self.ec:
            q = self.q()
            self.ec_on = (q > self.ec - self.ec_hyst) if self.ec_on else (q > self.ec + self.ec_hyst)
            if self.ec_on:
                want = self.ec
        if self.fv:                        # ramp the commanded target towards `want`
            step = float(self.fv) * DT
            self.cur = float(np.clip(want, self.cur - step, self.cur + step))
            want = self.cur
        if abs(float(self.target[self.jd]) - want) > 1e-9:
            self.target[self.jds] = want
            self.robot.apply_action(self.AA(joint_positions=self.target))

    def q(self):
        return float(self.robot.get_joint_positions()[self.jd])

    def centre(self):
        p, q = self.gb.get_world_poses()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = quat_mat(np.asarray(q).reshape(4)), np.asarray(p).reshape(3)
        T = T @ self.T_cen_in_gb
        return T[:3, :3], T[:3, 3]

    def pad_state(self):
        Rc, pc = self.centre()
        out = {}
        for k, v in self.padv.items():
            p, q = v.get_world_poses()
            w = (quat_mat(np.asarray(q).reshape(4)) @ self.pads[k].T).T + np.asarray(p).reshape(3)
            loc = (w - pc) @ Rc
            ay = np.abs(loc[:, 1])
            inner = ay.min()
            face = loc[(ay < inner + 0.0015)]
            out[k] = dict(inner=float(inner), z0=float(face[:, 2].min()), z1=float(face[:, 2].max()), tip=float(loc[:, 2].max()))
        return out


def rig_table(rig):
    """air close once per process: jaw gap and pad face position along the fingers vs drive joint angle"""
    if "table" in _RIG_CACHE:
        return _RIG_CACHE["table"]
    sc = Scene()
    R, Tcg, pads = _robot(sc, rig, np.eye(3), np.array([0.0, 0.0, 1.0]))
    sc.start()
    gr = _Gripper(sc, rig, R, Tcg, pads)
    sc.step(int(0.5 / DT))
    rows = []
    q_air = min(rig["q_closed"], rig["empty_close_q"]) if rig.get("empty_close_q") is not None else rig["q_closed"]
    for qd in np.linspace(float(rig.get("q_open", 0.0)), q_air, 12):     # air close: up to the pads' meeting point
        gr.set_finger(float(qd))
        sc.step(int(0.25 / DT))
        ps = gr.pad_state()
        rows.append(dict(q=gr.q(), gap=ps[0]["inner"] + ps[1]["inner"], z0=ps[0]["z0"], z1=ps[0]["z1"], tip=ps[0]["tip"]))
    sc.stop()
    _RIG_CACHE["table"] = rows
    log(f"rig: gap {rows[0]['gap'] * 1000:.1f} mm open .. {rows[-1]['gap'] * 1000:.1f} mm closed (q {rig['q_closed']:.3f}); "
        f"pad z {rows[0]['z0'] * 1000:.0f}-{rows[0]['z1'] * 1000:.0f} mm open")
    return rows


def _interp_rig(rows, width):
    gaps = np.array([r["gap"] for r in rows])
    o = np.argsort(gaps)
    f = lambda key: float(np.interp(width, gaps[o], np.array([r[key] for r in rows])[o]))  # noqa: E731
    return f("q"), f("z0"), f("z1"), f("tip")


def grasp_trial(a, values, rig, g):
    """one grasp: returns metrics for grasp_hold and carry"""
    rows = rig_table(rig)
    w = float(g["width_m"])
    qc, z0, z1, tip = _interp_rig(rows, w)
    zmid = (z0 + z1) / 2
    z_palm = min(r["z0"] for r in rows) - 0.005
    ap = np.asarray(g["approach"], float)
    ap /= np.linalg.norm(ap)
    cl = np.asarray(g["closing"], float)
    cl = cl - ap * (cl @ ap)
    cl /= np.linalg.norm(cl)
    side_lim = rig.get("side_top_max_m")          # dexterous hand (bmkgen/dexhand.py): level side grasps keep the
    if side_lim is not None and abs(ap[2]) < 0.5 and float(np.cross(cl, ap)[2]) < 0:   # hand body (centre +x) up
        cl = -cl
    R_des = np.column_stack([np.cross(cl, ap), cl, ap])
    p_c = np.array([0.0, 0.0, 1.0])
    sc = Scene()
    R, Tcg, pads = _robot(sc, rig, R_des, p_c)
    # object (as delivered orientation) so the pad middle is at the grasp point; keep the palm off the object
    sc.add_asset(a["usd"], "/World/Obj", (0.0, 0.0, 0.0))
    author_params(sc.stage, "/World/Obj", values, a.get("author"))
    if a.get("solver"):
        PR.author_solver(sc.stage, "/World/Obj", a["solver"])
    body = Body(sc.stage, "/World/Obj")
    pts = collision_points(sc.stage, "/World/Obj")
    pos = np.asarray(g["pos"], float)
    if side_lim is not None and abs(ap[2]) < 0.5:   # ... and the object top at most side_lim above the centre
        xa = R_des[:, 0]
        pos = pos + xa * max(0.0, float(((pts - pos) @ xa).max()) - float(side_lim))
    s = (pts - pos) @ ap
    shift = max(0.0, float(-s.min()) - (zmid - z_palm - 0.003))
    pos_g = pos - ap * shift
    obj_xyz = p_c + ap * zmid - pos_g
    set_xform(sc.stage.GetPrimAtPath("/World/Obj"), obj_xyz)
    body.no_sleep(sc.stage)
    pts_w = pts + obj_xyz
    zb = float(pts_w[:, 2].min())
    foot = pts_w[pts_w[:, 2] < zb + 0.01]
    fc = (foot.min(0) + foot.max(0)) / 2
    fw = max(0.01, 0.4 * float(min(np.ptp(foot[:, 0]), np.ptp(foot[:, 1]))))
    sc.box("/World/Pedestal", (fc[0], fc[1], zb - 0.1), (fw, fw, 0.2), kinematic=True)
    sc.start()
    gr = _Gripper(sc, rig, R, Tcg, pads)
    body.init()
    from isaacsim.core.prims import RigidPrim
    ped = RigidPrim("/World/Pedestal")
    ped.initialize()
    trace = []

    def rec(phase):
        def f():
            Rc, pc = gr.centre()
            p, q = body.pose()
            trace.append((phase, Rc.T @ (p - pc), Rc.T @ quat_mat(q), p.copy()))
        return f

    # no gravity until the jaws are shut: the object stays where the grasp put it (12-01: the pedestal sits under the
    # middle of the footprint, i.e. under the arch of the scraper, which then fell 34 mm before the close and the
    # fingers shut on air; the lemon rolled 104 mm off it). The table only steadies the object while closing.
    G = np.array([0, 0, -9.81])
    sc.gravity(np.zeros(3))
    sc.step(int(0.3 / DT))
    p_set, _ = body.pose()
    settle_push = float(np.linalg.norm(p_set - obj_xyz))
    gr.set_finger(rig["q_closed"])
    sc.step(int(1.0 / DT), rec("close"))
    sc.gravity(G)
    p_cl = trace[-1][3]
    close_push = float(np.linalg.norm(p_cl - p_set))
    q_end = gr.q()
    # the fingers stopped short of the closed limit by more than closed_tol (G2: 0.03 rad; Dex1: metres)
    sgn = 1.0 if rig["q_closed"] > float(rig.get("q_open", 0.0)) else -1.0
    q_stop = rig["q_closed"] if rig.get("empty_close_q") is None else min(rig["q_closed"], rig["empty_close_q"])
    closed_on = (q_stop - q_end) * sgn > float(rig.get("closed_tol", 0.03))     # an empty close ends at q_stop
    rel0, Rrel0 = trace[-1][1], trace[-1][2]
    pp, pq = ped.get_world_poses()
    pp, pq = np.asarray(pp).reshape(3), np.asarray(pq).reshape(4)
    n = int(1.0 / DT)
    for i in range(n):        # lift 10 cm = pedestal drops 10 cm
        ped.set_world_poses(positions=np.asarray([pp - np.array([0, 0, 0.10 * (i + 1) / n])]), orientations=np.asarray([pq]))
        sc.step(1, rec("lift"))
    sc.step(int(0.5 / DT), rec("hold"))
    i_sag = len(trace) - 1                       # settled load: the reference of slip / rotation
    sc.step(int(2.5 / DT), rec("hold"))
    for k in range(4):        # shake: +-2 m/s^2 along both horizontal axes, 0.25 s each
        d = np.array([1.0, 0, 0]) if k % 2 == 0 else np.array([0, 1.0, 0])
        sc.gravity(G + (2.0 if k < 2 else -2.0) * d)
        sc.step(int(0.25 / DT), rec("shake"))
    sc.gravity(G)
    sc.step(int(0.25 / DT), rec("shake"))
    hs = [r for r in trace if r[0] in ("lift", "hold", "shake")]
    sag = float(max(np.linalg.norm(r[1] - rel0) for r in trace[:i_sag + 1] if r[0] in ("lift", "hold")))
    rel1, Rrel1 = trace[i_sag][1], trace[i_sag][2]
    after = trace[i_sag:]
    slip = float(max(np.linalg.norm(r[1] - rel1) for r in after))
    rot = float(max(rot_deg(r[2] @ Rrel1.T) for r in after))
    rot_total = float(max(rot_deg(r[2] @ Rrel0.T) for r in hs))
    dropped = float(p_cl[2] - 0.10 - hs[-1][3][2]) > 0.05
    hold = {"width_mm": round(w * 1000, 1), "kind": g.get("kind"), "q_contact_expected": round(qc, 3),
            "q_end": round(q_end, 3), "closed_on_object": bool(closed_on), "palm_shift_mm": round(shift * 1000, 1),
            "settle_push_mm": round(settle_push * 1000, 1), "close_push_mm": round(close_push * 1000, 1),
            "sag_mm": round(sag * 1000, 2), "slip_mm": round(slip * 1000, 2), "rot_deg": round(rot, 2),
            "rot_total_deg": round(rot_total, 2), "dropped": bool(dropped)}
    hold["pass"] = bool(closed_on and not dropped and slip * 1000 < rules.PHYS_GRASP_SLIP_MM and rot < rules.PHYS_GRASP_ROT_DEG
                        and sag * 1000 < rules.PHYS_GRASP_SAG_MM
                        and close_push * 1000 < float(rig.get("push_mm") or rules.PHYS_GRASP_PUSH_MM))
    carry = {"tugs": {}}
    alive = not dropped and closed_on
    for name, d in (("+x", (1, 0, 0)), ("-x", (-1, 0, 0)), ("+y", (0, 1, 0)), ("-y", (0, -1, 0))):
        if not alive:
            carry["tugs"][name] = {"skipped": "dropped before"}
            continue
        r0 = trace[-1]
        sc.gravity(G - rules.PHYS_CARRY_ACC * np.asarray(d, float))   # gripper accelerating along d
        sc.step(int(0.75 / DT), rec("carry"))
        sc.gravity(G)
        sc.step(int(0.25 / DT), rec("carry"))
        s_ = float(np.linalg.norm(trace[-1][1] - r0[1]))
        alive = s_ < 0.02 and float(r0[3][2] - trace[-1][3][2]) < 0.05
        carry["tugs"][name] = {"slip_mm": round(s_ * 1000, 1), "held": bool(alive)}
    carry["pass"] = bool(alive)
    sc.stop()
    return hold, carry


def test_grasp(a, values, rig):
    holds, carries = [], []
    for g in a["grasps"]:
        try:
            h, c = grasp_trial(a, values, rig, g)
        except Exception as e:  # noqa: BLE001
            h, c = {"pass": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]}, {"pass": False}
        holds.append(h)
        carries.append(c)
        log(f"  grasp {g.get('kind')} w {g['width_m'] * 1000:.0f} mm: hold {h.get('pass')} slip {h.get('slip_mm')} mm "
            f"rot {h.get('rot_deg')} deg; carry {c.get('pass')}")
    # the object is usable when one grasp holds and carries: the planner then uses that kind (s1b demotes the
    # failing kinds in the meta it writes). 12-01: a top-down squeeze flings the lemon, its pinch holds; requiring
    # every grasp made the test fail although the oracle (pinch) succeeded, and calibration then moved mass / mu.
    ok = [i for i in range(len(holds)) if holds[i].get("pass") and carries[i].get("pass")]
    return ({"grasps": holds, "pass": bool(ok), "holding": ok},
            {"grasps": carries, "pass": bool(ok)})


# ============================================================================ job driver
def run_tests(a, values, todo, rig) -> dict:
    out = {}
    for t in todo:
        if t == "carry" and "grasp_hold" in todo:
            continue
        t0 = time.time()
        try:
            if t in ("grasp_hold", "carry"):
                out["grasp_hold"], out["carry"] = test_grasp(a, values, rig)
                out["grasp_hold"]["sec"] = out["carry"]["sec"] = round(time.time() - t0, 1)
                continue
            out[t] = globals()[f"test_{t}"](a, values)
        except Exception as e:  # noqa: BLE001
            out[t] = {"pass": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
        out[t]["sec"] = round(time.time() - t0, 1)
        log(f"  {a['asset_id']} {t}: pass={out[t]['pass']} ({out[t]['sec']} s)")
    return out


def run_asset(a, rig, max_rounds, ranges: bool = True) -> dict:
    values = {k: float(v["value"]) for k, v in a["params"].items()}
    bounds = {k: list(v["bounds"]) for k, v in a["params"].items()}
    latest, rounds, todo = {}, [], list(a["tests"])
    t0 = time.time()
    for rnd in range(max_rounds + 1):
        res = run_tests(a, values, todo, rig)
        latest.update(res)
        rounds.append({"round": rnd, "values": dict(values), "tests": res})
        ro = set(a.get("report_only") or [])           # measured, never calibrated (containers' grasp tests)
        failed = [t for t in a["tests"] if not latest.get(t, {}).get("pass") and t not in ro]
        if not failed or rnd == max_rounds:
            break
        changes: Dict[str, float] = {}
        for t in failed:
            if "error" in latest[t]:
                continue
            changes.update(calibrate(t, latest[t], {**values, **changes}, bounds))
        if not changes:
            break
        log(f"  {a['asset_id']} round {rnd + 1}: {changes}")
        values.update(changes)
        todo = [t for t in a["tests"] if t in failed or depends(t, changes)]
    out = {"asset_id": a["asset_id"], "values": values, "tests": {t: latest.get(t) for t in a["tests"]},
           "rounds": rounds, "passed": all(latest.get(t, {}).get("pass") for t in a["tests"]
                                           if t not in set(a.get("report_only") or [])),
           "sec_nominal": round(time.time() - t0, 1), "physics_hz": PHYSICS_HZ}
    if ranges and a.get("range_tests"):
        t1 = time.time()
        ac = dict(a)
        gl = (latest.get("grasp_hold") or {}).get("grasps") or []
        if len(a.get("grasps") or []) > 1 and len(gl) == len(a["grasps"]):
            # corners: only the grasp with the least margin at the nominal values (largest slip; a failed one first)
            # (among the grasps that hold, when any does: a failing kind is demoted, not tuned for)
            cand = [i for i in range(len(gl)) if gl[i].get("pass")] or list(range(len(gl)))
            k = max(cand, key=lambda i: (not gl[i].get("pass"), float(gl[i].get("slip_mm") or 0.0)))
            ac["grasps"] = [a["grasps"][k]]
        out["ranges"] = range_corners(ac, values, rig)
        out["ranges"]["grasps"] = len(ac.get("grasps") or [])
        out["ranges"]["sec"] = round(time.time() - t1, 1)
    out["sec"] = round(time.time() - t0, 1)
    return out


def range_corners(a, values, rig) -> dict:
    """robustness of the final values: a["range_tests"] at the lower and the upper corner of the ranges; a failing
    corner is pulled halfway to the nominal values (PHYS_RANGE_NARROW_ROUNDS times), then fixed to them"""
    params = {}
    for k, v in values.items():
        rg = (a["params"].get(k) or {}).get("range") or [v, v]
        params[k] = {"value": float(v), "range": [min(float(rg[0]), float(v)), max(float(rg[1]), float(v))]}
    sides = {}
    for side in ("lo", "hi"):
        ki = 0 if side == "lo" else 1
        for rnd in range(rules.PHYS_RANGE_NARROW_ROUNDS + 1):
            vals = PR.corner(params, side)
            if all(abs(vals[k] - float(values[k])) < 1e-9 for k in vals):
                sides[side] = {"pass": True, "narrowed": rnd, "note": "no range on this side", "values": vals}
                break
            res = run_tests(a, vals, list(a["range_tests"]), rig)
            failed = [t for t in a["range_tests"] if not (res.get(t) or {}).get("pass")]
            short = {t: {k2: v2 for k2, v2 in (r or {}).items() if k2 in ("pass", "slip_mm", "dropped", "error", "cases",
                                                                         "breakaway_n", "v_max", "too_stiff", "too_easy")}
                     for t, r in res.items()}
            log(f"  {a['asset_id']} range {side} round {rnd}: {vals} -> failed {failed}")
            if not failed:
                sides[side] = {"pass": True, "narrowed": rnd, "values": vals, "tests_short": short}
                break
            if rnd == rules.PHYS_RANGE_NARROW_ROUNDS:
                for k in rules.PHYS_RANGE_PARAMS:
                    if k in params:
                        params[k]["range"][ki] = params[k]["value"]
                sides[side] = {"pass": False, "narrowed": rnd, "failed": failed, "values": vals, "tests_short": short}
                break
            for k in rules.PHYS_RANGE_PARAMS:
                if k in params:
                    params[k]["range"][ki] = round((params[k]["range"][ki] + params[k]["value"]) / 2, 5)
    return {"sides": sides, "final": {k: params[k]["range"] for k in rules.PHYS_RANGE_PARAMS if k in params}}


def main(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text())
    out = Path(job["result"])
    t0 = time.time()
    set_rate(float(job.get("physics_hz") or rules.PHYSICS_HZ))
    start_app()
    res = {"assets": {}, "rig": None, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "physics_hz": PHYSICS_HZ,
           "base_mode": job.get("base_mode")}
    rig = job["rig"]
    log(f"physics {PHYSICS_HZ:g} Hz, base mode {job.get('base_mode')} (gripper rig pinned either way)")
    for a in job["assets"]:
        log(f"=== {a['asset_id']}: tests {a['tests']} range tests {a.get('range_tests')}")
        try:
            res["assets"][a["asset_id"]] = run_asset(a, rig, int(job.get("max_rounds", 3)), bool(job.get("ranges", True)))
            res["assets"][a["asset_id"]].update(physics_hz=PHYSICS_HZ, base_mode=job.get("base_mode"))
        except Exception as e:  # noqa: BLE001
            res["assets"][a["asset_id"]] = {"asset_id": a["asset_id"], "error": f"{type(e).__name__}: {e}",
                                            "trace": traceback.format_exc()[-2000:]}
        res["rig"] = {k: v for k, v in rig.items() if k != "usd"} | {"table": _RIG_CACHE.get("table")}
        res["sec"] = round(time.time() - t0, 1)
        out.write_text(json.dumps(res, indent=1, default=float))
    log(f"done in {time.time() - t0:.0f} s -> {out}")
    _APP.close()
    return 0


def main_warmup(argv) -> int:
    """--warmup <usd> [--hz H] [--vel-iters N] [--out f.json]: warm-up hold of one articulated asset with the
    articulated solver class (rules.SOLVER_BY_CLASS), optionally with another velocity iteration count"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", required=True)
    ap.add_argument("--hz", type=float, default=rules.PHYS_INCIDENT_HZ)
    ap.add_argument("--vel-iters", type=int, default=None)
    ap.add_argument("--pos-iters", type=int, default=None)
    ap.add_argument("--joint", action="append", default=[], help="handle joint name(s) to watch (default: all)")
    ap.add_argument("--obj", help="prim path of the asset inside --warmup when that is a whole scene")
    ap.add_argument("--gpu-dynamics", action="store_true", help="GPU PhysX (genie runs) instead of CPU")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    global GPU_DYNAMICS
    GPU_DYNAMICS = bool(a.gpu_dynamics)
    s = PR.solver_settings("articulated")
    if a.vel_iters is not None:
        s["vel_iters"] = a.vel_iters
    if a.pos_iters is not None:
        s["pos_iters"] = a.pos_iters
    start_app()
    res = []
    try:
        r = warmup_regression(a.warmup, a.hz, s, [{"name": j, "handle_prim": "x", "kind": "revolute"} for j in a.joint],
                              a.obj)
        res = {"usd": a.warmup, "hz": a.hz, "solver": s, "gpu_dynamics": GPU_DYNAMICS, "result": r}
    except Exception as e:  # noqa: BLE001
        res = {"usd": a.warmup, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
    txt = json.dumps(res, indent=1, default=float)
    print("WARMUP_RESULT " + json.dumps(res, default=float), flush=True)
    if a.out:
        Path(a.out).write_text(txt)
    _APP.close()
    return 0


if __name__ == "__main__":
    if "--warmup" in sys.argv:
        sys.exit(main_warmup(sys.argv[1:]))
    sys.exit(main(sys.argv[1]))
