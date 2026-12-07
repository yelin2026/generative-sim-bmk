"""Step 1 check of r1pro_wuji.usda (tools/r1pro/build_r1pro_wuji.py) in Isaac Sim: ground plane + PhysicsScene, the
robot referenced under /World/Robot (Xform at x, y, yaw), then
  T1 one articulation, dof count; base_link where the Xform put it
  T2 standing still 2 s: max link drift < 1 mm
  T3 base virtual joint x: 1 m step target, error after 3 s < 1 cm (+ rz 90 deg step)
  T4 hand geometry dump (fingertips / palm in right_arm_link7) for the presets of r1pro_hand.py
usage: geniesim-host-env.sh python3 hand_load_test.py --usd <r1pro_wuji.usda> --gpu 2 --out result.json"""
import argparse, json, math, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True); ap.add_argument("--gpu", type=int, default=2); ap.add_argument("--out", default="")
ap.add_argument("--xy_yaw", type=float, nargs=3, default=[1.5, -0.7, 30.0])
ap.add_argument("--no_hand", action="store_true", help="debug: deactivate the hand")
ap.add_argument("--gain_scale", type=float, default=1.0, help="debug: scale every robot drive stiffness / damping")
ap.add_argument("--no_ground", action="store_true")
ap.add_argument("--probe", default="", help="JSON {name: {joint: rad}} extra hand poses for the T4 geometry dump")
ap.add_argument("--body_kd_scale", type=float, default=1.0, help="debug: torso / arm damping x")
ap.add_argument("--body_force_scale", type=float, default=1.0, help="debug: torso / arm max force x")
ap.add_argument("--no_robot_collision", action="store_true", help="debug: every robot collider off")
a = ap.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "active_gpu": a.gpu, "physics_gpu": a.gpu, "multi_gpu": False,
                     "extra_args": ["--/plugins/carb.tasking.plugin/threadCount=32"]})   # devboxes: thread limit with 1000-thread Kits around
import numpy as np
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf, PhysxSchema
from scipy.spatial.transform import Rotation as R
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", ".."))
try:
    from bmkgen.robots import r1pro_hand as H
except Exception:
    import r1pro_hand as H
ctx = omni.usd.get_context(); ctx.new_stage()
for _ in range(5): app.update()
st = ctx.get_stage(); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, "/World"); st.SetDefaultPrim(st.GetPrimAtPath("/World"))
scene = UsdPhysics.Scene.Define(st, "/physicsScene")      # the path World() uses: a second scene splits the robot (12-07)
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); scene.CreateGravityMagnitudeAttr(9.81)
ps = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()); ps.CreateTimeStepsPerSecondAttr(120)
gp = UsdGeom.Cube.Define(st, "/World/Ground"); gp.CreateSizeAttr(1.0)
gx = UsdGeom.Xformable(gp); gx.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05)); gx.AddScaleOp().Set(Gf.Vec3f(20, 20, 0.1))
UsdPhysics.CollisionAPI.Apply(gp.GetPrim())
x0, y0, yaw0 = a.xy_yaw
rob = st.DefinePrim("/World/Robot", "Xform"); rob.GetReferences().AddReference(a.usd)
rx = UsdGeom.Xformable(rob); rx.ClearXformOpOrder()
rx.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(x0, y0, 0)); rx.AddRotateZOp().Set(yaw0)
for _ in range(5): app.update()
if a.no_hand:
    st.GetPrimAtPath("/World/Robot/right_hand").SetActive(False); st.GetPrimAtPath("/World/Robot/right_hand_mount").SetActive(False)
if a.no_ground:
    st.GetPrimAtPath("/World/Ground").SetActive(False)
if a.no_robot_collision:
    for p in Usd.PrimRange(rob, Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.CollisionAPI) and not p.IsInstanceProxy():
            UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Set(False)
    for p in Usd.PrimRange(rob):
        if p.IsInstance(): p.SetInstanceable(False)
    for p in Usd.PrimRange(rob):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
if a.body_kd_scale != 1.0 or a.body_force_scale != 1.0:
    for p in Usd.PrimRange(rob):
        if p.GetName().startswith(("torso_joint", "right_arm_joint", "left_arm_joint")) and p.HasAPI(UsdPhysics.DriveAPI, "angular"):
            d = UsdPhysics.DriveAPI.Get(p, "angular"); d.GetDampingAttr().Set(d.GetDampingAttr().Get() * a.body_kd_scale)
            d.GetMaxForceAttr().Set(d.GetMaxForceAttr().Get() * a.body_force_scale)
if a.gain_scale != 1.0:
    for p in Usd.PrimRange(rob):
        for k in ("angular", "linear"):
            if p.HasAPI(UsdPhysics.DriveAPI, k):
                d = UsdPhysics.DriveAPI.Get(p, k); d.GetStiffnessAttr().Set(d.GetStiffnessAttr().Get() * a.gain_scale)
                d.GetDampingAttr().Set(d.GetDampingAttr().Get() * a.gain_scale)
roots = [str(p.GetPath()) for p in Usd.PrimRange(rob) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
print("[LT] articulation roots", roots, flush=True)
from isaacsim.core.api import World
world = World(physics_dt=1 / 120, rendering_dt=1 / 60, stage_units_in_meters=1.0)
world.reset()
from isaacsim.core.prims import SingleArticulation, XFormPrim
from isaacsim.core.utils.types import ArticulationAction
art = SingleArticulation(prim_path=roots[0]); art.initialize()
names = list(art.dof_names); idx = {n: i for i, n in enumerate(names)}
res = {"usd": a.usd, "articulation_roots": roots, "dofs": len(names), "dof_names": names}
LINKS = ["base_link", "torso_link4", "right_arm_link7", "left_arm_link7"] + ([] if a.no_hand else ["right_hand/r_index_finger_tip", "right_hand/r_thumb_tip"])
rp = "/World/Robot"
LP = {l: XFormPrim(f"{rp}/{l}") for l in LINKS}
def pos(l):
    p, q = LP[l].get_world_poses(); return np.array(p[0], float), np.array(q[0], float)
def step(n, q=None):
    for _ in range(n):
        if q is not None: art.apply_action(ArticulationAction(joint_positions=q))
        world.step(render=False)
q0 = np.array(art.get_joint_positions(), float)
BJ = ["base_footprint_x_joint", "base_footprint_y_joint", "base_footprint_z_joint", "base_footprint_rx_joint",
      "base_footprint_ry_joint", "base_footprint_rz_joint"]
print("[LT] q0 base", {n: round(float(q0[idx[n]]), 4) for n in BJ}, "max|q0|", round(float(np.max(np.abs(q0))), 4), "base", pos("base_link")[0].round(4), flush=True)
q0[:] = 0.0
step(2, q0)
print("[LT] after 2 steps base", {n: round(float(art.get_joint_positions()[idx[n]]), 4) for n in BJ}, pos("base_link")[0].round(4), flush=True)
b, bq = pos("base_link")
res["T1"] = {"dofs": len(names), "n_roots": len(roots), "base_xyz": b.round(4).tolist(),
             "base_yaw_deg": round(float(R.from_quat([bq[1], bq[2], bq[3], bq[0]]).as_euler("xyz", True)[2]), 2),
             "expect": [x0, y0, yaw0]}
# T2 standing still at a working posture (torso table pose, arm at q_rest, hand open)
POSE = {"torso_joint1": 0.7, "torso_joint2": -1.4, "torso_joint3": -0.9, "right_arm_joint1": -1.0, "right_arm_joint2": -0.8,
        "right_arm_joint4": -1.2, "left_arm_joint2": 1.5, "left_arm_joint4": -1.5}
q = q0.copy()
for k, v in POSE.items(): q[idx[k]] = v
art.set_joint_positions(q); step(30, q)
p0 = {l: pos(l)[0] for l in LINKS}; qs = np.array(art.get_joint_positions())
step(240, q)
drift = {l: round(float(np.linalg.norm(pos(l)[0] - p0[l])) * 1000, 3) for l in LINKS}
res["T2"] = {"drift_mm": drift, "max_mm": max(drift.values()), "pass": max(drift.values()) < 1.0,
             "joint_err_max_rad": round(float(np.max(np.abs(np.array(art.get_joint_positions()) - q))), 5)}
print("[LT] T1", res["T1"], "\n[LT] T2", res["T2"], flush=True)
print("[LT] T2 worst joints", sorted([(round(float(abs(art.get_joint_positions()[i] - q[i])), 4), n) for i, n in enumerate(names)])[-6:], flush=True)
# T3 base step
bx = idx["base_footprint_x_joint"]; brz = idx["base_footprint_rz_joint"]
b0 = pos("base_link")[0]
q3 = q.copy(); q3[bx] += 1.0
trace = []
for i in range(360):
    step(1, q3)
    if i % 30 == 29: trace.append([round((i + 1) / 120, 2), round(float(art.get_joint_positions()[bx]), 4)])
b1 = pos("base_link")[0]
exp = b0 + np.array([math.cos(math.radians(yaw0)), math.sin(math.radians(yaw0)), 0.0])
res["T3"] = {"x_joint_err_m": round(float(abs(art.get_joint_positions()[bx] - q3[bx])), 5),
             "base_world_err_m": round(float(np.linalg.norm(b1 - exp)), 5), "trace": trace}
res["T3"]["worst_after_x"] = sorted([(round(float(abs(art.get_joint_positions()[i] - q3[i])), 4), n) for i, n in enumerate(names)])[-3:]
res["T3"]["link_z"] = {l: round(float(pos(l)[0][2]), 3) for l in LINKS}
q4 = q3.copy(); q4[brz] += math.pi / 2
step(360, q4)
res["T3"]["worst_after_rz"] = sorted([(round(float(abs(art.get_joint_positions()[i] - q4[i])), 4), n) for i, n in enumerate(names)])[-3:]
tj = idx["torso_joint1"]; hold = []
for i in range(8):
    step(30, q4); hold.append(round(float(art.get_joint_positions()[tj] - q4[tj]), 4))
res["T3"]["torso1_err_hold_0.25s"] = hold
res["T3"]["worst_after_rz_hold2s"] = sorted([(round(float(abs(art.get_joint_positions()[i] - q4[i])), 4), n) for i, n in enumerate(names)])[-3:]
res["T3"]["rz_err_deg"] = round(math.degrees(abs(art.get_joint_positions()[brz] - q4[brz])), 3)
res["T3"]["pass"] = res["T3"]["base_world_err_m"] < 0.01 and res["T3"]["x_joint_err_m"] < 0.01 and res["T3"]["rz_err_deg"] < 1
print("[LT] T3", res["T3"], flush=True)
if a.no_hand:
    print("[LT] RESULT", json.dumps({"dofs": len(names), "T2": res["T2"]["pass"], "T3": res["T3"]["pass"]}), flush=True); app.close(); sys.exit(0)
print("[LT] worst joints", sorted([(round(float(abs(art.get_joint_positions()[i] - q4[i])), 4), n) for i, n in enumerate(names)])[-6:], flush=True)
# T4 geometry of the hand in right_arm_link7 for the presets (kinematic: set positions, one step)
L7 = XFormPrim(f"{rp}/right_arm_link7")
TIPS = ["r_thumb_tip", "r_index_finger_tip", "r_middle_finger_tip", "r_ring_finger_tip", "r_pinky_tip"]
TP = {t: XFormPrim(f"{rp}/right_hand/{t}") for t in TIPS}
def in_l7(p):
    pl, ql = L7.get_world_poses(); Rl = R.from_quat([ql[0][1], ql[0][2], ql[0][3], ql[0][0]])
    return Rl.inv().apply(np.array(p) - np.array(pl[0]))
def palm_box():
    pts = []
    pl, ql = L7.get_world_poses(); Rl = R.from_quat([ql[0][1], ql[0][2], ql[0][3], ql[0][0]])
    xc = UsdGeom.XformCache()
    for p in Usd.PrimRange(st.GetPrimAtPath(f"{rp}/right_hand/r_wrist")):
        if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI):
            M = xc.GetLocalToWorldTransform(p)
            for v in UsdGeom.Mesh(p).GetPointsAttr().Get() or []:
                w = M.Transform(Gf.Vec3d(*v)); pts.append(Rl.inv().apply(np.array(w) - np.array(pl[0])))
    pts = np.array(pts)
    return {"min": pts.min(0).round(4).tolist(), "max": pts.max(0).round(4).tolist(), "n": len(pts)} if len(pts) else None
geo = {}
for tname, T in getattr(H, "TYPES", {}).items():
    for stage_ in ("open", "pre", "closed"):
        hp = T.get(stage_)
        if not hp: continue
        qq = q4.copy()
        for k, v in hp.items():
            if k in idx: qq[idx[k]] = v
        art.set_joint_positions(qq); step(1, qq)
        geo[f"{tname}.{stage_}"] = {t: in_l7(TP[t].get_world_poses()[0][0]).round(4).tolist() for t in TIPS}
for pname, hp in (json.loads(a.probe) if a.probe else {}).items():
    qq = q4.copy()
    for n in names:
        if n.startswith("r_"): qq[idx[n]] = 0.0
    for k, v in hp.items(): qq[idx[k]] = v
    art.set_joint_positions(qq); step(1, qq)
    geo["probe." + pname] = {t: in_l7(TP[t].get_world_poses()[0][0]).round(4).tolist() for t in TIPS[:2]}
qz = q4.copy()
for n in names:
    if n.startswith("r_"): qz[idx[n]] = 0.0
art.set_joint_positions(qz); step(1, qz)
geo["zero"] = {t: in_l7(TP[t].get_world_poses()[0][0]).round(4).tolist() for t in TIPS}
geo["palm_collision_box_l7"] = palm_box()
geo["r_mount_l7"] = in_l7(XFormPrim(f"{rp}/right_hand/r_mount").get_world_poses()[0][0]).round(4).tolist()
geo["right_tcp_l7"] = in_l7(XFormPrim(f"{rp}/right_arm_link7/right_tcp").get_world_poses()[0][0]).round(4).tolist()
res["T4"] = geo
print("[LT] T4", json.dumps(geo), flush=True)
lim = {}
for n in names:
    if n.startswith("r_"):
        p = next(pp for pp in Usd.PrimRange(rob) if pp.GetName() == n)
        j = UsdPhysics.RevoluteJoint(p); lim[n] = [round(math.radians(j.GetLowerLimitAttr().Get()), 4), round(math.radians(j.GetUpperLimitAttr().Get()), 4)]
res["hand_limits_rad"] = lim
res["pass"] = bool(res["T2"]["pass"] and res["T3"]["pass"] and len(roots) == 1)
print("[LT] RESULT", json.dumps({k: res[k] for k in ("dofs", "pass")}), flush=True)
if a.out: json.dump(res, open(a.out, "w"), indent=1)
app.close()
