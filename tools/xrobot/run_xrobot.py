"""play a retargeted plan (plan_xrobot.py) on another wheeled bimanual robot in the G2 hang scene: background.usda of
the layout + the cup (s1b physics layer) at its layout pose + the robot USD with its base on virtual x / y / yaw
joints (root fixed to the world, z / roll / pitch locked). Joint position targets interpolated from the plan rows.
Records states (10 Hz) and a judge: grasped / lifted / hung (cup off the worktop, still, hand away).
usage (geniesim-host-env python3): run_xrobot.py --robot r1pro.json --plan plan.json --scene background.usda
  --cup physics.usda --cup_xyz x y z --cup_wxyz w x y z --out dir [--finger_force N] [--video]"""
import argparse, json, math, os, time
ap = argparse.ArgumentParser()
ap.add_argument("--robot", required=True); ap.add_argument("--plan", required=True)
ap.add_argument("--scene", required=True); ap.add_argument("--cup", required=True)
ap.add_argument("--cup_xyz", type=float, nargs=3, required=True); ap.add_argument("--cup_wxyz", type=float, nargs=4, required=True)
ap.add_argument("--out", required=True); ap.add_argument("--finger_force", type=float, default=30.0)
ap.add_argument("--tail", type=float, default=4.0); ap.add_argument("--models", default=os.environ.get("XROBOT_MODELS", "/mnt/training/robot_learning/users/yelin/sim/tmp/robot_models"),
                help="dir holding r1pro/{usd,urdf} (robot.json usd is relative to it)")
a = ap.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import numpy as np
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf
from scipy.spatial.transform import Rotation as R
cfg = json.load(open(a.robot)); plan = json.load(open(a.plan)); rows = plan["rows"]
for r_ in rows:
    r_["t"] = r_.get("t_exec", r_["t"])          # plan_xrobot retimed clock
os.makedirs(a.out, exist_ok=True)
ctx = omni.usd.get_context(); ctx.open_stage(a.scene)
for _ in range(20): app.update()
st = ctx.get_stage()
from isaacsim.core.api import World
world = World(physics_dt=1 / 120, rendering_dt=1 / 60, stage_units_in_meters=1.0)
cup = st.DefinePrim("/World/XR_Cup", "Xform"); cup.GetPayloads().AddPayload(a.cup)
cx = UsdGeom.Xformable(cup); cx.ClearXformOpOrder()
cx.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*a.cup_xyz))
cx.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Quatf(*a.cup_wxyz))
rob = st.DefinePrim("/World/XR_Robot", "Xform"); rob.GetReferences().AddReference((cfg["usd"] if os.path.isabs(cfg["usd"]) else os.path.join(a.models, cfg["usd"])))
rx = UsdGeom.Xformable(rob); rx.ClearXformOpOrder(); rx.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0, 0, 0))
for _ in range(5): app.update()
roots = [p for p in Usd.PrimRange(rob) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
from pxr import PhysxSchema
PhysxSchema.PhysxArticulationAPI.Apply(roots[0]).CreateEnabledSelfCollisionsAttr(False)
fj = UsdPhysics.FixedJoint.Define(st, "/World/XR_RootFix"); fj.CreateBody1Rel().SetTargets([roots[0].GetPath()])
kp = float(cfg.get("drive_kp", 1e4)); fingers = set(cfg["fingers"])
for p in Usd.PrimRange(rob):
    if not p.IsA(UsdPhysics.Joint): continue
    n = p.GetName()
    for kind in ("angular", "linear"):
        d = UsdPhysics.DriveAPI.Get(p, kind)
        if d and d.GetStiffnessAttr().Get() is not None:
            k = kp * (math.pi / 180 if kind == "angular" else 1.0)
            if n in cfg["base_joints"].values(): k *= 100
            d.GetStiffnessAttr().Set(k); d.GetDampingAttr().Set(k * 0.1)
            if n in fingers: d.GetMaxForceAttr().Set(a.finger_force)
            elif n in cfg["base_joints"].values(): d.GetMaxForceAttr().Set(1e7)
            else: d.GetMaxForceAttr().Set(float(cfg.get("joint_max_force", 1e5)))   # position-controlled, stiff (USD 18-100)
    if n in cfg["locked_joints"]:
        kind = "linear" if n.endswith("z_joint") else "angular"
        d = UsdPhysics.DriveAPI.Apply(p, kind); d.CreateTypeAttr("force"); d.CreateStiffnessAttr(1e8); d.CreateDampingAttr(1e6)
        d.CreateMaxForceAttr(1e9); d.CreateTargetPositionAttr(0.0)
ee = next(p for p in Usd.PrimRange(rob) if p.GetName() == cfg["ee_link"])
for p in Usd.PrimRange(rob):
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
CONTACTS = {}
def on_contacts(headers, data):
    from pxr import PhysicsSchemaTools
    for h in headers:
        a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
        ra, rb = a0.startswith("/World/XR_Robot"), a1.startswith("/World/XR_Robot")
        if ra != rb:
            link, other = (a0, a1) if ra else (a1, a0)
            key = (link.split("/")[-1], "/".join(other.split("/")[:4]))
            CONTACTS.setdefault(key, round(SIM_T[0], 2))
SIM_T = [0.0]
world.reset()
from omni.physx import get_physx_simulation_interface
_sub = get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim, XFormPrim
art = SingleArticulation(prim_path=str(roots[0].GetPath())); art.initialize()
names = list(art.dof_names); idx = {n: i for i, n in enumerate(names)}
C = SingleRigidPrim(str(cup.GetPath()))
E = XFormPrim(str(ee.GetPath()))
tcp = np.array(cfg["tcp_xyz"], float)
def q_of(r):
    q = np.array(art.get_joint_positions(), float)
    bj = cfg["base_joints"]
    q[idx[bj["x"]]], q[idx[bj["y"]]], q[idx[bj["yaw"]]] = r["base"][0], r["base"][1], math.radians(r["base"][2])
    for k, v in zip(cfg["torso_joints"], r["torso"]): q[idx[k]] = v
    for k, v in zip(cfg["arm_joints"], r["arm"]): q[idx[k]] = v
    for k, v in cfg.get("other_arm", {}).items(): q[idx[k]] = v
    for k, (o, c) in cfg["fingers"].items(): q[idx[k]] = c if r.get("closed") else o
    for k in cfg["locked_joints"]: q[idx[k]] = 0.0
    return q
def lerp_row(t):
    if t <= rows[0]["t"]: return rows[0]
    if t >= rows[-1]["t"]: return rows[-1]
    k = next(i for i in range(1, len(rows)) if rows[i]["t"] >= t); r0, r1 = rows[k - 1], rows[k]
    f = (t - r0["t"]) / max(1e-6, r1["t"] - r0["t"])
    m = lambda u, v: [x + (y - x) * f for x, y in zip(u, v)]
    yaw0, yaw1 = r0["base"][2], r1["base"][2]; dy = (yaw1 - yaw0 + 180) % 360 - 180
    b = m(r0["base"], r1["base"]); b[2] = yaw0 + dy * f
    return {"base": b, "torso": m(r0["torso"], r1["torso"]), "arm": m(r0["arm"], r1["arm"]), "closed": r1["closed"] if f > 0.5 else r0["closed"]}
q0 = q_of(rows[0]); art.set_joint_positions(q0); art.set_joint_position_targets(q0) if hasattr(art, "set_joint_position_targets") else None
from isaacsim.core.utils.types import ArticulationAction
dt = 1 / 120; t_start = rows[0]["t"]; t_end = rows[-1]["t"] + a.tail
cup_z0 = None; states = []; last = -1e9; first_closed = None; lifted = False; t = t_start
yaw_unwrap = 0.0
wall = time.time()
while t < t_end:
    r = lerp_row(t)
    art.apply_action(ArticulationAction(joint_positions=q_of(r)))
    world.step(render=False); SIM_T[0] = t
    if t - last >= 0.1 - 1e-6:
        last = t
        pc, qc = C.get_world_pose(); pe, qe = E.get_world_poses(); pe, qe = pe[0], qe[0]
        Re = R.from_quat([qe[1], qe[2], qe[3], qe[0]]); ptcp = np.array(pe) + Re.apply(tcp)
        if cup_z0 is None: cup_z0 = float(pc[2])
        if r["closed"] and first_closed is None: first_closed = t
        if r["closed"] and pc[2] > cup_z0 + 0.05: lifted = True
        qa = art.get_joint_positions()
        states.append({"t": round(t, 2), "cup": [round(float(v), 4) for v in pc], "cup_wxyz": [round(float(v), 5) for v in qc],
                       "tcp": [round(float(v), 4) for v in ptcp], "tcp_cmd_closed": bool(r["closed"]),
                       "q": {n: round(float(qa[idx[n]]), 4) for n in cfg["arm_joints"] + cfg["torso_joints"] + list(cfg["fingers"])},
                       "base": [round(float(qa[idx[cfg['base_joints']['x']]]), 4), round(float(qa[idx[cfg['base_joints']['y']]]), 4),
                                round(math.degrees(float(qa[idx[cfg['base_joints']['yaw']]])), 2)]})
    t += dt
fin = states[-1]; v = np.linalg.norm(np.array(states[-1]["cup"]) - np.array(states[-3]["cup"])) / 0.2
hand_d = float(np.linalg.norm(np.array(fin["tcp"]) - np.array(fin["cup"])))
hung = bool(fin["cup"][2] > cup_z0 + 0.03 and v < 0.02 and hand_d > 0.06)
res = {"robot": cfg["name"], "plan": a.plan, "lifted": lifted, "hung": hung, "cup_z0": cup_z0, "cup_end": fin["cup"],
       "cup_speed_end": round(float(v), 4), "hand_cup_end_m": round(hand_d, 3), "sim_s": round(t_end - t_start, 1), "contacts": sorted([[k[0], k[1], v] for k, v in CONTACTS.items()], key=lambda x: x[2])[:40], "wall_s": round(time.time() - wall, 1)}
with open(os.path.join(a.out, "states.jsonl"), "w") as f:
    for s in states: f.write(json.dumps(s) + "\n")
json.dump(res, open(os.path.join(a.out, "result.json"), "w"))
print("[XR]", json.dumps(res), flush=True)
app.close()
