"""Wuji grasp sub-tests on the R1 Pro (r1pro_wuji.usda + bmkgen/robots/r1pro_hand.py): for every object the nine
benchmark tasks pick up (s1b physics layers of bmkgen_out/20261204/nine_*_g2m), put it on a table-height box in front of
the robot, then the Galaxea sequence: hand to the pre-grasp (pre_back_m back along the approach), straight in, close,
lift 10 cm, hold 5 s. The arm is driven through its own joints (torso 1-3 + right arm 7, damped least squares on the
simulator's Jacobian, Cartesian waypoints every 2 cm), the object gets pose noise per seed (+-1 cm, +-10 deg yaw)
while the hand goes to the nominal grasp.
Pass per object: >= 4/5 seeds still in hand after the 5 s hold (object >= 7 cm above its start and <= 8 cm from the
TCP, loose: the TCP is nominal) and no blow-up (object speed < 2 m/s, angular speed < 40 rad/s while held).
usage (devbox, geniesim-host-env.sh python3): hand_subtests.py --usd <r1pro_wuji.usda> --bmk <bmkgen_out/20261204>
  --gpu 4 --out res.json [--objects apple cola ...] [--seeds 5] [--effort_scale 1.0]"""
import argparse, json, math, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True); ap.add_argument("--bmk", required=True)
ap.add_argument("--gpu", type=int, default=4); ap.add_argument("--out", required=True)
ap.add_argument("--objects", nargs="*", default=[]); ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--hold", type=float, default=5.0)
ap.add_argument("--effort_scale", type=float, default=0.0, help="override the hand torque limits: x wuji-sim values (0 = as built)")
ap.add_argument("--hand_kp", type=float, default=0.0, help="override hand kp N m/rad (0 = as built)")
ap.add_argument("--hand_mu", type=float, default=0.0, help="override hand friction (0 = as built)")
ap.add_argument("--noise", type=float, nargs=2, default=[0.01, 10.0])
ap.add_argument("--close_s", type=float, default=0.8); ap.add_argument("--lift_s", type=float, default=1.0)
ap.add_argument("--carry", type=float, default=0.0, help="after the hold: carry-like motion (up 0.15 m, 45 deg yaw + 0.25 m sideways, back) at this hand speed m/s (0 = off)")
ap.add_argument("--overclose", type=float, default=0.0, help="command the flexion joints this far (rad) past the closed pose (stronger squeeze with a P drive)")
ap.add_argument("--thumb_lag", type=float, default=0.0, help="fraction of the close before the thumb starts (fingers first)")
a = ap.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "active_gpu": a.gpu, "physics_gpu": a.gpu, "multi_gpu": False,
                     "extra_args": ["--/plugins/carb.tasking.plugin/threadCount=32"]})
import numpy as np
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf, PhysxSchema
from scipy.spatial.transform import Rotation as R
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from bmkgen.robots import r1pro_hand as H
from build_r1pro_wuji import WUJI_JOINT          # noqa: E402 - per-joint torque limits (wuji-sim)

# object id -> (s1b dir under --bmk, grasp type, approach: top | side, z of the grasp centre above the bottom as a
# fraction of the height, object rotation (xyz deg) on the table)
OBJ = {
    "apple":        ("nine_grs_g2m", "power", "top", 0.5, (0, 0, 0)),
    "cola":         ("nine_cart_grs2_g2m", "power", "side", 0.45, (0, 0, 0)),  # CPFS nine_grs mirror lacks cola s0
    "can_b":        ("nine_slot_g2m", "power", "side", 0.45, (0, 0, 0)),
    "can_c":        ("nine_slot_g2m", "power", "side", 0.45, (0, 0, 0)),
    "toy_box":      ("nine_cart_plc1_g2m", "power", "side", 0.5, (0, 0, 0)),      # upright, across the 4.9 cm side
    # PLC-1 start: lying on its 7.3 x 9.7 face; 7.3 cm along the fingers (world x), 9.7 across the palm
    "toy_box_lying": ("nine_cart_plc1_g2m", "power", "top", 0.5, [[0, 1, 0], [0, 0, 1], [1, 0, 0]]),
    "toy_box_pinch": ("nine_cart_plc1_g2m", "pinch", "top", 0.75, (0, 0, 90)),   # small-item pinch, across 4.9 cm
    # galax_plc1 (12-07): the box stands upright in the cart; "root": object far face at the finger roots
    # (tcp z = MCP_Z + width/2) so the fingers wrap the far side face instead of pressing on the top
    "box_top49":  ("nine_cart_plc1_g2m", "power", "top", 0.5, (0, 0, 0), "root"),    # fingers across the 4.9 cm side
    "box_top73":  ("nine_cart_plc1_g2m", "power", "top", 0.5, (0, 0, 90), "root"),   # across the 7.3 cm side
    "box_side73": ("nine_cart_plc1_g2m", "power", "side", 0.5, (0, 0, 90), "root"),  # palm on a 4.9 face, wrap 7.3
    "box_side49": ("nine_cart_plc1_g2m", "power", "side", 0.5, (0, 0, 0), "root"),
    "box_lying_root": ("nine_cart_plc1_g2m", "power", "top", 0.5, [[0, 1, 0], [0, 0, 1], [1, 0, 0]], "root"),
}
NAMES = a.objects or list(OBJ)
AID = lambda n: "toy_box" if n.startswith(("toy_box", "box_")) else n
# s1_annotate size_m / bottom_offset_m (workstation bmkgen_out/20261204, 12-07)
S1_SIZE = {"apple": {"size_m": [0.0816, 0.081121, 0.076919], "bottom_offset_m": 0.035115},
           "cola": {"size_m": [0.064652, 0.064652, 0.115135], "bottom_offset_m": 0.057568},
           "can_b": {"size_m": [0.065934, 0.065694, 0.113821], "bottom_offset_m": 0.057985},
           "can_c": {"size_m": [0.066488, 0.066479, 0.115854], "bottom_offset_m": 0.057927},
           "toy_box": {"size_m": [0.049315, 0.073002, 0.097343], "bottom_offset_m": 0.048671}}
TABLE_TOP = 0.75
OBJ_XY = {"top": (0.62, -0.22), "side": (0.62, -0.12)}
TORSO0 = {"torso_joint1": 0.7, "torso_joint2": -1.4, "torso_joint3": -0.9, "torso_joint4": 0.0}
REST = {"right_arm_joint1": -1.0, "right_arm_joint2": -0.8, "right_arm_joint3": 0.0, "right_arm_joint4": -1.2,
        "right_arm_joint5": 0.0, "right_arm_joint6": 0.0, "right_arm_joint7": 0.0,
        "left_arm_joint1": 0.0, "left_arm_joint2": 1.5, "left_arm_joint4": -1.5}
IK_J = ["torso_joint1", "torso_joint2", "torso_joint3"] + [f"right_arm_joint{i}" for i in range(1, 8)]
IK_LIM = {"torso_joint1": (-0.6, 1.7), "torso_joint2": (-2.6, 0.5), "torso_joint3": (-1.2, 1.2)}
HZ = 120

ctx = omni.usd.get_context(); ctx.new_stage()
for _ in range(5): app.update()
st = ctx.get_stage(); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, "/World"); st.SetDefaultPrim(st.GetPrimAtPath("/World"))
scene = UsdPhysics.Scene.Define(st, "/physicsScene")          # the path World() uses (one scene)
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); scene.CreateGravityMagnitudeAttr(9.81)
PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateTimeStepsPerSecondAttr(HZ)
def box(path, center, size):
    c = UsdGeom.Cube.Define(st, path); c.CreateSizeAttr(1.0)
    x = UsdGeom.Xformable(c); x.AddTranslateOp().Set(Gf.Vec3d(*center)); x.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(c.GetPrim()); return c
box("/World/Ground", (0, 0, -0.05), (20, 20, 0.1))
box("/World/Table", (0.75, -0.15, TABLE_TOP / 2), (0.5, 0.8, TABLE_TOP))
rob = st.DefinePrim("/World/Robot", "Xform"); rob.GetReferences().AddReference(a.usd)
for _ in range(3): app.update()
if a.effort_scale > 0 or a.hand_kp > 0:
    for p in Usd.PrimRange(rob):
        if p.GetName() in WUJI_JOINT:
            d = UsdPhysics.DriveAPI.Get(p, "angular")
            if a.effort_scale > 0: d.GetMaxForceAttr().Set(WUJI_JOINT[p.GetName()][0] * a.effort_scale)
            if a.hand_kp > 0:
                d.GetStiffnessAttr().Set(a.hand_kp * math.pi / 180); d.GetDampingAttr().Set(a.hand_kp * 0.025 * math.pi / 180)
if a.hand_mu > 0:
    m = st.GetPrimAtPath("/World/Robot/right_hand_material")
    m.GetAttribute("physics:staticFriction").Set(a.hand_mu); m.GetAttribute("physics:dynamicFriction").Set(a.hand_mu)
# objects: s1b physics layer, parked far away until their test
OBJP, DIMS = {}, {}
bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
for i, n in enumerate(NAMES):
    d, *_ = OBJ[n]; aid = AID(n)
    path = os.path.join(a.bmk, d, "artifacts", "s1b_physics", aid, "physics.usda")
    p = st.DefinePrim(f"/World/Obj_{n}", "Xform"); p.GetReferences().AddReference(path)
    x = UsdGeom.Xformable(p); x.ClearXformOpOrder()
    x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(5 + i, 5, 0.5))
    x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1, 0, 0, 0))
    OBJP[n] = str(p.GetPath())
for _ in range(3): app.update()
for n in NAMES:                                  # object-frame box from s1 annotate: size_m, bottom_offset_m
    d, *_ = OBJ[n]; aid = AID(n)
    fj = os.path.join(a.bmk, d, "artifacts", "s1_annotate", aid + ".json")
    ann = json.load(open(fj)) if os.path.exists(fj) else S1_SIZE[aid]        # the CPFS mirror has no s1 json
    sz = np.array(ann["size_m"], float); bo = float(ann["bottom_offset_m"])
    DIMS[n] = (np.array([-sz[0] / 2, -sz[1] / 2, -bo]), np.array([sz[0] / 2, sz[1] / 2, sz[2] - bo]))
    print("[HS] object", n, "size", (DIMS[n][1] - DIMS[n][0]).round(4).tolist(), "centre", ((DIMS[n][1] + DIMS[n][0]) / 2).round(4).tolist(), flush=True)

from isaacsim.core.api import World
world = World(physics_dt=1 / HZ, rendering_dt=1 / 60, stage_units_in_meters=1.0)
world.reset()
from isaacsim.core.prims import SingleArticulation, XFormPrim, SingleRigidPrim
from isaacsim.core.utils.types import ArticulationAction
art = SingleArticulation(prim_path="/World/Robot/root_fix"); art.initialize()
names = list(art.dof_names); idx = {n: i for i, n in enumerate(names)}
view = art._articulation_view
bodies = list(view.body_names); l7i = bodies.index("right_arm_link7")
lim = np.array(view.get_dof_limits())[0]
L7 = XFormPrim("/World/Robot/right_arm_link7")
IKI = [idx[j] for j in IK_J]
RB = {n: SingleRigidPrim(OBJP[n]) for n in NAMES}
for r_ in RB.values():
    r_.initialize()

def q_home():
    q = np.zeros(len(names))
    for k, v in {**TORSO0, **REST}.items(): q[idx[k]] = v
    return q
def hand_q(q, pose):
    q = q.copy()
    for k, v in pose.items(): q[idx[k]] = v
    return q
def teleport(q):
    art.set_joint_positions(q); art.set_joint_velocities(np.zeros(len(q))); art.apply_action(ArticulationAction(joint_positions=q))
def step(q, n=1):
    for _ in range(n):
        art.apply_action(ArticulationAction(joint_positions=q)); world.step(render=False)
def l7_pose():
    p, qq = L7.get_world_poses(); qq = qq[0]
    return np.array(p[0], float), R.from_quat([qq[1], qq[2], qq[3], qq[0]])
def jac():
    J = np.array(view.get_jacobians())[0]
    k = l7i - 1 if J.shape[0] == len(bodies) - 1 else l7i
    return J[k][:, IKI]
def ik(q, p_t, R_t, iters=200, tol_p=5e-4, tol_r=0.3):
    """DLS on the simulator Jacobian (teleport + one physics step per iteration; object parked elsewhere)"""
    q = q.copy()
    for it in range(iters):
        teleport(q); world.step(render=False)
        p, Rc = l7_pose()
        ep = p_t - p; er = (R_t * Rc.inv()).as_rotvec()
        if np.linalg.norm(ep) < tol_p and math.degrees(np.linalg.norm(er)) < tol_r:
            return q, True, it
        J = jac(); e = np.concatenate([ep, er]); lam = 0.05
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
        dq = np.clip(dq, -0.2, 0.2)
        for j, i in zip(IK_J, IKI):
            lo, hi = IK_LIM.get(j, (lim[i][0], lim[i][1]))
            q[i] = float(np.clip(q[i] + dq[IK_J.index(j)], max(lo, lim[i][0]), min(hi, lim[i][1])))
    return q, False, iters

def hand_frame(mode):
    """right_arm_link7 world rotation: columns x (thumb side), y (palm normal = approach), z (-fingers)"""
    if mode == "top":
        y = np.array([0, 0, -1.0]); z = np.array([-1.0, 0, 0])     # palm down, fingers forward
    else:
        y = np.array([0, 1.0, 0]); z = np.array([-1.0, 0, 0])      # palm left (from the right side), fingers forward, thumb up
    x = np.cross(y, z)
    return R.from_matrix(np.stack([x, y, z], 1))

def tcp_local(typ, depth, width):
    t = np.array(H.tcp_for_width(typ, depth, width), float)
    return t

def place(n, xy, yaw_deg, dxy=(0, 0)):
    lo, hi = DIMS[n]; r4 = np.array(OBJ[n][4], float)
    rot = R.from_matrix(r4) if r4.ndim == 2 else R.from_euler("xyz", r4, degrees=True)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    cw = rot.apply(corners); c_off = (cw.min(0) + cw.max(0)) / 2; zmin = cw.min(0)[2]
    rz = R.from_euler("z", yaw_deg, degrees=True); full = rz * rot
    c_off = rz.apply(c_off)
    pos = np.array([xy[0] + dxy[0] - c_off[0], xy[1] + dxy[1] - c_off[1], TABLE_TOP - zmin + 0.002])
    qq = full.as_quat()
    RB[n].set_world_pose(pos, np.array([qq[3], qq[0], qq[1], qq[2]]))
    RB[n].set_linear_velocity(np.zeros(3)); RB[n].set_angular_velocity(np.zeros(3))
    ext = cw.max(0) - cw.min(0)
    return ext

def park(n, i):
    RB[n].set_world_pose(np.array([5.0 + i, 5.0, 0.3]), np.array([1.0, 0, 0, 0]))
    RB[n].set_linear_velocity(np.zeros(3)); RB[n].set_angular_velocity(np.zeros(3))

results = {"usd": a.usd, "effort_scale": a.effort_scale or H.HAND_EFFORT_SCALE, "hand_kp": a.hand_kp or H.HAND_KP,
           "hand_mu": a.hand_mu or None, "objects": {}}
rng = np.random.default_rng(0)
noise = [(rng.uniform(-1, 1) * a.noise[0], rng.uniform(-1, 1) * a.noise[0], rng.uniform(-1, 1) * a.noise[1]) for _ in range(a.seeds)]
for oi, n in enumerate(NAMES):
    for j, m in enumerate(NAMES):
        park(m, j)
    _, typ, mode, zf, _, *zrule = OBJ[n]; T = H.TYPES[typ]
    xy = OBJ_XY[mode]
    ext = place(n, xy, 0.0); park(n, oi)                      # extents on the table (object frame rotated)
    # depth = extent along the approach (palm -> object centre), width = extent along the closing direction
    # side: approach +Y, fingers / closing along +X; top power: approach -Z, closing along X; top pinch: closing along Y
    depth = float(ext[1] if mode == "side" else ext[2])
    width = float(ext[1] if typ == "pinch" else ext[0])
    height = float(ext[2])
    Rh = hand_frame(mode)
    tl = tcp_local(typ, depth, width)
    if zrule and zrule[0] == "root":
        tl[2] = -0.14 + width / 2
    centre = np.array([xy[0], xy[1], TABLE_TOP + height * zf])
    if mode == "top":
        centre[2] = TABLE_TOP + max(height - 0.02, height / 2) if typ == "pinch" else TABLE_TOP + height / 2
    appr = Rh.apply([0, 1.0, 0])
    p_grasp = centre - Rh.apply(tl)
    p_pre = p_grasp - appr * T["pre_back_m"]
    p_lift = p_grasp + np.array([0, 0, 0.10])
    q0 = hand_q(q_home(), T["open"])
    t0 = time.time()
    q_pre, ok1, it1 = ik(q0, p_pre, Rh)
    path_in, ok_in = [], True
    q = q_pre
    nwp = max(2, int(round(T["pre_back_m"] / 0.02)))
    for k in range(1, nwp + 1):
        q, ok, _ = ik(q, p_pre + (p_grasp - p_pre) * k / nwp, Rh, iters=60); path_in.append(q); ok_in &= ok
    path_up, ok_up = [], True
    for k in range(1, 6):
        q, ok, _ = ik(q, p_grasp + (p_lift - p_grasp) * k / 5, Rh, iters=60); path_up.append(q); ok_up &= ok
    path_carry, ok_c = [], True
    if a.carry > 0:
        pc = p_lift.copy(); Rc_ = Rh; wps = []
        up = p_lift + np.array([0, 0, 0.15]); side = up + np.array([-0.10, 0.23, 0.0])
        for k in range(1, 6): wps.append((p_lift + (up - p_lift) * k / 5, Rh))
        for k in range(1, 11): wps.append((up + (side - up) * k / 10, R.from_euler("z", 45 * k / 10, degrees=True) * Rh))
        for k in range(1, 11): wps.append((side + (up - side) * k / 10, R.from_euler("z", 45 * (10 - k) / 10, degrees=True) * Rh))
        qc = path_up[-1]
        for pp, rr in wps:
            qc, ok, _ = ik(qc, pp, rr, iters=60); path_carry.append(qc); ok_c &= ok
        carry_len = 0.15 + 2 * float(np.linalg.norm(side - up))
    ikinfo = {"carry_ik": bool(ok_c), "pre": bool(ok1), "in": bool(ok_in), "up": bool(ok_up), "iters_pre": it1, "sec": round(time.time() - t0, 1),
              "torso": [round(float(q_pre[idx[j]]), 3) for j in IK_J[:3]]}
    print("[HS]", n, typ, mode, "width", round(width, 4), "depth", round(depth, 4), "height", round(height, 4), "tcp", np.round(tl, 4).tolist(), "ik", ikinfo, flush=True)
    seeds = []
    if a.overclose > 0:
        T = dict(T); cl = dict(T["closed"])
        for j in H.JOINTS:
            dlt = T["closed"][j] - T["open"][j]
            if abs(dlt) > 1e-6 and "abd" not in j and "cmc_abd" not in j:
                cl[j] = T["closed"][j] + math.copysign(a.overclose, dlt)
        T["closed"] = cl
    def obj_rel_rot():
        _, Rl_ = l7_pose(); qo = RB[n].get_world_pose()[1]
        return Rl_.inv() * R.from_quat([qo[1], qo[2], qo[3], qo[0]])
    for s, (dx, dy, dyaw) in enumerate(noise):
        qa = hand_q(q_pre, T["open"]); teleport(qa)
        place(n, xy, dyaw, (dx, dy)); step(qa, int(0.5 * HZ))
        z0 = float(RB[n].get_world_pose()[0][2])
        qp = hand_q(q_pre, T["pre"]); step(qp, int(0.3 * HZ))
        def follow(path, sec, pose_fn):
            nst = int(sec * HZ); prev = path[0]
            seq = [path[0]] + path
            for i_ in range(nst):
                f = (i_ + 1) / nst * (len(seq) - 1); k = min(int(f), len(seq) - 2); u = f - k
                qq = seq[k] + (seq[k + 1] - seq[k]) * u
                step(pose_fn(qq, (i_ + 1) / nst))
        follow([q_pre] + path_in, 1.5, lambda qq, f: hand_q(qq, T["pre"]))
        qg = path_in[-1]
        def closed_hp(f):
            ft = min(1.0, max(0.0, (f - a.thumb_lag) / max(1e-6, 1 - a.thumb_lag)))
            return {j: T["pre"][j] + (T["closed"][j] - T["pre"][j]) * (ft if "thumb" in j else min(1.0, f)) for j in H.JOINTS}
        nst = int(a.close_s * HZ)
        for i_ in range(nst):
            step(hand_q(qg, closed_hp((i_ + 1) / nst)))
        step(hand_q(qg, T["closed"]), int(0.5 * HZ))
        grip_closed = float(art.get_joint_positions()[idx[H.GRIP_JOINT]])
        def obj_l7():
            pl_, Rl_ = l7_pose(); return np.round(Rl_.inv().apply(np.array(RB[n].get_world_pose()[0]) - pl_), 4).tolist()
        o_close = obj_l7(); r_close = obj_rel_rot(); tilt = {"lift": 0.0, "hold": 0.0, "carry": 0.0}
        def tilt_now():
            return math.degrees((obj_rel_rot() * r_close.inv()).magnitude())
        vmax = wmax = 0.0
        def obs():
            global vmax, wmax
            v = np.linalg.norm(RB[n].get_linear_velocity()); w = np.linalg.norm(RB[n].get_angular_velocity())
            vmax = max(vmax, float(v)); wmax = max(wmax, float(w))
        nl = int(a.lift_s * HZ); z_early = None
        for i_ in range(nl):
            if i_ == nl // 4: z_early = float(RB[n].get_world_pose()[0][2])
            f = (i_ + 1) / nl; seq = [qg] + path_up; ff = f * (len(seq) - 1); k = min(int(ff), len(seq) - 2); u = ff - k
            step(hand_q(seq[k] + (seq[k + 1] - seq[k]) * u, T["closed"])); obs(); tilt["lift"] = max(tilt["lift"], tilt_now())
        z_lift = float(RB[n].get_world_pose()[0][2])
        qh = hand_q(path_up[-1], T["closed"])
        for i_ in range(int(a.hold * HZ)):
            step(qh); obs(); tilt["hold"] = max(tilt["hold"], tilt_now())
        if path_carry:
            seq = [path_up[-1]] + path_carry; nc = max(10, int(carry_len / a.carry * HZ))
            for i_ in range(nc):
                ff = (i_ + 1) / nc * (len(seq) - 1); k = min(int(ff), len(seq) - 2); u = ff - k
                step(hand_q(seq[k] + (seq[k + 1] - seq[k]) * u, T["closed"])); obs(); tilt["carry"] = max(tilt["carry"], tilt_now())
            qh = hand_q(path_carry[-1], T["closed"])
            for i_ in range(int(1.0 * HZ)):
                step(qh); obs(); tilt["carry"] = max(tilt["carry"], tilt_now())
        po = np.array(RB[n].get_world_pose()[0]); pl, Rl = l7_pose(); ptcp = pl + Rl.apply(tl)
        d_tcp = float(np.linalg.norm(po - ptcp)); z_end = float(po[2])
        ok = bool(z_end - z0 > 0.07 and d_tcp < 0.08 and vmax < 2.0 and wmax < 40.0)
        if a.carry > 0: ok = ok and max(tilt.values()) < 5.0
        seeds.append({"seed": s, "noise": [round(dx, 4), round(dy, 4), round(dyaw, 1)], "ok": ok, "dz_lift": round(z_lift - z0, 4), "dz_lift25": round(z_early - z0, 4),
                      "dz_end": round(z_end - z0, 4), "d_tcp": round(d_tcp, 4), "obj_l7_close": o_close, "obj_l7_end": obj_l7(), "tilt": {k: round(v, 1) for k, v in tilt.items()}, "vmax": round(vmax, 3), "wmax": round(wmax, 2),
                      "grip_closed": round(grip_closed, 3), "grip_end": round(float(art.get_joint_positions()[idx[H.GRIP_JOINT]]), 3),
                      "hand_end": {j: round(float(art.get_joint_positions()[idx[j]]), 3) for j in H.JOINTS}})
        print("[HS]", n, "seed", s, {k: v for k, v in seeds[-1].items() if k != "hand_end"}, flush=True)
    npass = sum(r["ok"] for r in seeds)
    results["objects"][n] = {"type": typ, "approach": mode, "width_m": round(width, 4), "depth_m": round(depth, 4), "height_m": round(height, 4),
                             "tcp_local": np.round(tl, 4).tolist(), "ik": ikinfo, "pass": f"{npass}/{len(seeds)}",
                             "ok": npass >= max(1, len(seeds) - 1), "seeds": seeds}
    print("[HS] RESULT", n, results["objects"][n]["pass"], flush=True)
    json.dump(results, open(a.out, "w"), indent=1)
print("[HS] SUMMARY", json.dumps({n: r["pass"] for n, r in results["objects"].items()}), flush=True)
app.close()
