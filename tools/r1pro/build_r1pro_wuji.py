"""Build the combined Galaxea R1 Pro + Wuji Hand 2.2 (right) robot USD: robot/galaxea_r1pro/r1pro_wuji.usda.

One layer with relative references to r1pro/usd/r1pro.usda (OmniGibson robot assets, MIT) and the Wuji right hand
(wuji_hand2_2/.../usd/right/wujihand2_2.usd, github wuji-technology/wuji-description, MIT); everything baked in, so a
task USD only references it under /World/Robot (an Xform at the start x, y, yaw):

- default prim /r1pro = the robot root
- R1 parallel gripper (right) + wrist camera + right_eef_link removed; Wuji hand referenced at /r1pro/right_hand
  (every hand link path contains "right_hand"; collider Xforms de-instanced to bind the material), its own articulation root / world joint removed, fixed joint
  right_hand_mount: right_arm_link7 -> right_hand/r_mount at (-0.0295, 0, -0.03) (tools/xrobot/robots/r1pro.json)
  -> one articulation (6 base + 4 torso + 14 arm + 2 left gripper + 20 hand = 46 dofs)
- articulation root moved from the link base_footprint_x onto a world fixed joint /r1pro/root_fix (xrobot finding: on
  the link PhysX makes a floating base; the base drifted 1.5-2 cm / 72 cm without wheels)
- base virtual joints x / y / rz: OmniGibson R1Pro gains kp 1e7 / kd 1e5 (SI), max force 1000, max velocity 1.5 m/s
  and pi rad/s (OmniGibson robot.py:84-86); z / rx / ry locked by stiff drives at 0
- torso / arm drives: OmniGibson kp 1e7 N m/rad, kd 1e5 (controller_base.py), max force = URDF effort limits (torso
  100, arm 55 / 25 / 18 N m) x BODY_EFFORT_SCALE 3 (see there); USD angular stiffness is per degree -> x pi/180
- every joint whose body was removed is dropped too (right_arm_link7/right_gripper_joint: PhysX takes a missing body as
  the world -> link7 pinned, the arm exploded)
- hand drives: wuji-sim Isaac Lab values (Apache-2.0, (c) 2025 Wuji Technology; platforms/isaaclab.py,
  profiles/isaaclab.toml, model_overrides.toml): kp HAND_KP N m/rad, kd HAND_KD, per-joint armature and torque limit
  (x HAND_EFFORT_SCALE = 2), friction mu 1.0 on the hand colliders (why: bmkgen/robots/r1pro_hand.py)
- robot links without gravity (OmniGibson does the same for every link above the base: no gravity compensation),
  wheels without collision, contact report (threshold 0) on every robot rigid body
- TCP Xforms under right_arm_link7: right_tcp (power grasp centre) and right_tcp_pinch (bmkgen/robots/r1pro_hand.py)

usage (any python with pxr, e.g. the create_bmk .venv or geniesim-host-env.sh python3):
  build_r1pro_wuji.py --root <assets root>/robot/galaxea_r1pro [--copy_to <other galaxea_r1pro dir> ...]
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
try:
    from bmkgen.robots import r1pro_hand as H                     # TCP per grasp type
except Exception:                                                 # noqa: BLE001 - standalone copy on the devbox
    sys.path.insert(0, HERE)
    import r1pro_hand as H                                        # type: ignore

R1_REL = "r1pro/usd/r1pro.usda"
HAND_REL = "wuji_hand2_2/hand2/hand2_2/body/usd/right/wujihand2_2.usd"
OUT_NAME = "r1pro_wuji.usda"
ROOT = "/r1pro"
HAND = ROOT + "/right_hand"
MOUNT_LINK = "right_arm_link7"
MOUNT_XYZ = (-0.0295, 0.0, -0.03)                 # xrobot r1pro.json wuji_hand.mount_xyz (no R1 flange spec)
REMOVE = ["right_gripper_link", "right_gripper_finger_link1", "right_gripper_finger_link2", "right_realsense_link",
          "right_eef_link"]                       # their joints live under right_gripper_link
BASE_LIN = ["base_footprint_x_joint", "base_footprint_y_joint"]
BASE_ROT = ["base_footprint_rz_joint"]
LOCKED = {"base_footprint_z_joint": "linear", "base_footprint_rx_joint": "angular", "base_footprint_ry_joint": "angular"}
D2R = math.pi / 180.0
# OmniGibson R1Pro (MIT): kp 1e7 / kd 1e5 SI for every position-controlled dof; base max force 1000, 1.5 m/s, pi rad/s
OG_KP, OG_KD = 1.0e7, 1.0e5
# torso / arm max force = URDF effort x BODY_EFFORT_SCALE. x1 (torso 100 N m): a 1 m base step (1000 N, 1.5 m/s) swung
# torso_joint1 0.11 rad, a 90 deg yaw step 0.39 rad, still 0.17 rad 2 s later (saturated drive recovers slowly);
# x3 and x10: 0.000 rad (hand_load_test.py T3, 12-07). The robot links have no gravity, so this only covers inertia.
BODY_EFFORT_SCALE = 3.0
BASE_FORCE, BASE_VLIN, BASE_VROT_DEG = 1000.0, 1.5, 180.0
# wuji-sim (Apache-2.0): torque limit (N m) and armature (kg m^2) per joint, model_overrides.toml
WUJI_JOINT = {
    "r_thumb_cmc_flex": (0.620, 1.457e-4), "r_thumb_cmc_abd": (0.532, 1.366e-4), "r_thumb_mcp": (0.332, 1.274e-4),
    "r_thumb_ip": (0.200, 8.77e-5),
    "r_index_finger_mcp_flex": (0.620, 1.13e-4), "r_middle_finger_mcp_flex": (0.620, 2.01e-4),
    "r_ring_finger_mcp_flex": (0.620, 1.39e-4), "r_pinky_mcp_flex": (0.669, 9.7e-5),
    "r_index_finger_mcp_abd": (0.251, 5.1e-5), "r_middle_finger_mcp_abd": (0.251, 7.1e-5),
    "r_ring_finger_mcp_abd": (0.251, 3.5e-5), "r_pinky_mcp_abd": (0.167, 3.8e-5),
    "r_index_finger_pip": (0.251, 4.8e-5), "r_middle_finger_pip": (0.251, 6.1e-5),
    "r_ring_finger_pip": (0.251, 5.2e-5), "r_pinky_pip": (0.167, 4.7e-5),
    "r_index_finger_dip": (0.251, 7.9e-5), "r_middle_finger_dip": (0.251, 5.7e-5),
    "r_ring_finger_dip": (0.251, 6.0e-5), "r_pinky_dip": (0.167, 4.7e-5),
}
HAND_KP = H.HAND_KP                                # N m/rad (wuji-sim pen-spin policy kp 3.0; demo 1.0)
HAND_KD = H.HAND_KD                                # N m s/rad
HAND_EFFORT_SCALE = H.HAND_EFFORT_SCALE            # x wuji-sim torque limits (why: hand_subtests.py results)
HAND_MU = H.HAND_MU                                 # finger friction (r1pro_hand.py: why 1.0, not wuji-sim's 0.7)


def api(prim, name):
    if name not in prim.GetAppliedSchemas():
        prim.AddAppliedSchema(name)


def attr(prim, name, typ, value):
    a = prim.GetAttribute(name)
    if not a:
        a = prim.CreateAttribute(name, typ, custom=False)
    a.Set(value)


def drive(prim, kind, kp, kd, fmax, target=0.0):
    d = UsdPhysics.DriveAPI.Apply(prim, kind)
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr().Set(float(kp))
    d.CreateDampingAttr().Set(float(kd))
    d.CreateMaxForceAttr().Set(float(fmax))
    d.CreateTargetPositionAttr().Set(float(target))


def build(root_dir: str, level: int = 9) -> str:
    """level < 9: debug bisect builds (r1pro_wuji_L<level>.usda); 0 = xrobot run_xrobot.py replica"""
    out = os.path.join(root_dir, OUT_NAME if level >= 9 else OUT_NAME.replace(".usda", f"_L{level}.usda"))
    for rel in (R1_REL, HAND_REL):
        if not os.path.exists(os.path.join(root_dir, rel)):
            raise SystemExit(f"missing {os.path.join(root_dir, rel)}")
    layer = Sdf.Layer.CreateNew(out) if not os.path.exists(out) else Sdf.Layer.FindOrOpen(out)
    layer.Clear()
    st = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    rob = st.DefinePrim(ROOT, "Xform")
    rob.GetReferences().AddReference("./" + R1_REL, Sdf.Path("/r1pro"))
    st.SetDefaultPrim(rob)
    layer.customLayerData = {"generated_by": "create_bmk tools/r1pro/build_r1pro_wuji.py",
                             "sources": "r1pro: behavior-1k/omnigibson-robot-assets (MIT); hand: wuji-technology/"
                                        "wuji-description v2026.12.7 (MIT); gains: OmniGibson (MIT), wuji-sim (Apache-2.0)"}

    # 1. drop the right gripper (+ camera, eef frame)
    for n in REMOVE:
        p = st.GetPrimAtPath(f"{ROOT}/{n}")
        if not p:
            raise SystemExit(f"no {ROOT}/{n} in r1pro.usda")
        p.SetActive(False)
    # joints left pointing at a removed body (right_arm_link7/right_gripper_joint): PhysX reads a missing body as the
    # world -> link7 pinned in space, the arm exploded (12-07 bisect); drop them too
    for p in list(st.Traverse()):
        if p.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(p)
            tg = j.GetBody0Rel().GetTargets() + j.GetBody1Rel().GetTargets()
            if any(not st.GetPrimAtPath(t) or not st.GetPrimAtPath(t).IsActive() for t in tg):
                print("[build] drop joint", p.GetPath())
                p.SetActive(False)

    # 2. articulation root: link base_footprint_x -> world fixed joint
    bx = st.GetPrimAtPath(f"{ROOT}/base_footprint_x")
    bx.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    if "PhysxArticulationAPI" in bx.GetAppliedSchemas():
        bx.RemoveAppliedSchema("PhysxArticulationAPI")
    # body0 = the robot root Xform (not a rigid body -> static anchor, joint frame in its frame): the anchor follows
    # the /World/Robot placement (a world joint with no body0 has its frame in world coordinates -> snaps to the origin)
    fj = UsdPhysics.FixedJoint.Define(st, f"{ROOT}/root_fix")
    xc0 = UsdGeom.XformCache()
    bx_in_rob = xc0.GetLocalToWorldTransform(bx) * xc0.GetLocalToWorldTransform(rob).GetInverse()
    if level >= 1:
        fj.CreateBody0Rel().SetTargets([rob.GetPath()])
    fj.CreateBody1Rel().SetTargets([bx.GetPath()])
    tr, rq = bx_in_rob.ExtractTranslation(), bx_in_rob.ExtractRotationQuat()
    fj.CreateLocalPos0Attr().Set(Gf.Vec3f(*tr))
    fj.CreateLocalRot0Attr().Set(Gf.Quatf(rq.GetReal(), *rq.GetImaginary()))
    fj.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
    fj.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
    rf = fj.GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(rf)
    api(rf, "PhysxArticulationAPI")
    attr(rf, "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool, False)
    if level >= 3:
        attr(rf, "physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int, 32)
        attr(rf, "physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int, 4)
        attr(rf, "physxArticulation:sleepThreshold", Sdf.ValueTypeNames.Float, 0.0)
        attr(rf, "physxArticulation:stabilizationThreshold", Sdf.ValueTypeNames.Float, 0.0)

    # 3. hand
    hand = st.DefinePrim(HAND, "Xform")
    hand.GetReferences().AddReference("./" + HAND_REL)
    st.GetPrimAtPath(f"{HAND}/root_joint").SetActive(False)       # world fixed joint + the hand's articulation root
    for p in Usd.PrimRange(hand):
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if "PhysxArticulationAPI" in p.GetAppliedSchemas():
                p.RemoveAppliedSchema("PhysxArticulationAPI")
    # place the hand so r_mount sits at the mount pose (rest pose of the USD) -> no snap at the first step
    xc = UsdGeom.XformCache()
    link7 = st.GetPrimAtPath(f"{ROOT}/{MOUNT_LINK}")
    w_l7 = xc.GetLocalToWorldTransform(link7)
    w_rob = xc.GetLocalToWorldTransform(rob)
    mount_off = Gf.Matrix4d().SetTranslate(Gf.Vec3d(*MOUNT_XYZ))
    w_mount = mount_off * w_l7                                     # row-vector convention: local * parent
    rm = st.GetPrimAtPath(f"{HAND}/r_mount")
    hand_local_rm = xc.GetLocalToWorldTransform(rm) * xc.GetLocalToWorldTransform(hand).GetInverse()
    hand_world = hand_local_rm.GetInverse() * w_mount
    hand_in_rob = hand_world * w_rob.GetInverse()
    hx = UsdGeom.Xformable(hand)
    hx.ClearXformOpOrder()
    hx.AddTransformOp().Set(hand_in_rob)
    hm = UsdPhysics.FixedJoint.Define(st, f"{ROOT}/right_hand_mount")
    hm.CreateBody0Rel().SetTargets([link7.GetPath()])
    hm.CreateBody1Rel().SetTargets([rm.GetPath()])
    hm.CreateLocalPos0Attr().Set(Gf.Vec3f(*MOUNT_XYZ))
    hm.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
    hm.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
    hm.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))

    # 4. drives
    hand_joints = []
    for p in Usd.PrimRange(rob):
        n = p.GetName()
        if (p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint)) and level == 0:   # xrobot replica
            kind = "angular" if p.IsA(UsdPhysics.RevoluteJoint) else "linear"
            s = D2R if kind == "angular" else 1.0
            if n in WUJI_JOINT:
                drive(p, kind, 50 * D2R, 5 * D2R, 2.0); hand_joints.append(n)
            elif n in LOCKED:
                drive(p, LOCKED[n], 1e8, 1e6, 1e9)
            elif n in BASE_LIN + BASE_ROT:
                drive(p, kind, 1e6 * s, 1e5 * s, 1e7)
            else:
                drive(p, kind, 1e4 * s, 1e3 * s, 1e5)
        elif p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint):
            if level >= 2:
                api(p, "PhysxJointAPI")
            if n in WUJI_JOINT:
                eff, arm = WUJI_JOINT[n]
                drive(p, "angular", HAND_KP * D2R, HAND_KD * D2R, eff * HAND_EFFORT_SCALE)
                if level >= 2:
                    attr(p, "physxJoint:armature", Sdf.ValueTypeNames.Float, arm)
                    attr(p, "physxJoint:jointFriction", Sdf.ValueTypeNames.Float, 0.0)
                hand_joints.append(n)
            elif n in BASE_LIN:
                drive(p, "linear", OG_KP, OG_KD, BASE_FORCE)
                if level >= 2:
                    attr(p, "physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float, BASE_VLIN)
            elif n in BASE_ROT:
                drive(p, "angular", OG_KP * D2R, OG_KD * D2R, BASE_FORCE)
                if level >= 2:
                    attr(p, "physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float, BASE_VROT_DEG)
            elif n in LOCKED:
                k = LOCKED[n]
                drive(p, k, 1e8, 1e6, 1e9)
            else:                                                  # torso / arms / left gripper fingers
                kind = "angular" if p.IsA(UsdPhysics.RevoluteJoint) else "linear"
                d = UsdPhysics.DriveAPI.Get(p, kind)
                fmax = d.GetMaxForceAttr().Get() if d else None    # URDF effort limit (torso 100, arm 55/25/18, finger 100)
                s = D2R if kind == "angular" else 1.0
                fmax = fmax if fmax and math.isfinite(fmax) else 100.0
                if n.startswith(("torso_joint", "right_arm_joint", "left_arm_joint")):
                    fmax *= BODY_EFFORT_SCALE
                drive(p, kind, OG_KP * s, OG_KD * s, fmax)
    if len(hand_joints) != 20:
        raise SystemExit(f"hand revolute joints {len(hand_joints)} != 20")

    # 5. bodies: no gravity, contact report; wheels without collision; hand friction
    mat = UsdShade.Material.Define(st, f"{ROOT}/right_hand_material")
    mp = mat.GetPrim()
    UsdPhysics.MaterialAPI.Apply(mp)
    attr(mp, "physics:staticFriction", Sdf.ValueTypeNames.Float, HAND_MU)
    attr(mp, "physics:dynamicFriction", Sdf.ValueTypeNames.Float, HAND_MU)
    attr(mp, "physics:restitution", Sdf.ValueTypeNames.Float, 0.0)
    for p in list(Usd.PrimRange(hand)) if level >= 3 else []:     # instanced collider Xforms -> editable meshes
        if p.IsInstance():
            p.SetInstanceable(False)
    n_body = n_wheel = n_hcol = 0
    for p in Usd.PrimRange(rob):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            api(p, "PhysxRigidBodyAPI")
            attr(p, "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, True)
            api(p, "PhysxContactReportAPI")
            attr(p, "physxContactReport:threshold", Sdf.ValueTypeNames.Float, 0.0)
            n_body += 1
            if level >= 3 and p.GetPath().HasPrefix(Sdf.Path(HAND)) and p.HasAPI(UsdPhysics.MassAPI):
                m = UsdPhysics.MassAPI(p).GetMassAttr().Get()
                if m is not None and m < 1e-4:                     # tip frames 1e-7 kg -> 0.1 g (solver conditioning)
                    UsdPhysics.MassAPI(p).GetMassAttr().Set(1e-4)
        if p.HasAPI(UsdPhysics.CollisionAPI):
            if "wheel" in p.GetPath().pathString:
                attr(p, "physics:collisionEnabled", Sdf.ValueTypeNames.Bool, False)
                n_wheel += 1
            elif p.GetPath().HasPrefix(Sdf.Path(HAND)):
                UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
                api(p, "PhysxCollisionAPI")
                attr(p, "physxCollision:contactOffset", Sdf.ValueTypeNames.Float, 0.002)
                attr(p, "physxCollision:restOffset", Sdf.ValueTypeNames.Float, 0.0)
                n_hcol += 1

    # 6. TCP frames (right_arm_link7)
    for name, typ in (("right_tcp", "power"), ("right_tcp_pinch", "pinch")):
        t = UsdGeom.Xform.Define(st, f"{ROOT}/{MOUNT_LINK}/{name}")
        t.ClearXformOpOrder()
        t.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*H.TYPES[typ]["tcp_xyz"]))
    layer.Save()
    print(f"[build] {out}: bodies {n_body}, wheel colliders off {n_wheel}, hand colliders {n_hcol}, hand joints "
          f"{len(hand_joints)}, hand kp {HAND_KP} kd {HAND_KD} effort x{HAND_EFFORT_SCALE}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the robot/galaxea_r1pro dir holding r1pro/ and wuji_hand2_2/")
    ap.add_argument("--level", type=int, default=9, help="debug bisect level (see build)")
    ap.add_argument("--copy_to", nargs="*", default=[], help="other galaxea_r1pro dirs to copy the usda into")
    a = ap.parse_args()
    out = build(a.root, a.level)
    for d in a.copy_to:
        shutil.copy2(out, os.path.join(d, OUT_NAME))
        print("[build] copied to", os.path.join(d, OUT_NAME))


if __name__ == "__main__":
    main()
