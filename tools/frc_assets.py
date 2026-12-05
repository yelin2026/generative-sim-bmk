"""FRC (force feedback / twisting) assets for bmkgen: articulated USDs built from primitives (PhysX has no threads).

  twist_bottle : bottle body (root link, 1.6 kg) + cap on a revolute joint about +Z with a static friction effort
                 (torque needed to turn it). Tightening = clockwise seen from above = negative joint angle; the joint
                 stops at the 'tight' limit.
  jam_jar      : jar body (root, 1.4 kg) -> lid_turn (revolute +Z, friction) -> lid (prismatic +Z, 0..0.25 m). A bayonet
                 keeps the lid on: a lug ring on the neck (280 deg) above one tab hanging under the lid. Lifting is
                 blocked until the lid is turned counter-clockwise >= ~155 deg (tab under the 80 deg gap); limit 190.
                 Self-collision is on (lid tab vs jar lug).
  screw_board  : board (root, 3 kg) with a screwdriver holder (4 walls) + screw (revolute +Z, friction, limits
                 -800..5 deg). Torque reaches the screw only through the tip's friction on the head: the tip must press
                 down (torsional patch radius on the head and the tip).
  screwdriver  : free rigid body, handle + shaft, stands in the holder tip down.

usage: python frc_assets.py <out_dir> [--friction-scale k]
"""
import math
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

# ---- calibration knobs (sub-tests T1-T3, see the report)
# 12-05 sub-tests T6/T8/T9: PhysX joint friction efforts grow with the joint load (screw locked at >= 10-20 N axial,
# caps locked under the finger clamp -> bottle turned on the table). Resistance is an angular drive with damping only
# (stiffness 0): torque = D * speed, independent of the load; joints hold still without a torque (T9c).
CAP_DAMPING = 0.05            # N*m*s/rad: cap / lid turned at ~0.5 rad/s needs ~0.025 N*m
LID_DAMPING = 0.05
SCREW_DAMPING = 0.02          # screw: the tip's friction torque mu*F*r_patch must carry it -> needs axial force (T9a)
TORSION_PATCH_M = 0.004
SCREW_HEAD_R = 0.016
CAP_LO_DEG = float(__import__("os").environ.get("FRC_CAP_LO_DEG", "-190"))   # cap tight stop (12-05: was -370; FRC-1 = half a turn)
GAP_M = 0.002                 # cap / lid / screw head clear of the part below (head on the plate locked the screw at 50 N)


def _mat_vis(stage, path, rgb, rough=0.5, metal=0.0):
    m = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/S")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return m


def _mat_phys(stage, path, mu_s, mu_d=None):
    m = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    api.CreateStaticFrictionAttr(mu_s)
    api.CreateDynamicFrictionAttr(mu_d if mu_d is not None else mu_s * 0.9)
    api.CreateRestitutionAttr(0.0)
    return m


def _bind(prim, vis=None, phys=None):
    b = UsdShade.MaterialBindingAPI.Apply(prim)
    if vis is not None:
        b.Bind(vis)
    if phys is not None:
        b.Bind(phys, UsdShade.Tokens.weakerThanDescendants, "physics")


def cyl(stage, path, r, h, z, vis=None, phys=None, collide=True, xy=(0.0, 0.0), torsion=None):
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(r)
    c.CreateHeightAttr(h)
    c.CreateAxisAttr("Z")
    c.AddTranslateOp().Set(Gf.Vec3d(xy[0], xy[1], z))
    p = c.GetPrim()
    if collide:
        UsdPhysics.CollisionAPI.Apply(p)
        if torsion:
            p.AddAppliedSchema("PhysxCollisionAPI")
            p.CreateAttribute("physxCollision:torsionalPatchRadius", Sdf.ValueTypeNames.Float).Set(torsion)
            p.CreateAttribute("physxCollision:minTorsionalPatchRadius", Sdf.ValueTypeNames.Float).Set(torsion)
    _bind(p, vis, phys)
    return p


def box(stage, path, size, center, yaw_deg=0.0, vis=None, phys=None, collide=True, visible=True):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*center))
    if yaw_deg:
        c.AddRotateZOp().Set(float(yaw_deg))
    c.AddScaleOp().Set(Gf.Vec3f(*size))
    p = c.GetPrim()
    if collide:
        UsdPhysics.CollisionAPI.Apply(p)
    if not visible:
        UsdGeom.Imageable(p).MakeInvisible()
    _bind(p, vis, phys)
    return p


def link(stage, path, mass, origin=(0.0, 0.0, 0.0)):
    x = UsdGeom.Xform.Define(stage, path)
    x.AddTranslateOp().Set(Gf.Vec3d(*origin))
    p = x.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(p)
    UsdPhysics.MassAPI.Apply(p).CreateMassAttr(mass)
    return p


def joint(stage, path, kind, b0, b1, pos0, lo, hi, friction=0.0, damping=0.0, pos1=(0, 0, 0)):
    J = (UsdPhysics.RevoluteJoint if kind == "rev" else UsdPhysics.PrismaticJoint).Define(stage, path)
    J.CreateBody0Rel().SetTargets([b0])
    J.CreateBody1Rel().SetTargets([b1])
    J.CreateAxisAttr("Z")
    J.CreateLocalPos0Attr(Gf.Vec3f(*pos0))
    J.CreateLocalPos1Attr(Gf.Vec3f(*pos1))
    J.CreateLocalRot0Attr(Gf.Quatf(1))
    J.CreateLocalRot1Attr(Gf.Quatf(1))
    J.CreateLowerLimitAttr(lo)
    J.CreateUpperLimitAttr(hi)
    p = J.GetPrim()
    ax = "angular" if kind == "rev" else "linear"
    if damping:                 # damping-only drive (units per degree for angular drives)
        d = UsdPhysics.DriveAPI.Apply(p, ax)
        d.CreateTypeAttr("force")
        d.CreateStiffnessAttr(0.0)
        d.CreateDampingAttr(damping * (math.pi / 180.0 if kind == "rev" else 1.0))
        d.CreateTargetVelocityAttr(0.0)
        d.CreateMaxForceAttr(1.0e6)
    return p


def new_stage(path, name):
    path.parent.mkdir(parents=True, exist_ok=True)
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, f"/{name}").GetPrim()
    st.SetDefaultPrim(root)
    return st, root


def art_root(root, self_collide=False):
    UsdPhysics.ArticulationRootAPI.Apply(root)
    root.AddAppliedSchema("PhysxArticulationAPI")
    root.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(bool(self_collide))
    root.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(32)
    root.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(4)


def twist_bottle(out: Path):
    st, root = new_stage(out / "twist_bottle" / "asset.usda", "twist_bottle")
    art_root(root)
    R = f"/twist_bottle"
    green = _mat_vis(st, R + "/Looks/body", (0.20, 0.55, 0.35), 0.3)
    white = _mat_vis(st, R + "/Looks/cap", (0.92, 0.92, 0.90), 0.6)
    label = _mat_vis(st, R + "/Looks/label", (0.95, 0.80, 0.25), 0.6)
    ph_body = _mat_phys(st, R + "/Looks/ph_body", 0.8)
    ph_cap = _mat_phys(st, R + "/Looks/ph_cap", 1.0)
    # body: base cylinder R 0.045 x 0.11, shoulder, neck R 0.014 up to z 0.165
    # 12-05: shorter body + 4 cm cap (was 0.15 body, 2.5 cm cap at 0.207..0.232): the closed fingertips sit ~5 cm below
    # the gripper centre, so a grasp centre high enough to keep them on the cap (0.264) left almost no IRM stance on
    # the store table (s5 1/7 in 3000 tries); now the grasp centre is 0.222 with the fingertips 5 mm above the cap bottom
    # 12-05: 3 kg (was 1.6): the clamp + twist pushed the 1.6 kg bottle ~2 cm per cycle and the regrasp missed the cap
    body = link(st, R + "/body", 3.0)
    cyl(st, R + "/body/main", 0.045, 0.11, 0.055, green, ph_body)
    cyl(st, R + "/body/label", 0.0455, 0.06, 0.06, label, collide=False)
    cyl(st, R + "/body/shoulder", 0.030, 0.025, 0.1225, green, ph_body)
    cyl(st, R + "/body/neck", 0.014, 0.030, 0.150, green, ph_body)
    # cap: R 0.020 x 0.060, sits on the neck top (z 0.167 .. 0.227); link origin = cap centre
    # 12-05: 6 cm high: the G2 hand height in the world varies +-1.5-2 cm for one arm posture (body compliance under the
    # arm load), the closed fingertips must land on the cap at every regrasp
    zc = 0.165 + GAP_M + 0.030
    cap = link(st, R + "/cap", 0.04, (0, 0, zc))
    cyl(st, R + "/cap/shell", 0.020, 0.060, 0.0, white, ph_cap)
    for k in range(12):      # grip ribs (visual)
        a = math.radians(30 * k)
        box(st, R + f"/cap/rib{k}", (0.002, 0.003, 0.056), (0.0201 * math.cos(a), 0.0201 * math.sin(a), 0.0), 30 * k,
            white, collide=False)
    joint(st, R + "/cap_joint", "rev", body.GetPath(), cap.GetPath(), (0, 0, zc), CAP_LO_DEG, 5.0,
          0.0, CAP_DAMPING)
    st.GetRootLayer().Save()


def jam_jar(out: Path):
    st, root = new_stage(out / "jam_jar" / "asset.usda", "jam_jar")
    art_root(root, self_collide=True)
    R = "/jam_jar"
    glass = _mat_vis(st, R + "/Looks/glass", (0.55, 0.12, 0.15), 0.15)
    lidc = _mat_vis(st, R + "/Looks/lid", (0.85, 0.65, 0.15), 0.35, 0.6)
    ph_jar = _mat_phys(st, R + "/Looks/ph_jar", 0.8)
    ph_lid = _mat_phys(st, R + "/Looks/ph_lid", 1.0)
    jar = link(st, R + "/jar", 1.4)
    # 12-05: lid 6 cm (was 7.2 cm: near the 9 cm max opening the fingers slid off it while turning)
    # 12-05: lid 3.6 cm high (was 2.4): the closed G2 fingertips sit ~3.9 cm below the gripper centre (rules.G2_TIP_DEPTH_BY_GAP);
    # with a 2.4 cm lid they covered only its top 7 mm and closed past it (frc3 L4: jaws fully shut, lid not held)
    RN, RL, HL = 0.022, 0.030, 0.056          # neck, lid radius, lid height (5.6 cm: hand height +-1.5-2 cm, see twist_bottle)
    cyl(st, R + "/jar/main", 0.040, 0.10, 0.05, glass, ph_jar)
    cyl(st, R + "/jar/shoulder", 0.032, 0.008, 0.104, glass, ph_jar)
    cyl(st, R + "/jar/neck", RN, 0.022, 0.119, glass, ph_jar)          # neck top z 0.130
    z_top = 0.130
    z_lb = z_top + GAP_M                       # lid bottom
    # lug ring: 14 boxes over -140..140 deg, radial RN-0.0005 .. RN+0.0035, z [z_top-0.004, z_top]
    r_l = RN + 0.0015
    for k in range(14):
        a = -130.0 + 20.0 * k
        box(st, R + f"/jar/lug{k}", (0.004, 2 * r_l * math.tan(math.radians(10.0)) + 0.0004, 0.004),
            (r_l * math.cos(math.radians(a)), r_l * math.sin(math.radians(a)), z_top - 0.002), a, glass, ph_jar)
    lid_turn = link(st, R + "/lid_turn", 0.005, (0, 0, z_lb))
    zc = z_lb + HL / 2
    lid = link(st, R + "/lid", 0.06, (0, 0, zc))
    cyl(st, R + "/lid/top", RL, HL, 0.0, lidc, ph_lid)
    cyl(st, R + "/lid/skirt", RL + 0.0002, 0.012, -HL / 2 - 0.006, lidc, collide=False)   # visual skirt over the lugs
    # tab at lid-local angle 0 under the lugs: radial RN+0.0015 .. RN+0.0065, z [z_top-0.0085, z_top-0.0055];
    # post outside the lug ring (radial RN+0.0045 .. RN+0.008) from the tab up to the lid
    box(st, R + "/lid/tab", (0.005, 0.008, 0.003), (RN + 0.004, 0.0, (z_top - 0.007) - zc), 0.0, lidc, ph_lid)
    box(st, R + "/lid/post", (0.0035, 0.008, z_lb - (z_top - 0.0085)), (RN + 0.0058, 0.0, ((z_lb + z_top - 0.0085) / 2) - zc),
        0.0, lidc, ph_lid)
    joint(st, R + "/lid_turn_joint", "rev", jar.GetPath(), lid_turn.GetPath(), (0, 0, z_lb), -5.0, 190.0,
          0.0, LID_DAMPING)
    joint(st, R + "/lid_lift_joint", "pri", lid_turn.GetPath(), lid.GetPath(), (0, 0, HL / 2), 0.0, 0.25)
    st.GetRootLayer().Save()


def screw_board(out: Path):
    st, root = new_stage(out / "screw_board" / "asset.usda", "screw_board")
    art_root(root)
    R = "/screw_board"
    wood = _mat_vis(st, R + "/Looks/wood", (0.72, 0.55, 0.35), 0.7)
    steel = _mat_vis(st, R + "/Looks/steel", (0.75, 0.75, 0.78), 0.3, 0.9)
    dark = _mat_vis(st, R + "/Looks/dark", (0.15, 0.15, 0.17), 0.6)
    ph_wood = _mat_phys(st, R + "/Looks/ph_wood", 0.8)
    ph_head = _mat_phys(st, R + "/Looks/ph_head", 1.2)
    board = link(st, R + "/board", 3.0)
    T = 0.03
    box(st, R + "/board/plate", (0.22, 0.14, T), (0.0, 0.0, T / 2), 0, wood, ph_wood)
    # holder at x = +0.07 (block 0.045 x 0.045 x 0.06, hole 0.012): 4 walls
    hx, hz, hw, hole = 0.07, 0.06, 0.045, 0.012
    wt = (hw - hole) / 2
    zc = T + hz / 2
    box(st, R + "/board/h_n", (hw, wt, hz), (hx, (hole + wt) / 2, zc), 0, dark, ph_wood)
    box(st, R + "/board/h_s", (hw, wt, hz), (hx, -(hole + wt) / 2, zc), 0, dark, ph_wood)
    box(st, R + "/board/h_e", (wt, hole, hz), (hx + (hole + wt) / 2, 0.0, zc), 0, dark, ph_wood)
    box(st, R + "/board/h_w", (wt, hole, hz), (hx - (hole + wt) / 2, 0.0, zc), 0, dark, ph_wood)
    # screw at x = -0.05: head R 0.009 x 0.005 above the plate (z T .. T+0.005), shank (visual)
    sx = -0.05
    zs = T + GAP_M + 0.0025
    screw = link(st, R + "/screw", 0.01, (sx, 0, zs))
    # 12-05: head R 0.016 (was 0.009): the screwdriver tilts 3-4 deg in the hand, its tip lands ~1.1 cm off the axis
    cyl(st, R + "/screw/head", SCREW_HEAD_R, 0.005, 0.0, steel, ph_head, torsion=TORSION_PATCH_M)
    box(st, R + "/screw/slot_a", (1.6 * SCREW_HEAD_R, 0.0015, 0.001), (0, 0, 0.0026), 0, dark, collide=False)
    box(st, R + "/screw/slot_b", (1.6 * SCREW_HEAD_R, 0.0015, 0.001), (0, 0, 0.0026), 90, dark, collide=False)
    joint(st, R + "/screw_joint", "rev", board.GetPath(), screw.GetPath(), (sx, 0, zs), -800.0, 5.0,
          0.0, SCREW_DAMPING)
    st.GetRootLayer().Save()


def screwdriver(out: Path):
    st, root = new_stage(out / "screwdriver" / "asset.usda", "screwdriver")
    R = "/screwdriver"
    red = _mat_vis(st, R + "/Looks/handle", (0.80, 0.15, 0.12), 0.5)
    steel = _mat_vis(st, R + "/Looks/steel", (0.75, 0.75, 0.78), 0.3, 0.9)
    ph_h = _mat_phys(st, R + "/Looks/ph_handle", 1.0)
    ph_tip = _mat_phys(st, R + "/Looks/ph_tip", 1.2)
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(0.08)
    # origin at the tip; shaft 0.085 (R 0.003), handle 0.09 (R 0.014) above it
    cyl(st, R + "/tip", 0.0035, 0.004, 0.002, steel, ph_tip, torsion=TORSION_PATCH_M)
    cyl(st, R + "/shaft", 0.003, 0.081, 0.004 + 0.0405, steel, ph_tip)
    cyl(st, R + "/handle", 0.014, 0.09, 0.085 + 0.045, red, ph_h)
    cyl(st, R + "/cap", 0.012, 0.006, 0.085 + 0.09 + 0.003, red, ph_h)
    st.GetRootLayer().Save()


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for f in (twist_bottle, jam_jar, screw_board, screwdriver):
        f(out)
        print("wrote", f.__name__)
