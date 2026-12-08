#!/usr/bin/env python3
"""Build the Agibot G2 (crsB 90d body) + Sharpa Wave dexterous hands robot for bmkgen (hand preset "sharpa").

The hands replace the 90d jaw grippers 1:1 at the arm flanges (arm_*_end_link). They are driven as a virtual parallel
jaw ("pinch": thumb tip against the index + middle tips), so every consumer of the G2 gripper interface keeps working:

  * the 90d gripper drive joint idx72 / idx32_gripper_*_outer_joint1 is kept (same name, limits -52.1..0 deg, drive) but
    now turns a small massless drive link on the flange; all 13 thumb / index / middle joints are PhysX mimic joints of
    it (q_i = g_i * q_drive + o_i, fitted to the pinch synergy table, see tools/dexhand/sharpa_synergy.py), ring and
    pinky stay curled (own drives). genie's gripper command (0 open .. -0.909 closed), bmkgen.primitives.jaw_q(width),
    the bmk hook's open / closed test and genie's robot_type_mapping (cfg name contains G2_crsB_90d) work unchanged.
  * gripper_*_center_link (genie end_effector, hook gripper_center) is moved to the pinch centre: origin = c, y = the
    closing axis (thumb -> fingers), z = approach (the hand axis without its closing component), as the jaw centre frame.

Outputs (idempotent):
  <assets>/robot/G2_crsB_sharpa/robot_full_body_collision.usda   USD layer over robot/G2_crsB_90d (sublayer)
  <assets>/robot/G2_crsB_sharpa/G2_crsB_sharpa.urdf               kinematics for bmkgen (card / reach / posture)
  <assets>/robot/G2_crsB_sharpa/hand_model.json                    synergy, mimic fit, e2c, tip geometry
  <genie>/.../app/robot_cfg/G2_crsB_90d_sharpa_wbc.json            genie robot cfg (wbc body, sharpa hands)

  python tools/dexhand/build_g2_sharpa.py --assets ~/codes/genie_sim_assets --genie ~/codes/genie_sim \
      --synergy-dir bmkgen/data/dexhand
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from sharpa_fk import fk, pad_contacts  # noqa: E402

SIDES = {"right": {"s": "r", "drive": "idx72_gripper_r_outer_joint1", "center_joint": "idx92_gripper_r_center_joint",
                   "base_joint": "idx91_ee_r_joint"},
         "left": {"s": "l", "drive": "idx32_gripper_l_outer_joint1", "center_joint": "idx52_gripper_l_center_joint",
                  "base_joint": "idx51_ee_l_joint"}}
GRIP_Q_CLOSED = -0.909          # oracle_server --closed / genie gripper command fully closed
WMAX_FIT = 0.09                 # widths fitted into the mimic coupling
MOUNT_Z_M = 0.0                 # hand flange on the arm flange (arm_*_end_link)
DRIVE_LINK_MASS = 0.02


W_OPEN = 0.09                   # pad gap at drive 0 (fully open); the hand's width <-> drive map is linear


def jaw_q(width: float) -> float:
    """drive joint value for a pad gap `width`: 0 at W_OPEN .. GRIP_Q_CLOSED at 0 (bmkgen.dexhand.jaw_q)"""
    return round(GRIP_Q_CLOSED * (1.0 - min(max(float(width), 0.0), W_OPEN) / W_OPEN), 4)


def hand_urdf(sharpa: Path, side: str) -> Path:
    return sharpa / f"{side}_sharpa_wave" / f"{side}_sharpa_wave_with_flange.urdf"


def hand_usd(sharpa: Path, side: str) -> Path:
    return sharpa / f"{side}_sharpa_wave" / f"{side}_sharpa_wave_with_flange.usda"


def center_frame(c, a):
    """flange -> centre: y = closing axis a (thumb -> fingers), z = flange z minus its a component (approach)"""
    a = np.asarray(a, float) / np.linalg.norm(a)
    z = np.array([0.0, 0.0, 1.0]) - a[2] * a
    z /= np.linalg.norm(z)
    x = np.cross(a, z)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, a, z])
    T[:3, 3] = c
    return T


def fit_side(syn: dict, urdf: Path) -> dict:
    """linear mimic coupling q_i = g_i * q_drive + o_i over the synergy table (w <= WMAX_FIT), with its tip error"""
    rows = [r for r in syn["table"] if 0.02 - 1e-9 <= r["w"] <= WMAX_FIT + 1e-9]   # pads touch below 2 cm
    qd = np.array([jaw_q(r["w"]) for r in rows])
    Q = np.array([r["q"] for r in rows])
    A = np.column_stack([qd, np.ones_like(qd)])
    coef, *_ = np.linalg.lstsq(A, Q, rcond=None)
    g, o = coef[0], coef[1]
    P = syn["side"] + "_"
    c, a = np.array(syn["c"]), np.array(syn["a"])
    errs = []
    for r, q_d in zip(rows, qd):
        qq = dict(syn["extra"]); qq.update(dict(zip(syn["joints"], g * q_d + o)))
        t, i, mm = pad_contacts(str(urdf), syn["side"], qq, c, a)
        im = (i + mm) / 2
        wq = float(np.linalg.norm(im - t))
        errs.append({"w": r["w"], "q_drive": round(float(q_d), 4), "width_at_q": round(wq, 4),
                     "centre_err_m": round(float(np.linalg.norm((t + im) / 2 - c)), 4)})
    return {"joints": syn["joints"], "gear": g.tolist(), "offset": o.tolist(), "check": errs,
            "q_drive_range": [float(qd.min()), float(qd.max())]}


def _link_meshes(urdf: Path):
    """{link: [(T_link_mesh, vertices)]} of the collision meshes (trimesh, cached)"""
    import trimesh
    from sharpa_fk import T_of
    out = {}
    for l in ET.parse(urdf).getroot().findall("link"):
        for c in l.findall("collision"):
            m = c.find("geometry/mesh")
            if m is None:
                continue
            fn = m.get("filename")
            if fn.startswith("package://"):
                fn = fn.split("/", 3)[-1]
            p = (urdf.parent / fn) if not os.path.isabs(fn) else Path(fn)
            v = np.asarray(trimesh.load(str(p), force="mesh").vertices, float)
            if len(v) > 400:
                v = v[np.random.default_rng(0).choice(len(v), 400, replace=False)]
            out.setdefault(l.get("name"), []).append((T_of(c.find("origin")), v))
    return out


def tip_geometry(syn, fit, urdf: Path, T_fc):
    """hand collision mesh in the centre frame per jaw width: tip_below_center (deepest point along the approach z),
    palm_above_center (the nearest hand surface behind the centre between the pads, |y| < w/2 + 1 cm, |x| < 2 cm),
    open_half (largest |y|), x range"""
    P = syn["side"] + "_"
    Tinv = np.linalg.inv(T_fc)
    meshes = _link_meshes(urdf)
    out = []
    for r in syn["table"]:
        if r["w"] > WMAX_FIT + 1e-9:
            continue
        q_d = jaw_q(r["w"])
        qq = dict(syn["extra"]); qq.update(dict(zip(fit["joints"], np.array(fit["gear"]) * q_d + np.array(fit["offset"]))))
        o = fk(str(urdf), P + "hand_flange", qq)
        pts, body = [], []
        for ln, lst in meshes.items():
            if ln not in o:
                continue
            for Tm, v in lst:
                T = Tinv @ o[ln] @ Tm
                pts.append(v @ T[:3, :3].T + T[:3, 3])
                if not any(k in ln for k in ("_DP", "elastomer", "fingertip")):   # pads close onto the object
                    body.append(pts[-1])
        pts, bpts = np.vstack(pts), np.vstack(body)
        # palm side: the nearest non-pad hand surface behind the centre, between the pads (|y| < 3.5 cm: the open pads sit at 4.5 cm), in front of / behind the centre by < 2 cm
        mid = bpts[(np.abs(bpts[:, 1]) < min(0.035, max(0.005, r["w"] / 2 - 0.005))) & (np.abs(bpts[:, 0]) < 0.02) & (bpts[:, 2] < 0)]
        out.append({"w": r["w"], "tip_below_center_m": round(float(pts[:, 2].max()), 4),
                    "palm_above_center_m": round(float(-mid[:, 2].max()), 4) if len(mid) else None,
                    "open_half_m": round(float(np.abs(pts[:, 1]).max()), 4),
                    "x_min_m": round(float(pts[:, 0].min()), 4), "x_max_m": round(float(pts[:, 0].max()), 4)})
    return out


# ----------------------------------------------------------------------------------------------- USD
def build_usd(out: Path, base_usd: Path, sharpa: Path, model: dict):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    out.parent.mkdir(parents=True, exist_ok=True)
    base = Usd.Stage.Open(str(base_usd))
    layer = Sdf.Layer.CreateNew(str(out)) if not out.exists() else Sdf.Layer.FindOrOpen(str(out))
    layer.Clear()
    layer.subLayerPaths.append(os.path.relpath(base_usd, out.parent))
    stage = Usd.Stage.Open(layer)
    stage.SetEditTarget(layer)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/genie"))
    stage.SetMetadata("metersPerUnit", 1.0)
    stage.SetMetadata("upAxis", "Z")
    layer.documentation = ("Agibot G2 crsB 90d + Sharpa Wave hands (bmkgen hand preset sharpa), built by "
                           "create_bmk tools/dexhand/build_g2_sharpa.py. Hands driven as a virtual parallel jaw: "
                           "thumb/index/middle joints mimic the 90d gripper drive joint.")

    for side, cfg in SIDES.items():
        s = cfg["s"]
        m = model["sides"][side]
        # 1. the 90d jaw: every gripper_<s>_* link except the camera / centre, and its joints, off
        keep_links = {f"gripper_{s}_camera_link", f"gripper_{s}_center_link"}
        for p in base.GetPrimAtPath("/genie").GetChildren():
            n = p.GetName()
            if n.startswith(f"gripper_{s}_") and n not in keep_links:
                stage.OverridePrim(p.GetPath()).SetActive(False)
        drive_path = f"/genie/joints/{cfg['drive']}"
        for p in base.GetPrimAtPath("/genie/joints").GetChildren():
            n = p.GetName()
            if (f"gripper_{s}_" in n and n != cfg["drive"] and "camera" not in n and "center" not in n) or n == cfg["base_joint"]:
                stage.OverridePrim(p.GetPath()).SetActive(False)
        # 2. the hand, referenced under /genie/hand_<s> (its own articulation root joint off)
        hp = f"/genie/hand_{s}"
        hand = stage.DefinePrim(hp, "Xform")
        hand.GetReferences().AddReference(os.path.relpath(hand_usd(sharpa, side), out.parent), f"/{side}_sharpa_wave")
        # initial pose = the arm flange's in the robot's authored pose (rigs / tools read link poses before physics)
        cache = UsdGeom.XformCache()
        T_g = cache.GetLocalToWorldTransform(base.GetPrimAtPath("/genie"))
        T_e = cache.GetLocalToWorldTransform(base.GetPrimAtPath(f"/genie/arm_{s}_end_link"))
        T_rel = T_e * T_g.GetInverse()            # Gf row-vector convention: end link in /genie
        T_rel = Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0, MOUNT_Z_M)) * T_rel
        xf = UsdGeom.Xformable(hand)
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(T_rel)
        root_j = stage.OverridePrim(f"{hp}/root_joint")
        root_j.SetActive(False)
        # 3. mount: arm_<s>_end_link -> <side>_hand_flange
        mj = UsdPhysics.FixedJoint.Define(stage, f"{hp}/joints/hand_{s}_mount_joint")
        mj.CreateBody0Rel().SetTargets([f"/genie/arm_{s}_end_link"])
        mj.CreateBody1Rel().SetTargets([f"{hp}/{side}_hand_flange"])
        mj.CreateLocalPos0Attr(Gf.Vec3f(0, 0, MOUNT_Z_M))
        mj.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
        mj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        mj.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        # 4. drive link + the kept 90d drive joint (same name / limits / drive), now flange -> drive link
        dl = stage.DefinePrim(f"{hp}/gripper_{s}_drive_link", "Xform")
        UsdPhysics.RigidBodyAPI.Apply(dl)
        ma = UsdPhysics.MassAPI.Apply(dl)
        ma.CreateMassAttr(DRIVE_LINK_MASS)
        ma.CreateDiagonalInertiaAttr(Gf.Vec3f(2e-6, 2e-6, 2e-6))
        dj = stage.OverridePrim(drive_path)
        dj.GetRelationship("physics:body0").SetTargets([f"/genie/arm_{s}_end_link"])
        dj.GetRelationship("physics:body1").SetTargets([f"{hp}/gripper_{s}_drive_link"])
        for k, v in (("physics:localPos0", Gf.Vec3f(0, 0, 0.02)), ("physics:localPos1", Gf.Vec3f(0, 0, 0))):
            dj.CreateAttribute(k, Sdf.ValueTypeNames.Point3f).Set(v)
        for k in ("physics:localRot0", "physics:localRot1"):
            dj.CreateAttribute(k, Sdf.ValueTypeNames.Quatf).Set(Gf.Quatf(1, 0, 0, 0))
        # 5. fingers: thumb / index / middle mimic the drive; ring / pinky keep their own drives, curled
        for j, g, o in zip(m["fit"]["joints"], m["fit"]["gear"], m["fit"]["offset"]):
            jp = stage.OverridePrim(f"{hp}/joints/{j}")
            jp.AddAppliedSchema("PhysxMimicJointAPI:rotX")
            jp.CreateRelationship("physxMimicJoint:rotX:referenceJoint").SetTargets([drive_path])
            jp.CreateAttribute("physxMimicJoint:rotX:referenceJointAxis", Sdf.ValueTypeNames.Token).Set("rotX")
            # PhysX: q + gearing * q_ref + offset = 0; USD offset in DEGREES for revolute joints (sub-test T2b 12-07:
            # an offset in radians left every finger at offset/57.3)
            jp.CreateAttribute("physxMimicJoint:rotX:gearing", Sdf.ValueTypeNames.Float).Set(float(-g))
            jp.CreateAttribute("physxMimicJoint:rotX:offset", Sdf.ValueTypeNames.Float).Set(float(-math.degrees(o)))
            jp.CreateAttribute("drive:angular:physics:stiffness", Sdf.ValueTypeNames.Float).Set(0.0)
            jp.CreateAttribute("drive:angular:physics:damping", Sdf.ValueTypeNames.Float).Set(0.0)
        # mimic range: the linear coupling leaves a few joints up to ~3 deg past their limit at the ends of the drive
        # range (index MCP_AA open, thumb IP fully closed); a follower on its limit jams the drive -> widen to fit
        hl = ET.parse(hand_urdf(sharpa, side)).getroot()
        ulim = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
                for j in hl.findall("joint") if j.get("type") == "revolute"}
        qs = np.linspace(GRIP_Q_CLOSED, 0.0, 30)
        for j, g, o in zip(m["fit"]["joints"], m["fit"]["gear"], m["fit"]["offset"]):
            v = g * qs + o
            lo_, hi_ = ulim[j]
            if v.min() < lo_ or v.max() > hi_:
                jp = stage.OverridePrim(f"{hp}/joints/{j}")
                jp.CreateAttribute("physics:lowerLimit", Sdf.ValueTypeNames.Float).Set(math.degrees(min(lo_, v.min())) - 1.0)
                jp.CreateAttribute("physics:upperLimit", Sdf.ValueTypeNames.Float).Set(math.degrees(max(hi_, v.max())) + 1.0)
        # no self collision inside one hand (fingers are coupled; index / middle run within 1 mm of each other)
        links = [p for p in stage.GetPrimAtPath(hp).GetChildren() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        for p in links:
            fp = UsdPhysics.FilteredPairsAPI.Apply(p)
            fp.CreateFilteredPairsRel().SetTargets([q.GetPath() for q in links if q != p])
        for j, v in m["hold"].items():
            jp = stage.OverridePrim(f"{hp}/joints/{j}")
            jp.CreateAttribute("drive:angular:physics:targetPosition", Sdf.ValueTypeNames.Float).Set(math.degrees(v))
            jp.CreateAttribute("drive:angular:physics:stiffness", Sdf.ValueTypeNames.Float).Set(2.0)
            jp.CreateAttribute("drive:angular:physics:damping", Sdf.ValueTypeNames.Float).Set(0.05)
        # 6. gripper centre link at the pinch centre
        e2c = np.array(m["e2c"])
        cj = stage.OverridePrim(f"/genie/joints/{cfg['center_joint']}")
        qx, qy, qz, qw = R.from_matrix(e2c[:3, :3]).as_quat()
        cj.CreateAttribute("physics:localPos0", Sdf.ValueTypeNames.Point3f).Set(Gf.Vec3f(*[float(v) for v in e2c[:3, 3]]))
        cj.CreateAttribute("physics:localRot0", Sdf.ValueTypeNames.Quatf).Set(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))
        cl = stage.OverridePrim(f"/genie/gripper_{s}_center_link")
        cl.GetRelationship("physics:filteredPairs").SetTargets([])
        # authored (pre-physics) poses consistent with the joints: rigs / genie read the centre link before stepping
        T_e0 = T_e * T_g.GetInverse()
        Gc = Gf.Matrix4d(*[float(v) for v in e2c.T.reshape(-1)])         # numpy column-vector -> Gf row-vector
        for prim, T in ((cl, Gc * T_e0), (dl, T_e0)):
            x = UsdGeom.Xformable(prim)
            x.ClearXformOpOrder()
            x.AddTransformOp().Set(T)
    layer.Save()


# ----------------------------------------------------------------------------------------------- URDF
def build_urdf(out: Path, g2_urdf: Path, sharpa: Path, model: dict):
    tree = ET.parse(g2_urdf)
    root = tree.getroot()
    root.set("name", "G2_crsB_sharpa")
    for side, cfg in SIDES.items():
        s = cfg["s"]
        keep = {f"gripper_{s}_camera_link", f"gripper_{s}_center_link"}
        drop = {l.get("name") for l in root.findall("link") if l.get("name").startswith(f"gripper_{s}_") and l.get("name") not in keep}
        for l in list(root.findall("link")):
            if l.get("name") in drop:
                root.remove(l)
        for j in list(root.findall("joint")):
            ch = j.find("child").get("link")
            if ch in drop:
                root.remove(j)
            elif ch == f"gripper_{s}_center_link":
                j.find("parent").set("link", f"arm_{s}_end_link")
                e2c = np.array(model["sides"][side]["e2c"])
                o = j.find("origin")
                o.set("xyz", " ".join(f"{v:.6f}" for v in e2c[:3, 3]))
                o.set("rpy", " ".join(f"{v:.6f}" for v in R.from_matrix(e2c[:3, :3]).as_euler("xyz")))
        h = ET.parse(hand_urdf(sharpa, side)).getroot()
        hdir = hand_urdf(sharpa, side).parent
        for el in h:
            if el.tag not in ("link", "joint"):
                continue
            el = copy.deepcopy(el)
            for mesh in el.iter("mesh"):
                fn = mesh.get("filename")
                if fn.startswith("package://"):
                    fn = fn.split("/", 3)[-1]
                mesh.set("filename", str((hdir / fn).resolve()) if not os.path.isabs(fn) else fn)
            root.append(el)
        mj = ET.SubElement(root, "joint", {"name": f"hand_{s}_mount_joint", "type": "fixed"})
        ET.SubElement(mj, "origin", {"xyz": f"0 0 {MOUNT_Z_M}", "rpy": "0 0 0"})
        ET.SubElement(mj, "parent", {"link": f"arm_{s}_end_link"})
        ET.SubElement(mj, "child", {"link": f"{side}_hand_flange"})
    out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out, encoding="unicode")


def build_genie_cfg(out: Path, wbc_json: Path):
    d = json.loads(wbc_json.read_text())
    d["robot"]["robot_usd"] = "robot/G2_crsB_sharpa/robot_full_body_collision.usda"
    d["gripper"]["gripper_name"] = {"left": "sharpa_wave_pinch", "right": "sharpa_wave_pinch"}
    # the 90d inner joints are gone; genie only drives gripper_control_joint, finger_names[0] = the drive joint
    d["gripper"]["finger_names"] = {"left": ["idx32_gripper_l_outer_joint1"], "right": ["idx72_gripper_r_outer_joint1"]}
    out.write_text(json.dumps(d, indent=2) + "\n")


def build_card(out: Path, template: Path, assets: Path, genie: Path, model: dict, sim_gap: dict):
    """robot card (s3 provided card) of the sharpa robot from a G2 crsB 90d card: same body / arms / reach grids
    (the arm is unchanged; the reach grids were computed for the 90d centre, the hand's pinch centre sits within
    10 cm of it, s5 plan checks use the real TCP), grippers / usd / urdf / control of the hand"""
    d = json.loads(template.read_text())
    d["robot_id"] = "g2_crsb_90d_sharpa"
    d["usd"] = str(assets / "robot/G2_crsB_sharpa/robot_full_body_collision.usda")
    d["urdf"] = str(assets / "robot/G2_crsB_sharpa/G2_crsB_sharpa.urdf")
    for side, cfg in SIDES.items():
        s = cfg["s"]
        d["grippers"][side] = {"kind": "dex_pinch", "joints": [cfg["drive"]],
                               "max_width_m": float(sim_gap.get("open", W_OPEN)), "min_width_m": float(sim_gap.get("closed", 0.02)),
                               "max_force_n": None, "finger_length_m": 0.10, "source": "tools/dexhand/build_g2_sharpa.py"}
    c = d.setdefault("control", {})
    c["robot_cfg"] = "G2_crsB_90d_sharpa_wbc.json"
    for a in c.get("actions") or []:
        if "note" in a:
            a["note"] = "tool centre = end link @ hand_model.json e2c (Sharpa Wave pinch centre)"
    d.setdefault("source", {})["grippers"] = "code"
    d["hand"] = {"name": "sharpa", "model": str(assets / "robot/G2_crsB_sharpa/hand_model.json"),
                 "note": "Sharpa Wave 22-DoF hands driven as a pinch jaw (thumb vs index + middle), mimic joints on the "
                         "90d gripper drive joint; reach grids reused from the 90d card"}
    out.write_text(json.dumps(d, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--genie", required=True)
    ap.add_argument("--synergy-dir", required=True, help="sharpa_wave_{right,left}.json (tools/dexhand/sharpa_synergy.py)")
    ap.add_argument("--skip-usd", action="store_true")
    ap.add_argument("--card-template", default="", help="a G2 crsB 90d robot_card.json (s3) to derive the hand's card from")
    ap.add_argument("--sim-gap", default="0.084,0.018", help="pad gap open,closed measured by sharpa_subtests T2 (m)")
    a = ap.parse_args()
    assets, genie = Path(a.assets).expanduser(), Path(a.genie).expanduser()
    sharpa = assets / "robot" / "sharpa_wave_01"
    rcfg = genie / "source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg"
    outdir = assets / "robot" / "G2_crsB_sharpa"
    model = {"hand": "sharpa_wave_01", "mount_z_m": MOUNT_Z_M, "grip_q_closed": GRIP_Q_CLOSED, "wmax_m": WMAX_FIT,
             "w_open_m": W_OPEN, "sides": {}}
    for side in SIDES:
        syn = json.loads((Path(a.synergy_dir) / f"sharpa_wave_{side}.json").read_text())
        fit = fit_side(syn, hand_urdf(sharpa, side))
        T_fc = center_frame(syn["c"], syn["a"])
        T_ef = np.eye(4); T_ef[2, 3] = MOUNT_Z_M
        e2c = T_ef @ T_fc
        P = side + "_"
        allj = [j for j in syn["extra"]] + [P + "ring_MCP_AA", P + "pinky_MCP_AA"]
        hold = {j: float(syn["extra"].get(j, 0.0)) for j in allj}
        model["sides"][side] = {"c": syn["c"], "a": syn["a"], "e2c": e2c.tolist(), "fit": fit, "hold": hold,
                                "tips": tip_geometry(syn, fit, hand_urdf(sharpa, side), T_fc)}
        worst = max(r["centre_err_m"] for r in fit["check"])
        print(f"[{side}] e2c xyz {np.round(e2c[:3, 3], 4).tolist()}  mimic fit worst centre error {worst * 1000:.1f} mm")
        for r in fit["check"]:
            print(f"   w {r['w']:.3f} q_drive {r['q_drive']:+.3f} -> width {r['width_at_q']:.3f} centre err {r['centre_err_m'] * 1000:.1f} mm")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "hand_model.json").write_text(json.dumps(model, indent=1))
    build_urdf(outdir / "G2_crsB_sharpa.urdf", rcfg / "G2_crsB_90D" / "G2_crsB_90D.urdf", sharpa, model)
    build_genie_cfg(rcfg / "G2_crsB_90d_sharpa_wbc.json", rcfg / "G2_crsB_90d_wbc.json")
    if not a.skip_usd:
        build_usd(outdir / "robot_full_body_collision.usda", assets / "robot/G2_crsB_90d/robot_full_body_collision.usda", sharpa, model)
    if a.card_template:
        go, gc = (float(v) for v in a.sim_gap.split(","))
        build_card(outdir / "robot_card.json", Path(a.card_template).expanduser(), assets, genie, model, {"open": go, "closed": gc})
    print("wrote", outdir, rcfg / "G2_crsB_90d_sharpa_wbc.json")


if __name__ == "__main__":
    main()
