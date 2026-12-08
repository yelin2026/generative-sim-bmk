#!/usr/bin/env python3
"""G2 + Wuji hands (genie's official G2_crsB_wuji robot) as a pinch jaw for bmkgen (hand preset "wuji").

Same interface as tools/dexhand/build_g2_sharpa.py: a USD layer over genie_sim_assets/robot/G2_crsB_wuji/robot_fix.usda
adds the G2 90d gripper drive joints (idx72 / idx32_gripper_*_outer_joint1, limits -52.1..0 deg) on small drive links
at the arm flanges, makes the thumb / index / middle joints PhysX mimic joints of them (fit of the pinch synergy,
tools/dexhand/hand_synergy.py), holds ring / pinky curled, adds gripper_*_center_link at the pinch centre and turns
off self collision inside each hand. The arm is the 90d arm (identical URDF chain), so genie's G2_crsB_90d IK, the bmk
hook, primitives.jaw_q (hand linear map) and the oracle's 0 open .. -0.909 closed command all apply unchanged.

Outputs: <assets>/robot/G2_crsB_wuji_pinch/{robot.usda, G2_crsB_wuji_pinch.urdf, hand_model.json, robot_card.json}
         <genie>/.../app/robot_cfg/G2_crsB_90d_wuji_wbc.json
  python tools/dexhand/build_g2_wuji.py --synergy-dir bmkgen/data/dexhand --card-template <90d robot_card.json>
"""
import argparse
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand_fk as HF  # noqa: E402
from hand_specs import ASSETS, GENIE_CFG, spec  # noqa: E402

SIDES = {"right": {"s": "r", "drive": "idx72_gripper_r_outer_joint1", "center_joint": "idx92_gripper_r_center_joint"},
         "left": {"s": "l", "drive": "idx32_gripper_l_outer_joint1", "center_joint": "idx52_gripper_l_center_joint"}}
GRIP_Q_CLOSED = -0.909
W_OPEN = 0.06
MIMIC_HZ = float(os.environ.get("BUILD_MIMIC_HZ", "300"))
DRIVE_MASS = float(os.environ.get("BUILD_DRIVE_MASS", "0.2"))
DRIVE_I = float(os.environ.get("BUILD_DRIVE_I", "1e-3"))     # drive link inertia (the mimic stiffness scales with it)
INIT_STATE = os.environ.get("BUILD_INIT_STATE", "0") == "1"
HARD_LIMITS = os.environ.get("BUILD_HARD_LIMITS", "0") == "1"
DRIVE = {"stiffness": 100.0, "damping": 20.0, "maxForce": 15.0}     # the 90d gripper drive (robot_full_body_collision)
CAMERAS = ["/genie/head_link3/Head_Front_Camera", "/genie/hand_l_base_link/Left_Camera", "/genie/hand_r_base_link/Right_Camera"]
OUT_DIR = os.environ.get("BUILD_OUT_DIR", "robot/G2_crsB_wuji_pinch")


def jaw_q(width):
    return round(GRIP_Q_CLOSED * (1.0 - min(max(float(width), 0.0), W_OPEN) / W_OPEN), 4)


def center_frame(c, a):
    a = np.asarray(a, float) / np.linalg.norm(a)
    z = np.array([0.0, 0.0, 1.0]) - a[2] * a
    z /= np.linalg.norm(z)
    T = np.eye(4); T[:3, :3] = np.column_stack([np.cross(a, z), a, z]); T[:3, 3] = c
    return T


def fit_side(syn, sp):
    rows = [r for r in syn["table"] if 0.02 - 1e-9 <= r["w"] <= W_OPEN + 1e-9]
    qd = np.array([jaw_q(r["w"]) for r in rows])
    Q = np.array([r["q"] for r in rows])
    coef, *_ = np.linalg.lstsq(np.column_stack([qd, np.ones_like(qd)]), Q, rcond=None)
    g, o = coef[0], coef[1]
    c, a = np.array(syn["c"]), np.array(syn["a"])
    chk = []
    for r, q_d in zip(rows, qd):
        t, i, m = HF.pad_contacts(sp, HF.hand_q(sp, g * q_d + o), c, a)
        im = (i + m) / 2
        chk.append({"w": r["w"], "q_drive": round(float(q_d), 4), "width_at_q": round(float(np.linalg.norm(im - t)), 4),
                    "centre_err_m": round(float(np.linalg.norm((t + im) / 2 - c)), 4)})
    return {"joints": syn["joints"], "gear": g.tolist(), "offset": o.tolist(), "check": chk}


def tip_geometry(sp, fit, T_fc):
    Ti = np.linalg.inv(T_fc)
    out = []
    pads = HF.pad_links(sp)
    for w in np.arange(W_OPEN, -1e-9, -0.015):
        q_d = jaw_q(w)
        q = HF.hand_q(sp, np.array(fit["gear"]) * q_d + np.array(fit["offset"]))
        wp = HF.world_points(sp, q, HF.hand_links(sp))
        allp = np.vstack([v @ Ti[:3, :3].T + Ti[:3, 3] for v in wp.values()])
        body = np.vstack([v @ Ti[:3, :3].T + Ti[:3, 3] for l, v in wp.items() if l not in pads])
        mid = body[(np.abs(body[:, 1]) < min(0.035, max(0.005, w / 2 - 0.005))) & (np.abs(body[:, 0]) < 0.02) & (body[:, 2] < 0)]
        out.append({"w": round(float(w), 3), "tip_below_center_m": round(float(allp[:, 2].max()), 4),
                    "palm_above_center_m": round(float(-mid[:, 2].max()), 4) if len(mid) else None,
                    "open_half_m": round(float(np.abs(allp[:, 1]).max()), 4),
                    "x_min_m": round(float(allp[:, 0].min()), 4), "x_max_m": round(float(allp[:, 0].max()), 4)})
    return out


def build_usd(out: Path, base_usd: Path, model: dict):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    out.parent.mkdir(parents=True, exist_ok=True)
    base = Usd.Stage.Open(str(base_usd))
    layer = Sdf.Layer.FindOrOpen(str(out)) if out.exists() else Sdf.Layer.CreateNew(str(out))
    layer.Clear()
    layer.subLayerPaths.append(os.path.relpath(base_usd, out.parent))
    stage = Usd.Stage.Open(layer)
    stage.SetEditTarget(layer)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/genie"))
    stage.SetMetadata("metersPerUnit", 1.0)
    stage.SetMetadata("upAxis", "Z")
    layer.documentation = ("G2 crsB + Wuji hands (genie G2_crsB_wuji) as a pinch jaw for bmkgen (hand preset wuji), "
                           "built by create_bmk tools/dexhand/build_g2_wuji.py")
    # genie's predictive chassis control needs the 90d robot's wheel parking (G2_crsB_wuji has none: 12-07 s8
    # episodes stopped at start with "Predictive chassis pose control requires ... wheelParking:enabled=true")
    src_stage = Usd.Stage.Open(str(base_usd.parent.parent / "G2_crsB_90d" / "robot_full_body_collision.usda"))
    src = src_stage.GetPrimAtPath("/genie")
    g = stage.OverridePrim("/genie")
    for at in src.GetAttributes():
        n = at.GetName()
        if not (n.startswith("wheelParking:") or n == "omni:scripting:scripts"):
            continue
        v = at.Get()
        rel = lambda a_: Sdf.AssetPath(os.path.relpath(str(base_usd.parent.parent / "G2_crsB_90d" / a_.path.lstrip("./")), out.parent))
        if isinstance(v, Sdf.AssetPath):
            v = rel(v)
        elif n == "omni:scripting:scripts":
            v = Sdf.AssetPathArray([rel(x) for x in v])
        g.CreateAttribute(n, at.GetTypeName()).Set(v)
    # ... and its chassis: G2_crsB_wuji is the table-top variant, its wheel joints are locked (limits 0..0, 1.7 Nm/deg
    # drives); 12-08 wuji_grs1 s8: the base never moved. Copy the 90d wheel joint drives / limits.
    for jp_ in src_stage.GetPrimAtPath("/genie/joints").GetChildren():
        if "chassis" not in jp_.GetName() or not base.GetPrimAtPath(jp_.GetPath()).IsValid():
            continue
        dst = stage.OverridePrim(jp_.GetPath())
        for at in jp_.GetAttributes():
            n = at.GetName()
            if (n.startswith(("drive:", "physxJoint:", "physxLimit:")) or n in ("physics:lowerLimit", "physics:upperLimit")) \
                    and at.HasAuthoredValue():
                dst.CreateAttribute(n, at.GetTypeName()).Set(at.Get())
    cache = UsdGeom.XformCache()
    T_g = cache.GetLocalToWorldTransform(base.GetPrimAtPath("/genie"))
    for side, cfg in SIDES.items():
        s, m = cfg["s"], model["sides"][side]
        sp = spec("wuji", side)
        T_e0 = cache.GetLocalToWorldTransform(base.GetPrimAtPath(f"/genie/arm_{s}_end_link")) * T_g.GetInverse()
        # drive link + the 90d drive joint
        dl = stage.DefinePrim(f"/genie/gripper_{s}_drive_link", "Xform")
        UsdPhysics.RigidBodyAPI.Apply(dl)
        ma = UsdPhysics.MassAPI.Apply(dl); ma.CreateMassAttr(DRIVE_MASS)
        ma.CreateDiagonalInertiaAttr(Gf.Vec3f(DRIVE_I, DRIVE_I, DRIVE_I))
        x = UsdGeom.Xformable(dl); x.ClearXformOpOrder(); x.AddTransformOp().Set(T_e0)
        dpath = f"/genie/joints/{cfg['drive']}"
        dj = UsdPhysics.RevoluteJoint.Define(stage, dpath)
        dj.CreateAxisAttr("Z")
        dj.CreateBody0Rel().SetTargets([f"/genie/arm_{s}_end_link"])
        dj.CreateBody1Rel().SetTargets([dl.GetPath()])
        dj.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.02)); dj.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
        dj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0)); dj.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        dj.CreateLowerLimitAttr(math.degrees(GRIP_Q_CLOSED) - 0.03); dj.CreateUpperLimitAttr(0.0)
        dr = UsdPhysics.DriveAPI.Apply(dj.GetPrim(), "angular")
        dr.CreateTypeAttr("force"); dr.CreateStiffnessAttr(DRIVE["stiffness"]); dr.CreateDampingAttr(DRIVE["damping"])
        dr.CreateMaxForceAttr(DRIVE["maxForce"]); dr.CreateTargetPositionAttr(0.0)
        # centre link at the pinch centre
        e2c = np.array(m["e2c"])
        cl = stage.DefinePrim(f"/genie/gripper_{s}_center_link", "Xform")
        UsdPhysics.RigidBodyAPI.Apply(cl)
        ma = UsdPhysics.MassAPI.Apply(cl); ma.CreateMassAttr(0.001); ma.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-6, 1e-6, 1e-6))
        Gc = Gf.Matrix4d(*[float(v) for v in e2c.T.reshape(-1)])
        x = UsdGeom.Xformable(cl); x.ClearXformOpOrder(); x.AddTransformOp().Set(Gc * T_e0)
        cj = UsdPhysics.FixedJoint.Define(stage, f"/genie/joints/{cfg['center_joint']}")
        cj.CreateBody0Rel().SetTargets([f"/genie/arm_{s}_end_link"]); cj.CreateBody1Rel().SetTargets([cl.GetPath()])
        qx, qy, qz, qw = R.from_matrix(e2c[:3, :3]).as_quat()
        cj.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in e2c[:3, 3]]))
        cj.CreateLocalRot0Attr(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))
        cj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0)); cj.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        # thumb / index / middle mimic the drive (offset in degrees, see build_g2_sharpa); limits widened to the fit
        lim = HF.limits(sp["urdf"])
        qs = np.linspace(GRIP_Q_CLOSED, 0.0, 30)
        for j, g, o in zip(m["fit"]["joints"], m["fit"]["gear"], m["fit"]["offset"]):
            if os.environ.get("BUILD_NO_MIMIC"):          # sub-test: the robot without the coupling
                break
            jp = stage.OverridePrim(f"/genie/joints/{j}")
            jp.AddAppliedSchema("PhysxMimicJointAPI:rotX")
            jp.CreateRelationship("physxMimicJoint:rotX:referenceJoint").SetTargets([dpath])
            jp.CreateAttribute("physxMimicJoint:rotX:referenceJointAxis", Sdf.ValueTypeNames.Token).Set("rotX")
            jp.CreateAttribute("physxMimicJoint:rotX:gearing", Sdf.ValueTypeNames.Float).Set(float(-g))
            jp.CreateAttribute("physxMimicJoint:rotX:offset", Sdf.ValueTypeNames.Float).Set(float(-math.degrees(o)))
            if INIT_STATE:        # start the follower where the coupling wants it at drive 0 (no first-step jump)
                jp.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(float(math.degrees(o)))
            if HARD_LIMITS:       # Wuji authors soft joint limits (physxLimit stiffness 1000): make them hard
                jp.CreateAttribute("physxLimit:angular:stiffness", Sdf.ValueTypeNames.Float).Set(0.0)
                jp.CreateAttribute("physxLimit:angular:damping", Sdf.ValueTypeNames.Float).Set(0.0)
            if MIMIC_HZ > 0:      # compliant mimic: the hard coupling blew the Wuji hand up at the first step; 30 Hz was too soft to grip (fingers stopped, drive closed through), 300 Hz tracks within 0.001 rad (sub-tests 12-07)
                jp.CreateAttribute("physxMimicJoint:rotX:naturalFrequency", Sdf.ValueTypeNames.Float).Set(MIMIC_HZ)
                jp.CreateAttribute("physxMimicJoint:rotX:dampingRatio", Sdf.ValueTypeNames.Float).Set(1.0)
            jp.CreateAttribute("drive:angular:physics:stiffness", Sdf.ValueTypeNames.Float).Set(0.0)
            jp.CreateAttribute("drive:angular:physics:damping", Sdf.ValueTypeNames.Float).Set(0.0)
            v = g * qs + o
            if v.min() < lim[j][0] or v.max() > lim[j][1]:
                jp.CreateAttribute("physics:lowerLimit", Sdf.ValueTypeNames.Float).Set(math.degrees(min(lim[j][0], v.min())) - 1.0)
                jp.CreateAttribute("physics:upperLimit", Sdf.ValueTypeNames.Float).Set(math.degrees(max(lim[j][1], v.max())) + 1.0)
        for j, v in m["hold"].items():
            jp = stage.OverridePrim(f"/genie/joints/{j}")
            jp.CreateAttribute("drive:angular:physics:targetPosition", Sdf.ValueTypeNames.Float).Set(math.degrees(v))
        # no self collision inside one hand
        links = [base.GetPrimAtPath(f"/genie/{l}") for l in HF.hand_links(sp)]
        links = [p for p in links if p.IsValid() and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        for p in links:
            fp = UsdPhysics.FilteredPairsAPI.Apply(stage.OverridePrim(p.GetPath()))
            fp.CreateFilteredPairsRel().SetTargets([q.GetPath() for q in links if q != p])
    layer.Save()


def build_urdf(out: Path, model: dict):
    tree = ET.parse(spec("wuji", "right")["urdf"])
    root = tree.getroot()
    root.set("name", "G2_crsB_wuji_pinch")
    for side, cfg in SIDES.items():
        s = cfg["s"]
        e2c = np.array(model["sides"][side]["e2c"])
        ET.SubElement(root, "link", {"name": f"gripper_{s}_center_link"})
        j = ET.SubElement(root, "joint", {"name": cfg["center_joint"], "type": "fixed"})
        ET.SubElement(j, "origin", {"xyz": " ".join(f"{v:.6f}" for v in e2c[:3, 3]),
                                    "rpy": " ".join(f"{v:.6f}" for v in R.from_matrix(e2c[:3, :3]).as_euler("xyz"))})
        ET.SubElement(j, "parent", {"link": f"arm_{s}_end_link"})
        ET.SubElement(j, "child", {"link": f"gripper_{s}_center_link"})
    tree.write(out, encoding="unicode")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default=ASSETS)
    ap.add_argument("--genie-cfg", default=GENIE_CFG)
    ap.add_argument("--synergy-dir", required=True)
    ap.add_argument("--card-template", default="")
    ap.add_argument("--sim-gap", default="0.075,0.01")
    ap.add_argument("--skip-usd", action="store_true")
    a = ap.parse_args()
    assets, rcfg = Path(a.assets).expanduser(), Path(a.genie_cfg).expanduser()
    outdir = assets / OUT_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    model = {"hand": "wuji", "mount_z_m": 0.0, "grip_q_closed": GRIP_Q_CLOSED, "wmax_m": W_OPEN, "w_open_m": W_OPEN,
             "cameras": CAMERAS, "sides": {}}
    for side in SIDES:
        sp = spec("wuji", side, str(assets), str(rcfg))
        syn = json.loads((Path(a.synergy_dir) / f"wuji_{side}.json").read_text())
        fit = fit_side(syn, sp)
        T_fc = center_frame(syn["c"], syn["a"])
        hold = dict(syn["extra"]); hold.update({j: 0.0 for j in syn["hold_zero"]})
        model["sides"][side] = {"c": syn["c"], "a": syn["a"], "e2c": T_fc.tolist(), "fit": fit, "hold": hold,
                                "tips": tip_geometry(sp, fit, T_fc)}
        print(f"[{side}] e2c xyz {np.round(T_fc[:3, 3], 4).tolist()} worst centre err "
              f"{max(r['centre_err_m'] for r in fit['check']) * 1000:.1f} mm")
        for r in fit["check"][::3]:
            print(f"   w {r['w']:.3f} q {r['q_drive']:+.3f} -> width {r['width_at_q']:.3f} centre err {r['centre_err_m'] * 1000:.1f} mm")
    (outdir / "hand_model.json").write_text(json.dumps(model, indent=1))
    build_urdf(outdir / "G2_crsB_wuji_pinch.urdf", model)
    d = json.loads((rcfg / "G2_crsB_90d_wbc.json").read_text())
    d["robot"]["robot_usd"] = f"{OUT_DIR}/robot.usda"
    cams = json.loads((rcfg / "G2_crsB_wuji.json").read_text())["camera"]
    d["camera"] = cams if isinstance(cams, dict) else d["camera"]
    d["gripper"]["gripper_name"] = {"left": "wuji_pinch", "right": "wuji_pinch"}
    d["gripper"]["finger_names"] = {"left": ["idx32_gripper_l_outer_joint1"], "right": ["idx72_gripper_r_outer_joint1"]}
    (rcfg / "G2_crsB_90d_wuji_wbc.json").write_text(json.dumps(d, indent=2) + "\n")
    if a.card_template:
        c = json.loads(Path(a.card_template).expanduser().read_text())
        go, gc = (float(v) for v in a.sim_gap.split(","))
        c["robot_id"] = "g2_crsb_90d_wuji"
        c["usd"] = str(outdir / "robot.usda")
        c["urdf"] = str(outdir / "G2_crsB_wuji_pinch.urdf")
        for side, cfg in SIDES.items():
            c["grippers"][side] = {"kind": "dex_pinch", "joints": [cfg["drive"]], "max_width_m": go, "min_width_m": gc,
                                   "max_force_n": None, "finger_length_m": 0.10, "source": "tools/dexhand/build_g2_wuji.py"}
        c.setdefault("control", {})["robot_cfg"] = "G2_crsB_90d_wuji_wbc.json"
        c["cameras"] = [{"name": p.split("/")[-1].replace("_Camera", ""), "prim": p, "link": p.split("/")[-2],
                         "resolution": [640, 400], "hz": 30, "source": "genie G2_crsB_wuji.json"} for p in CAMERAS]
        c["hand"] = {"name": "wuji", "model": str(outdir / "hand_model.json"),
                     "note": "genie G2_crsB_wuji hands driven as a pinch jaw (thumb vs index + middle), mimic joints on "
                             "the 90d gripper drive joint; arm = 90d arm, reach grids reused from the 90d card"}
        (outdir / "robot_card.json").write_text(json.dumps(c, indent=1))
    if not a.skip_usd:
        build_usd(outdir / "robot.usda", assets / "robot/G2_crsB_wuji/robot_fix.usda", model)
    print("wrote", outdir, rcfg / "G2_crsB_90d_wuji_wbc.json")


if __name__ == "__main__":
    main()
