"""s3_robot: 机器人能力卡与可达图（v1: Agibot G2 crsB 90d, mobile）
Input : project.robot {id, platform, robot_cfg, urdf, usd, mobile, card?}
Output: artifacts/s3_robot/robot_card.json (RobotCard), reach_<arm>.npz (+ png slices), spec_sheet.json
provided(): project.robot.card given and complete -> skipped
  chains     : from the URDF (code): body joints idx01-05, arms idx21-27 / idx61-67, ee gripper_{l,r}_center_link;
               generic robots: name heuristics -> LLM over the joint list (llm) -> review
  gripper    : gp_90d angular gripper, control joints idx32/idx72, command 0 open .. -0.909 closed; max width from
               finger geometry at the open limit (code)
  base       : free wheeled base, POSE_DELTA [dx,dy,dyaw]; footprint ~0.75 x 0.64 m from the URDF base links (code)
  IK         : own batched DLS on the URDF chain (kin.py), body joints searched inside BODY_SEARCH; FK checked
               against genie HardIKFKSolver + WaistChain in geniesim4 (fk_check.json); elbow constraint
               |y| >= 0.17 in the torso frame (IK ignores self collision), torso pitch range
  reach map  : base-frame grid x height, top / side approach, body joints searched -> reachable mask + residuals
  control    : physics 120 Hz (genie app physics_step 60), control 30 Hz, actions EEF_ABS / JOINT_ABS / wheels;
               cameras head_front, Left, Right (from the genie robot_cfg json)
  spec sheet : Claude Code with web search fills the official-spec template (speed, payload, gripper force, DoF,
               sensors, interfaces) with source URLs (llm) -> every field `todo` until a person accepts it

Frames: the reach grid is in the base_link frame. base_link sits base_height_m above the floor (G2: 0.04 m, the
wheel contact; the USD root /genie is translated by the same 0.04), so world z = base z + base_height_m.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import kin, rules
from .. import shared_cache
from .. import provided as _provided_mod
from ..robots import g1 as G1
from ..robots import r1pro as R1
from ..schema import *  # noqa: F401,F403

needs_isaac = False
USES_LLM = True
PROJECT_KEYS: list = ["robot"]
PROVIDED = (("robot", "card"),)   # bmkgen/provided.py
CODE_DEPS: list = ["kin.py"]

STAGE = "s3_robot"
REACH_BOUNDS = ((0.0, 1.2), (-0.9, 0.9), (0.0, 1.9))      # base frame, metres
APPROACHES = ("top", "side")
COUNTER_Z_WORLD = 0.85

# ----------------------------------------------------------------------------- G2 crsB 90d profile
G2_BODY = [f"idx0{k}_body_joint{k}" for k in range(1, 6)]
G2_ARM = {"left": [f"idx2{k}_arm_l_joint{k}" for k in range(1, 8)],
          "right": [f"idx6{k}_arm_r_joint{k}" for k in range(1, 8)]}
G2_EE = {"left": "gripper_l_center_link", "right": "gripper_r_center_link"}
G2_GRIP_CTRL = {"left": "idx32_gripper_l_outer_joint1", "right": "idx72_gripper_r_outer_joint1"}
G2_GRIP_CLOSED_CMD = -0.909
# fallback init posture (genie robot_init_states.G2_STATES_1); read from genie_sim when available
G2_STATES_1 = {"body_state": [-0.83423, 1.2172, -0.18151424220741028, 0.0, 0.0],
               "init_arm": [0.739033, -0.717023, -1.524419, -1.537612, 0.27811, -0.925845, -0.839257,
                            -0.739033, -0.717023, 1.524419, -1.537612, -0.27811, -0.925845, 0.839257]}
# body postures used by the hand-made G2 BMKs (open_the_door waist, tuck arms) -> extra IK seeds
G2_DOOR_BODY = [-0.6981123166979405, 1.3523379066598955, -0.6, 0.0, 0.0]
G2_TUCK_ARM = {"left": [2.328, -1.647, -2.401, -2.299, -0.222, -0.801, 0.001],
               "right": [-2.328, -1.447, 1.601, -2.299, 0.222, -0.801, -0.001]}
# body joints the IK may move: the three pitch joints over (almost) their URDF range, roll locked (rarely used,
# small range), torso yaw limited to +-70 deg (the G1 waist search analogue, rules.WAIST_YAW_SEARCH_DEG)
G2_BODY_SEARCH_DEG_YAW = 70.0
G2_TORSO_PITCH = (-0.15, 0.75)       # j1+j2+j3 [rad]: keep the torso roughly upright (CoM over the base)
G2_ELBOW_Y = 0.17                    # |elbow y| in the torso frame (sim: right elbow hit the torso at -0.15)


def _is_g2(urdf: kin.URDF) -> bool:
    return all(j in urdf.joints for j in G2_BODY + G2_ARM["left"] + G2_ARM["right"]) and all(
        l in urdf.links for l in G2_EE.values())


def _genie_dirs(urdf_path: Path):
    """(robot_cfg dir, geniesim_benchmark package dir) when the URDF lives in genie_sim's app/robot_cfg"""
    cfg_dir = urdf_path.parent.parent
    return cfg_dir, cfg_dir.parent.parent


def _g2_init_state(urdf_path: Path) -> dict:
    _, gs = _genie_dirs(urdf_path)
    f = gs / "benchmark" / "config" / "robot_init_states.py"
    try:
        tree = ast.parse(f.read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "G2_STATES_1" for t in node.targets):
                d = ast.literal_eval(node.value)
                return {"body_state": d["body_state"], "init_arm": d["init_arm"], "source": str(f)}
    except Exception:
        pass
    return dict(G2_STATES_1, source="bmkgen fallback (G2_STATES_1)")


def _g2_profile(ctx, urdf: kin.URDF) -> dict:
    init = _g2_init_state(urdf.path)
    body0 = list(init["body_state"])
    arm0 = {"left": list(init["init_arm"][:7]), "right": list(init["init_arm"][7:])}
    search = {}
    for j in G2_BODY:
        js = urdf.joints[j]
        if j == "idx04_body_joint4":
            continue                                           # roll stays at the seed value (0)
        if j == "idx05_body_joint5":
            y = np.radians(G2_BODY_SEARCH_DEG_YAW)
            search[j] = [max(-y, js.lo), min(y, js.hi)]
        else:
            search[j] = [js.lo, js.hi]
    arms = []
    for side in ("left", "right"):
        s = side[0]
        tuck = dict(zip(G2_BODY + G2_ARM[side], body0 + arm0[side]))
        sign = 1.0 if side == "left" else -1.0
        elbow = kin.Constraint("point", link=f"arm_{s}_link4", frame="body_link5", axis=1, name="elbow_out",
                               lo=G2_ELBOW_Y if side == "left" else -np.inf, hi=-G2_ELBOW_Y if side == "right" else np.inf)
        pitch = kin.Constraint("linear", lo=G2_TORSO_PITCH[0], hi=G2_TORSO_PITCH[1],
                               coef={G2_BODY[0]: 1.0, G2_BODY[1]: 1.0, G2_BODY[2]: 1.0}, name="torso_pitch")
        seeds = [tuck,
                 dict(zip(G2_BODY + G2_ARM[side], G2_DOOR_BODY + G2_TUCK_ARM[side])),
                 dict(zip(G2_BODY + G2_ARM[side], G2_DOOR_BODY + arm0[side])),
                 dict(zip(G2_BODY + G2_ARM[side], [-0.3, 0.5, -0.1, 0.0, 0.0] + arm0[side])),
                 dict(zip(G2_BODY + G2_ARM[side], [-0.9, 2.0, -0.8, 0.0, -0.6 * sign] + arm0[side]))]
        arms.append({
            "name": side, "base_link": "base_link", "joints": G2_BODY + G2_ARM[side], "ee_link": G2_EE[side],
            "ee_offset": np.eye(4).ravel().tolist(), "tuck": tuck,
            "ik": {"search": search, "arm_joints": G2_ARM[side], "constraints": [elbow.to_dict(), pitch.to_dict()],
                   "seeds": seeds, "rest": tuck, "shoulder_link": f"arm_{s}_link2",
                   "params": {"joint_margin": 0.05}},
        })
    grippers = {}
    for side in ("left", "right"):
        s = side[0]
        grippers[side] = {
            "kind": "parallel_linkage", "base_link": f"gripper_{s}_base_link",
            "joints": [G2_GRIP_CTRL[side], f"idx{3 if s == 'l' else 7}1_gripper_{s}_inner_joint1"],
            "pads": [f"gripper_{s}_support_link1", f"gripper_{s}_support_link2"],
            # four-bar linkage (no <mimic> in the URDF): outer1 = q, support1 = -q, outer2 = -q, support2 = -q
            "open": {}, "closed": {},
            "_mimic": lambda q, s=s: {f"idx{3 if s == 'l' else 7}2_gripper_{s}_outer_joint1": q,
                                      f"idx{3 if s == 'l' else 7}3_gripper_{s}_left_support_joint": -q,
                                      f"idx{3 if s == 'l' else 7}5_gripper_{s}_outer_joint2": -q,
                                      f"idx{3 if s == 'l' else 7}6_gripper_{s}_right_support_joint": -q},
            "open_q": 0.0, "closed_q": urdf.joints[G2_GRIP_CTRL[side]].lo,
            "command": {"joint": G2_GRIP_CTRL[side], "open": 0.0, "closed": G2_GRIP_CLOSED_CMD},
        }
    return {"kind": "g2", "arms": arms, "grippers": grippers, "init": init,
            "base_links": ["base_link"], "wheel_links": [l for l in urdf.links if re.search(r"wheel_.*link2$", l)],
            "head_links": ["head_link3"], "source": "code"}


# ----------------------------------------------------------------------------- generic fallback
_SIDE = {"left": re.compile(r"(^|[_\-])(l|left)([_\-]|\d|$)", re.I), "right": re.compile(r"(^|[_\-])(r|right)([_\-]|\d|$)", re.I)}
_EE_PAT = re.compile(r"(tcp|center|ee|end_effector|tool|grasp|palm|hand|gripper_base|wrist_.*3|link7|link6)", re.I)


def _generic_profile(ctx, urdf: kin.URDF) -> dict:
    """joint-name heuristics -> LLM over the joint list -> review"""
    leafs = [l for l in urdf.links if not urdf.children(l)]
    cands = {}
    for side, pat in _SIDE.items():
        best = None
        for l in urdf.links:
            if not (_EE_PAT.search(l) and pat.search(l)):
                continue
            try:
                n = sum(js.kind != "fixed" for js in urdf.path_joints(urdf.root_link, l))
            except ValueError:
                continue
            score = (n >= 6, "center" in l or "tcp" in l, -abs(n - 7))
            if n >= 5 and (best is None or score > best[0]):
                best = (score, l)
        if best:
            cands[side] = best[1]
    source = "code"
    if not cands:
        cands, source = _llm_arms(ctx, urdf, leafs), "llm"
    arms, grippers = [], {}
    for side, ee in cands.items():
        joints = [js.name for js in urdf.path_joints(urdf.root_link, ee) if js.kind != "fixed"]
        waist = [j for j in joints if re.search(r"waist|torso|body|trunk|spine|lift", j, re.I)]
        tuck = {j: float(np.clip(0.0, urdf.joints[j].lo, urdf.joints[j].hi)) for j in joints}
        arms.append({"name": side, "base_link": urdf.root_link, "joints": joints, "ee_link": ee,
                     "ee_offset": np.eye(4).ravel().tolist(), "tuck": tuck,
                     "ik": {"search": {j: [urdf.joints[j].lo, urdf.joints[j].hi] for j in waist},
                            "arm_joints": [j for j in joints if j not in waist], "constraints": [], "seeds": [tuck],
                            "rest": tuck, "shoulder_link": urdf.joints[joints[len(waist)]].child if len(joints) > len(waist) else "",
                            "params": {"joint_margin": 0.05}}})
        # gripper: movable joints below the arm tip whose name mentions a finger
        parent = urdf.joints[joints[-1]].child
        sub, stack = [], [parent]
        while stack:
            l = stack.pop()
            for js in urdf.children(l):
                stack.append(js.child)
                if js.kind != "fixed" and re.search(r"finger|gripper|jaw|hand", js.name, re.I):
                    sub.append(js)
        grippers[side] = {"kind": "parallel" if sub else "unknown", "joints": [js.name for js in sub],
                          "base_link": parent, "pads": [js.child for js in sub[:2]],
                          "_mimic": (lambda q, sub=sub: {js.name: (js.hi if q == "open" else js.lo) for js in sub}),
                          "open_q": "open", "closed_q": "closed", "command": {}}
    ctx.review.add(f"{STAGE}.generic_chains", STAGE, "Arm chains / grippers found by joint-name heuristics on a non-G2 robot: "
                   "confirm ee links, waist joints, tuck posture (zeros) and gripper open direction",
                   proposed={a["name"]: {"ee_link": a["ee_link"], "joints": a["joints"]} for a in arms},
                   source=source if source == "llm" else "default")
    return {"kind": "generic", "arms": arms, "grippers": grippers, "init": {}, "base_links": [urdf.root_link],
            "wheel_links": [l for l in urdf.links if "wheel" in l.lower()], "head_links": [], "source": source}


def _llm_arms(ctx, urdf: kin.URDF, leafs) -> dict:
    joints = [{"name": js.name, "type": js.kind, "parent": js.parent, "child": js.child} for js in urdf.joints.values()]
    schema = {"type": "object", "required": ["arms"], "properties": {"arms": {"type": "array", "items": {
        "type": "object", "required": ["side", "ee_link"], "properties": {
            "side": {"type": "string", "enum": ["left", "right", "single"]},
            "ee_link": {"type": "string"}, "reason": {"type": "string"}}}}}}
    ans = ctx.llm.ask("You identify manipulator chains in robot URDF files. Answer only from the given joint list.",
                      f"Robot {urdf.name}. Joints (name, type, parent, child):\n{json.dumps(joints)}\nLeaf links: {leafs}\n"
                      "Which links are the tool centres / end effectors of the arms (prefer a gripper centre link)?",
                      schema=schema, tag="s3_arms")
    out = {}
    for a in (ans or {}).get("arms", []):
        try:
            urdf.path_joints(urdf.root_link, a["ee_link"])
            out["right" if a["side"] == "single" else a["side"]] = a["ee_link"]
        except (ValueError, KeyError):
            continue
    ctx.review.add(f"{STAGE}.arms", STAGE, "Arm end-effector links of this robot (proposed by the LLM from the joint list)",
                   proposed=out, source="llm" if out else "default", evidence={"answer": ans}, blocking=not out)
    return out


# ----------------------------------------------------------------------------- geometry
def _gripper_widths(urdf: kin.URDF, g: dict) -> dict:
    """jaw opening between the pad links at the open and closed limits (inner faces along the line between pads)"""
    res = {}
    if len(g.get("pads", [])) < 2:
        return {}
    for key in ("open_q", "closed_q"):
        q = g["_mimic"](g[key])
        ms = [urdf.load_link_mesh(p, q_frame=urdf.link_transform(g["base_link"], p, q)) for p in g["pads"][:2]]
        if any(m is None for m in ms):
            return {}
        c0, c1 = ms[0].vertices.mean(0), ms[1].vertices.mean(0)
        ax = c0 - c1
        ax[2] = 0.0 if abs(ax[0]) + abs(ax[1]) > 1e-6 else ax[2]
        ax = ax / np.linalg.norm(ax)
        w = float((ms[0].vertices @ ax).min() - (ms[1].vertices @ ax).max())
        z = np.r_[ms[0].vertices[:, 2], ms[1].vertices[:, 2]]
        res[key] = {"width": max(w, 0.0), "pad_z": [float(z.min()), float(z.max())], "axis": ax.tolist()}
    return res


def _footprint(urdf: kin.URDF, prof: dict) -> dict:
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    zmin = np.inf
    for l in prof["base_links"] + prof["wheel_links"]:
        m = urdf.load_link_mesh(l, q_frame=urdf.link_transform(prof["base_links"][0], l, {}))
        if m is None:
            continue
        lo, hi = np.minimum(lo, m.bounds[0]), np.maximum(hi, m.bounds[1])
        if l in prof["wheel_links"]:
            zmin = min(zmin, m.bounds[0][2])
    if not np.all(np.isfinite(lo)):
        return {}
    corners = np.array([[x, y] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
    return {"box_lo": lo.tolist(), "box_hi": hi.tolist(), "size_xy": (hi[:2] - lo[:2]).tolist(),
            "radius": float(np.linalg.norm(corners, axis=1).max()),
            "base_height": float(-zmin) if np.isfinite(zmin) else 0.0}


def _usd_root_z(usd_path: str):
    """translate z of the robot USD's root prim (first xformOp:translate in the file header), None if unknown"""
    try:
        with open(usd_path, "r", errors="ignore") as f:
            for i, line in enumerate(f):
                m = re.search(r"xformOp:translate\s*=\s*\(([^)]*)\)", line)
                if m:
                    return float(m.group(1).split(",")[2])
                if i > 400:
                    break
    except OSError:
        pass
    return None


def _cameras(urdf: kin.URDF, robot_cfg: str) -> list:
    cfg_dir, _ = _genie_dirs(urdf.path)
    f = cfg_dir / robot_cfg if robot_cfg else None
    out = []
    try:
        cams = json.loads(f.read_text()).get("camera", {})
    except Exception:
        return out
    for prim, res in cams.items():
        if not prim.startswith("/genie/"):
            continue                                            # /World/Camera is the scene's observer camera
        link, name = prim.split("/")[2], prim.split("/")[-1]
        out.append({"name": name.replace("_Camera", ""), "prim": prim, "link": link, "resolution": res[:2],
                    "hz": res[2] if len(res) > 2 else None, "source": "provided"})
    return out


def _g1_cameras(ctx, r) -> list:
    """G1 cameras from the evaluate_sim_bmk interface file (configs/g1_interface.yaml)"""
    try:
        import yaml
        cams = yaml.safe_load(Path(ctx.local(r.get("interface", ""))).read_text()).get("cameras", {})
    except Exception:
        return []
    out = []
    for name, c in cams.items():
        c = dict(cams[c["same_as"]], **{k: v for k, v in c.items() if k != "same_as"}) if "same_as" in c else c
        out.append({"name": name, "prim": c.get("prim", ""), "link": c.get("parent_link"), "resolution": [c.get("width"), c.get("height")],
                    "depth": bool(c.get("depth")), "default_on": bool(c.get("default_on")), "source": "provided"})
    return out


# ----------------------------------------------------------------------------- FK check vs genie
_FK_GENIE = r'''
import contextlib, io, json, sys
import numpy as np
sys.path.insert(0, "/workspace/source/geniesim_benchmark/src")
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    from geniesim_benchmark.utils.hard_ik import HardIKFKSolver
    from geniesim_benchmark.utils.waist_kinematics import WaistChain, _parse_chain
    sv = HardIKFKSolver(robot_cfg=sys.argv[3])
from scipy.spatial.transform import Rotation as R
U = str(sv.urdf_path)
wc = WaistChain(_parse_chain(U))
e2c = {s: WaistChain(_parse_chain(U, f"arm_{s[0]}_end_link", f"gripper_{s[0]}_center_link")).transform({}) for s in ("left", "right")}
d = json.load(open(sys.argv[1]))
out = {"left": [], "right": [], "waist": list(wc.actuated_joint_names), "arm": list(sv.joint_names)}
for q in d["q"]:
    Tab = wc.transform(dict(zip(wc.actuated_joint_names, q[:5])))
    with contextlib.redirect_stdout(io.StringIO()):
        e = sv.compute_eef(list(q[5:]))
    for s in ("left", "right"):
        p, w = e[s][:3], e[s][3:]
        T = np.eye(4); T[:3, :3] = R.from_quat([w[1], w[2], w[3], w[0]]).as_matrix(); T[:3, 3] = p
        out[s].append((Tab @ T @ e2c[s]).tolist())
json.dump(out, open(sys.argv[2], "w"))
'''


def fk_check_genie(ctx, urdf: kin.URDF, arms: list, n: int = 50) -> dict:
    """FK of our chains vs genie's HardIKFKSolver (ik_solver SDK) + WaistChain inside the Isaac container"""
    if not shutil.which("docker"):
        return {"ok": None, "reason": "docker not available"}
    from .. import sitecfg
    container = ctx.p.isaac.get("container") or sitecfg.get("container.name") or "geniesim4"   # project, else site container.name
    robot_cfg = re.sub(r"_wbc$", "", Path(ctx.p.robot.get("robot_cfg", "G2_crsB_90d")).stem)
    d = ctx.out / "cache" / "fk_check"
    d.mkdir(parents=True, exist_ok=True)
    names = G2_BODY + G2_ARM["left"] + G2_ARM["right"]
    lo = np.array([urdf.joints[j].lo for j in names])
    hi = np.array([urdf.joints[j].hi for j in names])
    Q = np.random.default_rng(7).uniform(lo, hi, (n, len(names)))
    (d / "in.json").write_text(json.dumps({"q": Q.tolist()}))
    (d / "fk_genie.py").write_text(_FK_GENIE)
    cmd = ["docker", "exec", "-u", "isaac-sim", container, "python3", ctx.ctr(str(d / "fk_genie.py")),
           ctx.ctr(str(d / "in.json")), ctx.ctr(str(d / "genie.json")), robot_cfg]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    except Exception as e:
        return {"ok": None, "reason": f"{type(e).__name__}: {e}"}
    if r.returncode != 0 or not (d / "genie.json").exists():
        return {"ok": None, "reason": f"exit {r.returncode}: {r.stderr.strip()[-300:]}"}
    g = json.loads((d / "genie.json").read_text())
    res = {"n": n, "robot_cfg": robot_cfg, "container": container, "reference": "HardIKFKSolver.compute_eef + WaistChain"}
    worst = 0.0
    for a in arms:
        ch = urdf.chain(a["base_link"], a["ee_link"], a["ee_offset"])
        A = np.array([ch.fk(dict(zip(names, q))) for q in Q])
        B = np.array(g[a["name"]])
        pe = np.linalg.norm(A[:, :3, 3] - B[:, :3, 3], axis=1)
        tr = np.clip((np.einsum("nij,nij->n", A[:, :3, :3], B[:, :3, :3]) - 1) / 2, -1, 1)
        re_ = np.degrees(np.arccos(tr))
        res[a["name"]] = {"pos_err_max_mm": float(pe.max() * 1e3), "pos_err_mean_mm": float(pe.mean() * 1e3),
                          "rot_err_max_deg": float(re_.max())}
        worst = max(worst, pe.max())
    res["ok"] = bool(worst <= 0.005)
    return res


# ----------------------------------------------------------------------------- reach maps
def _reach_job(args):
    urdf_path, arm_chain, spec, pts, approach = args
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    a = kin.arm_ik_from_spec(urdf_path, arm_chain, spec)
    r = kin.solve_points(a, pts, approach)
    return r["ok"], r["pos_err"], r["rot_err"], r["q"]


def _keepout(urdf: kin.URDF, prof: dict, arm: dict) -> list:
    """base-frame boxes the gripper centre may not be in: the base (+3 cm), the torso column at the tuck posture,
    the floor band below the finger tips"""
    boxes = []
    for links in (prof["base_links"], ["body_link1", "body_link2", "body_link3", "body_link5"]):
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for l in links:
            if l not in urdf.links:
                continue
            m = urdf.load_link_mesh(l, q_frame=urdf.link_transform(prof["base_links"][0], l, arm["tuck"]))
            if m is not None:
                lo, hi = np.minimum(lo, m.bounds[0]), np.maximum(hi, m.bounds[1])
        if np.all(np.isfinite(lo)):
            boxes.append(((lo - 0.03).tolist(), (hi + 0.03).tolist()))
    return boxes


def compute_reach(ctx, urdf: kin.URDF, prof: dict, base_height: float, workers: int = 0) -> dict:
    step = rules.REACH_GRID_M
    xs, ys, zs = (np.round(np.arange(a, b + 1e-9, step), 6) for a, b in REACH_BOUNDS)
    G = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
    shape = (len(xs), len(ys), len(zs))
    kin_src = (Path(kin.__file__)).read_bytes()
    workers = workers or min(24, os.cpu_count() or 4)
    cache_dir = ctx.out / "cache" / "reach"
    cache_dir.mkdir(parents=True, exist_ok=True)
    floor_z = 0.03 - base_height                      # gripper centre at least 3 cm above the floor (finger tips)
    results, jobs, meta = {}, [], {}
    for a in prof["arms"]:
        arm_chain = {k: a[k] for k in ("name", "base_link", "joints", "ee_link", "ee_offset", "tuck")}
        boxes = _keepout(urdf, prof, a)
        mask = G[:, 2] >= floor_z
        for lo, hi in boxes:
            mask &= ~np.all((G >= lo) & (G <= hi), axis=1)
        sh = urdf.chain(a["base_link"], a["ik"]["shoulder_link"]).fk(a["tuck"])[:3, 3]
        mask &= np.linalg.norm(G - sh, axis=1) <= 1.9          # beyond any body + arm stretch
        meta[a["name"]] = {"keepout_boxes": boxes, "floor_z": floor_z, "candidates": int(mask.sum())}
        for ap in APPROACHES:
            key = hashlib.sha256(kin_src + json.dumps([str(urdf.path), arm_chain, a["ik"], REACH_BOUNDS, step, ap,
                                                       floor_z, boxes], sort_keys=True, default=str).encode()).hexdigest()[:16]
            cpath = cache_dir / f"{a['name']}_{ap}_{key}.npz"
            if shared_cache.fetch(cpath, "reach"):       # same robot / code in another project
                with np.load(cpath) as f:
                    results[(a["name"], ap)] = {k: f[k] for k in f.files}
                continue
            idx = np.nonzero(mask)[0]
            chunks = np.array_split(idx, max(1, workers // (len(prof["arms"]) * len(APPROACHES)) * 2 + 1))
            for c in chunks:
                jobs.append(((a["name"], ap, cpath, mask), c, (str(urdf.path), arm_chain, a["ik"], G[c], ap)))
    if jobs:
        ctx.log(f"[{STAGE}] reach maps: {len(jobs)} jobs over {workers} workers, {len(G)} grid points per map")
        with ProcessPoolExecutor(max_workers=workers) as ex:
            outs = list(ex.map(_reach_job, [j[2] for j in jobs]))
        acc = {}
        for (key, c, _), (ok, pe, re_, q) in zip(jobs, outs):
            name, ap, cpath, mask = key
            r = acc.setdefault((name, ap), {"ok": np.zeros(len(G), bool), "pos_err": np.full(len(G), np.nan, np.float32),
                                            "rot_err_deg": np.full(len(G), np.nan, np.float32),
                                            "q": np.full((len(G), q.shape[1]), np.nan, np.float32), "cpath": cpath,
                                            "candidate": mask})
            r["ok"][c], r["pos_err"][c], r["rot_err_deg"][c], r["q"][c] = ok, pe, np.degrees(re_), q
        for (name, ap), r in acc.items():
            d = {"ok": r["ok"].reshape(shape), "pos_err": r["pos_err"].reshape(shape),
                 "rot_err_deg": r["rot_err_deg"].reshape(shape), "q": r["q"].reshape(shape + (-1,)),
                 "candidate": r["candidate"].reshape(shape)}
            np.savez_compressed(r["cpath"], **d)
            shared_cache.publish(r["cpath"], "reach")
            results[(name, ap)] = d
    return {"x": xs, "y": ys, "z": zs, "maps": results, "meta": meta}


def _summary(R: dict, arm: str, base_height: float) -> dict:
    xs, ys, zs = R["x"], R["y"], R["z"]
    out = {}
    for ap in APPROACHES:
        d = R["maps"][(arm, ap)]
        ok = d["ok"]
        zr = zs[ok.any(axis=(0, 1))]
        izc = int(np.argmin(np.abs(zs + base_height - COUNTER_Z_WORLD)))
        okc = ok[:, :, izc]
        xr = xs[okc.any(axis=1)]
        out[ap] = {"reachable_points": int(ok.sum()), "candidate_points": int(d["candidate"].sum()),
                   "fraction_of_candidates": round(float(ok.sum() / max(1, d["candidate"].sum())), 3),
                   "z_range_base": [float(zr.min()), float(zr.max())] if zr.size else None,
                   "counter_slice_z_base": float(zs[izc]),
                   "counter_slice_x_range": [float(xr.min()), float(xr.max())] if xr.size else None,
                   "counter_slice_points": int(okc.sum()),
                   "pos_err_mm_median_ok": float(np.nanmedian(d["pos_err"][ok]) * 1e3) if ok.any() else None}
    return out


def _counter_checks(card: RobotCard, base_height: float) -> dict:
    """direct IK at counter height (world 0.85 m), 0.4-0.7 m in front, each arm on its own side and centre"""
    zb = COUNTER_Z_WORLD - base_height
    res = {}
    for a in card.arms:
        sgn = 1.0 if a.name == "left" else -1.0
        rows = []
        for x in (0.4, 0.5, 0.6, 0.7):
            for y in (0.0, 0.2 * sgn):
                for ap in APPROACHES:
                    ok, r = kin.reachable(card, a.name, (x, y, zb), ap)
                    rows.append({"p": [x, y, round(zb, 3)], "approach": ap, "ok": ok, "residual": round(r, 4)})
        res[a.name] = {"all_ok": all(r["ok"] for r in rows), "n_ok": sum(r["ok"] for r in rows), "n": len(rows), "rows": rows}
    return res


def _pngs(out_dir: Path, R: dict, arms: list, fp: dict) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = out_dir / "reach_png"
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*.png"):
        old.unlink()
    xs, ys, zs = R["x"], R["y"], R["z"]
    files = []
    ext = [ys[0] - 0.02, ys[-1] + 0.02, xs[0] - 0.02, xs[-1] + 0.02]
    for iz, z in enumerate(zs):
        fig, axs = plt.subplots(1, len(arms) * len(APPROACHES), figsize=(3.2 * len(arms) * len(APPROACHES), 3.6))
        k = 0
        for arm in arms:
            for ap in APPROACHES:
                m = R["maps"][(arm, ap)]
                img = np.where(m["ok"][:, :, iz], 2, np.where(m["candidate"][:, :, iz], 1, 0))
                ax = axs[k]
                k += 1
                ax.imshow(img[::-1, ::-1], extent=ext, cmap=matplotlib.colors.ListedColormap(["#d9d9d9", "#f4b6b6", "#2e8b57"]),
                          vmin=0, vmax=2, interpolation="nearest")
                if fp:
                    lo, hi = fp["box_lo"], fp["box_hi"]
                    ax.plot([lo[1], hi[1], hi[1], lo[1], lo[1]], [lo[0], lo[0], hi[0], hi[0], lo[0]], "k-", lw=0.8)
                ax.set_xlim(ys[-1] + 0.02, ys[0] - 0.02)          # +y (robot left) on the left of the image
                ax.set_title(f"{arm} / {ap}", fontsize=9)
                ax.set_xlabel("y [m] (left +)", fontsize=7)
                ax.set_ylabel("x [m] (forward)", fontsize=7)
                ax.tick_params(labelsize=6)
        fig.suptitle(f"reach @ base z = {z:.2f} m  (green reachable, pink not, grey self/floor keep-out)", fontsize=9)
        fig.tight_layout()
        f = d / f"reach_z{int(round(z * 100)):03d}.png"
        fig.savefig(f, dpi=70)
        plt.close(fig)
        files.append(f.name)
    return files


# ----------------------------------------------------------------------------- spec sheet (LLM + web)
SPEC_KEYS = {
    "model_name": "official product / variant name",
    "dimensions_m": "overall length x width x height (standing)",
    "mass_kg": "total robot mass",
    "max_base_speed_mps": "maximum driving speed of the wheeled base",
    "payload_per_arm_kg": "rated payload per arm",
    "arm_dof": "degrees of freedom per arm",
    "waist_body_dof": "degrees of freedom of the waist / body (lifting / bending)",
    "total_dof": "total actuated degrees of freedom",
    "arm_reach_m": "arm reach / workspace",
    "gripper_stroke_mm": "gripper opening stroke (90d gripper if listed)",
    "gripper_force_n": "gripper grip force",
    "head_sensors": "head cameras / depth sensors",
    "wrist_sensors": "wrist / hand cameras, force-torque sensors",
    "base_sensors": "lidar / ultrasonic / other base sensors",
    "battery_runtime_h": "battery capacity / runtime",
    "compute": "onboard compute",
    "interfaces": "software / communication interfaces (SDK, ROS, network)",
}


def spec_sheet(ctx, card: RobotCard, gw: dict) -> dict:
    r = ctx.p.robot
    schema = {"type": "object", "required": ["fields"], "properties": {
        "robot": {"type": "string"},
        "fields": {"type": "array", "items": {"type": "object", "required": ["key", "value", "source_url"], "properties": {
            "key": {"type": "string", "enum": list(SPEC_KEYS)},
            "value": {"type": "string", "description": "the value as written in the source; empty string when no source states it"},
            "unit": {"type": "string"},
            "source_url": {"type": "string"},
            "quote": {"type": "string", "description": "short phrase from the source supporting the value"},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]}}}}}}
    prompt = (f"Robot: Agibot (Zhiyuan) Genie G2, variant '{r.get('platform', r.get('id'))}' (crsB body, 90d parallel gripper, "
              f"wheeled mobile base). Find its OFFICIAL specifications with web search (agibot.com product pages, official "
              f"datasheets, official press releases; reputable press only if nothing official exists). Fill one entry per key:\n"
              + "\n".join(f"- {k}: {v}" for k, v in SPEC_KEYS.items())
              + "\nUse an empty string as value when no source states it; never guess. Every non-null value needs the URL it came from.")
    system = "You are a careful robotics hardware researcher. Report only numbers you found in a cited source."
    ans = ctx.llm.ask(system, prompt, schema=schema, web=True, tag="s3_spec")
    if ans is None:
        ctx.review.add(f"{STAGE}.spec_sheet", STAGE, "Official spec sheet not looked up (LLM unavailable or failed): "
                       "fill the fields of SPEC_KEYS with source URLs", proposed={k: None for k in SPEC_KEYS},
                       source="default", evidence={"llm_enabled": ctx.llm.enabled})
        card.todo.append("spec_sheet")
        return {"status": "skipped", "reason": "llm unavailable or failed", "fields": {}}
    fields = {}
    for f in ans.get("fields", []):
        k = f.get("key")
        if k not in SPEC_KEYS:
            continue
        if f.get("value") in ("", None):
            f["value"] = None
        rid = f"{STAGE}.spec.{k}"
        ev = {"source_url": f.get("source_url"), "quote": f.get("quote"), "confidence": f.get("confidence")}
        if k == "gripper_stroke_mm" and gw:
            ev["code_check"] = f"URDF finger geometry gives {gw['max_width_m'] * 1e3:.1f} mm max opening"
        ctx.review.add(rid, STAGE, f"Official spec '{k}' ({SPEC_KEYS[k]}) of the G2: confirm value and source",
                       proposed={"value": f.get("value"), "unit": f.get("unit", ""), "source_url": f.get("source_url")},
                       source="llm", evidence=ev)
        dec = ctx.review.decided(rid)
        val = ctx.review.resolve(rid, None)
        fields[k] = dict(val or {}, source="human" if dec else "llm")
        if not dec:
            card.todo.append(f"spec_sheet.{k}")
    for k in SPEC_KEYS:
        if k not in fields:
            fields[k] = {"value": None, "source_url": None, "source": "llm"}
    return {"status": "ok", "robot": ans.get("robot", ""), "fields": fields}


# ----------------------------------------------------------------------------- stage
def provided(ctx) -> bool:
    """the robot ships a complete RobotCard (sidecar / robot.provided.card / robot.card: path or dict; arms, grippers,
    reach maps) -> copy it and skip"""
    p = _provided_mod.robot(ctx).get("card")
    try:
        if isinstance(p, dict):
            card = RobotCard.from_dict(p)
        elif p and Path(ctx.local(p)).exists():
            card = RobotCard.load(ctx.local(p))
        else:
            return False
    except Exception:
        return False
    complete = card.arms and all(a.name in card.grippers for a in card.arms) and all(
        Path(ctx.local(str((card.reach.get(a.name) or {}).get("grid", "")))).is_file() for a in card.arms)
    if complete:
        card.source["card"] = "provided"
        card.save(ctx.path(STAGE, "robot_card.json"))
    return bool(complete)


def run(ctx) -> dict:
    t0 = time.time()
    r = ctx.p.robot
    out = ctx.path(STAGE, "robot_card.json").parent
    gs_root = ctx.p.external.get("genie_sim", "")
    g1 = r.get("kind") == "g1"
    r1 = r.get("kind") == "r1pro"                          # Galaxea R1 Pro + Wuji (bmkgen/robots/r1pro.py)
    urdf_path = ctx.local(r.get("urdf") or (str(G1.URDF) if g1 else ""))
    urdf = kin.URDF(urdf_path, search_roots=[ctx.local(gs_root) + "/source"] if gs_root else [])
    g2 = not g1 and not r1 and _is_g2(urdf)
    prof = (_g2_profile(ctx, urdf) if g2 else G1.profile(urdf) if g1 else R1.profile(urdf) if r1
            else _generic_profile(ctx, urdf))
    if not prof["arms"]:
        return {"ok": False, "reason": "no arm chain found (see review item s3_robot.arms)"}
    ctx.log(f"[{STAGE}] {'G2 profile' if g2 else 'G1 profile' if g1 else 'R1 Pro profile' if r1 else 'generic profile'}: arms {[a['name'] for a in prof['arms']]}, "
            f"{len(prof['arms'][0]['joints'])} joints per chain")

    card = RobotCard(robot_id=r.get("id", urdf.name), usd=r.get("usd", ""), urdf=r.get("urdf") or (G1.URDF_REF if g1 else urdf_path),
                     root_prim="/genie" if g2 else "/World/Robot")
    src = card.source
    # ---- base
    fp = _footprint(urdf, prof)
    usd_z = _usd_root_z(ctx.local(r.get("usd", ""))) if r.get("usd") else None
    card.mobile = bool(r.get("mobile", False))
    card.base = "wheeled" if prof["wheel_links"] else ("fixed" if not card.mobile else "floating_teleport")
    card.base_height_m = round(fp.get("base_height", 0.0), 4)
    card.footprint_radius_m = round(fp.get("radius", 0.25), 3)
    src.update(mobile="provided", base="code", base_height_m="code", footprint_radius_m="code")
    for k in ("base_height_m", "footprint_radius_m"):        # own robots: values the URDF cannot tell (mount height)
        if r.get(k) is not None:
            setattr(card, k, float(r[k]))
            src[k] = "provided"
    if g1:                                                  # measured G1 values (bmkgen/robots/g1.py)
        floating = r.get("base", "floating") != "fixed"
        card.mobile = bool(r.get("mobile", True)) and floating
        card.base = "legged_policy" if floating else "fixed"
        card.base_height_m = float(r.get("base_height_m", G1.PELVIS_Z))
        card.footprint_radius_m = float(r.get("footprint_radius_m", G1.FOOTPRINT_RADIUS_M))
        src.update(mobile="code", base="code", base_height_m="code", footprint_radius_m="code")
    elif r1:                                                # holonomic base on virtual joints, base_link on the floor
        card.mobile = bool(r.get("mobile", True))
        card.base = "holonomic"
        card.base_height_m = float(r.get("base_height_m", R1.BASE_HEIGHT_M))
        card.footprint_radius_m = float(r.get("footprint_radius_m", R1.FOOTPRINT_RADIUS_M))
        src.update(mobile="code", base="code", base_height_m="code", footprint_radius_m="code")
    elif r.get("base"):
        card.base, src["base"] = str(r["base"]), "provided"
    if not g2 and not g1 and not r1 and r.get("base_height_m") is None and not prof["wheel_links"]:
        ctx.review.add(f"{STAGE}.mount_height", STAGE, "Height of the robot base_link above the floor is unknown (no wheels in "
                       "the URDF; reach maps assume 0 m): set robot.base_height_m (a table-top arm: the table height)",
                       proposed=0.0, source="default")
        card.todo.append("base_height_m")
    if usd_z is not None and abs(usd_z - card.base_height_m) > 0.005 and not r1:
        ctx.review.add(f"{STAGE}.base_height", STAGE, f"base_link height from the wheels {card.base_height_m} m differs from the "
                       f"USD root translate {usd_z} m: which one does the simulator use?", proposed=usd_z, source="code")
        card.todo.append("base_height_m")
    # ---- arms
    for a in prof["arms"]:
        card.arms.append(ArmChain(a["name"], a["base_link"], a["joints"], a["ee_link"], a["ee_offset"], a["tuck"]))
        card.reach[a["name"]] = {"ik": a["ik"]}
    src["arms"] = prof["source"]
    # ---- grippers
    gw_all = {}
    for side, g in prof["grippers"].items():
        if g1:                                              # no finger meshes in the kinematic URDF: measured Dex1
            card.grippers[side] = Gripper(kind=G1.DEX1["kind"], joints=g["joints"], max_width_m=G1.DEX1["max_width_m"],
                                          min_width_m=G1.DEX1["min_width_m"], max_force_n=G1.DEX1["max_force_n"],
                                          finger_length_m=G1.DEX1["finger_length_m"], source="measured (bmkgen/robots/g1.py)")
            gw_all[side] = {"max_width_m": G1.DEX1["max_width_m"], "pads": [], "command": g.get("command"), "measure": {}}
            continue
        if r1:                                              # Wuji hand: widths from r1pro_hand (fallback constants)
            # the hand limit is an object width (power grasp), s1 subtracts GRASP_MARGIN_M from a jaw opening: add it back
            wmax = round(R1.max_width() + rules.GRASP_MARGIN_M, 4)
            card.grippers[side] = Gripper(kind="dexterous", joints=g["joints"], max_width_m=wmax, min_width_m=0.0,
                                          max_force_n=None, finger_length_m=None,
                                          source="bmkgen/robots/r1pro.py hand_limits (r1pro_hand when present)")
            gw_all[side] = {"max_width_m": wmax, "pads": [], "command": g.get("command"), "measure": {}}
            continue
        w = _gripper_widths(urdf, g)
        mx = w.get("open_q", {}).get("width")
        mn = w.get("closed_q", {}).get("width", 0.0)
        flen = None
        if w:
            pz = w["open_q"]["pad_z"]
            flen = round(pz[1] - pz[0], 4)
        if mx is None:
            ctx.review.add(f"{STAGE}.gripper_{side}", STAGE, f"{side} gripper opening could not be measured from the URDF",
                           proposed=0.08, source="default", blocking=True)
            card.todo.append(f"grippers.{side}.max_width_m")
        card.grippers[side] = Gripper(kind=g["kind"], joints=g["joints"], max_width_m=round(mx if mx is not None else 0.08, 4),
                                      min_width_m=round(mn, 4), max_force_n=None, finger_length_m=flen,
                                      source="code" if mx is not None else "default")
        gw_all[side] = {"max_width_m": mx or 0.0, "pads": g.get("pads"), "command": g.get("command"), "measure": w}
    # ---- control / cameras
    card.control = {
        "physics_hz": rules.PHYSICS_HZ, "control_hz": rules.CONTROL_HZ,
        "actions": [
            {"name": "EEF_ABS", "frame": "arm_base_link", "link": {"left": "arm_l_end_link", "right": "arm_r_end_link"},
             "dims": "left/right xyz + rpy (+ 2 gripper scalars)", "note": "tool centre = end link + 0.185 m along z"},
            {"name": "JOINT_ABS", "joints": [j for a in card.arms for j in a.joints[-7:]]},
            {"name": "wheels", "type": "POSE_DELTA", "dims": ["dx", "dy", "dyaw"], "frame": "base_link"},
        ] if g2 else [{"name": "JOINT_ABS", "joints": sorted({j for a in card.arms for j in a.joints})}],
        "gripper_command": {s: g.get("command") for s, g in prof["grippers"].items()},
        "body_joints": G2_BODY if g2 else [], "init_state": prof.get("init", {}),
        "platform": r.get("platform"), "robot_cfg": r.get("robot_cfg"),
        "base": {"footprint": fp, "usd_root_z": usd_z},
    }
    if r1:
        card.control = dict(R1.control(), init_state=prof.get("init", {}), platform=r.get("platform"),
                            gripper_command={s: g.get("command") for s, g in prof["grippers"].items()},
                            base={"footprint_fb_m": list(R1.FOOTPRINT_FB), "usd_root_z": usd_z})
    if g1:
        card.control = dict(G1.control(r.get("base", "floating")), init_state=prof.get("init", {}),
                            platform=r.get("platform"), gripper_command={s: G1.DEX1["command"] for s in prof["grippers"]})
    src["control"] = "code"
    card.cameras = _cameras(urdf, r.get("robot_cfg", "")) if g2 else _g1_cameras(ctx, r) if g1 else []
    src["cameras"] = "provided" if card.cameras else "default"
    # ---- FK check vs genie
    fkc = fk_check_genie(ctx, urdf, prof["arms"]) if g2 else {"ok": None, "reason": (
        "G1 URDF built from the USD PhysX joint frames (Agent2FootAct make_g1_urdf.py); not re-checked here "
        "(the same chain in kosmo/g1_kin.py is 2-10 mm from PhysX)") if g1 else (
        "R1 Pro URDF (OmniGibson r1pro_original_mirror) + Wuji TCP; xrobot replays track it to 0.3 cm in Isaac") if r1
        else "no reference FK for this robot"}
    (out / "fk_check.json").write_text(json.dumps(fkc, indent=1))
    if fkc.get("ok") is not True:
        ctx.review.add(f"{STAGE}.fk_check", STAGE, "FK of the URDF chain was not confirmed against the simulator's FK",
                       proposed=fkc, source="code", blocking=False)
        card.todo.append("fk_check")
    ctx.log(f"[{STAGE}] FK vs genie: {json.dumps({k: v for k, v in fkc.items() if k in ('ok', 'left', 'right', 'reason')})}")
    # ---- IK defaults that matter -> review (default values from the hand-made BMKs)
    if g2:
        ctx.review.add(f"{STAGE}.ik_body_search", STAGE, "Body joints searched by the IK (roll locked, torso yaw limited, torso "
                       "pitch j1+j2+j3 range, elbow |y| >= 0.17 m in the torso frame)",
                       proposed={"search": prof["arms"][0]["ik"]["search"], "torso_pitch": G2_TORSO_PITCH, "elbow_y": G2_ELBOW_Y},
                       source="default")
    # ---- reach maps
    t1 = time.time()
    R = compute_reach(ctx, urdf, prof, card.base_height_m)
    t_reach = time.time() - t1
    for a in card.arms:
        maps = {ap: R["maps"][(a.name, ap)] for ap in APPROACHES}
        f = out / f"reach_{a.name}.npz"
        np.savez_compressed(f, x=R["x"], y=R["y"], z=R["z"], step=np.array(rules.REACH_GRID_M),
                            base_height=np.array(card.base_height_m),
                            **{f"{ap}_{k}": v for ap, m in maps.items() for k, v in m.items() if k != "q"})
        card.reach[a.name].update(grid=str(f), frame="base_link", bounds=REACH_BOUNDS, step=rules.REACH_GRID_M,
                                  approaches=list(APPROACHES), summary=_summary(R, a.name, card.base_height_m),
                                  keepout=R["meta"][a.name])
    src["reach"] = "code"
    pngs = _pngs(out, R, [a.name for a in card.arms], fp)
    checks = _counter_checks(card, card.base_height_m)
    card.reach["checks"] = {"counter_height": checks}
    ctx.log(f"[{STAGE}] reach maps in {t_reach:.0f} s; counter checks: "
            + ", ".join(f"{k} {v['n_ok']}/{v['n']}" for k, v in checks.items()))
    # ---- spec sheet
    gw = {"max_width_m": card.grippers[card.arms[0].name].max_width_m} if card.grippers else {}
    card.spec_sheet = spec_sheet(ctx, card, gw)
    if g1:                                                  # measured G1 stance footprint (nav.footprint_from_card)
        card.spec_sheet["footprint_m"] = list(G1.FOOTPRINT_M)
    if r1:                                                  # [front, back, wide] around base_link (nav.footprint_from_card)
        card.spec_sheet["footprint_m"] = list(R1.FOOTPRINT_M)
    src["spec_sheet"] = "llm" if card.spec_sheet.get("status") == "ok" else "default"
    (out / "spec_sheet.json").write_text(json.dumps(card.spec_sheet, ensure_ascii=False, indent=1))
    card.todo = sorted(set(card.todo))
    card.save(out / "robot_card.json")
    summ = {a.name: {ap: {k: v for k, v in card.reach[a.name]["summary"][ap].items()
                          if k in ("reachable_points", "fraction_of_candidates", "counter_slice_x_range")}
                     for ap in APPROACHES} for a in card.arms}
    return {"ok": True, "profile": prof["kind"], "fk_check": {k: fkc.get(k) for k in ("ok", "left", "right", "reason") if k in fkc},
            "grippers": {s: g.max_width_m for s, g in card.grippers.items()}, "base_height_m": card.base_height_m,
            "footprint": fp.get("size_xy"), "reach": summ,
            "counter_checks": {k: f"{v['n_ok']}/{v['n']}" for k, v in checks.items()},
            "spec_sheet": card.spec_sheet.get("status"), "todo": len(card.todo), "png_slices": len(pngs),
            "sec_reach": round(t_reach, 1), "sec": round(time.time() - t0, 1)}
