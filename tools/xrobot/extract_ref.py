"""robot-agnostic action reference from a G2 oracle episode (states.jsonl): per sample the base pose, the right TCP
(gripper centre) in the world, its approach / closing directions in the world and the jaw state. The approach /
closing axes in the G2 hand frame come from the planned grasp (cup frame) at the first closed sample.
usage (geniesim-host-env python3, PYTHONPATH=<bmkgen tree>):
  extract_ref.py <s6 plan.json> <hook episode dir> <out.json> [obj] [grasp x,y,z in the object origin frame]
G2 hang runs from before the AABB-centre fix (create_bmk_ego 9f77e83) pinched at 0.0687,0,0.024; later ones at the default"""
import json, sys, math
import numpy as np
from scipy.spatial.transform import Rotation as R
from bmkgen import primitives as PR
plan = json.load(open(sys.argv[1])); ep = sys.argv[2].rstrip("/"); out = sys.argv[3]
O = sys.argv[4] if len(sys.argv) > 4 else "SmallWhiteCup3"
arm = PR.Arm(plan["arm"], plan["init_state"]["body_state"], plan["ik_cfg"], None)
def names(s): return [f"robot.idx{6 if s == 'r' else 2}{k}_arm_{s}_joint{k}" for k in range(1, 8)]
JN = names("l") + names("r")
S = [json.loads(l) for l in open(ep + "/states.jsonl")]
snap = json.loads(open(ep + "/snapshots.jsonl").readline()); bz = float(snap["robot"]["base_pos"][2])
res = json.load(open(ep + "/result.json")); res = res.get("result", res)
def hand(s):
    p, Rh = arm.fk(np.array([s["joints"][n] for n in JN]))
    x, y, yaw = s["robot"]["base"]; Rz = R.from_euler("z", yaw, degrees=True)
    return Rz.apply(p) + np.array([x, y, bz]), Rz * Rh
def cup(s):
    o = s["objects"][O]; w, x, y, z = o["quat"]; return np.array(o["pos"]), R.from_quat([x, y, z, w])
g = lambda s: s["grippers"]["right"]
first = next(s for s in S if g(s)["closed"] and O in str(g(s)["contacts"]))
ph, Rh = hand(first); pc, Rc = cup(first)
a_cup, c_cup = np.array([0, 0, -1.0]), np.array([0, 1.0, 0])     # ego hang grasp (build.py): approach down, closing y
a_ee = Rh.inv().apply(Rc.apply(a_cup)); c_ee = Rh.inv().apply(Rc.apply(c_cup))
# snap to the nearest hand axes (FK error 2-8 mm / few deg)
def snap_ax(v):
    k = int(np.argmax(np.abs(v))); e = np.zeros(3); e[k] = np.sign(v[k]); return e, float(np.degrees(np.arccos(min(1, abs(v[k]) / np.linalg.norm(v)))))
(a_e, a_err), (c_e, c_err) = snap_ax(a_ee), snap_ax(c_ee)
# the logged gripper pos is not the pinch point: carry the planned grasp point (cup frame) into the hand frame once
GRASP = np.array([float(v) for v in (sys.argv[5].split(",") if len(sys.argv) > 5 else (0.062, 0.0, 0.015))])
p_pinch = pc + Rc.apply(GRASP)
off_h = Rh.inv().apply(p_pinch - np.array(g(first)["pos"]))
print("[ref] pinch offset in the G2 hand frame (m)", np.round(off_h, 4).tolist(), "|off| cm", round(float(np.linalg.norm(off_h)) * 100, 2))
rows = []; last = -1e9
for s in S:
    if s["t"] - last < 0.1: continue
    last = s["t"]; p, Rw = hand(s); pc, Rc = cup(s)
    rows.append({"t": round(s["t"], 2), "base": [round(float(v), 4) for v in s["robot"]["base"]],
                 "tcp": [round(float(v), 4) for v in np.array(g(s)["pos"]) + Rw.apply(off_h)], "g2_pos": [round(float(v), 4) for v in g(s)["pos"]], "tcp_fk": [round(float(v), 4) for v in p],
                 "approach": [round(float(v), 4) for v in Rw.apply(a_e)], "closing": [round(float(v), 4) for v in Rw.apply(c_e)],
                 "closed": bool(g(s)["closed"]), "cup": [round(float(v), 4) for v in pc], "cup_q": [round(float(v), 5) for v in Rc.as_quat()]})
json.dump({"source": ep, "obj": O, "success": res.get("success"), "checkpoints": res.get("checkpoints"), "base_z": bz,
           "pinch_offset_hand": off_h.tolist(), "g2_axes": {"approach": a_e.tolist(), "closing": c_e.tolist(), "snap_err_deg": [round(a_err, 1), round(c_err, 1)]},
           "hooks": {k: v for k, v in S[0]["objects"].items() if k.startswith("Hook")}, "rows": rows}, open(out, "w"))
print("[ref]", out, len(rows), "rows, success", res.get("success"), "g2 axes", a_e.tolist(), c_e.tolist(), "snap err", a_err, c_err)
