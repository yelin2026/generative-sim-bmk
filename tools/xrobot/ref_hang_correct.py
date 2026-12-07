"""cup-in-hand correction for the carry / hang: the R1 hand holds the cup at another pose than the G2 gripper did, so
replaying the G2 hand path puts the cup off the hook. Measure the cup in the R1 hand frame (states of a run of the same
plan, after the lift) and the cup in the G2 hand frame (reference); from t_meas on, blended in over blend_s, the hand
target becomes T_ref(t) * D with D = C_G2 * inv(C_R1), so the R1 cup follows the G2 cup path.
The hand frame of the R1 run is taken from its plan target (IK <= 1 mm / 0.5 deg, tracking ~0.3 cm with the fixed base).
usage: ref_hang_correct.py ref.json plan.json run_states.jsonl out.json [t_meas=46] [blend_s=2]"""
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
ref = json.load(open(sys.argv[1])); plan = json.load(open(sys.argv[2]))["rows"]
S = [json.loads(l) for l in open(sys.argv[3])]; out = sys.argv[4]
t_meas = float(sys.argv[5]) if len(sys.argv) > 5 else 46.0; blend = float(sys.argv[6]) if len(sys.argv) > 6 else 2.0
rows = ref["rows"]
def hand_T(r):
    z = np.array(r["approach"], float); z /= np.linalg.norm(z); y = np.array(r["closing"], float); y -= z * (y @ z); y /= np.linalg.norm(y)
    T = np.eye(4); T[:3, :3] = np.column_stack([np.cross(y, z), y, z]); T[:3, 3] = r["tcp"]; return T
def T_of(p, Rm):
    T = np.eye(4); T[:3, :3] = Rm.as_matrix(); T[:3, 3] = p; return T
rm = min(rows, key=lambda r: abs(r["t"] - t_meas))
pm = min(plan, key=lambda r: abs(r["t"] - rm["t"]))
sm = min(S, key=lambda s: abs(s["t"] - pm["t_exec"]))
w, x, y, z = sm["cup_wxyz"]
C_r1 = np.linalg.inv(hand_T(rm)) @ T_of(sm["cup"], R.from_quat([x, y, z, w]))          # cup in the R1 hand (plan target frame)
C_g2 = np.linalg.inv(hand_T(rm)) @ T_of(rm["cup"], R.from_quat(rm["cup_q"]))            # cup in the G2 hand (ref: xyzw)
D = C_g2 @ np.linalg.inv(C_r1)
print(f"[hang] measured at ref t {rm['t']} (exec {pm['t_exec']}, state t {sm['t']}); R1 cup {sm['cup']} G2 cup {rm['cup']}")
rot = np.degrees((R.from_matrix(C_r1[:3, :3]).inv() * R.from_matrix(C_g2[:3, :3])).magnitude())
print(f"[hang] cup in hand R1 {np.round(C_r1[:3, 3]*100, 1).tolist()} cm, G2 {np.round(C_g2[:3, 3]*100, 1).tolist()} cm; "
      f"rotation between them {rot:.1f} deg; hand correction |dp| {np.linalg.norm(D[:3, 3])*100:.1f} cm")
sl = Slerp([0, 1], R.concatenate([R.identity(), R.from_matrix(D[:3, :3])]))
new = []
for r in rows:
    r2 = dict(r)
    if r["t"] >= rm["t"]:
        f = min(1.0, (r["t"] - rm["t"]) / blend); f = 0.5 - 0.5 * np.cos(np.pi * f)
        Df = np.eye(4); Df[:3, :3] = sl(f).as_matrix(); Df[:3, 3] = f * D[:3, 3]
        T = hand_T(r) @ Df
        r2["tcp"] = T[:3, 3].tolist(); r2["approach"] = T[:3, 2].tolist(); r2["closing"] = T[:3, 1].tolist()
    new.append(r2)
r3 = {k: v for k, v in ref.items() if k != "rows"}; r3["rows"] = new
r3["source"] = f"cup-in-hand corrected from t {rm['t']} ({sys.argv[3]}) on {sys.argv[1]}"; r3["hang_correction"] = D.tolist()
json.dump(r3, open(out, "w")); print("[hang]", out, len(new), "rows")
