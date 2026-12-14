"""BIM-2 stage A: can the LEFT arm hold a dustpan by its handle just outside the table edge,
while the RIGHT arm can still sweep to the edge?  Pure IK, no sim."""
import json, math, sys
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from bmkgen.primitives import Arm, PlanError
from scipy.spatial.transform import Rotation as R

plan = json.load(open(sys.argv[1]))
st0 = plan["init_state"]
waist = st0["body_state"]
q0 = np.asarray(st0["init_arm"], float)
AL = Arm("left", waist, plan["ik_cfg"], plan.get("posture"))
AR = Arm("right", waist, plan["ik_cfg"], plan.get("posture"))
print("stance", plan["start"], "waist", waist)

TOP = 0.7621                 # meeting table top (world z)
BASE_Z = __import__("bmkgen.primitives", fromlist=["x"]).BASE_Z_M
print("BASE_Z", BASE_Z, "table top in base frame z =", round(TOP - BASE_Z, 4))

def grasp_R(roll_deg, yaw_deg=0.0):
    """gripper frame: z = approach (pointing down-ish onto the handle), x = closing.
    level side grasp rolled about the forward axis by roll_deg"""
    return R.from_euler("zyx", [yaw_deg, 0.0, roll_deg], degrees=True)

ZT = TOP - BASE_Z
rows = []
for fwd in (0.34, 0.38, 0.42, 0.46, 0.50):
    for lat in (0.0, 0.10, 0.20, 0.28):
        for dz in (-0.02, -0.06, -0.10):     # hand this far below the table top
            for roll in (0.0, 20.0, -20.0):
                p = np.array([fwd, lat, ZT + dz])
                ok = None
                for app, clo in (([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),   # from above, pads across the handle
                                 ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),   # from the left, pads vertical
                                 ([0.0, 0.0, -1.0], [1.0, 0.0, 0.0])):
                    z = np.asarray(app, float); x = np.asarray(clo, float)
                    y = np.cross(z, x)
                    M = np.column_stack([x, y, z])
                    Rg = R.from_matrix(M) * R.from_euler("x", roll, degrees=True)
                    try:
                        br = AL.branches(p, Rg, [p + np.asarray(app, float) * -0.08], q0, n=120)
                    except PlanError:
                        br = []
                    if br:
                        ok = (app, clo); break
                rows.append((fwd, lat, dz, roll, ok is not None))
hit = [r for r in rows if r[4]]
print(f"left-hand hold poses: {len(hit)}/{len(rows)} reachable")
for f in (0.34, 0.38, 0.42, 0.46, 0.50):
    line = []
    for l in (0.0, 0.10, 0.20, 0.28):
        n = sum(1 for r in hit if r[0] == f and r[1] == l)
        line.append(f"lat{l:+.2f}:{n:2d}/9")
    print(f"  fwd {f:.2f}  " + "  ".join(line))
