"""hand yaw (deg, about world z, base frame) from recorded arm joints: python3 fkyaw.py <plan.json> <states.jsonl> <step_s>"""
import json, sys, math
import numpy as np
sys.path.insert(0, ".")
from bmkgen import primitives as PR
plan = json.load(open(sys.argv[1]))
arm = PR.Arm(plan["arm"], plan["init_state"]["body_state"], plan["ik_cfg"])
home = np.array(plan["init_state"]["init_arm"], float)
step = float(sys.argv[3]); nxt = 0
for l in open(sys.argv[2]):
    r = json.loads(l)
    if r["t"] < nxt:
        continue
    nxt = r["t"] + step
    J = r["joints"]
    q = home.copy()
    for k in range(7):
        q[7 + k] = J.get(f"robot.idx6{k+1}_arm_r_joint{k+1}", q[7 + k])
        q[k] = J.get(f"robot.idx2{k+1}_arm_l_joint{k+1}", q[k])
    p, R = arm.fk(q)
    x = R.apply([1, 0, 0]); z = R.apply([0, 0, 1])
    objs = {k: v for k, v in r["joints"].items() if k.endswith(".door")}
    print(r["t"], "hand", np.round(p, 3).tolist(), "xyaw", round(math.degrees(math.atan2(x[1], x[0])), 1), "z", np.round(z, 2).tolist(), {k: round(v, 1) for k, v in objs.items()})
