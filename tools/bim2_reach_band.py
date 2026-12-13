"""bim2 sub-test: the right hand's usable forward band at table height, top-down, from the plan's own IK."""
import json, sys, math
sys.path.insert(0, ".")
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from bmkgen.primitives import Arm, _yaw_to_base, PlanError
P = json.load(open("/geniesim_assets/bmkgen_out/20261211_bim/bim2_l1/artifacts/s6_build/bim2_sweep_over_edge/L0_plan.json"))
waist = P["init_state"]["body_state"]
A = Arm("right", waist, P["ik_cfg"], P.get("posture"))
q0 = np.zeros(14)
z = 0.7621 + 0.03 - 0.04          # table top + 3 cm, base frame (base_z 0.04)
Rg = Rot.from_matrix(np.column_stack([np.array([1.0, 0, 0]), np.array([0, -1.0, 0]), np.array([0, 0, -1.0])]))
print("forward band at z=%.3f (base frame), top-down" % z)
for lat in (-0.20, -0.10, 0.0, 0.10, 0.20):
    row = []
    for f in [x / 100 for x in range(45, 85, 5)]:
        try:
            br = A.branches(np.array([f, lat, z]), Rg, [], q0, n=120)
            row.append("#" if br else ".")
        except PlanError:
            row.append(".")
        except Exception as ex:
            print("ERR", type(ex).__name__, str(ex)[:120]); raise SystemExit
            row.append("?")
    print(f"lat {lat:+.2f}: " + " ".join(row) + "   (0.45 .. 0.80 m)")
