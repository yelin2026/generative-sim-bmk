"""Top-down reach band for the cloth preflight: run on a host that has the geniesim IK sdk.

   <isaac python> mkreach.py <out.json>

Sweeps the forward reach on the centre line at a range of table heights, for the waist postures the cloth BMKs
use. bmkgen/preflight.py reads the result; nothing in the loop runs IK.
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from bmkgen import primitives as PR
from bmkgen.genie_task import G2_DEFAULTS

HOME = np.array(G2_DEFAULTS["init_state"]["init_arm"], float)
BODIES = [[-0.6981123166979405, 1.3523379066598955, w, 0.0, 0.0] for w in (-0.45, -0.6, -0.3, 0.0)]
ZS = [round(z, 3) for z in np.arange(0.45, 1.101, 0.05)]
XS = [round(x, 3) for x in np.arange(0.30, 0.951, 0.025)]
LATS = [0.0, -0.20, -0.40, 0.10]
TRIES = 10

def hit(arm, x, y, z, rng):
    for yd in PR.CLOTH_YAWS:
        Rc = PR.frame([0, 0, -1], [math.cos(math.radians(yd)), math.sin(math.radians(yd)), 0])
        for _ in range(TRIES):
            seed = HOME.copy()
            seed[arm.sl] = rng.uniform(arm.lo, arm.hi)
            try:
                q = arm.solve(np.array([x, y, z - PR.BASE_Z_M]), Rc, seed)
            except arm.IKErr:
                continue
            if arm.ok(q):
                p, _ = arm.fk(q)
                if np.linalg.norm(p - [x, y, z - PR.BASE_Z_M]) < 0.01:
                    return True
    return False

rows = []
for body in BODIES:
    for side in ("right",):
        arm = PR.Arm(side, body, "G2_crsB_90d")
        for z in ZS:
            rng = np.random.default_rng(0)
            rec = {"ik_cfg": "G2_crsB_90d", "side": side, "body": body, "z": z, "lat": {}}
            for y in LATS:
                xs = [x for x in XS if hit(arm, x, y, z, rng)]
                rec["lat"][f"{y:+.2f}"] = [min(xs), max(xs)] if xs else None
            rows.append(rec)
            b = rec["lat"]["+0.00"]
            print(f"body w={body[2]:+.2f} z={z:.2f} centre {b}", flush=True)
json.dump({"made": "tools/mkreach.py", "rows": rows}, open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1], len(rows), "rows")
