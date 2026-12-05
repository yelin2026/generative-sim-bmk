import json, math, sys
import numpy as np
sys.path.insert(0, ".")
from bmkgen import primitives as PR
from bmkgen.genie_task import G2_DEFAULTS
st = G2_DEFAULTS["init_state"]
home = np.array(st["init_arm"], float)
zt = float(sys.argv[1]) if len(sys.argv) > 1 else 0.78
body = json.loads(sys.argv[2]) if len(sys.argv) > 2 else st["body_state"]
sides = sys.argv[3].split(",") if len(sys.argv) > 3 else ["right", "left"]
for side in sides:
    arm = PR.Arm(side, body, "G2_crsB_90d")
    rng = np.random.default_rng(0)
    print(side, "z", zt, "body", body)
    ys = np.arange(-0.40, 0.41, 0.1)
    print("      " + " ".join(f"{y:5.2f}" for y in ys))
    for x in np.arange(0.35, 0.86, 0.05):
        row = []
        for y in ys:
            ok = False
            for yd in (0, 90, 45, -45):
                Rc = PR.frame([0, 0, -1], [math.cos(math.radians(yd)), math.sin(math.radians(yd)), 0])
                for _ in range(12):
                    seed = home.copy(); seed[arm.sl] = rng.uniform(arm.lo, arm.hi)
                    try:
                        q = arm.solve(np.array([x, y, zt - PR.BASE_Z_M]), Rc, seed)
                    except arm.IKErr:
                        continue
                    if arm.ok(q):
                        p, _ = arm.fk(q)
                        if np.linalg.norm(p - [x, y, zt - PR.BASE_Z_M]) < 0.01:
                            ok = True; break
                if ok: break
            row.append("  ok " if ok else "  .  ")
        print(f"{x:5.2f} " + " ".join(row), flush=True)
