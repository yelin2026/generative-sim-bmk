"""rows/s of the fused IK kernel (bmkgen/ik_kernel.cu) on the C++ build vs CUDA, at the row counts s5 actually
calls it with - the number that decides whether batching s5's IK across draws onto the GPU can pay."""
import sys, time
import numpy as np
from bmkgen import kin, kin_fast
from bmkgen.tests.test_reach_check import INIT, G2_URDF

from bmkgen.schema import ArmChain, RobotCard
from bmkgen.stages import s3_robot
u = kin.URDF(G2_URDF)
prof = s3_robot._g2_profile(None, u)
c = RobotCard(robot_id="g2", usd="", urdf=str(G2_URDF))
for a in prof["arms"]:
    c.arms.append(ArmChain(a["name"], a["base_link"], a["joints"], a["ee_link"], a["ee_offset"], a["tuck"]))
    c.reach[a["name"]] = {"ik": a["ik"]}
card = RobotCard.from_dict(c.to_dict())
body = {f"idx0{k}_body_joint{k}": v for k, v in enumerate(INIT["body_state"], 1)}
a = kin.arm_ik_from_card(card, "right")
T = kin.PoseTracker(a.chain, a.arm_joints, body, keepout=[("arm_r_link4", 1, None, -0.17)])
rng = np.random.default_rng(0)
lo, hi = T.lo[T.arm_idx], T.hi[T.arm_idx]

def rows(n):
    Q = T.full(rng.uniform(lo + 0.2, hi - 0.2, (n, 7)))
    F = T.fk(Q)
    Q0 = Q.copy()
    Q0[:, T.arm_idx] += rng.uniform(-0.8, 0.8, (n, 7))
    return F[:, :3, 3], F[:, :3, :3], np.clip(Q0, T.lo, T.hi)

print(f"{'rows':>7} {'cpu ms':>9} {'cpu rows/s':>11} {'cuda ms':>9} {'cuda rows/s':>12}")
for n in (48, 480, 1024, 1920, 5000, 20000, 100000):
    P, R, Q0 = rows(n)
    out = {}
    for kind in ("cpu", "cuda"):
        try:
            kin_fast.solve(T.ch, P[:8], R[:8], Q0[:8], T.active, T.lo, T.hi, "pose", None, T.P, kind=kind)  # warm
            t = []
            for _ in range(3):
                t0 = time.perf_counter()
                r = kin_fast.solve(T.ch, P, R, Q0, T.active, T.lo, T.hi, "pose", None, T.P, kind=kind)
                t.append(time.perf_counter() - t0)
                if r is None:
                    raise RuntimeError("backend unavailable")
            out[kind] = min(t)
        except Exception as e:  # noqa: BLE001
            out[kind] = None
            print(f"  {kind}: {type(e).__name__}: {e}")
    cp, cu = out.get("cpu"), out.get("cuda")
    print(f"{n:>7} {1e3*cp:>9.1f} {n/cp:>11.0f} " + (f"{1e3*cu:>9.1f} {n/cu:>12.0f}" if cu else f"{'-':>9} {'-':>12}"))
