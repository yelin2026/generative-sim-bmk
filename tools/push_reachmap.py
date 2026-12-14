"""Where on a table can the G2 put the closed fingertips down and push, and in which directions?

  PYTHONPATH=. .venv/bin/python tools/push_reachmap.py <project.yaml> [fwd_lo fwd_hi lat_lo lat_hi step]

Prints a map over the stance frame (rows = forward distance, columns = lateral): per cell the number of the 8 push
directions whose contact start has an IK branch from the arm's home posture (reach_check.HostPlanner, the same
branches / interp the reference solution uses). Push BMK layouts are placed inside the cells that score high.
"""
import math
import sys

import numpy as np

from bmkgen.pipeline import Ctx, Project
from bmkgen.stages import s5_layout as S5
from bmkgen import primitives as PR, reach_check


def main():
    ctx = Ctx(Project.load(sys.argv[1]), llm_enabled=False)
    a = [float(x) for x in sys.argv[2:7]] if len(sys.argv) > 6 else [0.40, 0.80, -0.35, 0.35, 0.05]
    fwd_lo, fwd_hi, lat_lo, lat_hi, step = a
    w = S5.World(ctx)
    tasks, _ = S5.load_tasks(ctx)
    t = tasks[0]
    L = S5.Sampler(w, t, np.random.default_rng(1)).sample()   # the checks may fail: this is a probe
    plan = PR.build_plan(t, L, None, w.metas(), w.rc)
    s = next(x for x in plan["steps"] if x["op"] in ("push_pose", "push"))
    spec = PR.push_pose_spec(s, plan["start"]) if s["op"] == "push_pose" else None
    z = spec["z"] if spec else float(s["xyz"][2]) - PR.BASE_Z_M
    st = plan["init_state"]
    P = reach_check.HostPlanner(w.card, plan["arm"], st["body_state"], st["init_arm"], scene=None)
    dirs = [(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)]
    print(f"push height z={z:.3f} (base frame), arm={plan['arm']}, 8 directions per cell")
    hdr = "fwd\\lat " + " ".join(f"{lat_lo + i * step:+5.2f}" for i in range(int((lat_hi - lat_lo) / step) + 1))
    print(hdr)
    f = fwd_hi
    while f >= fwd_lo - 1e-9:
        row = []
        lat = lat_lo
        while lat <= lat_hi + 1e-9:
            n = 0
            for dx, dy in dirs:
                a0 = np.array([f, lat, z])
                a1 = a0 + np.array([dx, dy, 0.0]) * 0.06
                pre = a0 + [0, 0, PR.PUSH_ABOVE_M]
                post = a1 + [0, 0, PR.PUSH_ABOVE_M]
                try:
                    r = P._push_line(P.T, pre, a0, a1, post, P.home.copy())
                except Exception:  # noqa: BLE001
                    r = {"ok": False}
                n += int(bool(r.get("ok")))
            row.append(n)
            lat += step
        print(f"{f:5.2f}   " + " ".join(f"{v:5d}" for v in row))
        f -= step


if __name__ == "__main__":
    main()
