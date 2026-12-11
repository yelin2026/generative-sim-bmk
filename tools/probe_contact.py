"""Which push lines at one contact point have an IK branch? (push BMK debugging)

  PYTHONPATH=. .venv/bin/python tools/probe_contact.py <project.yaml> [fwd lat]

Takes the push height and the arm from the project's layout, then tries 12 push directions at the given contact
point, each as reach_check.HostPlanner._push_line from the home posture (what the reference solution does).
"""
import math
import sys

import numpy as np

from bmkgen.pipeline import Ctx, Project
from bmkgen.stages import s5_layout as S5
from bmkgen import primitives as PR, reach_check

ctx = Ctx(Project.load(sys.argv[1]), llm_enabled=False)
w = S5.World(ctx)
tasks, _ = S5.load_tasks(ctx)
t = tasks[0]
L = S5.Sampler(w, t, np.random.default_rng(1)).sample()
plan = PR.build_plan(t, L, None, w.metas(), w.rc)
s = next(x for x in plan["steps"] if x["op"] in ("push_pose", "push"))
spec = PR.push_pose_spec(s, plan["start"]) if s["op"] == "push_pose" else None
z = spec["z"] if spec else float(s["xyz"][2]) - PR.BASE_Z_M
st = plan["init_state"]
P = reach_check.HostPlanner(w.card, plan["arm"], st["body_state"], st["init_arm"], scene=None)
pts = [(float(sys.argv[2]), float(sys.argv[3]))] if len(sys.argv) > 3 else [
    (0.50, -0.20), (0.50, 0.10), (0.60, -0.20), (0.60, 0.0), (0.60, 0.20), (0.67, -0.02), (0.67, 0.15), (0.72, -0.13)]
print(f"push height {z:.3f} (base frame), arm {plan['arm']}; 12 directions per point, 6 cm lines")
for fwd, lat in pts:
    hits = []
    for k in range(12):
        ang = k * math.pi / 6
        d = np.array([math.cos(ang), math.sin(ang), 0.0])
        a0 = np.array([fwd, lat, z])
        a1 = a0 + d * 0.06
        r = P._push_line(P.T, a0 + [0, 0, PR.PUSH_ABOVE_M], a0, a1, a1 + [0, 0, PR.PUSH_ABOVE_M], P.home.copy())
        hits.append("+" if r.get("ok") else ".")
    print(f"  fwd {fwd:5.2f} lat {lat:+5.2f}: " + "".join(hits) + "   (0 deg = forward, counterclockwise)")
