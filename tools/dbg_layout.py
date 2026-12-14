"""debug: sample a fixed-pose layout and print every check in detail (push BMKs)"""
import json
import sys

import numpy as np

from bmkgen.pipeline import Ctx, Project
from bmkgen.stages import s5_layout as S5

ctx = Ctx(Project.load(sys.argv[1]), llm_enabled=False)
w = S5.World(ctx)
tasks, _ = S5.load_tasks(ctx)
t = tasks[int(sys.argv[2]) if len(sys.argv) > 2 else 0]
S = S5.Sampler(w, t, np.random.default_rng(1))
L = S.sample()
print("stance", L.stance_xy, L.stance_yaw_deg)
for p in L.placements:
    a = w.asset(p.asset_id)
    print(f"  {p.asset_id:12s} xyz {[round(v,3) for v in p.xyz]} yaw {p.yaw_deg:7.1f} size {[round(v,3) for v in a.size]} lo {[round(v,3) for v in a.lo]} hi {[round(v,3) for v in a.hi]}")
ch = S5.check_layout(w, t, L)
for k, v in ch.items():
    print(f"{k:10s} {str(v.get('ok')):5s} {json.dumps(v.get('detail'), default=str)[:600]}")
