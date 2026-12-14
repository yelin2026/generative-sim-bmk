"""debug: sample the fixed layout of a push project and run the host plan check"""
import json, sys, traceback
from bmkgen.pipeline import Ctx, Project
from bmkgen.stages import s5_layout as S5

ctx = Ctx(Project.load(sys.argv[1]), llm_enabled=False)
w = S5.World(ctx)
tasks, src = S5.load_tasks(ctx)
t = tasks[0]
d = S5._draw(w, t, 1, {})
L = d.get("L")
print("draw kind:", d.get("kind"), d.get("bad"))
if L is None:
    sys.exit(0)
print("placements:", [(p.asset_id, [round(v, 3) for v in p.xyz], round(p.yaw_deg, 1)) for p in L.placements])
print("stance:", L.stance_xy, L.stance_yaw_deg)
ch = S5.check_layout(w, t, L)
for k, v in ch.items():
    print(k, v.get("ok"), json.dumps(v.get("detail"), default=str)[:400])

from bmkgen.stages.s5_layout import plan_check
L.checks = ch
r = plan_check(w, t, L)
print("PLAN", r.get("ok"), json.dumps(r.get("detail"), default=str)[:500])
