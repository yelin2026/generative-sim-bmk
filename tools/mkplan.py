import json, sys
import numpy as np
from bmkgen.pipeline import Ctx, Project
from bmkgen.stages import s5_layout as S5
from bmkgen import primitives as PR
ctx = Ctx(Project.load(sys.argv[1]), llm_enabled=False)
w = S5.World(ctx)
tasks, _ = S5.load_tasks(ctx)
t = tasks[0]
L = S5.Sampler(w, t, np.random.default_rng(1)).sample()
plan = PR.build_plan(t, L, None, w.metas(), w.rc)
json.dump(plan, open(sys.argv[2], "w"))
print("plan ->", sys.argv[2], [s["op"] for s in plan["steps"]])
