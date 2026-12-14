import sys, math
import numpy as np
from bmkgen.pipeline import Ctx, Project
from bmkgen.stages import s5_layout as S5
from bmkgen import primitives as PR, pushing
ctx = Ctx(Project.load(sys.argv[1]), llm_enabled=False)
w = S5.World(ctx); tasks,_ = S5.load_tasks(ctx); t = tasks[0]
L = S5.Sampler(w, t, np.random.default_rng(1)).sample()
plan = PR.build_plan(t, L, None, w.metas(), w.rc)
s = next(x for x in plan["steps"] if x["op"]=="push_pose")
spec = PR.push_pose_spec(s, plan["start"])
pose = spec["nominal"]
print("hull", [[round(v,3) for v in h] for h in spec["hull"]], "c2", round(spec["c2"],5), "centroid", [round(v,3) for v in spec["centroid"]])
raw = pushing.best_strokes(pose, spec["goal"], spec["hull"], spec["c2"], spec["centroid"], sym_deg=spec["sym_deg"], n=5)
print("no limits:", len(raw))
for o in raw[:3]:
    print("   contact", [round(v,3) for v in o["contact"]], "dir", [round(v,2) for v in o["dir"]], "len", o["len"], "-> err", [round(v,3) for v in pushing.err(o["pose_after"], spec["goal"])])
b = pushing.best_strokes(pose, spec["goal"], spec["hull"], spec["c2"], spec["centroid"], sym_deg=spec["sym_deg"], n=5, ok=PR._pose_ok(spec))
print("with bounds:", len(b))
print("with reach box:", len(PR.stroke_options(spec, pose)))
