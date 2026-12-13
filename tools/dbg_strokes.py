"""debug: the model's stroke sequence for a push_pose layout (no IK), with contact points in the stance frame"""
import json
import math
import sys

from bmkgen.pipeline import Ctx, Project
from bmkgen.stages import s5_layout as S5
from bmkgen import primitives as PR

ctx = Ctx(Project.load(sys.argv[1]), llm_enabled=False)
w = S5.World(ctx)
tasks, _ = S5.load_tasks(ctx)
t = tasks[0]
d = S5._draw(w, t, 1, {})
L = d["L"]
from bmkgen import genie_task
plan = PR.build_plan(t, L, None, w.metas(), w.rc)
s = next(x for x in plan["steps"] if x["op"] == "push_pose")
stance = plan["start"]
spec = PR.push_pose_spec(s, stance)
print("stance", [round(v, 3) for v in stance])
print("nominal", [round(v, 3) for v in spec["nominal"]], "goal", [round(v, 3) for v in spec["goal"]])
print("reach_box", spec.get("reach_box"), "bounds", spec.get("bounds"))
pose = list(spec["nominal"])
for k in range(int(s.get("max_strokes") or 10)):
    if PR.push_pose_done(spec, pose):
        print("done at stroke", k)
        break
    opts = PR.stroke_options(spec, pose)
    if not opts:
        print(f"stroke {k}: no options (err {PR.push_pose_err(spec, pose)})")
        break
    o = opts[0]
    pre, a0, a1, post = PR.stroke_points(spec, o)
    dp, dth = PR.push_pose_err(spec, pose)
    print(f"stroke {k}: pose {[round(v,3) for v in pose]} err {dp*100:5.1f} cm {math.degrees(dth):5.1f} deg "
          f"| {len(opts)} options, best: contact {[round(v,3) for v in o['contact']]} dir {[round(v,2) for v in o['dir']]} "
          f"len {o['len']:.3f} a0 {[round(v,3) for v in a0]} a1 {[round(v,3) for v in a1]}")
    pose = list(o["pose_after"])
print("final", [round(v, 3) for v in pose], "err", [round(v, 4) for v in PR.push_pose_err(spec, pose)])
