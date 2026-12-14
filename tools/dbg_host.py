"""which stroke of a push_pose layout has no IK branch on the host?"""
import sys
import numpy as np
from bmkgen.pipeline import Ctx, Project
from bmkgen.stages import s5_layout as S5
from bmkgen import primitives as PR, reach_check

ctx = Ctx(Project.load(sys.argv[1]), llm_enabled=False)
w = S5.World(ctx); tasks, _ = S5.load_tasks(ctx); t = tasks[0]
L = S5.Sampler(w, t, np.random.default_rng(1)).sample()
plan = PR.build_plan(t, L, None, w.metas(), w.rc)
s = next(x for x in plan["steps"] if x["op"] == "push_pose")
st0 = plan["init_state"]
P = reach_check.HostPlanner(w.card, plan["arm"], st0["body_state"], st0["init_arm"], scene=None)
spec = PR.push_pose_spec(s, plan["start"])
pose, q = list(spec["nominal"]), P.home.copy()
for k in range(int(s.get("max_strokes") or 10)):
    if PR.push_pose_done(spec, pose):
        print(f"done at stroke {k}"); break
    opts = PR.stroke_options(spec, pose)
    got = None
    for q0 in (q, P.home.copy()):
        for o in opts:
            pts = [np.asarray(v, float) for v in PR.stroke_points(spec, o)]
            r = P._push_line(P.T, pts[0], pts[1], pts[2], pts[3], q0)
            if r["ok"]:
                got = (r, o); break
        if got: break
    dp, dth = PR.push_pose_err(spec, pose)
    if not got:
        print(f"stroke {k}: FAIL, {len(opts)} options, pose {[round(v,3) for v in pose]} err {dp*100:.1f} cm")
        for o in opts[:4]:
            pre, a0, a1, post = PR.stroke_points(spec, o)
            print("   a0", [round(float(v),3) for v in a0], "a1", [round(float(v),3) for v in a1], "len", o["len"])
        break
    r, o = got
    print(f"stroke {k}: ok ({len(opts)} options) pose {[round(v,3) for v in pose]} err {dp*100:.1f} cm {np.degrees(dth):.0f} deg")
    q, pose = r["q"], list(o["pose_after"])
