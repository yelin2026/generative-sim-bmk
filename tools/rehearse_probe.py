#!/usr/bin/env python3
"""Run one layout's reference solution as a grasp rehearsal and time it against the full episode on record.

    tools/devbox_run.sh -m tools.rehearse_probe <project> --task <id> --layout L3 [--full] [--out ..] [--bmk-root ..]
"""
import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bmkgen.pipeline import Ctx, Project   # noqa: E402
from bmkgen.stages import s8_oracle as S8   # noqa: E402


def entry(ctx, task_id, layout):
    """the manifest row for one (task, layout); the file is named for the robot, e.g. manifest_g2m.json"""
    seen = []
    for m in sorted(Path(ctx.out).glob("manifest*.json")):
        man = json.loads(m.read_text())
        rows = man if isinstance(man, list) else man.get("entries") or man.get("episodes") or []
        for e in rows:
            seen.append((e.get("task_id"), e.get("layout")))
            if e.get("task_id") == task_id and e.get("layout") == layout:
                return e
    raise SystemExit("no manifest entry for %s/%s in %s (have %s)"
                     % (task_id, layout, ctx.out, seen[:10]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--task", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--full", action="store_true", help="also run the whole episode, to time both here")
    ap.add_argument("--plan-from", default="", help="run this layout's scene with ANOTHER layout's plan: the hand "
                    "closes where the object is not. A synthetic grasp miss, for testing the rehearsal's verdict "
                    "when no project on this host has a real one.")
    ap.add_argument("--plain", action="store_true", help="no rehearsal: the control that says the host can run "
                    "this episode at all, so a rehearsal result means the rehearsal and not the environment")
    ap.add_argument("--gpu", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--bmk-root", default="")
    a = ap.parse_args()
    if a.gpu:
        os.environ["BMKGEN_GPU"] = str(a.gpu)
    pr = Project.load(a.project)
    if a.out:
        pr.out = a.out
        pr.raw["out"] = a.out
    if a.bmk_root:
        pr.external["bmk_mirror"] = a.bmk_root
        pr.raw.setdefault("external", {})["bmk_mirror"] = a.bmk_root
    ctx = Ctx(pr, llm_enabled=False)
    e = entry(ctx, a.task, a.layout)

    rec = ctx.art / "s8_oracle" / a.task / f"{a.layout}_summary.json"
    if rec.exists():
        d = json.loads(rec.read_text())
        runs = d.get("runs") or []
        print("on record: ok=%s  %d runs  steps %s  end %s" %
              (d.get("ok"), len(runs), [r.get("steps_used") for r in runs], [r.get("end_reason") for r in runs]))

    os.environ["BMKGEN_REHEARSE"] = "0" if a.plain else "1"
    t0 = time.time()
    kw = {}
    if a.plan_from:
        other = entry(ctx, a.task, a.plan_from)
        kw["episode_plans"] = [other["plan"]]
        kw["episode_policies"] = ["oracle"]      # without this the server ignores --episode-plans and uses --plan
        print("  MISMATCHED: %s's scene, %s's plan" % (a.layout, a.plan_from))
    rs = S8.run_episodes(ctx, e, policy="oracle", tags=["plain" if a.plain else "reh"], judge=True, **kw)
    dt = time.time() - t0
    r = rs[0] if rs else {}
    print("\n%s  %.1f s  steps=%s  end=%s  tags=%s" %
          ("PLAIN    " if a.plain else "REHEARSAL", dt, r.get("steps_used"), r.get("end_reason"),
           r.get("failure_tags")))
    print("  run dir:", r.get("dir") or r.get("run_dir"))

    # the rehearsal's own verdict: the task judge cannot give it one, because a rehearsal stops before the goal
    from bmkgen import rehearse as RH
    ran = entry(ctx, a.task, a.plan_from) if a.plan_from else e
    plan = json.loads(Path(ctx.local(ran["plan"])).read_text())
    steps = None
    try:
        from bmkgen import primitives as PR
        steps = PR.expand(plan, log=lambda m: None)
    except Exception as ex:
        print("  (could not expand the plan here: %s)" % ex)
    obj = RH.grasp_object(steps) if steps else None
    rd = Path(r.get("dir") or r.get("run_dir") or "")
    z0 = z1 = None
    if obj:
        hk = sorted((rd / "hook").glob("*"))
        f = (hk[0] / "states.jsonl") if hk else None
        if f and f.exists():
            for line in f.read_text().splitlines():      # first and last frame that name the object
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                for k, v2 in (d.get("objects") or {}).items():
                    if k.rsplit("/", 1)[-1] != obj:
                        continue
                    q = (v2.get("pos") or v2.get("position")) if isinstance(v2, dict) else v2
                    if isinstance(q, (list, tuple)) and len(q) >= 3:
                        z1 = float(q[2])
                        if z0 is None:
                            z0 = z1
    v = RH.verdict(z1, z0)
    print("  VERDICT for %s: held=%s  %s  (z %s -> %s)" % (obj, v.get("held"), v.get("why"), z0, z1))

    if a.full:
        os.environ["BMKGEN_REHEARSE"] = "0"
        t1 = time.time()
        fs = S8.run_episodes(ctx, e, policy="oracle", tags=["full"], judge=True)
        dtf = time.time() - t1
        f = fs[0] if fs else {}
        print("\nFULL       %.1f s  steps=%s  end=%s  tags=%s" %
              (dtf, f.get("steps_used"), f.get("end_reason"), f.get("failure_tags")))
        print("\nrehearsal is %.1fx faster" % (dtf / dt if dt else 0))


if __name__ == "__main__":
    main()
