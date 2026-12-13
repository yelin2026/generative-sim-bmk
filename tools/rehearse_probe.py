#!/usr/bin/env python3
"""Run one layout's reference solution as a grasp rehearsal and time it against the full episode on record.

    tools/devbox_run.sh -m tools.rehearse_probe <project> --task <id> --layout L3 [--full] [--out ..] [--bmk-root ..]
"""
import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bmkgen.project import Project          # noqa: E402
from bmkgen.pipeline import Ctx             # noqa: E402
from bmkgen.stages import s8_oracle as S8   # noqa: E402


def entry(ctx, task_id, layout):
    for m in sorted((ctx.art / "s6_build").glob("manifest*.json")):
        for e in json.loads(m.read_text()).get("episodes") or []:
            if e.get("task_id") == task_id and e.get("layout") == layout:
                return e
    raise SystemExit(f"no manifest entry for {task_id}/{layout}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--task", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--full", action="store_true", help="also run the whole episode, to time both here")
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

    os.environ["BMKGEN_REHEARSE"] = "1"
    t0 = time.time()
    rs = S8.run_episodes(ctx, e, policy="oracle", tags=["reh"], judge=False)
    dt = time.time() - t0
    r = rs[0] if rs else {}
    print("\nREHEARSAL  %.1f s  steps=%s  end=%s  tags=%s" %
          (dt, r.get("steps_used"), r.get("end_reason"), r.get("failure_tags")))
    print("  run dir:", r.get("dir") or r.get("run_dir"))

    if a.full:
        os.environ["BMKGEN_REHEARSE"] = "0"
        t1 = time.time()
        fs = S8.run_episodes(ctx, e, policy="oracle", tags=["full"], judge=False)
        dtf = time.time() - t1
        f = fs[0] if fs else {}
        print("\nFULL       %.1f s  steps=%s  end=%s  tags=%s" %
              (dtf, f.get("steps_used"), f.get("end_reason"), f.get("failure_tags")))
        print("\nrehearsal is %.1fx faster" % (dtf / dt if dt else 0))


if __name__ == "__main__":
    main()
