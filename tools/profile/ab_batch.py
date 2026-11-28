"""A/B batch of oracle episodes: tasks x environment configs over (GPU, slot) workers, one result line per episode.
Runs under the geniesim env (devbox host mode or the geniesim4 container), e.g. on mm-dev4:
  tools/devbox_isaac.sh tools/profile/ab_batch.py <project> --tasks tasks.txt --configs configs.json \
      --slots 0:0,0:1,1:0 --out /tmp/ab/results.jsonl [--profile]
tasks.txt: one genie task name per line (first word); configs.json: {"<name>": {<env for the genie process>}, ...};
a config's optional "_tasks": n runs it on the first n tasks only.
(files, because tools/devbox_isaac.sh passes its arguments through `bash -c`, which strips JSON quotes). Jobs are interleaved task by task (all configs of task 1, then
task 2, ...), so the configs of a task run at about the same time and see the same machine load. Each episode:
tools/profile/run_episode.py with BMKGEN_GPU=<gpu>, ROS_DOMAIN_ID=60+gpu+8*slot, oracle ports from
23000+100*(5*gpu+slot). Already finished (task, config, rep) lines in --out are skipped (resume).
Summary: python3 tools/profile/ab_batch.py --report <results.jsonl>"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def report(path):
    import statistics as S
    rows = [json.loads(x) for x in open(path) if x.strip()]
    cfgs = sorted({r["config"] for r in rows}, key=lambda c: [r["config"] for r in rows].index(c))
    by = {}
    for r in rows:
        by.setdefault((r["task"], r.get("rep", 0)), {})[r["config"]] = r
    both = [v for v in by.values() if all(c in v for c in cfgs)]
    print(f"{len(rows)} episodes, {len(both)} tasks with all of {cfgs}")
    for c in cfgs:
        xs = [v[c] for v in both]
        ok = [x for x in xs if x.get("success")]
        f = lambda k: [x[k] for x in xs if isinstance(x.get(k), (int, float))]
        msu = [1e3 * x["episode_wall_s"] / x["physics_ticks"] for x in xs if x.get("physics_ticks")]
        print(f"{c:>12}: success {len(ok)}/{len(xs)}  episode wall median {S.median(f('episode_wall_s') or [0]):.0f} s"
              f" (mean {S.mean(f('episode_wall_s') or [0]):.0f})  sim median {S.median(f('sim_s') or [0]):.0f} s"
              f"  ms/physics step median {S.median(msu or [0]):.1f}  control steps median {S.median(f('steps_used') or [0]):.0f}")
    if len(cfgs) >= 2:
        a = cfgs[0]
        for c in cfgs[1:]:
            flips = [(k, v[a].get("success"), v[c].get("success")) for k, v in by.items() if a in v and c in v
                     and v[a].get("success") != v[c].get("success")]
            print(f"success differs {a} vs {c}: {len(flips)} " + " ".join(f"{t[0][0][-40:]}:{t[1]}->{t[2]}" for t in flips))


def infra_fail(r) -> bool:
    """no episode ran (Isaac / thread start failed, no result): retried, and not counted as done on resume"""
    return not r.get("physics_ticks") and r.get("end_reason") in (None, "no_result", "plan_error")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project", nargs="?")
    ap.add_argument("--tasks")
    ap.add_argument("--configs", help="JSON file {name: {env}}")
    ap.add_argument("--slots", default="0:0")
    ap.add_argument("--out")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--stagger", type=float, default=45.0, help="seconds between worker starts (Isaac startup load)")
    ap.add_argument("--report")
    a = ap.parse_args()
    if a.report:
        return report(a.report)
    raw = json.load(open(a.configs)) if a.configs else {"base": {}}
    limit = {k: v.pop("_tasks", None) for k, v in raw.items()}
    cfgs = [(k, json.dumps(v)) for k, v in raw.items()]
    tasks = [ln.split()[0] for ln in open(a.tasks) if ln.strip() and not ln.startswith("#")]
    done = set()
    if os.path.exists(a.out):
        for ln in open(a.out):
            if ln.strip():
                r = json.loads(ln)
                if not infra_fail(r):
                    done.add((r["task"], r["config"], r.get("rep", 0)))
    q = queue.Queue()
    for rep in range(a.repeat):
        for i, t in enumerate(tasks):
            for name, env in cfgs:
                if (t, name, rep) not in done and (limit[name] is None or i < limit[name]):
                    q.put((t, name, env, rep, 0))
    lock = threading.Lock()
    print(f"[ab] {q.qsize()} episodes on slots {a.slots}", flush=True)

    def worker(g, s):
        while True:
            try:
                t, name, env, rep, tries = q.get_nowait()
            except queue.Empty:
                return
            e = dict(os.environ, BMKGEN_GPU=str(g), ROS_DOMAIN_ID=str(60 + g + 8 * s),
                     BMKGEN_ORACLE=json.dumps({"port_base": 23000 + 100 * (5 * g + s)}))
            cmd = [sys.executable, str(HERE / "run_episode.py"), a.project, t, "--tag", name, "--env", env]
            if a.profile:
                cmd.append("--profile")
            t0 = time.time()
            p = subprocess.run(cmd, env=e, capture_output=True, text=True)
            res = next((json.loads(x[7:]) for x in p.stdout.splitlines() if x.startswith("RESULT ")), None)
            rec = {"task": t, "config": name, "rep": rep, "gpu": g, "slot": s, "t0": t0, "t1": time.time(), "rc": p.returncode}
            rec.update(res or {"error": (p.stdout + p.stderr)[-800:]})
            if infra_fail(rec) and tries < 2:          # e.g. thread / pid limit of a shared host: retry later
                print(f"[ab] retry {name} {t[-50:]}: {rec.get('end_reason') or rec.get('error', '')[-120:]}", flush=True)
                time.sleep(60)
                q.put((t, name, env, rep, tries + 1))
                continue
            with lock:
                with open(a.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            print(f"[ab] {name} {t[-50:]} gpu{g}/s{s}: success={rec.get('success')} wall={rec.get('episode_wall_s')} "
                  f"sim={rec.get('sim_s')}", flush=True)

    ths = []
    for x in a.slots.split(","):
        g, s = (int(v) for v in x.split(":"))
        th = threading.Thread(target=worker, args=(g, s), daemon=True)
        for _ in range(10):
            try:
                th.start()
                break
            except RuntimeError:                    # "can't start new thread": host thread limit, try again
                time.sleep(30)
        ths.append(th)
        time.sleep(a.stagger)
    for th in ths:
        if th.is_alive() or th.ident:
            th.join()
    report(a.out)


if __name__ == "__main__":
    main()
