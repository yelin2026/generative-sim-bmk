"""A/B batch of oracle episodes: tasks x environment configs over (GPU, slot) workers, one result line per episode.
Runs under the geniesim env (devbox host mode or the geniesim4 container), e.g. on the 4-GPU devbox:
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


def report(path, base=None):
    """per config: success, episode wall, sim time, wall ms per physics step; each other config paired with `base`
    (default: the first config) on the tasks both ran (infra failures excluded)"""
    import statistics as S
    rows = [r for r in (json.loads(x) for x in open(path) if x.strip()) if not infra_fail(r)]
    cfgs = list(dict.fromkeys(r["config"] for r in rows))
    base = base or (cfgs[0] if cfgs else None)
    by = {}
    for r in rows:
        by.setdefault((r["task"], r.get("rep", 0)), {})[r["config"]] = r       # last run of a (task, config) wins
    med = lambda v: round(S.median(v), 1) if v else None
    print(f"{len(rows)} episodes (infra failures excluded), base = {base}")
    for c in cfgs:
        pairs = [(v[base], v[c]) for v in by.values() if base in v and c in v]
        if not pairs:
            continue
        a_, b_ = [p[0] for p in pairs], [p[1] for p in pairs]
        msu = lambda xs: [1e3 * x["episode_wall_s"] / x["physics_ticks"] for x in xs if x.get("physics_ticks")]
        f = lambda xs, k: [x[k] for x in xs if isinstance(x.get(k), (int, float))]
        flips = [(x["task"][-45:], x.get("success"), y.get("success")) for x, y in pairs if bool(x.get("success")) != bool(y.get("success"))]
        print(f"{c:>14} vs {base} on {len(pairs)} tasks: success {sum(bool(y.get('success')) for y in b_)}/{len(b_)} vs "
              f"{sum(bool(x.get('success')) for x in a_)}/{len(a_)}; episode wall median {med(f(b_, 'episode_wall_s'))} vs "
              f"{med(f(a_, 'episode_wall_s'))} s (sum {sum(f(b_, 'episode_wall_s')):.0f} vs {sum(f(a_, 'episode_wall_s')):.0f}); "
              f"sim median {med(f(b_, 'sim_s'))} vs {med(f(a_, 'sim_s'))} s; ms/physics step median {med(msu(b_))} vs "
              f"{med(msu(a_))}; control steps median {med(f(b_, 'steps_used'))} vs {med(f(a_, 'steps_used'))}")
        for t in flips:
            print(f"{'':>16}success differs: {t[0]} {base}={t[1]} {c}={t[2]}")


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
    ap.add_argument("--base", help="--report: config the others are paired with (default: the first one)")
    a = ap.parse_args()
    if a.report:
        return report(a.report, a.base)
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
