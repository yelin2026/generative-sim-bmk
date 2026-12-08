#!/usr/bin/env python3
"""G1 (robot.preset g1) acceptance: the s7-s9 equivalent of the genie_sim stages for the Unitree G1 tasks that s6 builds
(bmkgen/robots/g1_task.py, <out>/manifest_g1.json). Runs on the workstation; the episodes run on the sim hosts
(MaxMerlin devboxes, host mode, shared CPFS) through tools/g1_episode.sh (evaluate_sim_bmk tools/g1/run_episode.py +
bmkgen/oracle_server_g1.py).

  .venv/bin/python tools/g1_accept.py run P.yaml [P2.yaml ...] --slots mm-dev4b:0,1,2,3 mm-dev8:1,2,3 [--per-gpu 2]
  .venv/bin/python tools/g1_accept.py report P.yaml [...]        # re-read the run results, write the report
  .venv/bin/python tools/g1_accept.py status P.yaml [...]
  .venv/bin/python tools/g1_accept.py settle P.yaml [...] --slot mm-dev8:0   # physics settle gate (before run)

`settle` (12-08): tools/g1_settle_check.py on one sim host GPU: every layout's scene objects (robot off) for SETTLE_S
of physics; a layout whose objects move more than SETTLE_TOL_M is unstable (PLC-3: the riser stack shoved the cola
out of the cart during the runner's 0.5 s settle). Writes <out>/artifacts/g1_accept/settle.json; `run` skips the
unstable layouts (--ignore-settle runs them), `report` lists them and never accepts them.
What `run` does per project (all projects share one queue and the slots):
  oracle   every layout of manifest_g1.json: reference solution (oracle_server_g1 --policy oracle), up to --oracle-tries
           episodes until one succeeds (all tries recorded)
  nulls    stand_still / declare_done / flail on the first layout of each task whose oracle succeeded (s9 rule): each
           must fail (declare_done with end_reason false_claim, the others with the template's expected failure tag
           when the template has one in s9_judge.EXPECTED, else just not success)
  report   card validate / compile (bmk cli, as s9), t_max calibration (max oracle duration x rules.T_MAX_FACTOR, rounded
           up to T_MAX_ROUND_S, >= T_MAX_MIN_S) written into the s4 card + manifest_g1.json t_max_steps (--apply-tmax),
           <out>/artifacts/g1_accept/report.json: per layout {oracle runs, ok}, per task {nulls, validate, t_max}, and
           the accepted layouts (oracle ok) in L order
Runs: <out>/g1_runs/<task>/<tag>/ on the CPFS copy of <out> (MAP_FROM -> MAP_TO), synced there by the caller first.
Episodes are started detached on the host (setsid) and polled (sim_rc file), so a dropped ssh does not kill them.
"""
import argparse
import json
import math
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SIM = "/mnt/training/robot_learning/users/yelin/sim"
MAP_FROM = os.environ.get("MAP_FROM", "/home/yelin/codes/genie_sim_assets")
MAP_TO = os.environ.get("MAP_TO", f"{SIM}/genie_sim_assets")
EVAL_CODE = os.environ.get("EVAL_CODE", f"{SIM}/codes/mss_g1nine")
BMKGEN_CODE = os.environ.get("BMKGEN_CODE", f"{SIM}/codes/create_bmk_g1nine")
NULLS = ("stand_still", "declare_done", "flail")
PORT_BASE = int(os.environ.get("G1_PORT_BASE", "23100"))
LOCK = threading.Lock()
SETTLE_S, SETTLE_TOL_M = 1.0, 0.01


def log(msg):
    with LOCK:
        print(time.strftime("%H:%M:%S"), msg, flush=True)


def sh(host, cmd, timeout=120, tries=4):
    """ssh host cmd -> (rc, out); retried on ssh failures (rc 255): the workstation's wifi drops connections"""
    out = ""
    for k in range(tries):
        try:
            r = subprocess.run(["ssh", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", host, cmd],
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            out = "timeout"
            time.sleep(5 * (k + 1))
            continue
        if r.returncode != 255:
            return r.returncode, r.stdout + r.stderr
        out = r.stderr
        time.sleep(5 * (k + 1))
    return 255, out


def m(p):
    return str(p).replace(MAP_FROM, MAP_TO)


def load(project):
    from bmkgen.pipeline import Ctx, Project
    ctx = Ctx(Project.load(project), llm_enabled=False)
    man = json.loads((ctx.out / "manifest_g1.json").read_text())
    return ctx, man


def run_dir(ctx, task, tag):
    return f"{m(ctx.out)}/g1_runs/{task}/{tag}"


def read_result(host, W):
    """result of a finished episode dir (on the CPFS): dict with success, end_reason, failure_tags, steps_used, ..."""
    py = ("import json,glob,sys\nW=sys.argv[1]\nf=sorted(glob.glob(W+'/hook/*/result.json'))\n"
          "o={'rc':open(W+'/sim_rc').read().strip() if __import__('os').path.exists(W+'/sim_rc') else None}\n"
          "try:\n o['wall_s']=int(open(W+'/end_epoch').read())-int(open(W+'/start_epoch').read())\nexcept Exception: pass\n"
          "if f:\n d=json.load(open(f[-1])); r=d.get('result') or {}\n"
          " o.update(valid=d.get('valid'), errors=d.get('errors'), **{k:r.get(k) for k in ('success','end_reason','failure_tags',"
          "'steps_used','t_max_steps','progress','violations','first_failed_step','claim')})\n"
          " o['hook']=f[-1]\nelse:\n o['end_reason']='no_result'\n"
          "import subprocess\no['sim_tail']=subprocess.run(['bash','-c','grep -v Warning '+W+'/sim.log | grep -E \"done:|Error|Traceback|fell|FELL\" | tail -4'],capture_output=True,text=True).stdout[-600:]\n"
          "o['oracle_tail']=subprocess.run(['bash','-c','tail -3 '+W+'/oracle.log'],capture_output=True,text=True).stdout[-500:]\n"
          "print(json.dumps(o))")
    rc, out = sh(host, f"/usr/bin/python3.12 -c {shlex.quote(py)} {shlex.quote(W)}", timeout=120)
    try:
        return json.loads(out.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return {"end_reason": "no_result", "read_error": out[-300:]}


class Job:
    def __init__(self, ctx, e, policy, tag):
        self.ctx, self.e, self.policy, self.tag = ctx, e, policy, tag
        # one fresh dir per attempt: a launch retried after an ssh error (rc 255) whose command did run must not wipe
        # and restart the running episode (12-07: logs deleted, two episodes on one dir / port)
        self.W = run_dir(ctx, e["task"], f"{tag}_{time.strftime('%m%d%H%M%S')}_{id(self) % 1000:03d}")
        self.res = None


def launch_and_wait(job, host, gpu, port, video):
    W = job.W
    man = m(job.ctx.out / "manifest_g1.json")
    max_s = round(job.e["t_max_steps"] / job.e["control_hz"])
    env = f"EVAL_CODE={EVAL_CODE} BMKGEN_CODE={BMKGEN_CODE} VIDEO={video} MAP_FROM={MAP_FROM} MAP_TO={MAP_TO}"
    for k, v in (job.ctx.p.raw.get("g1_episode_env") or {}).items():
        env += f" {k}={shlex.quote(str(v))}"
    cmd = (f"mkdir -p {os.path.dirname(W)} && if mkdir {W} 2>/dev/null; then cd {W} && {env} setsid nohup bash "
           f"{BMKGEN_CODE}/tools/g1_episode.sh {man} {job.e['task']} {W} {port} {job.policy} {gpu} > {W}/launch.log 2>&1 "
           f"< /dev/null & fi; echo ok")
    rc, out = sh(host, cmd)
    if "ok" not in out:
        return {"end_reason": "launch_failed", "detail": out[-300:]}
    t0 = time.time()
    limit = max_s * 6 + 900
    while time.time() - t0 < limit:
        time.sleep(20)
        rc, out = sh(host, f"test -f {W}/sim_rc && echo done || (test -f {W}/preflight_failed && echo pre)")
        if "done" in out or "pre" in out:
            break
    else:
        # by exact pid (pgrep never lists itself; skip this shell): a plain pkill -f matched the ssh command line
        sh(host, f"for p in $(pgrep -f 'policy 127.0.0.1:{port} '); do [ $p != $$ ] && kill $p; done; "
                 f"for p in $(pgrep -f 'oracle_server_g1.py.*--port {port} '); do [ $p != $$ ] && kill $p; done; true")
        return {"end_reason": "wall_timeout"}
    r = read_result(host, W)
    r.update(host=host, gpu=gpu, run_dir=W)
    return r


CLI_HOST = os.environ.get("G1_CLI_HOST", "mm-dev4")


def bmk_cli(*args):
    """evaluate_sim_bmk bmk cli (with bmkgen's predicates, bmkgen.bmk_ext) on a sim host: the host env has jsonschema,
    the workstation python does not (s9 runs it inside Isaac)"""
    inner = (f"export PYTHONPATH=\"$PYTHONPATH:{EVAL_CODE}:{BMKGEN_CODE}\"; cd {EVAL_CODE} && "
             f"python3 -m bmkgen.bmk_ext {' '.join(shlex.quote(str(x)) for x in args)}")
    rc, out = sh(CLI_HOST, f"{SIM}/bin/geniesim-host-env.sh bash -c {shlex.quote(inner)}; echo RC=$?", timeout=300)
    ok = "RC=0" in out.strip().splitlines()[-1] if out.strip() else False
    return {"ok": ok, "out": out[-1200:]}


def sync_file(path):
    subprocess.run(["rsync", "-a", str(path), f"{CLI_HOST}:{m(path)}"], check=False)


def null_ok(template, r, policy):
    from bmkgen.stages.s9_judge import EXPECTED
    if r.get("end_reason") in ("no_result", "launch_failed", "wall_timeout", None) or r.get("valid") is False:
        return None                                         # not judged: run again / report
    if policy == "declare_done":     # G1 runner: {"done": true} ends the episode (policy_done), judged as it stands
        return (not r.get("success")) and r.get("end_reason") in ("false_claim", "episode_ended", "policy_done")
    exp = EXPECTED.get(template)
    tags = set(r.get("failure_tags") or [])
    if exp:
        return (not r.get("success")) and any(t in tags for t in exp)
    return not r.get("success")


def results_path(ctx):
    p = ctx.out / "artifacts" / "g1_accept"
    p.mkdir(parents=True, exist_ok=True)
    return p / "runs.json"


def stale_on_host(ctx, host):
    """files the sim host reads (manifest, task USDs, s0 / s1 / s1b asset layers) whose CPFS copy differs from <out>
    (12-08 PLC-1: a rebuild that did not reach the CPFS left the old open-box carton colliders in the sim, the settle
    check reported 0/6 for a layout set that was 6/6 stable)"""
    import hashlib
    rel = ["manifest_g1.json"] + [str(f.relative_to(ctx.out)) for d in ("artifacts/s0_ingest", "artifacts/s1_annotate",
                                                                        "artifacts/s1b_physics", "g1_tasks")
                                  for f in sorted((ctx.out / d).rglob("*.usd*")) if f.is_file()]
    want = {r: hashlib.md5((ctx.out / r).read_bytes()).hexdigest() for r in rel}
    py = ("import hashlib,json,sys,os\nb=sys.argv[1];w=json.loads(sys.stdin.read())\n"
          "print(json.dumps([r for r,h in w.items() if not os.path.exists(b+'/'+r) or "
          "hashlib.md5(open(b+'/'+r,'rb').read()).hexdigest()!=h]))")
    for _ in range(4):
        try:
            r = subprocess.run(["ssh", "-o", "ConnectTimeout=20", host,
                                f"/usr/bin/python3.12 -c {shlex.quote(py)} {shlex.quote(m(ctx.out))}"],
                               input=json.dumps(want), capture_output=True, text=True, timeout=180)
            if r.returncode == 0:
                return json.loads(r.stdout.strip().splitlines()[-1])
        except (subprocess.TimeoutExpired, ValueError, IndexError):
            pass
        time.sleep(5)
    return ["<could not check the host copy>"]


def settle_path(ctx):
    return ctx.out / "artifacts" / "g1_accept" / "settle.json"


def unstable_layouts(ctx):
    f = settle_path(ctx)
    if not f.exists():
        return {}
    rep = json.loads(f.read_text())
    return {L: v["worst_m"] for L, v in rep.get("layouts", {}).items() if not v.get("stable")}


def cmd_settle(a):
    host, gpu = a.slot.split(":")
    for p in a.projects:
        ctx, man = load(p)
        stale = stale_on_host(ctx, host)
        if stale:
            log(f"{ctx.p.name}: the CPFS copy on {host} differs from {ctx.out} ({len(stale)} files, e.g. {stale[:3]}): "
                f"sync it first")
            continue
        W = f"{m(ctx.out)}/g1_runs/_settle"
        out = f"{W}/settle.json"
        cmd = (f"mkdir -p {W} && rm -f {out} && cd {BMKGEN_CODE} && {SIM}/bin/geniesim-host-env.sh python3 "
               f"tools/g1_settle_check.py {m(ctx.out)}/manifest_g1.json --code {EVAL_CODE} --gpu {gpu} "
               f"--settle-s {SETTLE_S} --tol {SETTLE_TOL_M} --out {out} > {W}/settle.log 2>&1")
        log(f"{ctx.p.name}: settle check on {host}:{gpu}")
        sh(host, f"setsid nohup bash -c {shlex.quote(cmd)} < /dev/null > /dev/null 2>&1 &", timeout=60)
        for _ in range(240):
            time.sleep(15)
            rc, txt = sh(host, f"test -f {out} && cat {out} || (grep -c Traceback {W}/settle.log; true)", timeout=60)
            if rc == 0 and txt.strip().startswith("{"):
                break
            if rc == 0 and txt.strip() not in ("", "0"):
                rc2, t2 = sh(host, f"tail -20 {W}/settle.log")
                log(f"{ctx.p.name}: settle check failed:\n{t2}")
                break
        else:
            log(f"{ctx.p.name}: settle check timed out")
            continue
        if not txt.strip().startswith("{"):
            continue
        settle_path(ctx).parent.mkdir(parents=True, exist_ok=True)
        settle_path(ctx).write_text(txt)
        rep = json.loads(txt)
        bad = {L: v["worst_m"] for L, v in rep["layouts"].items() if not v["stable"]}
        log(f"{ctx.p.name}: {len(rep['layouts']) - len(bad)}/{len(rep['layouts'])} layouts stable; unstable {bad}")


def cmd_run(a):
    projs = [load(p) for p in a.projects]
    slots = []
    for s in a.slots:
        host, gpus = s.split(":")
        per = a.per_gpu
        if "@" in gpus:
            gpus, per = gpus.split("@")
            per = int(per)
        for g in gpus.split(","):
            for k in range(per):
                slots.append((host, g))
    q = queue.Queue()
    store = {}
    for ctx, man in projs:
        f = results_path(ctx)
        store[ctx.p.name] = json.loads(f.read_text()) if f.exists() and not a.fresh else {}
    sel_tasks = set(a.tasks.split(",")) if a.tasks else None
    sel_layouts = set(a.layouts.split(",")) if a.layouts else None
    pending = {}            # task -> number of oracle jobs not finished
    null_started = set()

    def save(ctx):
        with LOCK:
            results_path(ctx).write_text(json.dumps(store[ctx.p.name], indent=1))

    def runs_of(ctx, e):
        return store[ctx.p.name].setdefault(e["task"], {"task_id": e["task_id"], "layout": e["layout"], "template": e["template"],
                                                         "oracle": [], "nulls": {}})

    def want(e):
        return (sel_tasks is None or e["task_id"] in sel_tasks) and (sel_layouts is None or e["layout"] in sel_layouts)

    def enqueue_nulls(ctx, man, task_id):
        if a.no_nulls or (ctx.p.name, task_id) in null_started:
            return
        es = sorted([e for e in man if e["task_id"] == task_id], key=lambda e: int(e["layout"].lstrip("L").split("_")[0]))
        tgt = next((e for e in es if any(r.get("success") for r in runs_of(ctx, e)["oracle"])), None)
        if tgt is None:
            return
        null_started.add((ctx.p.name, task_id))
        for pol in NULLS:
            have = runs_of(ctx, tgt)["nulls"].get(pol)
            if have and null_ok(tgt["template"], have, pol) is not None and not a.rerun_nulls:
                continue
            q.put(Job(ctx, tgt, pol, f"null_{pol}"))

    for ctx, man in projs:
        bad = {} if a.ignore_settle else unstable_layouts(ctx)
        if bad:
            log(f"{ctx.p.name}: skipping unstable layouts (settle.json) {bad}")
        for e in man:
            if not want(e) or e["layout"] in bad:
                continue
            rs = runs_of(ctx, e)
            if any(r.get("success") for r in rs["oracle"]) and not a.rerun_oracle:
                continue
            pending[(ctx.p.name, e["task_id"])] = pending.get((ctx.p.name, e["task_id"]), 0) + 1
            q.put(Job(ctx, e, "oracle", f"oracle_{len(rs['oracle'])}"))
        for tid in sorted({e["task_id"] for e in man if want(e)}):
            if pending.get((ctx.p.name, tid), 0) == 0:
                enqueue_nulls(ctx, man, tid)
    for ctx, man in projs:
        stale = stale_on_host(ctx, slots[0][0])
        if stale:
            sys.exit(f"{ctx.p.name}: the CPFS copy differs from {ctx.out} ({len(stale)} files, e.g. {stale[:3]}): sync it first")
    log(f"{q.qsize()} episodes queued on {len(slots)} slots")
    mans = {ctx.p.name: man for ctx, man in projs}

    def worker(i, host, gpu):
        port = PORT_BASE + i
        while True:
            try:
                job = q.get(timeout=5)
            except queue.Empty:
                if all(v == 0 for v in pending.values()):
                    return
                continue
            ctx, e = job.ctx, job.e
            log(f"[{host}:{gpu}#{i}] {ctx.p.name} {e['task']} {job.policy} -> start")
            r = launch_and_wait(job, host, gpu, port, a.video if job.policy == "oracle" else 0)
            r["tag"], r["t"] = job.tag, time.strftime("%m-%d %H:%M")
            key = (ctx.p.name, e["task_id"])
            with LOCK:
                rs = runs_of(ctx, e)
                if job.policy == "oracle":
                    rs["oracle"].append(r)
                else:
                    rs["nulls"][job.policy] = r
            save(ctx)
            ok = r.get("success") if job.policy == "oracle" else null_ok(e["template"], r, job.policy)
            log(f"[{host}:{gpu}#{i}] {ctx.p.name} {e['task']} {job.policy} -> {'OK' if ok else 'FAIL'} "
                f"({r.get('end_reason')} {r.get('failure_tags')} steps {r.get('steps_used')} wall {r.get('wall_s')})")
            crashed = r.get("end_reason") in ("no_result", "launch_failed", "wall_timeout")
            if crashed:                       # Isaac died at start (devbox pid limit: many Kit starts at once): not a try
                with LOCK:
                    rs = runs_of(ctx, e)
                    if job.policy == "oracle":
                        rs["oracle"].remove(r)
                    rs.setdefault("crashes", []).append(r)
                    n_crash = len(rs["crashes"])
                save(ctx)
                if n_crash <= a.crash_retries:
                    time.sleep(30)
                    q.put(Job(ctx, e, job.policy, job.tag + "c"))
                    continue
            if job.policy == "oracle":
                tries = len(runs_of(ctx, e)["oracle"])
                if not r.get("success") and tries < a.oracle_tries and not crashed:
                    q.put(Job(ctx, e, "oracle", f"oracle_{tries}"))
                else:
                    with LOCK:
                        pending[key] -= 1
                    if r.get("success") or pending[key] == 0:
                        enqueue_nulls(ctx, mans[ctx.p.name], e["task_id"])
            elif ok is None and not getattr(job, "retried", False):
                j2 = Job(ctx, e, job.policy, job.tag)
                j2.retried = True
                q.put(j2)

    th = []
    for i, (host, gpu) in enumerate(slots):
        t = threading.Thread(target=worker, args=(i, host, gpu), daemon=True)
        t.start()
        th.append(t)
        time.sleep(a.stagger)
    for t in th:
        t.join()
    while not q.empty():           # nulls queued after the workers saw an empty queue: run them on slot 0
        worker(0, *slots[0])
    for ctx, man in projs:
        report(ctx, man, a.apply_tmax)


def report(ctx, man, apply_tmax=False):
    from bmkgen import rules
    from bmkgen.stages import s9_judge
    store = json.loads(results_path(ctx).read_text()) if results_path(ctx).exists() else {}
    bad = unstable_layouts(ctx)
    tasks = {}
    for e in man:
        rs = store.get(e["task"]) or {"oracle": [], "nulls": {}}
        t = tasks.setdefault(e["task_id"], {"template": e["template"], "layouts": {}, "nulls": {}, "spec": e["spec"],
                                            "contract": e.get("contract"), "control_hz": e["control_hz"]})
        succ = [r for r in rs["oracle"] if r.get("success")]
        t["layouts"][e["layout"]] = {"task": e["task"], "ok": bool(succ) and e["layout"] not in bad,
                                     "unstable_m": bad.get(e["layout"]), "tries": len(rs["oracle"]),
                                     "successes": len(succ),
                                     "runs": [{k: r.get(k) for k in ("success", "end_reason", "failure_tags", "steps_used",
                                                                     "wall_s", "run_dir", "first_failed_step")} for r in rs["oracle"]]}
        for pol, r in (rs.get("nulls") or {}).items():
            ok = null_ok(e["template"], r, pol)
            if ok is None and (t["nulls"].get(pol) or {}).get("ok") is not None:
                continue                      # a judged result (any layout) wins over a run that crashed
            t["nulls"][pol] = {"layout": e["layout"], "ok": ok,
                               **{k: r.get(k) for k in ("success", "end_reason", "failure_tags", "run_dir")}}
    out = {}
    for tid, t in tasks.items():
        durs = [float(r["steps_used"]) / float(t["control_hz"]) for L in t["layouts"].values() for r in L["runs"]
                if r.get("success") and r.get("steps_used")]
        t_max = None
        if durs:
            t_max = float(max(rules.T_MAX_MIN_S, math.ceil(max(durs) * rules.T_MAX_FACTOR / rules.T_MAX_ROUND_S) * rules.T_MAX_ROUND_S))
        card = Path(t["spec"])
        val = bmk_cli("validate", m(card))
        comp = bmk_cli("compile", m(card), "--contract", m(t["contract"])) if t.get("contract") else {"ok": None}
        accepted = sorted([L for L, v in t["layouts"].items() if v["ok"]], key=lambda s: int(s.lstrip("L").split("_")[0]))
        nulls_ok = len(t["nulls"]) == len(NULLS) and all(v["ok"] for v in t["nulls"].values())
        tm = {"t_max_s": t_max, "oracle_max_s": round(max(durs), 1) if durs else None,
              "card_t_max_s": s9_judge.card_t_max(card.read_text())}
        if apply_tmax and t_max is not None and val["ok"]:
            txt = card.read_text()
            if s9_judge.card_t_max(txt) != t_max:
                card.write_text(s9_judge.card_with_t_max(txt, t_max))
                sync_file(card)
                v2 = bmk_cli("validate", m(card))
                if not v2["ok"]:
                    card.write_text(txt)
                    tm["apply_error"] = v2["out"][-300:]
            tm["applied"] = s9_judge.card_t_max(card.read_text()) == t_max
        out[tid] = {"template": t["template"], "accepted_layouts": accepted, "n_accepted": len(accepted),
                    "n_layouts": len(t["layouts"]), "nulls_ok": nulls_ok, "nulls": t["nulls"],
                    "validate": val["ok"], "compile": comp["ok"], "validate_out": None if val["ok"] else val["out"][-400:],
                    "compile_out": None if comp["ok"] in (True, None) else comp["out"][-400:], **tm, "layouts": t["layouts"]}
    if apply_tmax:
        changed = False
        for e in man:
            tm = out.get(e["task_id"], {})
            if tm.get("applied"):
                steps = int(round(tm["t_max_s"] * float(e["control_hz"])))
                if e["t_max_steps"] != steps:
                    e["t_max_steps"], changed = steps, True
        if changed:
            (ctx.out / "manifest_g1.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    (ctx.out / "artifacts" / "g1_accept" / "report.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for tid, r in out.items():
        log(f"{ctx.p.name} {tid}: oracle {r['n_accepted']}/{r['n_layouts']} {r['accepted_layouts']} nulls_ok {r['nulls_ok']} "
            f"({ {k: v['ok'] for k, v in r['nulls'].items()} }) validate {r['validate']} compile {r['compile']} "
            f"t_max {r['t_max_s']} (oracle max {r['oracle_max_s']} s)")
    return out


def cmd_report(a):
    for p in a.projects:
        ctx, man = load(p)
        report(ctx, man, a.apply_tmax)


def cmd_status(a):
    for p in a.projects:
        ctx, man = load(p)
        store = json.loads(results_path(ctx).read_text()) if results_path(ctx).exists() else {}
        for e in man:
            rs = store.get(e["task"]) or {"oracle": [], "nulls": {}}
            print(ctx.p.name, e["task"], "oracle", [(r.get("success"), r.get("end_reason")) for r in rs["oracle"]],
                  "nulls", {k: (v.get("success"), v.get("end_reason")) for k, v in rs["nulls"].items()})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("projects", nargs="+")
    r.add_argument("--slots", nargs="+", required=True, help="host:gpu,gpu ... (e.g. mm-dev4b:0,1,2,3)")
    r.add_argument("--per-gpu", type=int, default=2)
    r.add_argument("--oracle-tries", type=int, default=2)
    r.add_argument("--crash-retries", type=int, default=4, help="episodes that crashed at start, per layout")
    r.add_argument("--tasks", default="", help="task ids (comma list)")
    r.add_argument("--layouts", default="", help="layout names (comma list)")
    r.add_argument("--video", type=int, default=0)
    r.add_argument("--stagger", type=float, default=15.0)
    r.add_argument("--fresh", action="store_true", help="forget earlier results")
    r.add_argument("--rerun-oracle", action="store_true")
    r.add_argument("--rerun-nulls", action="store_true")
    r.add_argument("--no-nulls", action="store_true")
    r.add_argument("--apply-tmax", action="store_true")
    r.add_argument("--ignore-settle", action="store_true", help="run layouts settle.json marks unstable")
    st = sub.add_parser("settle")
    st.add_argument("projects", nargs="+")
    st.add_argument("--slot", required=True, help="host:gpu (e.g. mm-dev8:0)")
    for name in ("report", "status"):
        s = sub.add_parser(name)
        s.add_argument("projects", nargs="+")
        s.add_argument("--apply-tmax", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report, "status": cmd_status, "settle": cmd_settle}[a.cmd](a)


if __name__ == "__main__":
    main()
