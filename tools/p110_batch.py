#!/usr/bin/env python3
"""bmkgen batch on P110: the simulator stages (s7_physics, s8_oracle, s9_judge) of one project, spread over the free
P110 slots (tools/p110_run.sh: P110_SLOTS_PER_GPU slots on each GPU of P110_GPUS) as a queue. Runs on the workstation
with its own ssh key (no agent needed), unattended:

    cd /home/yelin/codes/create_bmk
    setsid nohup .venv/bin/python tools/p110_batch.py run <project.yaml> --stages s7 s8 s9 > /tmp/bmkgen_batch.log 2>&1 < /dev/null &
    .venv/bin/python tools/p110_batch.py status <project.yaml>       # progress of the newest batch
    .venv/bin/python tools/p110_batch.py stop <project.yaml>         # stop the driver and our P110 runs (by PID)

Work: the (task, layout) entries of <out>/manifest_g2m.json, restricted to artifacts/s5_layout/kept_tasks.json (when it
exists), minus artifacts/repair/rejected_layouts.json, the project's oracle.pick / oracle.layouts and --tasks.
  unit "L" per (task, layout): the per-layout stages (s7, s8) in one P110 run, BMKGEN_ORACLE pick = that layout
           (inside, the pipeline stops after a failed s7, as a full run would: s8 is then skipped for that layout)
  unit "T" per task (s9): pick = the task's layouts, started once all its L units ended
Queue: longest expected first (previous s8 times, else a per-template guess); a unit whose P110 run broke (exit code
other than 0/1, or its result file missing) is retried once; a failed episode / stage is only recorded.
After the queue: `bmkgen.cli tmax` (s9's host-side follow-up). state.json's s7/s8/s9 entries are those of the last
unit (each P110 run writes its subset); --consolidate adds one run over every finished layout so state.json covers the
batch, which is free only with per-layout reuse on (BMKGEN_REUSE=1, pipeline.reuse_key), else it reruns every episode.
The code is snapshotted at batch start (<batch>/code): edits in the repo during the batch do not reach later units.
Files: <out>/p110_batch/<id>/ progress.json, progress.txt (done/total, ETA, per-GPU), units/<unit>.log, driver.log,
summary.json at the end. Results land where the stages write them (artifacts/s7_physics, s8_oracle, s9_judge, runs/).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STAGE = {"s7": "s7_physics", "s8": "s8_oracle", "s9": "s9_judge"}
PER_LAYOUT = ("s7_physics", "s8_oracle")
# seconds per oracle episode when no earlier s8 summary exists (no_render; P110 2026-11-27: ok ~216 s, failed ~468 s)
TEMPLATE_S = {"pick_place": 330, "fetch_from_shelf": 330, "open_articulated": 250, "put_in_container": 420,
              "open_then_pick": 480, "push_then_load": 520}
UNIT_OVERHEAD_S = 150          # sync + container start + planning
S7_S = 120
S9_S = 400


def load_project(path: str) -> dict:
    text = Path(path).read_text()
    if path.endswith((".yaml", ".yml")):
        import yaml
        return yaml.safe_load(text)
    return json.loads(text)


def to_ctr(p: dict, path: str) -> str:
    for h, c in p.get("path_map") or []:
        if path.startswith(h):
            return c + path[len(h):]
    return path


def oracle_runs(p: dict) -> int:
    o = p.get("oracle") or {}
    o.update(json.loads(os.environ.get("BMKGEN_ORACLE") or "{}"))
    return int(o.get("runs", 3))


def work_items(p: dict, tasks=None) -> list:
    """[(task_id, layout, entry)] of the manifest the batch covers"""
    out = Path(p["out"])
    man = json.loads((out / "manifest_g2m.json").read_text())
    kp = out / "artifacts" / "s5_layout" / "kept_tasks.json"
    kept = set(json.loads(kp.read_text()).get("kept", [])) if kp.exists() else None
    rp = out / "artifacts" / "repair" / "rejected_layouts.json"
    rej = json.loads(rp.read_text()) if rp.exists() else {}
    o = dict(p.get("oracle") or {})
    o.update(json.loads(os.environ.get("BMKGEN_ORACLE") or "{}"))
    pick = [list(x) for x in o.get("pick") or []]
    lays = o.get("layouts")
    items = []
    for e in man:
        t, lay = e["task_id"], e["layout"]
        if kept is not None and t not in kept:
            continue
        if lay in (rej.get(t) or {}):
            continue
        if pick and [t, lay] not in pick:
            continue
        if not pick and lays and lay not in lays:
            continue
        if tasks and t not in tasks:
            continue
        items.append((t, lay, e))
    return items


def expected_s(p: dict, t: str, lay: str, e: dict, stages) -> float:
    out = Path(p["out"])
    s = UNIT_OVERHEAD_S
    if "s7_physics" in stages:
        s += S7_S
    if "s8_oracle" in stages:
        prev = out / "artifacts" / "s8_oracle" / t / f"{lay}_summary.json"
        per = TEMPLATE_S.get(e.get("template"), 400)
        try:
            runs = json.loads(prev.read_text()).get("runs") or []
            w = [r.get("episode_wall_s") or 0 for r in runs if r.get("episode_wall_s")]
            if w:
                per = max(w) + 30
        except (OSError, ValueError):
            pass
        s += per * oracle_runs(p)
    return float(s)


class Batch:
    def __init__(self, a, p: dict):
        self.a, self.p = a, p
        self.out = Path(p["out"])
        self.stages = [STAGE.get(s, s) for s in a.stages]
        self.dir = Path(a.batch_dir) if a.batch_dir else self.out / "p110_batch" / time.strftime("%Y%m%d_%H%M%S")
        (self.dir / "units").mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.units = {}            # name -> dict
        self.procs = {}            # name -> Popen
        self.stopping = False

    def log(self, msg):
        line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(self.dir / "driver.log", "a") as f:
            f.write(line + "\n")

    # ------------------------------------------------------------------ setup
    def snapshot(self):
        code = self.dir / "code"
        if not code.exists():
            shutil.copytree(REPO, code, ignore=shutil.ignore_patterns(".git", ".venv", "out", "__pycache__", "._*"))
        self.code = code
        # the project copy the containers read: a top-level out-dir file (selective sync uploads those)
        self.pcopy = self.out / f"project.batch_{self.dir.name}.json"
        self.pcopy.write_text(json.dumps(self.p, ensure_ascii=False, indent=1, default=str))

    def plan(self):
        items = work_items(self.p, self.a.tasks)
        lay_st = [s for s in self.stages if s in PER_LAYOUT]
        by_task = {}
        for t, lay, e in items:
            by_task.setdefault(t, []).append(lay)
            if lay_st:
                n = f"L__{t}__{lay}"
                self.units[n] = {"name": n, "kind": "L", "task": t, "layout": lay, "pick": [[t, lay]], "stages": lay_st,
                                 "expected_s": expected_s(self.p, t, lay, e, lay_st), "state": "queued", "attempts": 0}
        if "s9_judge" in self.stages:
            for t, lays in by_task.items():
                n = f"T__{t}"
                self.units[n] = {"name": n, "kind": "T", "task": t, "pick": [[t, x] for x in lays], "stages": ["s9_judge"],
                                 "expected_s": float(UNIT_OVERHEAD_S + S9_S), "state": "queued", "attempts": 0}
        self.log(f"batch {self.dir}: {len(items)} layouts of {len(by_task)} tasks, stages {self.stages}, "
                 f"{len(self.units)} units, slots/GPU {self.a.slots}, GPUs {self.a.gpus}, parallel {self.a.parallel}")

    def resume(self):
        """a restarted driver: keep finished units, reattach to P110 runs that are still going"""
        f = self.dir / "progress.json"
        if not f.exists():
            return
        old = {u["name"]: u for u in json.loads(f.read_text()).get("units", [])}
        for n, u in self.units.items():
            o = old.get(n)
            if not o:
                continue
            if o["state"] in ("done", "failed"):
                self.units[n] = o
            elif o["state"] == "running" and o.get("run_id"):
                u.update(attempts=o.get("attempts", 1), run_id=o["run_id"], gpu=o.get("gpu"), slot=o.get("slot"),
                         attach=True)
        self.log(f"resume: {sum(u['state'] in ('done', 'failed') for u in self.units.values())} units already finished")

    # ------------------------------------------------------------------ units
    def env(self, u):
        e = dict(os.environ)
        o = json.loads(os.environ.get("BMKGEN_ORACLE") or "{}")
        o["pick"] = u["pick"]
        e.update(BMKGEN_ORACLE=json.dumps(o), P110_SLOTS_PER_GPU=str(self.a.slots), P110_GPUS=self.a.gpus)
        e.pop("BMKGEN_P110_ATTACH", None)
        if u.get("attach"):
            e["BMKGEN_P110_ATTACH"] = u["run_id"]
        return e

    def start(self, u):
        st = u["stages"]
        cmd = [str(self.code / "tools" / "p110_run.sh"), "-m", "bmkgen.cli", "run", to_ctr(self.p, str(self.pcopy)),
               "--only", *st, "--force", *st]
        u["attempts"] += 0 if u.get("attach") else 1
        u.update(state="running", started=time.time(), log=str(self.dir / "units" / f"{u['name']}.{u['attempts']}.log"))
        self.procs[u["name"]] = subprocess.Popen(cmd, cwd=self.code, env=self.env(u), stdout=open(u["log"], "a"),
                                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        self.log(f"start {u['name']} (attempt {u['attempts']}{', reattach ' + u['run_id'] if u.get('attach') else ''})")
        u.pop("attach", None)

    def scan_log(self, u):
        try:
            txt = Path(u["log"]).read_text(errors="ignore")
        except OSError:
            return
        m = re.search(r"\[p110 (\d{8}_\d{6}_\d+)\]", txt)
        if m and not u.get("run_id"):
            u["run_id"] = m.group(1)
        m = re.search(r"on GPU (\d+) slot (\d+)", txt)
        if m:
            u["gpu"], u["slot"] = int(m.group(1)), int(m.group(2))
            if not u.get("gpu_start"):
                u["gpu_start"] = time.time()

    def result_ok(self, u) -> bool:
        """the unit's result files exist (an episode may have failed: that is a result)"""
        a = self.out / "artifacts"
        if u["kind"] == "T":
            f = a / "s9_judge" / "tasks" / f"{u['task']}.json"
            return f.exists() and f.stat().st_mtime >= u["started"] - 5
        t, lay = u["task"], u["layout"]
        s7 = a / "s7_physics" / t / f"{lay}.json"
        s8 = a / "s8_oracle" / t / f"{lay}_summary.json"
        if "s7_physics" in u["stages"]:
            if not s7.exists():
                return False
            try:
                if not json.loads(s7.read_text()).get("ok") and not s8.exists():
                    return True                       # s7 failed: the pipeline skips s8 (recorded)
            except ValueError:
                return False
        return "s8_oracle" not in u["stages"] or s8.exists()

    def outcome(self, u) -> str:
        a = self.out / "artifacts"
        try:
            if u["kind"] == "T":
                return "ok" if json.loads((a / "s9_judge" / "tasks" / f"{u['task']}.json").read_text()).get("ok") else "failed"
            res = []
            for st, f in (("s7_physics", a / "s7_physics" / u["task"] / f"{u['layout']}.json"),
                          ("s8_oracle", a / "s8_oracle" / u["task"] / f"{u['layout']}_summary.json")):
                if st in u["stages"]:
                    res.append(f"{st[:2]}:{'ok' if f.exists() and json.loads(f.read_text()).get('ok') else ('fail' if f.exists() else 'skip')}")
            return " ".join(res)
        except (OSError, ValueError):
            return "?"

    def poll(self):
        for n, pr in list(self.procs.items()):
            u = self.units[n]
            self.scan_log(u)
            rc = pr.poll()
            if rc is None:
                continue
            del self.procs[n]
            u.update(rc=rc, ended=time.time(), wall_s=round(time.time() - u["started"]))
            if self.stopping:
                u["state"] = "stopped"
                continue
            if rc in (0, 1) and self.result_ok(u):
                u.update(state="done", outcome=self.outcome(u))
                self.log(f"done  {n}: {u['outcome']} ({u['wall_s']} s, GPU {u.get('gpu')} slot {u.get('slot')})")
            elif rc == 3 and u.get("run_id") and u.get("reattach", 0) < 20:
                u.update(state="queued", attach=True, reattach=u.get("reattach", 0) + 1)   # link lost, P110 run goes on
                self.log(f"reattach {n}: lost P110 link, run {u['run_id']} keeps running there")
            elif u["attempts"] < 2:
                u.update(state="queued", run_id=None, gpu=None, slot=None, gpu_start=None)
                self.log(f"retry {n}: rc {rc}, results {'present' if self.result_ok(u) else 'missing'} (log {u['log']})")
            else:
                u.update(state="failed", outcome=f"broken rc {rc}")
                self.log(f"FAIL  {n}: rc {rc} twice (log {u['log']})")

    def ready(self, u) -> bool:
        if u["state"] != "queued":
            return False
        if u["kind"] == "T":
            return all(x["state"] in ("done", "failed") for x in self.units.values() if x["kind"] == "L" and x["task"] == u["task"])
        return True

    # ------------------------------------------------------------------ progress
    def write_progress(self, final=False):
        us = list(self.units.values())
        done = [u for u in us if u["state"] in ("done", "failed")]
        run = [u for u in us if u["state"] == "running"]
        left = [u for u in us if u["state"] == "queued"]
        ratio = [u["wall_s"] / u["expected_s"] for u in done if u.get("wall_s") and u["state"] == "done"]
        cal = sum(ratio) / len(ratio) if ratio else 1.0
        rem = sum(u["expected_s"] for u in left) * cal + sum(max(0.0, u["expected_s"] * cal - (time.time() - u["started"])) for u in run)
        par = max(1, min(self.a.parallel, len(run) or self.a.parallel))
        gpus = {}
        for u in us:
            if u.get("gpu") is None:
                continue
            g = gpus.setdefault(str(u["gpu"]), {"running": 0, "done": 0, "busy_s": 0})
            if u["state"] == "running":
                g["running"] += 1
                g["busy_s"] += int(time.time() - (u.get("gpu_start") or u["started"]))
            elif u.get("wall_s"):
                g["done"] += 1
                g["busy_s"] += int(u["wall_s"])
        prog = {"batch": str(self.dir), "project": self.a.project, "stages": self.stages, "slots_per_gpu": self.a.slots,
                "gpus": self.a.gpus, "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t0)),
                "elapsed_s": int(time.time() - self.t0), "total": len(us), "done": len(done), "running": len(run),
                "queued": len(left), "failed_units": sum(u["state"] == "failed" for u in us),
                "eta_s": 0 if final else int(rem / par), "time_ratio_actual_vs_expected": round(cal, 2),
                "per_gpu": gpus, "units": us, "final": final}
        tmp = self.dir / "progress.json.tmp"
        tmp.write_text(json.dumps(prog, indent=1, default=str))
        os.replace(tmp, self.dir / "progress.json")
        lines = [f"batch {self.dir.name}  {len(done)}/{len(us)} units done, {len(run)} running, {len(left)} queued, "
                 f"{prog['failed_units']} broken; elapsed {prog['elapsed_s'] // 60} min, ETA {prog['eta_s'] // 60} min"
                 + ("  [FINISHED]" if final else ""),
                 "per GPU: " + ", ".join(f"GPU {g}: {v['running']} running, {v['done']} done, {v['busy_s'] // 60} slot-min"
                                         for g, v in sorted(gpus.items()))]
        for u in run:
            lines.append(f"  running {u['name']}  GPU {u.get('gpu')} slot {u.get('slot')}  {int(time.time() - u['started'])} s  run {u.get('run_id')}")
        for u in done:
            lines.append(f"  {u['state']:7s} {u['name']}  {u.get('outcome')}  {u.get('wall_s')} s  GPU {u.get('gpu')}")
        (self.dir / "progress.txt").write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ main loop
    def run(self):
        (self.dir / "driver.pid").write_text(str(os.getpid()))
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stopping", True))
        self.snapshot()
        self.plan()
        self.resume()
        last_start = 0.0
        for u in [u for u in self.units.values() if u.get("attach")]:
            self.start(u)
        while not self.stopping:
            self.poll()
            queued = sorted((u for u in self.units.values() if self.ready(u)), key=lambda u: -u["expected_s"])
            if queued and len(self.procs) < self.a.parallel and time.time() - last_start >= self.a.stagger:
                self.start(queued[0])
                last_start = time.time()
            self.write_progress()
            if not self.procs and not any(u["state"] == "queued" for u in self.units.values()):
                break
            time.sleep(5)
        if self.stopping:
            self.log("stop requested: stopping our P110 runs")
            ids = [u["run_id"] for u in self.units.values() if u["state"] == "running" and u.get("run_id")]
            if ids:
                subprocess.run([str(self.code / "tools" / "p110_run.sh"), "--stop", *ids], cwd=self.code)
            for pr in self.procs.values():
                pr.wait(600)
            self.poll()
            self.write_progress(final=True)
            return 3
        self.finish()
        return 0

    def finish(self):
        lay_st = [s for s in self.stages if s in PER_LAYOUT]
        done_l = [u for u in self.units.values() if u["kind"] == "L" and u["state"] == "done"]
        if lay_st and done_l and self.a.consolidate:
            u = {"name": "consolidate", "kind": "C", "task": "", "pick": [x for d in done_l for x in d["pick"]],
                 "stages": lay_st, "expected_s": 300.0, "state": "queued", "attempts": 0}
            self.log(f"consolidation run over {len(done_l)} layouts (reused, no episodes)")
            self.start(u)
            pr = self.procs.pop("consolidate")
            while pr.poll() is None:
                self.scan_log(u)
                if self.stopping and u.get("run_id"):
                    subprocess.run([str(self.code / "tools" / "p110_run.sh"), "--stop", u["run_id"]], cwd=self.code)
                    self.stopping = False
                time.sleep(5)
            rc = pr.returncode
            self.log(f"consolidation rc {rc}")
        if "s9_judge" in self.stages and not self.a.no_tmax:
            r = subprocess.run([sys.executable, "-m", "bmkgen.cli", "tmax", self.a.project], cwd=self.code,
                               capture_output=True, text=True)
            (self.dir / "tmax.log").write_text(r.stdout + r.stderr)
            self.log(f"bmkgen.cli tmax rc {r.returncode} (tmax.log)")
        self.write_progress(final=True)
        us = list(self.units.values())
        summ = {"batch": str(self.dir), "elapsed_min": round((time.time() - self.t0) / 60, 1),
                "units": len(us), "done": sum(u["state"] == "done" for u in us),
                "broken": [u["name"] for u in us if u["state"] == "failed"],
                "s7_ok": sum("s7:ok" in (u.get("outcome") or "") for u in us),
                "s8_ok": sum("s8:ok" in (u.get("outcome") or "") for u in us),
                "s8_failed": [u["name"] for u in us if "s8:fail" in (u.get("outcome") or "")],
                "s9_ok": sum(u["kind"] == "T" and u.get("outcome") == "ok" for u in us),
                "s9_failed": [u["task"] for u in us if u["kind"] == "T" and u.get("outcome") == "failed"],
                "per_gpu": json.loads((self.dir / "progress.json").read_text())["per_gpu"]}
        (self.dir / "summary.json").write_text(json.dumps(summ, indent=1))
        self.log("summary: " + json.dumps({k: v for k, v in summ.items() if k != "per_gpu"}))


def newest(p: dict, batch_dir=None) -> Path:
    if batch_dir:
        return Path(batch_dir)
    ds = sorted((Path(p["out"]) / "p110_batch").glob("*/progress.json"))
    if not ds:
        sys.exit("no batch")
    return ds[-1].parent


def main(argv=None):
    ap = argparse.ArgumentParser(prog="p110_batch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("project")
    r.add_argument("--stages", nargs="+", default=["s7", "s8", "s9"])
    r.add_argument("--tasks", nargs="*")
    r.add_argument("--gpus", default=os.environ.get("P110_GPUS", "0 2 3 6 7"))
    r.add_argument("--slots", type=int, default=int(os.environ.get("P110_SLOTS_PER_GPU", "1")))
    r.add_argument("--parallel", type=int, help="units in flight (default GPUs x slots)")
    r.add_argument("--stagger", type=float, default=20.0, help="seconds between unit starts")
    r.add_argument("--batch-dir", help="resume this batch (finished units are kept, running P110 runs reattached)")
    r.add_argument("--consolidate", action="store_true", help="after the queue, one run of the per-layout stages over "
                   "all finished layouts so state.json covers the batch; only with BMKGEN_REUSE=1 (otherwise it reruns every episode)")
    r.add_argument("--no-tmax", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    for n in ("status", "stop"):
        s = sub.add_parser(n)
        s.add_argument("project")
        s.add_argument("--batch-dir")
    a = ap.parse_args(argv)
    p = load_project(a.project)
    if a.cmd == "status":
        print((newest(p, a.batch_dir) / "progress.txt").read_text(), end="")
        return 0
    if a.cmd == "stop":
        d = newest(p, a.batch_dir)
        pid = int((d / "driver.pid").read_text())
        os.kill(pid, signal.SIGTERM)      # the driver stops its P110 runs (p110_run.sh --stop <ids>) and exits
        print(f"sent SIGTERM to driver {pid}; follow {d / 'driver.log'}")
        return 0
    if any(g in a.gpus.split() for g in ("1", "4", "5")):
        sys.exit("GPUs 1, 4, 5 belong to other people")
    a.parallel = a.parallel or len(a.gpus.split()) * a.slots
    a.project = str(Path(a.project).resolve())
    b = Batch(a, p)
    if a.dry_run:
        b.plan()
        for u in sorted(b.units.values(), key=lambda u: -u["expected_s"]):
            print(f"{u['expected_s']:7.0f} s  {u['name']}")
        if not a.batch_dir:
            shutil.rmtree(b.dir, ignore_errors=True)
        return 0
    return b.run()


if __name__ == "__main__":
    sys.exit(main())
