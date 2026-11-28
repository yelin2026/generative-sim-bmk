"""Unattended acceptance run (bmkgen.cli accept; was tools/accept_unattended.sh): no Claude, no Mac, nothing asks.

    python -m bmkgen.cli accept projects/kosmo_teahouse.yaml --detach                  # P110, persistent workers
    python -m bmkgen.cli accept P.yaml --slots 3 --host p110|mm-dev4|p110,mm-dev4 [--host-gpus mm-dev4=0 1] [--host-slots mm-dev4=4]
                               [--mode container] [--no-probe-first] --detach
    python -m bmkgen.cli accept P.yaml --resume --detach      # after a workstation reboot / a killed driver: continue the
                                                              # newest acceptance (finished steps skipped, batch resumed)
Steps (each logged; a failed step is recorded and the next one still runs when it can):
  0. recovery: state.json that does not parse is rebuilt from the artifacts (state_tools.rebuild); a state.json from
     before the cache-key scheme change gets its unchanged upstream stages adopted once (state_tools.adopt)
  1. s0..s6 on the workstation (s4 tasks, s5 layouts, s6 genie tasks)
  2. s7 physics, s8 oracle, s9 judge self-check on the sim host (tools/p110_batch.py with the batch options below), on
     <out>/p110_accept.yaml = the project + accept overrides (project section `accept: {oracle: {...}}` merged over the
     defaults ACCEPT_ORACLE; isaac.cmd -> tools/p110_run.sh; confirm_runs false; repair off)
  3. s10 variants, s11 freeze + report on the workstation
  4. summary: <out>/accept/<ts>/{run.log, status.json, summary.txt, summary.json}
--detach starts itself with setsid nohup (survives the ssh session; SSH_AUTH_SOCK unset: the workstation's own key) and
prints the log path. Resume after a reboot is the --resume command above; it is not installed as a cron / systemd entry.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import state_tools

REPO = Path(__file__).resolve().parents[1]
# oracle settings of the acceptance batch (tools/accept_unattended.sh 11-27), overridable by the project's accept.oracle
ACCEPT_ORACLE = {"runs": 1, "null_policies": ["stand_still", "declare_done", "flail"], "gpu_free_mb": 9500, "port_base": 19440}
STEPS = ["recover", "workstation", "sim", "freeze", "summary"]


def _load(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def sim_project(project: str, out: Path) -> Path:
    """<out>/p110_accept.yaml: the project with the acceptance overrides, isaac through tools/p110_run.sh"""
    import yaml
    p = _load(project)
    acc = p.pop("accept", None) or {}
    p["oracle"] = _merge(_merge(p.get("oracle") or {}, ACCEPT_ORACLE), acc.get("oracle") or {})
    p.setdefault("isaac", {})["cmd"] = "tools/p110_run.sh"
    p["confirm_runs"] = False
    p["repair"] = {"enabled": False}
    dst = out / "p110_accept.yaml"
    dst.write_text("# written by bmkgen.cli accept from " + str(Path(project).resolve()) + "\n" +
                   yaml.safe_dump(p, sort_keys=False, allow_unicode=True))
    return dst


def summarize(out: Path) -> dict:
    art = out / "artifacts"
    kp = art / "s5_layout" / "kept_tasks.json"
    kept = json.loads(kp.read_text()).get("kept", []) if kp.exists() else []
    rep = json.loads((art / "s9_judge" / "report.json").read_text()) if (art / "s9_judge" / "report.json").exists() else {}
    rows, tot_ok, tot = [], 0, 0
    for t in kept:
        sums = []
        for f in sorted(glob.glob(str(art / "s8_oracle" / t / "L*_summary.json"))):
            try:
                sums.append(json.loads(Path(f).read_text()))
            except (OSError, ValueError):
                pass
        ok = sum(1 for s in sums if s.get("ok"))
        tot_ok += ok
        tot += len(sums)
        s9 = rep.get(t, {}) if isinstance(rep.get(t), dict) else {}
        rows.append({"task": t, "ok": ok, "layouts": len(sums), "s9_ok": s9.get("ok"),
                     "nulls": {k: v.get("ok") for k, v in (s9.get("null_policies") or {}).items()}})
    return {"tasks": len(kept), "oracle_ok": tot_ok, "oracle_layouts": tot,
            "tasks_with_success": sum(1 for r in rows if r["ok"] > 0),
            "tasks_all_ok": sum(1 for r in rows if r["layouts"] and r["ok"] == r["layouts"]),
            "s9_ok": sum(1 for r in rows if r["s9_ok"]), "rows": rows}


class Accept:
    def __init__(self, a):
        self.a = a
        self.project = str(Path(a.project).resolve())
        from .pipeline import Project, to_local
        p = Project.load(self.project)
        self.out = Path(to_local(p.out, p.path_map))
        base = self.out / "accept"
        if a.resume:
            ds = sorted(d for d in base.glob("*/status.json"))
            if not ds:
                sys.exit(f"--resume: no acceptance under {base}")
            self.dir = ds[-1].parent
        else:
            self.dir = base / time.strftime("%Y%m%d_%H%M%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.status_f = self.dir / "status.json"
        self.status = json.loads(self.status_f.read_text()) if self.status_f.exists() else {"steps": {}}
        self.logf = open(self.dir / "run.log", "a")

    def log(self, msg):
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        self.logf.write(line + "\n")
        self.logf.flush()

    def save(self):
        tmp = self.status_f.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.status, indent=1))
        os.replace(tmp, self.status_f)

    def sh(self, cmd, **kw) -> int:
        self.log("$ " + " ".join(str(c) for c in cmd))
        r = subprocess.run([str(c) for c in cmd], cwd=REPO, stdout=self.logf, stderr=subprocess.STDOUT, **kw)
        self.logf.flush()
        return r.returncode

    def step(self, name, fn):
        st = self.status["steps"].get(name) or {}
        if st.get("done") and self.a.resume:
            self.log(f"=== {name}: done in an earlier start (rc {st.get('rc')}), skipped")
            return st.get("rc")
        self.log(f"=== {name}")
        st.update(started=time.strftime("%F %T"), done=False)
        self.status["steps"][name] = st
        self.save()
        try:
            rc = fn()
        except Exception as e:  # noqa: BLE001 - logged, the next step still runs
            self.log(f"{name} raised {type(e).__name__}: {e}")
            rc = 98
        st.update(rc=rc, done=True, ended=time.strftime("%F %T"))
        self.save()
        self.log(f"{name}: exit {rc}")
        return rc

    # ------------------------------------------------------------------ steps
    def recover(self):
        if not state_tools.parses(self.project):
            state_tools.rebuild(self.project, log=self.log)
        state_tools.adopt(self.project, log=self.log, only_if_unmigrated=True)
        return 0

    def workstation(self):
        py = sys.executable
        rc = self.sh([py, "-m", "bmkgen.cli", "run", self.project, "--until", "s6_build", "--yes"])
        if rc != 0 and not state_tools.parses(self.project):       # a broken state.json in the middle: once more
            state_tools.rebuild(self.project, log=self.log)
            rc = self.sh([py, "-m", "bmkgen.cli", "run", self.project, "--until", "s6_build", "--yes"])
        return rc

    def sim(self):
        if self.status["steps"].get("workstation", {}).get("rc") not in (0, None):
            self.log("skipped: the workstation stages failed")
            return 99
        if not (self.out / "artifacts" / "s5_layout" / "kept_tasks.json").exists():
            self.log("skipped: no kept_tasks.json (the batch would run the whole manifest)")
            return 99
        y = sim_project(self.project, self.out)
        cmd = [sys.executable, REPO / "tools" / "p110_batch.py", "run", y, "--stages", "s7", "s8", "s9",
               "--slots", self.a.slots, "--host", self.a.host, "--mode", self.a.mode,
               "--probe-max", self.a.probe_max, "--probe-continue", self.a.probe_continue,
               "--probe-first" if self.a.probe_first else "--no-probe-first"]
        if self.a.gpus:
            cmd += ["--gpus", self.a.gpus]
        if self.a.slot_ids:
            cmd += ["--slot-ids", self.a.slot_ids]
        for x in getattr(self.a, "host_gpus", None) or []:
            cmd += ["--host-gpus", x]
        for x in getattr(self.a, "host_slots", None) or []:
            cmd += ["--host-slots", x]
        bd = self.status.get("batch_dir")
        if bd and Path(bd, "progress.json").exists() and not json.loads(Path(bd, "progress.json").read_text()).get("final"):
            cmd += ["--batch-dir", bd]             # resume the unfinished batch of an earlier start
        else:
            bd = str(self.out / "p110_batch" / time.strftime("%Y%m%d_%H%M%S"))
            cmd += ["--batch-dir", bd]
        self.status["batch_dir"] = bd
        self.save()
        return self.sh(cmd)

    def freeze(self):
        rc = self.status["steps"].get("sim", {}).get("rc")
        if rc not in (0, None):           # s10/s11 on the previous s8 results would look like this acceptance's outcome
            self.status["failed"] = f"sim step exit {rc}: no s10/s11, summary from no new oracle results"
            self.save()
            self.log(f"skipped: the sim step failed (exit {rc}); s10/s11 not run")
            return 99
        return self.sh([sys.executable, "-m", "bmkgen.cli", "run", self.project, "--only", "s10_variants", "s11_freeze", "--yes"])

    def summary(self):
        s = summarize(self.out)
        st = {k: v.get("rc") for k, v in self.status["steps"].items()}
        bsum = {}
        if self.status.get("batch_dir") and Path(self.status["batch_dir"], "summary.json").exists():
            bsum = json.loads(Path(self.status["batch_dir"], "summary.json").read_text())
        s.update(steps=st, batch=self.status.get("batch_dir"), batch_timing=bsum.get("timing"),
                 skipped_units=len(bsum.get("skipped") or []), code_snapshot=bsum.get("code_snapshot"))
        sim_rc = st.get("sim")
        if sim_rc not in (0, None):
            # the s8 / s9 files on disk are from an earlier batch: no oracle numbers in this acceptance's summary
            s = {"failed": True, "reason": self.status.get("failed") or f"sim step exit {sim_rc}",
                 "batch_log": str(Path(self.status["batch_dir"], "driver.log")) if self.status.get("batch_dir") else None,
                 "steps": st, "batch": self.status.get("batch_dir"), "code_snapshot": bsum.get("code_snapshot")}
            (self.dir / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
            txt = (f"accept {self.dir.name}  FAILED: {s['reason']}\n"
                   "exit codes: " + ", ".join(f"{k} {v}" for k, v in st.items()) + "\n"
                   f"batch {s['batch']} (log {s['batch_log']}); s10/s11 not run; the s8/s9 results on disk are from an "
                   "earlier batch and are not summarized\n")
            (self.dir / "summary.txt").write_text(txt)
            self.log(txt.strip())
            return 1
        (self.dir / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
        code = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        st_txt = subprocess.run([sys.executable, "-m", "bmkgen.cli", "status", self.project], cwd=REPO,
                                capture_output=True, text=True).stdout
        lines = [f"accept {self.dir.name}  code {code}  host {self.a.host} mode {self.a.mode}",
                 "exit codes: " + ", ".join(f"{k} {v}" for k, v in st.items()), st_txt,
                 f"oracle: {s['oracle_ok']}/{s['oracle_layouts']} layouts succeeded over {s['tasks']} kept tasks "
                 f"({s['skipped_units']} batch units skipped by probe-first / s9 gating)",
                 f"tasks with >=1 success: {s['tasks_with_success']}; all run layouts ok: {s['tasks_all_ok']}; s9 ok: {s['s9_ok']}"]
        for r in sorted(s["rows"], key=lambda r: (-r["ok"], r["task"])):
            lines.append(f"  {r['ok']}/{r['layouts']}  {r['task']}  s9 {r['s9_ok']} nulls {r['nulls']}")
        if s.get("batch_timing"):
            lines.append("batch timing: " + json.dumps(s["batch_timing"]))
        (self.dir / "summary.txt").write_text("\n".join(lines) + "\n")
        self.log("\n".join(lines[:6]))
        return 0

    def run(self) -> int:
        (self.dir / "driver.pid").write_text(str(os.getpid()))
        self.log(f"accept {self.project} -> {self.out}  host {self.a.host} mode {self.a.mode} slots {self.a.slots} "
                 f"probe-first {self.a.probe_first}{' (resume)' if self.a.resume else ''}")
        for n in STEPS:
            self.step(n, getattr(self, n))
        self.log("done")
        return 0


def add_args(ap):
    ap.add_argument("project")
    # 5: 11-28 on mm-dev4 (same CPU load, one GPU each): 3 / 4 / 5 slots -> 28 / 33 / 44 oracle units per GPU-hour,
    # median episode 319 / 364 / 339 s (within 1.15x of 3 slots)
    ap.add_argument("--slots", type=int, default=int(os.environ.get("SLOTS", "5")), help="slots per GPU (default 5)")
    ap.add_argument("--host", default="p110", help="p110 | mm-dev4 | p110,mm-dev4 (one batch queue over both)")
    ap.add_argument("--host-gpus", action="append", default=[], metavar="HOST=GPUS", help="p110_batch --host-gpus")
    ap.add_argument("--host-slots", action="append", default=[], metavar="HOST=N", help="p110_batch --host-slots")
    ap.add_argument("--mode", choices=["worker", "container"], default="worker")
    ap.add_argument("--gpus")
    ap.add_argument("--slot-ids")
    ap.add_argument("--probe-first", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--probe-max", type=int, default=3)
    ap.add_argument("--probe-continue", choices=["success", "infra"], default="success")
    ap.add_argument("--resume", action="store_true", help="continue the newest acceptance of this project")
    ap.add_argument("--detach", action="store_true", help="start detached (setsid nohup) and return")


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="bmkgen accept")
    add_args(ap)
    a = ap.parse_args(argv)
    if a.detach:
        env = {k: v for k, v in os.environ.items() if k != "SSH_AUTH_SOCK"}
        args = [x for x in argv if x != "--detach"]
        acc = Accept(a)                       # creates / picks the run dir, so the log path is known now
        acc.save()                            # status.json marks it as the newest acceptance for the child's --resume
        if not a.resume:
            args.append("--resume")           # the child continues exactly this run dir
        log = acc.dir / "run.log"
        p = subprocess.Popen([sys.executable, "-m", "bmkgen.cli", "accept", *args], cwd=REPO, env=env,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=open(acc.dir / "detach.err", "a"),
                             start_new_session=True)
        print(f"accept started detached: pid {p.pid}\n  log      {log}\n  summary  {acc.dir / 'summary.txt'}\n"
              f"  batch    python tools/p110_batch.py status {acc.out / 'p110_accept.yaml'}\n"
              f"  resume   python -m bmkgen.cli accept {a.project} --resume --detach   (after a reboot / kill)")
        return 0
    return Accept(a).run()
