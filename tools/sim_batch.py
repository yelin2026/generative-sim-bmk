#!/usr/bin/env python3
"""bmkgen batch on the 8-GPU host (or the 4-GPU devbox): the simulator stages (s7_physics, s8_oracle, s9_judge) of one project,
spread over free GPU slots as a queue. Runs on the workstation with its own ssh key (no agent needed), unattended:

    cd <repo>
    setsid nohup .venv/bin/python tools/sim_batch.py run <project.yaml> --stages s7 s8 s9 > /tmp/bmkgen_batch.log 2>&1 < /dev/null &
    .venv/bin/python tools/sim_batch.py status <project.yaml>       # progress of the newest batch
    .venv/bin/python tools/sim_batch.py stop <project.yaml>         # stop the driver and our remote runs (by PID)
(also `python -m bmkgen.cli batch run|status|stop ...`; `bmkgen.cli accept` runs a whole acceptance around it)

Work: the (task, layout) entries of <out>/manifest_g2m.json, restricted to artifacts/s5_layout/kept_tasks.json (when it
exists), minus artifacts/repair/rejected_layouts.json, the project's oracle.pick / oracle.layouts and --tasks.
  unit "L" per (task, layout): the per-layout stages (s7, s8) in one run, BMKGEN_ORACLE pick = that layout
           (inside, the pipeline stops after a failed s7, as a full run would: s8 is then skipped for that layout)
  unit "T" per task (s9): pick = the task's layouts that ran, once all its L units ended; only for tasks with >= 1
           oracle success (otherwise skipped, reason in summary.json)
  unit "N" per task (s9 null phase, --s9-early, default on): s9's null policies (stand_still / declare_done / flail on
           the task's first layout; they do not depend on the s8 results) start as soon as the task has one oracle
           success and that first layout's L unit ended, next to the remaining layouts' s8; the T unit then reuses
           them (bmkgen/stages/s9_judge.py null phase, matched by target layout, policies, card sha256, sim version
           and this batch's token) and only adds validate / compile / oracle / t_max. An N unit that has not started
           when the task's layouts are all done is skipped (T runs the null policies as before)
Execution (--mode):
  worker (default): one persistent worker per (GPU, slot) for the whole batch (tools/sim_host_run.sh --worker,
           tools/sim_worker.sh): the code and the out dir are synced once (sim_host_run.sh --sync), the container starts
           once, the geniesim bootstrap is skipped (tools/sim_entry.sh); a unit is a job file in the worker's queue,
           its results (that layout's s7 / s8 files and run dirs) come back right after it ends while the worker already
           runs the next one. --host gpu4 runs the workers on the devbox (host mode, no containers).
           --host gpu8,gpu4: one queue over the slots of both hosts (each host synced once, its own workers,
           GPUs per host from --host-gpus "gpu4=0 1" or the host's default, slots per GPU from --host-slots
           gpu4=4 or --slots); a unit's results come back from the host that ran it, and a trajectory a unit stored
           (s8 <layout>_traj.json, bmkgen/traj_reuse.py) is pushed to the other hosts right away.
  container: the earlier mode, one sim_host_run.sh run (sync, container, bootstrap, sync back) per unit; 8-GPU host only.
Probe first (--probe-first, default on): per task one layout runs first (s5's rank / score when the layout file has one,
else layout order); the task's other layouts are queued once a probe's oracle succeeded. A probe whose oracle failed
for a task reason (episode ran, failed) is followed by the next layout until --probe-max such failures with no success:
then the remaining layouts are skipped (recorded with the reason). A probe whose s7 failed (s8 not run) or that broke on
infrastructure (no result, plan timeout, robot fell in the first EARLY_FALL_S s, unit broken) does not count: the next layout probes; with
--probe-continue infra such a probe opens the task instead.
Parallel probes (--probe-parallel, default on): a worker that would otherwise idle starts the task's next probe layouts
(rank order) while its first probe still runs, at most --probe-max minus the real failures so far probes of a task at a
time. The task can then only close when every probe in flight has failed, so the set of layouts that run and the skip
result are those of the one-at-a-time order; these speculative probes come after every other ready unit in the queue.
summary.json "probes": per task the probe layouts, how many ran at the same time at most, the gate result.
Feedback (project feedback.enabled, bmkgen/feedback.py): a task whose object asset was never carried / whose goal
support never accepted a placement in earlier oracle results of the same oracle code (and, online, in this batch's
other tasks) probes with feedback.dead_budget (1) instead of --probe-max; the batch's results are appended to the
feedback records at the end; summary.json "feedback".
Queue: probes first, then longest expected first (previous s8 times, else a per-template guess); a unit whose run
broke (exit code other than 0/1, or its result file missing) is retried once; a failed episode / stage is only recorded.
After the queue: `bmkgen.cli tmax` (s9's host-side follow-up). state.json's s7/s8/s9 entries are those of the last
unit (each run writes its subset); --consolidate adds one run over every finished layout so state.json covers the
batch, which is free only with per-layout reuse on (BMKGEN_REUSE=1, pipeline.reuse_key), else it reruns every episode.
The code is snapshotted at batch start (<batch>/code) from the repo's git HEAD (git archive: committed code only;
uncommitted edits of other windows in the working tree never reach a batch), plus the *.patch files of --patch-dir
(env BMKGEN_SNAPSHOT_PATCHES; an explicit whitelist, e.g. the uncommitted 4-GPU devbox GPU pinning) applied with git apply;
<batch>/code/SNAPSHOT.json and summary.json record the commit, whether the tree was dirty and the patches (sha256).
genie_sim version (bmkgen/sim_version.py, --genie-version auto, the default): at batch start the genie_sim / G2 control
version the project points at (external.genie_sim + the robot dir in genie_sim_assets) is exported from the committed
tree (git archive HEAD; uncommitted changes in the version paths stop the batch unless --allow-dirty-genie, which ships
and records them) to ~/.cache/bmkgen/genie_versions/<id>, synced to each sim host as $SIM/genie_sim_versions/<id>
(tools/sim_host_run.sh --genie-sync, digest verified there) and every worker runs with /workspace = that dir (the shared
genie_sim copies other windows use are not touched). <batch>/sim_version.json and summary.json record the id, commit,
dirty state and each host's verification. --genie-version shared = the old behaviour (the host's shared copy, unverified).
Files: <out>/batches/<id>/ (batches before the rename: <out>/p110_batch/<id>/) progress.json, progress.txt (done/total, ETA, per-GPU), units/<unit>.<attempt>.log,
driver.log, summary.json at the end (skipped units with reasons, timing). Results land where the stages write them
(artifacts/s7_physics, s8_oracle, s9_judge, runs/).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import fcntl
import json
import os
import re
import secrets
import shutil
import socket
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from bmkgen import sitecfg  # noqa: E402
from bmkgen.rules import NULL_POLICIES  # noqa: E402
from bmkgen.stages.s9_judge import OFFLINE_NULLS  # noqa: E402
STAGE = {"s7": "s7_physics", "s8": "s8_oracle", "s9": "s9_judge"}
PER_LAYOUT = ("s7_physics", "s8_oracle")
# seconds per oracle episode when no earlier s8 summary exists (no_render; 8-GPU host 2026-11-27: ok ~216 s, failed ~468 s)
TEMPLATE_S = {"pick_place": 330, "fetch_from_shelf": 330, "open_articulated": 250, "put_in_container": 420,
              "open_then_pick": 480, "push_then_load": 520}
UNIT_OVERHEAD_S = 150          # sync + container start + planning (container mode)
STUCK_FACTOR = 6.0             # a running unit past this many times its expected wall clock is wedged (see poll)
STUCK_MIN_S = 3600.0
WORKER_OVERHEAD_S = 45         # Isaac starts (s7, s8) + offline IK (worker mode)
S7_S = 120
S9_S = 400
S9_FINAL_S = 60                # final s9 run when the null phase already ran (validate, compile, t_max)
# end reasons of an oracle episode that say nothing about the task (the simulator / planner broke, not the policy)
INFRA_END = {"no_result", "plan_timeout", None, ""}
# the robot falling over within the first seconds (before the policy did anything; 11-28: L0 fell at 3.9 s, the same
# layout succeeded in the two reruns) counts as infrastructure too, not as the task being hopeless
EARLY_FALL_S = 10.0
# an L unit whose results say "infrastructure" (s7 without states.jsonl, every oracle run no_result / plan_timeout /
# early fall) is queued again up to INFRA_RETRIES times before its verdict counts (12-05 devbox pid limit: Kit died
# with "Resource temporarily unavailable" -> s7 "no states.jsonl" / s8 no_result sim_exit 139 on 7 of 24 HRI layouts,
# every one succeeded on a manual rerun)
INFRA_RETRIES = int(os.environ.get("BMKGEN_INFRA_RETRIES", "2"))


def infra_run(r: dict) -> bool:
    if r.get("end_reason") in INFRA_END:
        return True
    t = r.get("sim_s") if r.get("sim_s") is not None else r.get("episode_wall_s")
    return str(r.get("end_reason") or "").startswith("violation:fallen") and t is not None and float(t) < EARLY_FALL_S
# shared ssh connection (as tools/sim_host_run.sh): the master is started explicitly with stdio on /dev/null (an implicit
# ControlMaster=auto master inherits a captured stdout and the call hangs); calls only use it (ControlMaster=no)
CM_PATH = "/tmp/bmkgen_cm_%u_%r@%h:%p"
SSH_BASE = ["-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=8", "-o", "ConnectTimeout=20"]
SSH_OPTS = [*SSH_BASE, "-o", "ControlMaster=no", "-o", f"ControlPath={CM_PATH}"]
# the recordings a unit writes stay on the sim host with states.jsonl: the deformable one is read there (the
# replay renders on the sim host), the fluid one by exec_doctor, which fetches it when it needs it. 12-12: of a
# dfm2 batch's 44 MB of run dirs these were 27 MB, and the final judge unit spent 622 s of its 625 s syncing.
def _list_file(kind: str) -> Path:
    """a --files-from list, outside every directory this syncs.

    It used to be written into the project out dir, which is itself synced: a concurrent sync listed the file,
    its owner deleted it before the transfer reached it, and rsync ended 23 ("some files were not transferred")
    on every one of its retries, which failed the batch. Three runs died that way on 12-12, and the early replay
    video made it likelier by adding a writer of its own."""
    fd, name = tempfile.mkstemp(prefix=f"bmkgen_rsync_{kind}_", suffix=".txt")
    os.close(fd)
    return Path(name)


# parallel rsyncs per transfer (BMKGEN_RSYNC_STREAMS). Default 1: the mechanism is here and tested, but on
# 12-12 it could not be shown to help. Several streams pay off on a path whose limit is loss, where each stream's
# congestion window collapses on its own; this path looks capped instead - upload ran at 2.1 MB/s while download
# ran at 8.5 KB/s, a 250x asymmetry that TCP does not explain. The A/B (8 x 4 MB down, 90 s windows, 1/4/1/4)
# gave 8.5, 0, 0, 0 KB/s: the link fell to nothing mid-test under the other windows' traffic, so it says nothing
# about stream count either way. Re-measure on a quiet link before raising this; more connections also take
# capacity from the other windows.
RSYNC_STREAMS = 1
HEAVY = ["--exclude=states.jsonl", "--exclude=snapshots.jsonl", "--exclude=cloth_nodes.bin",
         "--exclude=fluid_particles.bin"]
# sim hosts and their GPUs from the site (bmkgen/sitecfg.py hosts.<name>.gpus; defaults 8-GPU host "0 2 3 6 7", its 1/4/5
# are other people's = forbidden_gpus; 4-GPU devbox "0 1 2 3")
DEFAULT_GPUS = sitecfg.batch_gpus()
# slots per GPU when --host-slots does not name the host (site max_slots_per_gpu). 4-GPU devbox: 3, its pid limit (set
# outside the container, pids.events max 7500 on 11-28) made concurrent Kit starts die creating threads; 8-GPU host uses --slots
DEFAULT_HOST_SLOTS = sitecfg.batch_max_slots()


def load_project(path: str) -> dict:
    """the project dict with the site variables expanded (as pipeline.Project.load)"""
    text = Path(path).read_text()
    if path.endswith((".yaml", ".yml")):
        import yaml
        return sitecfg.expand_project(yaml.safe_load(text))
    return sitecfg.expand_project(json.loads(text))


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
    from bmkgen.repair import pending_rejections
    rej = pending_rejections(out / "artifacts")      # replaced ones: a new draw under the same name, run it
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


def expected_s(p: dict, t: str, lay: str, e: dict, stages, overhead: float = UNIT_OVERHEAD_S) -> float:
    out = Path(p["out"])
    s = overhead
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


def layout_rank(out: Path, t: str, lay: str):
    """probe order of a layout: s5's rank / score when its layout file carries one (lower rank, higher score first),
    else the layout index (L0 first)"""
    m = re.search(r"(\d+)$", lay)
    idx = int(m.group(1)) if m else 0
    try:
        d = json.loads((out / "artifacts" / "s5_layout" / t / f"{lay}.json").read_text())
    except (OSError, ValueError):
        d = {}
    if isinstance(d.get("rank"), (int, float)):
        return (0, float(d["rank"]), idx)
    if isinstance(d.get("score"), (int, float)):
        return (0, -float(d["score"]), idx)
    return (1, 0.0, idx)


def s7_infra(s7: dict) -> bool:
    """an s7 result that failed because the hold episode produced nothing (simulator died), not because of the layout"""
    return s7.get("error") == "no states.jsonl" and s7.get("end") in INFRA_END


def unit_fresh(u: dict, f: Path) -> bool:
    """f was written by this run of unit u (not left over from an earlier run or a copied out dir)"""
    t0 = u.get("job_t0") or u.get("started")
    try:
        return f.exists() and (t0 is None or f.stat().st_mtime >= t0 - 5)
    except OSError:
        return False


def verdict(out: Path, u: dict) -> str:
    """what a finished L unit says about its task: success | oracle_fail | infra | s7_fail | none"""
    if u.get("state") == "failed":
        return "infra"
    a = out / "artifacts"
    f8 = a / "s8_oracle" / u["task"] / f"{u['layout']}_summary.json"
    try:
        s8 = json.loads(f8.read_text()) if unit_fresh(u, f8) else None    # an older summary (earlier run / copied
    except (OSError, ValueError):                                         # out dir) is not this unit's result
        s8 = None
    if s8 is not None and "s8_oracle" in u["stages"]:
        if s8.get("ok"):
            return "success"
        runs = s8.get("runs") or []
        if runs and all(infra_run(r) for r in runs):
            return "infra"
        return "oracle_fail"
    if "s7_physics" in u["stages"]:
        try:
            s7 = json.loads((a / "s7_physics" / u["task"] / f"{u['layout']}.json").read_text())
        except (OSError, ValueError):
            return "infra"
        if not s7.get("ok"):
            return "infra" if s7_infra(s7) else "s7_fail"
    return "none"


# ---------------------------------------------------------------------------------------------- remote sim host
class Remote:
    """ssh / rsync to the sim host (8-GPU host or 4-GPU devbox); where things are comes from `sim_host_run.sh --info`"""

    def __init__(self, code: Path, host: str, env: dict):
        self.code, self.host, self.env = code, host, env
        # the link to the sim host can stall for minutes (12-09: 2.5 min while an asset rsync saturates the link;
        # 12-11: --info took 79 s on a healthy link and a 120 s timeout killed a whole accept run), so give it
        # room and retry
        timeout_s = int(os.environ.get("SIM_HOST_INFO_TIMEOUT", "600"))
        r, err = None, ""
        for attempt in range(3):
            try:
                r = subprocess.run([str(code / "tools" / "sim_host_run.sh"), "--info"], env=env,
                                   capture_output=True, text=True, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                r, err = None, f"timed out after {timeout_s} s"
            else:
                if r.returncode == 0:
                    break
                err = f"{r.stdout}{r.stderr}"
            if attempt < 2:
                time.sleep(10)
        if r is None or r.returncode != 0:
            raise RuntimeError(f"sim_host_run.sh --info failed: {err}")
        info = dict(ln.split("=", 1) for ln in r.stdout.splitlines() if "=" in ln)
        self.target, self.sim, self.kind = info["P"], info["SIM"], info["KIND"]
        self.chown = info.get("CHOWN", "")
        self.master()

    def master(self):
        """(re)start the shared ssh connection when it is not up"""
        if subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", f"ControlPath={CM_PATH}", "-O", "check", self.target],
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
            subprocess.run(["ssh", *SSH_BASE, "-o", f"ControlPath={CM_PATH}", "-o", "ControlMaster=yes", "-o", "ControlPersist=600",
                            "-fN", self.target], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=60)

    def ssh(self, script: str, stdin: str = None, timeout: float = 120, tries: int = 3):
        """(rc, stdout) of a bash script on the host; ssh failures (rc 255) are retried"""
        for k in range(tries):
            if k:
                try:
                    self.master()
                except subprocess.TimeoutExpired:
                    pass
            cmd, inp = (["ssh", *SSH_OPTS, self.target, "bash -s"], script) if stdin is None else \
                (["ssh", *SSH_OPTS, self.target, script], stdin)
            try:
                r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                r = None
            if r is not None and r.returncode != 255:
                return r.returncode, r.stdout
            time.sleep(5 + 10 * k)
        return 255, ""

    def _rsync(self, kind: str, rels: list, argv_for, ok=(0,), tries: int = 1) -> int:
        """one rsync over `rels` through a --files-from list, retried `tries` times with a growing sleep"""
        lst = _list_file(kind)
        lst.write_text("\n".join(rels) + "\n")
        try:
            r = None
            for k in range(tries):
                r = subprocess.run(argv_for(lst), capture_output=True, text=True, timeout=1800)
                if r.returncode in ok:
                    return 0
                if k + 1 < tries:
                    time.sleep(10 + 10 * k)
            return r.returncode if r else 1
        finally:
            lst.unlink(missing_ok=True)

    def _fan_out(self, kind: str, rels: list, argv_for, ok=(0,), tries: int = 1) -> int:
        """the same transfer as several rsyncs over disjoint slices of `rels`, run at once.

        Loss, not bandwidth, is what limits this link: 216 ms to the cloud host and ~1 % loss, with cubic at both
        ends, so one TCP stream collapses to tens of KB/s (12-12: 16 MB down did not finish in 12 minutes, and the
        whole link was moving 37 KB/s). Each stream's congestion window collapses on its own, so n of them carry
        about n times as much. Round-robin, because the sizes are unknown. BMKGEN_RSYNC_STREAMS=1 turns it off."""
        n = max(1, int(os.environ.get("BMKGEN_RSYNC_STREAMS") or RSYNC_STREAMS))
        if n == 1 or len(rels) < 2:
            return self._rsync(kind, rels, argv_for, ok, tries)
        parts = [rels[i::n] for i in range(min(n, len(rels)))]
        with cf.ThreadPoolExecutor(max_workers=len(parts)) as ex:
            rcs = list(ex.map(lambda s: self._rsync(kind, s, argv_for, ok, tries), parts))
        return next((rc for rc in rcs if rc), 0)

    def rsync_up(self, src_root: Path, rels: list, dst_root: str) -> int:
        """rsync the relative files src_root/<rel> (local) -> dst_root/<rel> on the host; -u: never replaces a newer
        file there; owned by the container user on the 8-GPU host"""
        # --timeout 600 (not 120) + --partial: the link stalls for minutes when several windows sync at once,
        # and a restart from zero costs more than the wait (tools/sim_host_run.sh says what this was measured on)
        def argv(lst):
            return ["rsync", "-rlt", "-u", "-z", "--timeout=600", "--partial", *([f"--chown={self.chown}"] if self.chown else []),
                    "-e", "ssh " + " ".join(SSH_OPTS), f"--files-from={lst}", f"{src_root}/", f"{self.target}:{dst_root}/"]
        return self._fan_out("up", rels, argv)

    def rsync_back(self, src_root: str, rels: list, dst_root: Path, extra=()) -> int:
        """rsync the relative paths (files or dirs) src_root/<rel> -> dst_root/<rel>; missing ones are fine"""
        dst_root.mkdir(parents=True, exist_ok=True)

        def argv(lst):
            return ["rsync", "-rlt", "-z", "--timeout=600", "--partial", *extra, "-e", "ssh " + " ".join(SSH_OPTS),
                    f"--files-from={lst}", f"{self.target}:{src_root}/", f"{dst_root}/"]
        return self._fan_out("back", rels, argv, ok=(0, 23, 24), tries=4)   # 23: listed paths not there (yet): fine


class WorkerPool:
    """persistent workers w_<batch>_<k> on the sim host, each with a job queue (tools/sim_worker.sh)"""

    def __init__(self, batch: "Batch", remote: Remote, host: str = None):
        self.b, self.r = batch, remote
        self.host = host or batch.host
        self.bid = batch.bid
        self.workers = {}          # id -> {"k", "alive", "rc", "slot", "ready", "launch", "unit", "host"}
        self.restarts = {}         # k -> restarts so far
        self.p_out = None

    def run_dir(self, wid: str) -> str:
        return f"{self.r.sim}/bmkgen/runs/{wid}"

    def sync(self, picks, stages):
        """genie_sim version dir, then code + out dir + genie files + mirror, once per batch (sim_host_run.sh --sync,
        selective by the batch's picks; genie files / mirror go into the version dir)"""
        self.b.genie_sync(self.host)
        e = dict(self.b.base_env(self.host))
        o = json.loads(os.environ.get("BMKGEN_ORACLE") or "{}")
        o["pick"] = picks
        e.update(BMKGEN_ORACLE=json.dumps(o), BMKGEN_BATCH_ID=self.bid, BMKGEN_BATCH_OWNER=batch_owner(self.b.dir))
        t0 = time.time()
        r = subprocess.run([str(self.b.code / "tools" / "sim_host_run.sh"), "--sync", "-m", "bmkgen.cli", "run",
                            to_ctr(self.b.p, str(self.b.pcopy)), "--only", *stages, "--force", *stages],
                           cwd=self.b.code, env=e, capture_output=True, text=True, timeout=7200)
        (self.b.dir / ("sync.log" if len(self.b.hosts) == 1 else f"sync_{self.host}.log")).write_text(r.stdout + r.stderr)
        m = re.search(r"^P_OUT=(.+)$", r.stdout, re.M)
        if r.returncode != 0 or not m:
            raise RuntimeError(f"sync failed (rc {r.returncode}), see {self.b.dir / 'sync.log'}")
        self.p_out = m.group(1).strip()
        self.b.log(f"synced code + out dir to {self.r.target}:{self.p_out} ({time.time() - t0:.0f} s, {len(picks)} layouts, host {self.host})")
        self.slot_preflight()

    def slot_preflight(self):
        """Before the workers start: how many slots of this host are free. 0 free means the batch would queue
        silently (12-11: 13 h, 0 units, GPUs empty), so the workers of drivers that are gone are ended first
        (sim_host_run.sh --reap kill, a running unit of another window is never touched) and the batch says so."""
        def probe():
            r = subprocess.run([str(self.b.code / "tools" / "sim_host_run.sh"), "--probe"], cwd=self.b.code,
                               env=self.b.base_env(self.host), capture_output=True, text=True, timeout=300)
            m = re.search(r"^total (\d+)$", r.stdout, re.M)
            return int(m.group(1)) if m else None
        try:
            n = probe()
        except Exception as e:
            self.b.log(f"slot preflight on {self.host} skipped: {e}")
            return
        # reap on sight: tools/reap_workers.py decides by the owner (driver.lock on the driver's machine), not by
        # age, so a worker of a running batch is never touched and one of a dead driver never has to wait for the
        # slots to run out first (12-11: 7 of 8 slots held by batches 1-6 days dead, a new batch queued 13 h)
        try:
            r = subprocess.run([sys.executable, str(self.b.code / "tools" / "reap_workers.py"), self.host, "--kill"],
                               cwd=self.b.code, env=self.b.base_env(self.host), capture_output=True, text=True,
                               timeout=300)
            for ln in r.stdout.splitlines():
                if ln.startswith("ended "):
                    self.b.log(f"reap {self.host}: {ln.strip()}")
                    n = probe()
        except Exception as e:                           # noqa: BLE001
            self.b.log(f"reap on {self.host} failed: {e}")
        if n is None or n > 0:
            self.b.log(f"slots free on {self.host}: {n if n is not None else '?'}")
            return
        self.b.log(f"WARNING: {self.host} has 0 free slots and no worker of a dead driver to reap - this batch "
                   f"will queue until another window frees a slot. Add a second host (--host gpu8b,{self.host}).")

    def start(self, k: int, wid: str = None):
        """launch one worker on this host. A launch that fails or hangs costs this worker, never the batch: the other
        workers keep the units moving (12-12 LIQ-1: one launch hit the 600 s timeout while another batch was syncing
        to the same host, TimeoutExpired escaped run_workers and ended a batch with 5 queued units and 4 workers that
        had not been tried yet - 15 min of GPUs for nothing)."""
        n = self.restarts.get(k, 0)
        wid = wid or f"w_{self.bid}_{k}" + (f"r{n}" if n else "")
        try:
            r = subprocess.run([str(self.b.code / "tools" / "sim_host_run.sh"), "--worker", self.bid, wid[len(f"w_{self.bid}_"):]],
                               cwd=self.b.code, env=self.b.base_env(self.host), capture_output=True, text=True,
                               timeout=float(os.environ.get("SIM_WORKER_START_TIMEOUT", "1800")))
        except subprocess.TimeoutExpired:
            self.b.log(f"worker {wid}: start timed out on {self.host} - skipping this worker, the batch goes on")
            return None
        except Exception as e:                      # noqa: BLE001 - ssh / env trouble is this worker's, not the batch's
            self.b.log(f"worker {wid}: start failed on {self.host}: {e}")
            return None
        if r.returncode != 0:
            self.b.log(f"worker {wid}: start failed rc {r.returncode}: {(r.stdout + r.stderr)[-300:]}")
            return None
        self.workers[wid] = {"k": k, "alive": True, "rc": None, "slot": None, "ready": None, "launch": None, "unit": None,
                             "t_start": time.time(), "host": self.host}
        self.b.log(f"worker {wid} started on {self.host} (waits for a free slot)")
        return wid

    def poll(self):
        """refresh the worker table; returns [(worker, job, rc, t_start, t_end)] of finished jobs"""
        if not self.workers:
            return []
        ids = " ".join(self.workers)
        rc, out = self.r.ssh(f"""cd {self.r.sim}/bmkgen/runs || exit 0
for w in {ids}; do d=$w; [ -d $d ] || {{ echo "W $w gone"; continue; }}
  touch $d/driver_hb
  jp=$(cat $d/job.pid 2>/dev/null); a=0; [ -n "$jp" ] && [ -d /proc/$jp ] && a=1
  echo "W $w alive=$a rc=$(cat $d/rc 2>/dev/null) slot=$(tr ' ' , < $d/slot 2>/dev/null) ready=$(cat $d/ready 2>/dev/null) launch=$(cat $d/t_launch 2>/dev/null)"
  for f in $d/done/*.rc; do [ -e "$f" ] && echo "D $w $(basename $f .rc) $(cat $f)"; done
done
exit 0""", timeout=60)
        if rc != 0:
            return []
        done = []
        for ln in out.splitlines():
            f = ln.split()
            if f[:1] == ["W"] and f[1] in self.workers:
                w = self.workers[f[1]]
                if len(f) > 2 and f[2] == "gone":
                    w["alive"] = False
                    continue
                kv = dict(x.split("=", 1) for x in f[2:] if "=" in x)
                w["alive"] = kv.get("alive") == "1"
                w["rc"] = kv.get("rc") or None
                if kv.get("slot"):
                    w["slot"] = [int(x) for x in kv["slot"].split(",")]
                w["ready"] = float(kv["ready"]) if kv.get("ready") else None
                w["launch"] = float(kv["launch"]) if kv.get("launch") else None
            elif f[:1] == ["D"] and len(f) >= 4:
                done.append((f[1], f[2], int(f[3]), float(f[4]) if len(f) > 4 else None, float(f[5]) if len(f) > 5 else None))
        return done

    def idle(self):
        return [w for w, v in self.workers.items() if v["alive"] and v["ready"] and not v["rc"] and v["unit"] is None]

    def dispatch(self, wid: str, job: str, oracle: dict, args: list) -> bool:
        d = self.run_dir(wid)
        body = json.dumps(oracle) + "\n" + "\n".join(args) + "\n"
        rc, _ = self.r.ssh(f"cat > {d}/inbox/.{job}.tmp && chmod 644 {d}/inbox/.{job}.tmp && mv {d}/inbox/.{job}.tmp {d}/inbox/{job}.job",
                           stdin=body, timeout=60)
        return rc == 0

    def ack(self, wid: str, job: str):
        """the finished job's rc file is consumed (kept as done/<job>.rc.seen)"""
        d = self.run_dir(wid)
        self.r.ssh(f"mv {d}/done/{job}.rc {d}/done/{job}.rc.seen 2>/dev/null; true", timeout=60)

    def fetch_log(self, wid: str, job: str, dst: Path):
        self.r.rsync_back(self.run_dir(wid), [f"logs/{job}.log"], dst.parent / ".worker_logs")
        src = dst.parent / ".worker_logs" / "logs" / f"{job}.log"
        if src.exists():
            with open(dst, "a") as f:
                f.write(src.read_text(errors="ignore"))
            src.unlink()

    def stop(self, wids=None):
        wids = list(wids or self.workers)
        if not wids:
            return
        r = subprocess.run([str(self.b.code / "tools" / "sim_host_run.sh"), "--stop", *wids], cwd=self.b.code,
                           env=self.b.base_env(self.host), capture_output=True, text=True, timeout=1800)
        self.b.log(f"stopped workers {' '.join(wids)}: {(r.stdout + r.stderr).strip()[-600:]}")
        for w in wids:
            if w in self.workers:
                self.workers[w]["alive"] = False


# ---------------------------------------------------------------------------------------------- batch
class Batch:
    def __init__(self, a, p: dict):
        self.a, self.p = a, p
        self.out = Path(p["out"])
        # oracle.enough {task: n} (bmkgen.cli accept keep-passed): stop a task's layouts once n of them succeeded in
        # this batch, and never have more in flight than the successes still missing (the rest are reserves)
        self.enough = {str(k): int(v) for k, v in ((p.get("oracle") or {}).get("enough") or {}).items()}
        self.stages = [STAGE.get(s, s) for s in a.stages]
        self.mode = getattr(a, "mode", "container")
        self.runner = getattr(a, "runner", "tools/sim_host_run.sh")     # container mode: per-unit runner
        self.host = getattr(a, "host", None) or sitecfg.accept_host().split(",")[0]
        self.hosts = [h for h in str(self.host).split(",") if h]
        self.host_gpus = getattr(a, "host_gpus_map", None) or {self.hosts[0]: getattr(a, "gpus", "")}
        self.host_slots = getattr(a, "host_slots_map", None) or {}
        self.probe_first = bool(getattr(a, "probe_first", False))
        self.probe_max = int(getattr(a, "probe_max", 3) or 1)
        self.probe_continue = getattr(a, "probe_continue", "success")
        self.probe_parallel = bool(getattr(a, "probe_parallel", False))
        self.s9_early = bool(getattr(a, "s9_early", False))
        # default dir: start time + pid (two drivers started in the same second used to share one dir and batch id)
        self.dir = Path(a.batch_dir) if a.batch_dir else self.out / "batches" / f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
        (self.dir / "units").mkdir(parents=True, exist_ok=True)
        self.bid = batch_id(self.dir)
        self.t0 = time.time()
        self.units = {}            # name -> dict
        self.procs = {}            # name -> Popen (container mode)
        self.syncing = {}          # name -> Future (worker mode: results coming back)
        self.pool = None           # the first host's pool (single-host code paths, progress)
        self.pools = {}            # host -> WorkerPool
        self.stopping = False
        self.code = REPO
        self.pcopy = self.out / f"project.batch_{self.dir.name}.json"
        self.fb = None             # bmkgen.feedback.BatchFeedback, made on first use (after the code snapshot / sim version)

    def log(self, msg):
        line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(self.dir / "driver.log", "a") as f:
            f.write(line + "\n")

    def base_env(self, host: str = None) -> dict:
        host = host or self.hosts[0]
        e = dict(os.environ)
        e.update(SIM_SLOTS_PER_GPU=str(self.host_slots.get(host, self.a.slots)),
                 SIM_GPUS=self.host_gpus.get(host) or DEFAULT_GPUS.get(host, self.a.gpus), BMKGEN_SIMHOST=host)
        e.setdefault("BMKGEN_PY", sys.executable)      # sim_host_run.sh reads the site with this python (the code snapshot has no .venv)
        if getattr(self.a, "slot_ids", None):
            e["SIM_SLOT_IDS"] = self.a.slot_ids
        e.pop("BMKGEN_SIM_ATTACH", None)
        e.pop("BMKGEN_P110_ATTACH", None)
        e.pop("BMKGEN_GENIE_VERSION", None)
        if (getattr(self, "simv", None) or {}).get("id"):
            e["BMKGEN_GENIE_VERSION"] = self.simv["id"]
        return e

    # ------------------------------------------------------------------ genie_sim version (bmkgen/sim_version.py)
    def genie_version(self):
        """export the batch's genie_sim version (once; a resumed batch keeps the one it started with)"""
        f = self.dir / "sim_version.json"
        if getattr(self.a, "genie_version", "auto") == "shared":
            self.simv = {"mode": "shared", "id": None,
                         "note": "--genie-version shared: the sim hosts' shared genie_sim copies, not exported / verified"}
            f.write_text(json.dumps(self.simv, indent=1))
            self.log("genie_sim version: shared host copies (not exported, not verified)")
            return
        sys.path.insert(0, str(REPO))
        from bmkgen import sim_version
        old = json.loads(f.read_text()) if f.exists() else None
        if old and old.get("id") and Path(old.get("dir", "")).joinpath(sim_version.META).is_file():
            self.simv = old
            self.log(f"genie_sim version {old['id']} (resumed batch, export {old['dir']})")
            return
        m = sim_version.export(self.p, allow_dirty=bool(getattr(self.a, "allow_dirty_genie", False)), log=self.log)
        if old and old.get("id") and old["id"] != m["id"]:
            raise RuntimeError(f"resumed batch started with genie_sim version {old['id']}, the tree is now {m['id']}")
        g = m["genie"]
        self.simv = {"mode": "version", "id": m["id"], "dir": m["dir"], "commit": g.get("commit"), "dirty": g.get("dirty"),
                     "dirty_hash": g.get("dirty_hash"), "dirty_files": [d["path"] for d in g.get("dirty_files") or []],
                     "allow_dirty": m.get("allow_dirty"), "genie_digest": (g.get("digest") or "")[:16],
                     "assets_digest": (m["assets"].get("digest") or "")[:16], "robot": m["assets"].get("robot"),
                     "hosts": {}}
        f.write_text(json.dumps(self.simv, indent=1))
        self.log(f"genie_sim version {m['id']}: commit {str(g.get('commit'))[:12]}"
                 f"{' DIRTY ' + str(g.get('dirty_hash')) + ' (allowed)' if g.get('dirty') else ''}, export {m['dir']}")

    def genie_sync(self, host: str):
        """the version dir on one sim host, digest verified there (tools/sim_host_run.sh --genie-sync)"""
        if not (getattr(self, "simv", None) or {}).get("id"):
            return
        t0 = time.time()
        r = subprocess.run([str(self.code / "tools" / "sim_host_run.sh"), "--genie-sync", self.simv["dir"]], cwd=self.code,
                           env=self.base_env(host), capture_output=True, text=True, timeout=7200)
        (self.dir / f"genie_sync_{host}.log").write_text(r.stdout + r.stderr)
        m = re.search(r"^GENIE_VERIFY=(.+)$", r.stdout, re.M)
        v = json.loads(m.group(1)) if m else None
        if r.returncode != 0 or not v or not v.get("ok"):
            raise RuntimeError(f"genie_sim version {self.simv['id']} on {host}: sync / digest check failed "
                               f"(rc {r.returncode}), see {self.dir / f'genie_sync_{host}.log'}")
        v["sync_s"] = round(time.time() - t0, 1)
        self.simv.setdefault("hosts", {})[host] = v
        (self.dir / "sim_version.json").write_text(json.dumps(self.simv, indent=1))
        self.log(f"genie_sim version {self.simv['id']} on {host}: {v['dir']} digest ok "
                 f"({v['genie_files']} genie + {v['assets_files']} robot files{', shared robot dir ' + ('matches' if v['live_assets']['ok'] else 'DIFFERS') if v.get('live_assets') else ''}, {v['sync_s']} s)")

    # ------------------------------------------------------------------ setup
    def snapshot(self):
        code = self.dir / "code"
        if not code.exists():
            self.snap = make_snapshot(REPO, code, getattr(self.a, "patch_dir", None) or os.environ.get("BMKGEN_SNAPSHOT_PATCHES"))
            self.log(f"code snapshot: commit {self.snap.get('commit')}{' (working tree dirty: not included)' if self.snap.get('dirty') else ''}, "
                     f"patches {[x['name'] for x in self.snap.get('patches', [])]}")
        else:
            try:
                self.snap = json.loads((code / "SNAPSHOT.json").read_text())
            except (OSError, ValueError):
                self.snap = {"commit": None, "source": "earlier snapshot without SNAPSHOT.json"}
        self.code = code
        # the project copy the containers read: a top-level out-dir file (selective sync uploads those)
        self.pcopy.write_text(json.dumps(self.p, ensure_ascii=False, indent=1, default=str))

    def plan(self):
        items = work_items(self.p, self.a.tasks)
        lay_st = [s for s in self.stages if s in PER_LAYOUT]
        ovh = WORKER_OVERHEAD_S if self.mode == "worker" else UNIT_OVERHEAD_S
        by_task = {}
        for t, lay, e in items:
            by_task.setdefault(t, []).append(lay)
            if lay_st:
                n = f"L__{t}__{lay}"
                self.units[n] = {"name": n, "kind": "L", "task": t, "layout": lay, "gtask": e.get("task"), "pick": [[t, lay]],
                                 "stages": lay_st, "expected_s": expected_s(self.p, t, lay, e, lay_st, ovh),
                                 "rank": list(layout_rank(self.out, t, lay)), "state": "queued", "attempts": 0}
        if "s9_judge" in self.stages:
            early = self.s9_early and bool(lay_st)
            for t, lays in by_task.items():
                n = f"T__{t}"
                self.units[n] = {"name": n, "kind": "T", "task": t, "pick": [[t, x] for x in lays], "stages": ["s9_judge"],
                                 "gtasks": [e.get("task") for tt, _, e in items if tt == t],
                                 "expected_s": float(ovh + (S9_FINAL_S if early else S9_S)), "state": "queued", "attempts": 0}
                if early:              # null phase: starts after the task's first success (see the module doc)
                    n = f"N__{t}"
                    self.units[n] = {"name": n, "kind": "N", "task": t, "pick": [], "stages": ["s9_judge"],
                                     "gtasks": [], "expected_s": float(ovh + S9_S), "state": "queued", "attempts": 0,
                                     "token": f"{self.bid}:{t}"}
        if lay_st and self.a.consolidate and self.mode == "worker":
            self.units["consolidate"] = {"name": "consolidate", "kind": "C", "task": "", "pick": [], "stages": lay_st,
                                         "expected_s": 300.0, "state": "queued", "attempts": 0}
        self.log(f"batch {self.dir}: {len(items)} layouts of {len(by_task)} tasks, stages {self.stages}, "
                 f"{len(self.units)} units, mode {self.mode} on {self.host}, slots/GPU {self.a.slots}, GPUs {self.host_gpus}, "
                 f"parallel {self.a.parallel}, probe first {'on (max ' + str(self.probe_max) + ' failed probes, continue on ' + self.probe_continue + ')' if self.probe_first else 'off'}")

    def resume(self):
        """a restarted driver: keep finished units, reattach to runs / worker jobs that are still going"""
        f = self.dir / "progress.json"
        if not f.exists():
            return {}
        prog = json.loads(f.read_text())
        old = {u["name"]: u for u in prog.get("units", [])}
        for n, u in self.units.items():
            o = old.get(n)
            if not o:
                continue
            if o["state"] in ("done", "failed", "skipped"):
                self.units[n] = o
            elif o["state"] in ("running", "syncing") and self.mode == "worker" and o.get("worker"):
                self.units[n] = dict(o, state="running")
            elif o["state"] == "running" and o.get("run_id"):
                u.update(attempts=o.get("attempts", 1), run_id=o["run_id"], gpu=o.get("gpu"), slot=o.get("slot"),
                         attach=True)
        self.log(f"resume: {sum(u['state'] in ('done', 'failed', 'skipped') for u in self.units.values())} units already finished")
        return prog

    # ------------------------------------------------------------------ gating (probe first, s9 after a success)
    def task_gate(self, t: str):
        """('open' | 'probing' | 'closed', reason) for the L units of task t"""
        ls = [u for u in self.units.values() if u["kind"] == "L" and u["task"] == t]
        fin = [u for u in ls if u["state"] in ("done", "failed")]
        for u in fin:
            u.setdefault("verdict", verdict(self.out, u))
        if not self.probe_first or any(u["verdict"] == "success" for u in fin):
            return "open", ""
        if self.probe_continue == "infra" and any(u["verdict"] == "infra" for u in fin):
            return "open", "probe broke on infrastructure (--probe-continue infra)"
        fails = [u for u in fin if u["verdict"] == "oracle_fail"]
        pm, why = self.task_probe_max(t)
        if len(fails) >= pm and any(u["state"] in ("running", "syncing") for u in ls):
            return "probing", ""       # never close with a probe in flight (an online budget cut must not skip a late success)
        if len(fails) >= pm:
            return "closed", (f"probe first: {len(fails)} layouts' oracle failed, no success (" +
                              ", ".join(f"{u['layout']}: {u.get('outcome')}" for u in fails) + ")" + (f"; {why}" if why else ""))
        return "probing", ""

    def feedback(self):
        if self.fb is None:
            from bmkgen import feedback
            snap = self.dir / "code"
            self.fb = feedback.BatchFeedback(self.p, self.out, snap if (snap / "bmkgen").exists() else REPO,
                                             (getattr(self, "simv", None) or {}).get("id"))
            if self.fb.enabled:
                self.log(f"feedback on: code {self.fb.ck}, {len(self.fb.hist)} earlier records ({self.fb.db})")
        return self.fb

    def task_probe_max(self, t: str):
        """(probe budget of task t, reason): --probe-max, or less from the outcome feedback"""
        fb = self.feedback()
        if not fb.enabled:
            return self.probe_max, ""
        for u in self.units.values():          # finished layouts of this batch feed the other tasks' budgets (online)
            if u["kind"] == "L" and u["state"] == "done" and u.get("verdict") in ("success", "oracle_fail"):
                fb.note(u["task"], u["layout"])
        return fb.probe_max(t, self.probe_max)

    def s9_target(self, t: str):
        """the L unit whose layout s9 runs the null policies on: the task's first layout (manifest order) that is not
        skipped (s9_judge: first selected layout of the T unit's pick = the layouts that ran). Once the task has a
        success nothing of it is skipped any more, so this does not change after the first success"""
        return next((x for x in self.units.values() if x["kind"] == "L" and x["task"] == t and x["state"] != "skipped"), None)

    def enough_counts(self, t: str):
        """(successes still missing, L units in flight) of task t under oracle.enough; (None, n) without a target"""
        ls = [u for u in self.units.values() if u["kind"] == "L" and u["task"] == t]
        fly = sum(1 for u in ls if u["state"] in ("running", "syncing"))
        need = self.enough.get(t)
        if need is None:
            return None, fly
        ok = 0
        for u in ls:
            if u["state"] in ("done", "failed"):
                u.setdefault("verdict", verdict(self.out, u))
                ok += u["verdict"] == "success"
        return max(0, need - ok), fly

    def gate(self):
        """skip what probing / s9 gating rules out; returns nothing (unit states change)"""
        for t in {u["task"] for u in self.units.values() if u["kind"] == "L"}:
            miss, _ = self.enough_counts(t)
            if miss == 0:
                for u in self.units.values():
                    if u["kind"] == "L" and u["task"] == t and u["state"] == "queued":
                        u.update(state="skipped", reason=f"enough: {self.enough[t]} layouts passed (oracle.enough)")
                        self.log(f"skip  {u['name']}: {u['reason']}")
            st, why = self.task_gate(t)
            if st == "closed":
                for u in self.units.values():
                    if u["kind"] == "L" and u["task"] == t and u["state"] == "queued":
                        u.update(state="skipped", reason=why)
                        self.log(f"skip  {u['name']}: {why}")
        for u in self.units.values():
            if u["kind"] != "T" or u["state"] != "queued":
                continue
            ls = [x for x in self.units.values() if x["kind"] == "L" and x["task"] == u["task"]]
            if ls and not all(x["state"] in ("done", "failed", "skipped") for x in ls):
                continue
            if ls:
                ran = [x for x in ls if x["state"] in ("done", "failed")]
                ok = [x for x in ran if x.get("verdict", verdict(self.out, x)) == "success"]
                nu = self.units.get(f"N__{u['task']}")
                if not ok:
                    u.update(state="skipped", reason=f"no oracle success in {len(ran)} run layouts ({len(ls) - len(ran)} skipped)")
                    self.log(f"skip  {u['name']}: {u['reason']}")
                    if nu and nu["state"] == "queued":
                        nu.update(state="skipped", reason=u["reason"])
                    continue
                if nu and nu["state"] == "queued":     # not started before the layouts were all done: T runs the nulls
                    nu.update(state="skipped", reason="all layouts ended before the null phase started (T runs the null policies)")
                    self.log(f"skip  {nu['name']}: {nu['reason']}")
                u["pick"] = [x["pick"][0] for x in ran]
            else:                      # s9 alone: the oracle summaries already on disk
                ok = [x for x in u["pick"] if self._s8_ok(*x)]
                if not ok:
                    u.update(state="skipped", reason="no successful s8 summary for the task")
                    self.log(f"skip  {u['name']}: {u['reason']}")

    def _s8_ok(self, t, lay) -> bool:
        try:
            return bool(json.loads((self.out / "artifacts" / "s8_oracle" / t / f"{lay}_summary.json").read_text()).get("ok"))
        except (OSError, ValueError):
            return False

    def ready(self, u) -> bool:
        if u["state"] != "queued":
            return False
        if u["kind"] == "T":
            nu = self.units.get(f"N__{u['task']}")
            if nu and nu["state"] in ("running", "syncing"):
                return False           # the null phase is running: T reuses its results
            return all(x["state"] in ("done", "failed", "skipped") for x in self.units.values() if x["kind"] == "L" and x["task"] == u["task"])
        if u["kind"] == "N":
            return self.n_ready(u)
        if u["kind"] == "C":
            return all(x["state"] in ("done", "failed", "skipped") for x in self.units.values() if x["kind"] in ("L", "T", "N"))
        miss, fly = self.enough_counts(u["task"])
        if miss is not None and fly >= miss:
            return False               # oracle.enough: the layouts in flight can already close the task (reserve)
        if not self.probe_first:
            return True
        st, _ = self.task_gate(u["task"])
        if st == "open":
            return True
        if st == "closed":
            return False
        ls = [x for x in self.units.values() if x["kind"] == "L" and x["task"] == u["task"]]
        queued = sorted((x for x in ls if x["state"] == "queued"), key=lambda x: (x.get("rank") or [1, 0, 0]))
        running = [x for x in ls if x["state"] in ("running", "syncing")]
        if not running:
            return bool(queued) and queued[0] is u
        if not self.probe_parallel:
            return False               # one probe of a task at a time
        # parallel probes: in flight + real failures never exceed probe_max, so the task closes only with nothing in
        # flight and runs the same layouts as the one-at-a-time order
        fails = sum(1 for x in ls if x["state"] in ("done", "failed") and x.get("verdict") == "oracle_fail")
        cap = self.task_probe_max(u["task"])[0] - fails - len(running)
        return cap > 0 and any(x is u for x in queued[:cap])

    def n_ready(self, u) -> bool:
        """null phase of task t: once the task has an oracle success and its s9 target layout's L unit ended - or,
        on an otherwise idle worker, beside the layout that is running (see n_early)"""
        ls = [x for x in self.units.values() if x["kind"] == "L" and x["task"] == u["task"]]
        fin = [x for x in ls if x["state"] in ("done", "failed")]
        if not any(x.get("verdict", verdict(self.out, x)) == "success" for x in fin):
            tg = self.n_early(u, ls)
            if tg is None:
                return False
        else:
            if all(x["state"] in ("done", "failed", "skipped") for x in ls):
                return False           # gate() skips it: T runs the nulls itself
            tg = self.s9_target(u["task"])
            if tg is None or tg["state"] not in ("done", "failed"):
                return False
            u.pop("sim_only", None)
        u["pick"] = [tg["pick"][0]]
        u["gtasks"] = [tg.get("gtask")]
        return True

    def n_early(self, u, ls):
        """the layout a null phase may start on before the task has a success: the one layout that is running, on a
        worker nothing else wants. Waiting for the success puts the whole null phase after the last layout, and with
        one layout per task that is a full t_max episode alone on the critical path (12-11 dfm2: 12 of 43 min).
        Only the policies that need the simulator run then - the offline ones (s9_judge.OFFLINE_NULLS) are judged
        from the layout's s7 frames, which it is still writing; the final s9 run does those."""
        if not getattr(self.a, "s9_early_parallel", True) or len(ls) != 1:
            return None
        run = [x for x in ls if x["state"] in ("running", "syncing")]
        if not run or any(x["kind"] == "L" and x["state"] == "queued" and self.ready(x) for x in self.units.values()):
            return None                # a layout is waiting for a worker: it goes first
        sim_only = [p for p in (self.p.get("oracle") or {}).get("null_policies", list(NULL_POLICIES))
                    if p not in OFFLINE_NULLS]
        if not sim_only:
            return None
        u["sim_only"] = sim_only
        return run[0]

    def is_probe(self, u) -> bool:
        return self.probe_first and u["kind"] == "L" and self.task_gate(u["task"])[0] == "probing"

    def is_spec_probe(self, u) -> bool:
        """a probe started while another probe of the same task still runs (parallel probes)"""
        return self.is_probe(u) and any(x["kind"] == "L" and x["task"] == u["task"] and x is not u and
                                        x["state"] in ("running", "syncing") for x in self.units.values())

    # ------------------------------------------------------------------ units: container mode
    def env(self, u):
        e = self.base_env()
        o = json.loads(os.environ.get("BMKGEN_ORACLE") or "{}")
        o["pick"] = u["pick"]
        o.update(self.s9_opts(u))
        e["BMKGEN_ORACLE"] = json.dumps(o)
        if u.get("attach"):
            e["BMKGEN_SIM_ATTACH"] = u["run_id"]
        return e

    def s9_opts(self, u) -> dict:
        """oracle overrides of an s9 unit: the null phase (N) and the token the final run (T) reuses it by"""
        nu = self.units.get(f"N__{u['task']}") if u["kind"] in ("N", "T") else None
        if u["kind"] == "N":
            o = {"s9_phase": "nulls", "s9_nulls_token": u["token"]}
            if u.get("sim_only"):      # started beside the layout: only the policies that need the simulator
                o["null_policies"] = list(u["sim_only"])
            return o
        if u["kind"] == "T" and nu and nu["state"] == "done":
            return {"s9_nulls_token": nu["token"]}
        return {}

    def cli_args(self, u) -> list:
        st = u["stages"]
        return ["-m", "bmkgen.cli", "run", to_ctr(self.p, str(self.pcopy)), "--only", *st, "--force", *st]

    def start(self, u):
        cmd = [str(self.code / self.runner), *self.cli_args(u)]
        u["attempts"] += 0 if u.get("attach") else 1
        u.update(state="running", started=time.time(), probe=self.is_probe(u), probe_spec=self.is_spec_probe(u),
                 log=str(self.dir / "units" / f"{u['name']}.{u['attempts']}.log"))
        self.procs[u["name"]] = subprocess.Popen(cmd, cwd=self.code, env=self.env(u), stdout=open(u["log"], "a"),
                                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        self.log(f"start {u['name']} (attempt {u['attempts']}{', probe' if u['probe'] else ''}"
                 f"{', reattach ' + u['run_id'] if u.get('attach') else ''})")
        u.pop("attach", None)

    def scan_log(self, u):
        try:
            txt = Path(u["log"]).read_text(errors="ignore")
        except OSError:
            return
        m = re.search(r"\[(?:simhost|p110|devbox) (\d{8}_\d{6}_\d+)\]", txt)   # p110: logs of older runs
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
        since = (u.get("job_t0") or u["started"]) - 5
        if u["kind"] == "C":
            return True
        if u["kind"] in ("T", "N"):
            f = a / "s9_judge" / ("tasks" if u["kind"] == "T" else "nulls") / f"{u['task']}.json"
            return f.exists() and f.stat().st_mtime >= since
        t, lay = u["task"], u["layout"]
        s7 = a / "s7_physics" / t / f"{lay}.json"
        s8 = a / "s8_oracle" / t / f"{lay}_summary.json"
        fresh = (lambda f: f.stat().st_mtime >= since) if u.get("job_t0") else (lambda f: True)
        if "s7_physics" in u["stages"]:
            if not s7.exists() or not fresh(s7):
                return False
            try:
                if not json.loads(s7.read_text()).get("ok") and not (s8.exists() and fresh(s8)):
                    return True                       # s7 failed: the pipeline skips s8 (recorded)
            except ValueError:
                return False
        return "s8_oracle" not in u["stages"] or (s8.exists() and fresh(s8))

    def outcome(self, u) -> str:
        a = self.out / "artifacts"
        try:
            if u["kind"] == "C":
                return f"rc {u.get('rc')}"
            if u["kind"] == "T":
                return "ok" if json.loads((a / "s9_judge" / "tasks" / f"{u['task']}.json").read_text()).get("ok") else "failed"
            if u["kind"] == "N":
                r = json.loads((a / "s9_judge" / "nulls" / f"{u['task']}.json").read_text()).get("results") or {}
                return "nulls " + " ".join(f"{k}:{'ok' if v.get('ok') else 'fail'}" for k, v in r.items())
            res = []
            for st, f in (("s7_physics", a / "s7_physics" / u["task"] / f"{u['layout']}.json"),
                          ("s8_oracle", a / "s8_oracle" / u["task"] / f"{u['layout']}_summary.json")):
                if st in u["stages"]:
                    res.append(f"{st[:2]}:{'ok' if unit_fresh(u, f) and json.loads(f.read_text()).get('ok') else ('fail' if unit_fresh(u, f) else 'skip')}")
            return " ".join(res)
        except (OSError, ValueError):
            return "?"

    def videos_early(self, u):
        """render the replay video of a layout that just passed, while the rest of the batch runs. The video needs
        only that episode, so waiting for the accept run's videos step (after select) leaves it on the tail of the
        critical path. Only when the task has no other layout left to run, so this is the layout the BMK will pick"""
        if not getattr(self.a, "videos_early", True) or self.stopping:
            return
        t = u["task"]
        if any(x["kind"] == "L" and x["task"] == t and x is not u and x["state"] not in ("done", "failed", "skipped")
               for x in self.units.values()):
            return                     # another layout of the task may yet become the pick
        d = self.dir / "videos_early"
        d.mkdir(exist_ok=True)
        pick = d / f"{t}.pick.json"
        pick.write_text(json.dumps({t: [u["pick"][0][1]]}, ensure_ascii=False))
        log = d / f"{t}.log"
        try:
            self._vearly = getattr(self, "_vearly", [])
            self._vearly.append(subprocess.Popen(
                [sys.executable, "-m", "bmkgen.cli", "videos", self.a.project, "--pick", str(pick),
                 "--no-failures", "--per-task", "1"], cwd=self.code, env=self.base_env(u.get("host")),
                stdout=open(log, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True))
            self.log(f"videos of {u['name']} started in the background, log {log}")
        except OSError as e:           # noqa: BLE001 - the accept run's videos step renders it instead
            self.log(f"early videos of {u['name']} did not start: {e}")

    def finalize(self, u, rc: int):
        """a unit's run ended (rc) and its results are here: done / retry / failed"""
        u.update(rc=rc, ended=time.time(), wall_s=round(time.time() - u["started"]))
        if self.stopping:
            u["state"] = "stopped"
            return
        if rc in (0, 1) and self.result_ok(u):
            u.update(state="done", outcome=self.outcome(u))
            if u["kind"] == "L":
                u["verdict"] = verdict(self.out, u)
                if u["verdict"] == "infra" and u.get("infra_retries", 0) < INFRA_RETRIES:
                    u["infra_retries"] = u.get("infra_retries", 0) + 1
                    self.log(f"retry {u['name']}: {u['outcome']} on infrastructure (no states.jsonl / no_result / early fall), "
                             f"infra retry {u['infra_retries']}/{INFRA_RETRIES} ({u['wall_s']} s, GPU {u.get('gpu')} slot {u.get('slot')})")
                    u.pop("verdict", None)
                    u.update(state="queued", outcome=None, run_id=None, gpu=None, slot=None, gpu_start=None,
                             worker=None, job=None, job_t0=None, attach=False)
                    return
            if u["kind"] == "L" and u.get("verdict") == "success":
                self.videos_early(u)
            self.log(f"done  {u['name']}: {u['outcome']} ({u['wall_s']} s{', job ' + str(u['job_s']) + ' s' if u.get('job_s') else ''}, "
                     f"GPU {u.get('gpu')} slot {u.get('slot')}{', probe' if u.get('probe') else ''})")
        elif rc == 3 and u.get("run_id") and u.get("reattach", 0) < 20:
            u.update(state="queued", attach=True, reattach=u.get("reattach", 0) + 1)   # link lost, 8-GPU host run goes on
            self.log(f"reattach {u['name']}: lost 8-GPU host link, run {u['run_id']} keeps running there")
        elif u["attempts"] - u.get("infra_retries", 0) < 2:   # infra reruns above do not use up the rc retry
            u.update(state="queued", run_id=None, gpu=None, slot=None, gpu_start=None, worker=None, job=None, job_t0=None)
            self.log(f"retry {u['name']}: rc {rc}, results {'present' if self.result_ok(u) else 'missing'} (log {u.get('log')})")
        else:
            u.update(state="failed", outcome=f"broken rc {rc}")
            if u["kind"] == "L":
                u["verdict"] = "infra"
            self.log(f"FAIL  {u['name']}: rc {rc} twice (log {u.get('log')})")

    def poll(self):
        for n, pr in list(self.procs.items()):
            u = self.units[n]
            self.scan_log(u)
            rc = pr.poll()
            if rc is None:
                continue
            del self.procs[n]
            self.finalize(u, rc)

    # ------------------------------------------------------------------ units: worker mode
    def result_paths(self, u) -> list:
        """out-dir relative paths of a unit's results (synced back right after the job)"""
        if u["kind"] == "L":
            t, lay = u["task"], u["layout"]
            r = [f"artifacts/s7_physics/{t}/{lay}.json"] + [f"artifacts/s8_oracle/{t}/{lay}_{x}.json" for x in ("summary", "plan", "ik_check", "traj")]
            return r + ([f"runs/{u['gtask']}"] if u.get("gtask") else [])
        if u["kind"] == "T":
            return ["artifacts/s9_judge"] + [f"runs/{g}" for g in u.get("gtasks") or [] if g]
        if u["kind"] == "N":
            return [f"artifacts/s9_judge/nulls/{u['task']}.json"] + [f"runs/{g}" for g in u.get("gtasks") or [] if g]
        return [f"artifacts/{s}" for s in u["stages"]] + ["runs"]

    def sync_back(self, u, wid: str, job: str):
        """(in a thread) the unit's result files, then its worker log"""
        t0 = time.time()
        pool = self.pool_of(wid)
        rels = self.result_paths(u)
        rc = pool.r.rsync_back(pool.p_out, rels, self.out, HEAVY + ["-u"])
        for rel in rels:               # run dirs whose states.jsonl stayed remote: a note where they are
            d = self.out / rel
            if rel.startswith("runs/") and d.is_dir():
                for x in d.iterdir():
                    if x.is_dir() and not (x / "SIM_LOCATION").exists() and (x.stat().st_mtime >= (u.get("job_t0") or 0) - 5):
                        (x / "SIM_LOCATION").write_text(f"full run dir (states.jsonl, snapshots.jsonl, "
                                                        f"cloth_nodes.bin, fluid_particles.bin): "
                                                        f"{pool.r.target}:{pool.p_out}/{rel}/{x.name}\n")
        pool.fetch_log(wid, job, Path(u["log"]))
        if u["kind"] == "N" and len(self.pools) > 1:   # the null phase result serves the T unit on any host
            nf = f"artifacts/s9_judge/nulls/{u['task']}.json"
            if (self.out / nf).exists():
                for h, other in self.pools.items():
                    if other is not pool and other.p_out:
                        other.r.rsync_up(self.out, [nf], other.p_out)
        if u["kind"] == "L" and len(self.pools) > 1:   # a stored trajectory serves the task's layouts on every host
            tr = f"artifacts/s8_oracle/{u['task']}/{u['layout']}_traj.json"
            if (self.out / tr).exists():
                for h, other in self.pools.items():
                    if other is not pool and other.p_out:
                        other.r.rsync_up(self.out, [tr], other.p_out)
        return rc, round(time.time() - t0, 1)

    def dispatch(self, u, wid: str) -> bool:
        u["attempts"] += 1
        job = f"{u['name']}.{u['attempts']}"
        o = json.loads(os.environ.get("BMKGEN_ORACLE") or "{}")
        o["pick"] = u["pick"] if u["kind"] != "C" else [x["pick"][0] for x in self.units.values() if x["kind"] == "L" and x["state"] == "done"]
        o.update(self.s9_opts(u))
        pool = self.pool_of(wid)
        w = pool.workers[wid]
        u.update(state="running", started=time.time(), worker=wid, job=job, probe=self.is_probe(u), host=pool.host,
                 probe_spec=self.is_spec_probe(u),
                 gpu=self.gpu_key(pool.host, (w["slot"] or [None, None])[0]), slot=(w["slot"] or [None, None])[1],
                 log=str(self.dir / "units" / f"{u['name']}.{u['attempts']}.log"))
        if u["kind"] == "T" and len(self.pools) > 1 and not self.push_task_results(u, pool):
            u.update(state="queued", worker=None, job=None)
            u["attempts"] -= 1
            self.log(f"dispatch of {u['name']} to {wid} postponed: the task's s7/s8 results could not be pushed to {pool.host}")
            return False
        if not pool.dispatch(wid, job, o, self.cli_args(u) + ["--llm", "off"]):
            u.update(state="queued", worker=None, job=None)
            u["attempts"] -= 1
            self.log(f"dispatch of {u['name']} to {wid} failed (ssh); requeued")
            return False
        w["unit"] = u["name"]
        self.log(f"start {u['name']} on {wid} GPU {u['gpu']} slot {u['slot']} (attempt {u['attempts']}"
                 f"{(', parallel probe' if u.get('probe_spec') else ', probe') if u['probe'] else ''})")
        return True

    def task_result_rels(self, u) -> list:
        """out-dir relative s7/s8 result files of the layouts a T unit judges (the ones it picks that exist here)"""
        rels = []
        for t, lay in u["pick"]:
            for rel in [f"artifacts/s7_physics/{t}/{lay}.json"] + [f"artifacts/s8_oracle/{t}/{lay}_{x}.json" for x in ("summary", "plan", "ik_check", "traj")]:
                if (self.out / rel).exists():
                    rels.append(rel)
        return rels

    def push_task_results(self, u, pool) -> bool:
        """multi-host: s9 reads the oracle summaries of all the task's layouts from the host it runs on, but each L unit's
        results only come back to this machine. Push them to the T unit's host first (11-30: a T on gpu8 saw only the
        layouts gpu8 ran, e.g. pen {L0: ok} of 5 -> s9 ok, while 3 layouts that failed on gpu4 were missing)"""
        rels = self.task_result_rels(u)
        if not rels or not pool.p_out:
            return bool(rels) or not u["pick"]
        return pool.r.rsync_up(self.out, rels, pool.p_out) == 0

    def pool_of(self, wid: str) -> "WorkerPool":
        for pl in self.pools.values():
            if wid in pl.workers:
                return pl
        return self.pool

    def gpu_key(self, host: str, gpu):
        """per-GPU key of progress / units: the GPU index, prefixed with the host when the batch spans several"""
        if gpu is None:
            return None
        return f"{host}:{gpu}" if len(self.hosts) > 1 else gpu

    def all_workers(self) -> dict:
        return {w: v for pl in self.pools.values() for w, v in pl.workers.items()}

    def idle_workers(self) -> list:
        return [w for pl in self.pools.values() for w in pl.idle()]

    def poll_workers(self):
        done = [d for pl in self.pools.values() for d in pl.poll()]
        by_job = {(u.get("worker"), u.get("job")): u for u in self.units.values() if u["state"] == "running"}
        for wid, job, rc, t1, t2 in done:
            u = by_job.get((wid, job))
            pool = self.pool_of(wid)
            pool.ack(wid, job)
            if wid in pool.workers and pool.workers[wid]["unit"] == (u or {}).get("name"):
                pool.workers[wid]["unit"] = None
            if u is None:
                continue
            u.update(state="syncing", job_rc=rc, job_t0=t1, job_s=round(t2 - t1) if t1 and t2 else None,
                     slot_s=round(time.time() - u["started"]))
            self.syncing[u["name"]] = self.ex.submit(self.sync_back, u, wid, job)
        for n, fut in list(self.syncing.items()):
            if not fut.done():
                continue
            del self.syncing[n]
            u = self.units[n]
            try:
                src, secs = fut.result()
                u["sync_s"] = secs
                if src:
                    self.log(f"warning: results of {n} came back incompletely (rsync rc {src})")
            except Exception as ex:  # noqa: BLE001 - the unit is retried below when its results are missing
                self.log(f"sync back of {n} failed: {type(ex).__name__}: {ex}")
            self.finalize(u, u.get("job_rc", 2))
        # a unit far past its budget: its sim is wedged (12-11: a stand_still episode held a mm-dev4 slot for 35 h and
        # every other batch queued behind it). Stop the worker; the loop below retries the unit and restarts it
        for u in list(self.units.values()):
            if u["state"] != "running" or not u.get("started") or not u.get("worker"):
                continue
            budget = max(float(u.get("expected_s") or 0) * STUCK_FACTOR, STUCK_MIN_S)
            if time.time() - u["started"] > budget and not self.stopping:
                wid = u["worker"]
                self.log(f"{u['name']} stuck on {wid}: {(time.time() - u['started']) / 60:.0f} min "
                         f"(budget {budget / 60:.0f} min); stopping the worker")
                self.pool_of(wid).stop([wid])
        # workers that died: their unit is retried, the worker restarted (a few times)
        for wid, w in list(self.all_workers().items()):
            if w["alive"] and not w["rc"]:
                continue
            un = w.get("unit")
            if un and self.units[un]["state"] == "running" and self.units[un].get("worker") == wid:
                u = self.units[un]
                self.log(f"worker {wid} ended (rc {w['rc']}) during {un}")
                w["unit"] = None
                self.finalize(u, 2)
            if not w.get("replaced") and not self.stopping:
                w["replaced"] = True
                k, pool = w["k"], self.pool_of(wid)
                if pool.restarts.setdefault(k, 0) < 3 and any(x["state"] == "queued" for x in self.units.values()):
                    pool.restarts[k] += 1
                    self.log(f"restarting worker {k} on {pool.host} (restart {pool.restarts[k]})")
                    pool.start(k)

    # ------------------------------------------------------------------ progress
    def write_progress(self, final=False):
        us = list(self.units.values())
        done = [u for u in us if u["state"] in ("done", "failed")]
        skip = [u for u in us if u["state"] == "skipped"]
        run = [u for u in us if u["state"] in ("running", "syncing")]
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
            if u["state"] in ("running", "syncing"):
                g["running"] += 1
                g["busy_s"] += int(time.time() - (u.get("gpu_start") or u["started"]))
            elif u.get("wall_s"):
                g["done"] += 1
                g["busy_s"] += int(u.get("slot_s") or u["wall_s"])
        prog = {"batch": str(self.dir), "project": self.a.project, "stages": self.stages, "mode": self.mode, "host": self.host,
                "slots_per_gpu": self.a.slots, "gpus": self.a.gpus,
                "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t0)),
                "elapsed_s": int(time.time() - self.t0), "total": len(us), "done": len(done), "running": len(run),
                "queued": len(left), "skipped": len(skip), "failed_units": sum(u["state"] == "failed" for u in us),
                "eta_s": 0 if final else int(rem / par), "time_ratio_actual_vs_expected": round(cal, 2),
                "per_gpu": gpus, "units": us, "final": final,
                "workers": self.all_workers() if self.pools else {},
                "worker_restarts": {str(k): v for pl in self.pools.values() for k, v in pl.restarts.items()},
                "p_out": self.pool.p_out if self.pool else None,
                "p_outs": {h: pl.p_out for h, pl in self.pools.items()}, "hosts": self.hosts,
                "host_gpus": {h: self.base_env(h)["SIM_GPUS"] for h in self.hosts},
                "host_slots": {h: int(self.base_env(h)["SIM_SLOTS_PER_GPU"]) for h in self.hosts}}
        tmp = self.dir / "progress.json.tmp"
        tmp.write_text(json.dumps(prog, indent=1, default=str))
        os.replace(tmp, self.dir / "progress.json")
        lines = [f"batch {self.dir.name} ({self.mode} on {self.host})  {len(done)}/{len(us)} units done, {len(run)} running, "
                 f"{len(left)} queued, {len(skip)} skipped, {prog['failed_units']} broken; elapsed {prog['elapsed_s'] // 60} min, "
                 f"ETA {prog['eta_s'] // 60} min" + ("  [FINISHED]" if final else ""),
                 "per GPU: " + ", ".join(f"GPU {g}: {v['running']} running, {v['done']} done, {v['busy_s'] // 60} slot-min"
                                         for g, v in sorted(gpus.items()))]
        if self.pools:
            lines.append("workers: " + ", ".join(f"{w[len('w_' + self.dir.name) + 1:]}:{'x' if not v['alive'] else ('busy' if v['unit'] else ('idle' if v['ready'] else 'starting'))}"
                                                 f"@{(v.get('host') + ':') if len(self.hosts) > 1 else ''}{v['slot']}"
                                                 for w, v in self.all_workers().items()))
        for u in run:
            lines.append(f"  {u['state']:7s} {u['name']}  GPU {u.get('gpu')} slot {u.get('slot')}  {int(time.time() - u['started'])} s"
                         f"  {'worker ' + str(u.get('worker')) if u.get('worker') else 'run ' + str(u.get('run_id'))}{'  probe' if u.get('probe') else ''}")
        for u in done:
            lines.append(f"  {u['state']:7s} {u['name']}  {u.get('outcome')}  {u.get('wall_s')} s  GPU {u.get('gpu')}")
        for u in skip:
            lines.append(f"  skipped {u['name']}  {u.get('reason')}")
        (self.dir / "progress.txt").write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ main loop
    def queue(self):
        # first probes (they open / close tasks), then s9 null phases (each ends its task's critical path; behind a long
        # layout queue they never started before the last layout, feas2 11-30: 6 of 7 skipped, a 1100 s s9 tail),
        # then the rest longest first; parallel probes only fill otherwise idle workers
        return sorted((u for u in self.units.values() if self.ready(u)),
                      key=lambda u: (self.is_spec_probe(u), 0 if self.is_probe(u) else (1 if u["kind"] == "N" else 2),
                                     u["kind"] == "C", -u["expected_s"]))

    def run(self):
        # one driver per batch dir: an exclusive lock held for the driver's life (a second driver on the same dir,
        # e.g. a resume while the first still runs, stops here instead of mixing workers)
        self._lock = open(self.dir / "driver.lock", "a+")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit(f"batch {self.dir} is already driven by another process (driver.lock held; pid "
                     f"{(self.dir / 'driver.pid').read_text().strip() if (self.dir / 'driver.pid').exists() else '?'})")
        (self.dir / "driver.pid").write_text(str(os.getpid()))
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stopping", True))
        self.snapshot()
        try:
            self.genie_version()
        except Exception as e:  # noqa: BLE001 - dirty genie paths / no git: the batch does not start
            self.log(f"genie_sim version: {type(e).__name__}: {e}")
            (self.dir / "summary.json").write_text(json.dumps({"batch": str(self.dir), "failed": f"genie_sim version: {e}",
                                                               "code_snapshot": getattr(self, "snap", None)}, indent=1))
            return 2
        self.plan()
        if not self.units:
            self.log("nothing to run (no manifest entry matches the picks / tasks)")
            (self.dir / "summary.json").write_text(json.dumps({"batch": str(self.dir), "units": 0,
                                                               "sim_version": getattr(self, "simv", None)}, indent=1))
            return 0
        prog = self.resume()
        if self.mode == "worker":
            return self.run_workers(prog)
        self.genie_sync(self.hosts[0])
        last_start = 0.0
        for u in [u for u in self.units.values() if u.get("attach")]:
            self.start(u)
        while not self.stopping:
            self.poll()
            self.gate()
            queued = self.queue()
            if queued and len(self.procs) < self.a.parallel and time.time() - last_start >= self.a.stagger:
                self.start(queued[0])
                last_start = time.time()
            self.write_progress()
            if not self.procs and not any(u["state"] == "queued" for u in self.units.values()):
                break
            time.sleep(5)
        if self.stopping:
            self.log("stop requested: stopping our 8-GPU host runs")
            ids = [u["run_id"] for u in self.units.values() if u["state"] == "running" and u.get("run_id")]
            if ids:
                subprocess.run([str(self.code / self.runner), "--stop", *ids], cwd=self.code, env=self.base_env())
            for pr in self.procs.values():
                pr.wait(600)
            self.poll()
            self.write_progress(final=True)
            return 3
        self.finish()
        return 0

    def run_workers(self, prog: dict):
        self.ex = cf.ThreadPoolExecutor(max_workers=4 * len(self.hosts))
        for h in self.hosts:
            self.pools[h] = WorkerPool(self, Remote(self.code, h, self.base_env(h)), h)
        self.pool = self.pools[self.hosts[0]]
        picks = [u["pick"][0] for u in self.units.values() if u["kind"] == "L"] or \
                [x for u in self.units.values() if u["kind"] == "T" for x in u["pick"]]
        stages = sorted({s for u in self.units.values() for s in u["stages"]}, key=lambda s: s[1:])
        for fut in [self.ex.submit(pl.sync, picks, stages) for pl in self.pools.values()]:
            fut.result()
        # re-adopt the workers of a resumed batch that are still alive
        for wid, w in (prog.get("workers") or {}).items():
            pl = self.pools.get(w.get("host") or self.hosts[0])
            if pl is not None:
                pl.workers[wid] = dict(w, unit=None)
        for k, v in (prog.get("worker_restarts") or {}).items():
            for pl in self.pools.values():
                if any(w["k"] == int(k) for w in pl.workers.values()):
                    pl.restarts[int(k)] = v
        for u in self.units.values():
            pl = self.pool_of(u.get("worker") or "")
            if u["state"] == "running" and u.get("worker") in pl.workers:
                pl.workers[u["worker"]]["unit"] = u["name"]
        for pl in self.pools.values():
            pl.poll()
        aw = self.all_workers()
        alive = {w["k"] for w in aw.values() if w["alive"] and not w["rc"]}
        for wid, w in list(aw.items()):
            if not (w["alive"] and not w["rc"]):
                w["replaced"] = w["k"] in alive
        n_work = sum(u["state"] in ("queued", "running") for u in self.units.values())
        # worker k -> host: each host gets its own GPUs x slots share of the workers (k ranges per host)
        quota, k0 = [], 0
        for h in self.hosts:
            e = self.base_env(h)
            n_slots = len(e["SIM_SLOT_IDS"].split()) if e.get("SIM_SLOT_IDS") else int(e["SIM_SLOTS_PER_GPU"])
            n = len(e["SIM_GPUS"].split()) * n_slots
            quota += [(k, h) for k in range(k0, k0 + n)]
            k0 += n
        if len(self.hosts) == 1:
            quota = [(k, self.hosts[0]) for k in range(self.a.parallel)]
        else:                          # interleave the hosts so a short queue still uses both
            rank = {kh: sum(1 for x in quota if x[1] == kh[1] and x[0] < kh[0]) for kh in quota}   # (list.sort empties
            quota.sort(key=lambda kh: (rank[kh], self.hosts.index(kh[1])))                          # the list meanwhile)
        # workers start one per stagger interval inside the dispatch loop: units run on the first workers while the
        # others still start (12-08: the 4th of 4 workers came up 2.3 min after the first, no unit ran before it)
        pending = [(k, h) for k, h in quota[:min(self.a.parallel, max(1, n_work))] if k not in alive]
        last_start = 0.0
        try:
            while not self.stopping:
                if pending and time.time() - last_start >= min(self.a.stagger, 30) and \
                        any(u["state"] == "queued" for u in self.units.values()):
                    k, h = pending.pop(0)
                    try:
                        self.pools[h].start(k)
                    except Exception as e:          # noqa: BLE001 - belt and braces: one host must not end the batch
                        self.log(f"worker start on {h} raised {e!r}: the batch goes on with the other workers")
                    last_start = time.time()
                self.poll_workers()
                self.gate()
                for wid in self.idle_workers():
                    q = self.queue()
                    if not q:
                        break
                    self.dispatch(q[0], wid)
                self.write_progress()
                busy = any(u["state"] in ("running", "syncing") for u in self.units.values())
                if not busy and not any(u["state"] == "queued" for u in self.units.values()):
                    break
                if not busy and not pending and not self.idle_workers() and \
                        not any(w["alive"] and not w["rc"] for w in self.all_workers().values()):
                    self.log("no live worker and nothing running: giving up on the queued units")
                    for u in self.units.values():
                        if u["state"] == "queued":
                            u.update(state="failed", outcome="no worker")
                    break
                time.sleep(float(getattr(self.a, "poll_s", 5)))
        finally:
            if self.stopping:
                self.log("stop requested: stopping our workers")
            for pl in self.pools.values():
                pl.stop([w for w, v in pl.workers.items() if v["alive"] or not v.get("rc")])
            for n, fut in list(self.syncing.items()):
                try:
                    fut.result(timeout=900)
                except Exception:  # noqa: BLE001
                    pass
            for u in self.units.values():
                if u["state"] in ("running", "syncing"):
                    u["state"] = "stopped" if self.stopping else "queued"
            for pl in self.pools.values():
                self.final_sync(pl)
        if self.stopping:
            self.write_progress(final=True)
            return 3
        self.finish()
        return 0

    def batch_run_dirs(self) -> list:
        """runs/ paths the final sync has to cover: this batch's own genie task dirs, not the whole runs/ tree.

        The per-unit sync_back already fetched each unit's results in a thread while the batch ran; the final sync is
        only the safety net for a unit whose own sync failed. Walking all of runs/ made that net cost more than the
        probes it protected (12-11 LIQ-3: probes 12 min, final sync 21 min over a 613 MB runs/ tree).
        """
        gs = set()
        for u in self.units.values():
            if u.get("gtask"):
                gs.add(u["gtask"])
            for g in u.get("gtasks") or []:
                if g:
                    gs.add(g)
        if not gs:
            return ["runs"]            # nothing to narrow by: keep the old blanket sync
        return [f"runs/{g}" for g in sorted(gs)]

    def final_sync(self, pool=None):
        """end of a worker batch: state.json / review.json (replaced only by a copy that parses), and every result once
        more (a unit whose own sync back failed); per host, the first host last (its state.json wins)"""
        pool = pool or self.pool
        r = pool.r
        d = self.out / "sim_logs"
        d.mkdir(parents=True, exist_ok=True)
        tag = f"batch_{self.dir.name}" + (f"_{pool.host}" if len(self.hosts) > 1 else "")
        tmp = d / f".{tag}"
        r.rsync_back(pool.p_out, ["state.json", "review.json"], tmp)
        for f in ("state.json", "review.json"):
            src = tmp / f
            if not src.exists():
                continue
            try:
                json.loads(src.read_text())
            except ValueError:
                self.log(f"warning: remote {f} does not parse, workstation copy kept ({src})")
                continue
            shutil.copy(src, d / f"{tag}.{f}")
            shutil.copy(src, self.out / f".{f}.tmp_{tag}")
            os.replace(self.out / f".{f}.tmp_{tag}", self.out / f)
        rels = [f"artifacts/{s}" for s in self.stages] + self.batch_run_dirs()
        # -u: another host's copy of a layout it did not run is the stale one synced up at batch start; without -u it
        # replaced the newer result of the host that ran the layout (two-host batch, 11-28)
        rc = r.rsync_back(pool.p_out, rels, self.out, HEAVY + ["-u"])
        self.log(f"final sync back of {', '.join(rels)} from {pool.host}: rsync rc {rc}")

    def timing(self) -> dict:
        us = [u for u in self.units.values() if u["state"] == "done" and u["kind"] == "L"]

        def med(k):
            v = [u[k] for u in us if u.get(k)]
            return round(statistics.median(v)) if v else None
        eps = []
        for u in us:
            try:
                s8 = json.loads((self.out / "artifacts" / "s8_oracle" / u["task"] / f"{u['layout']}_summary.json").read_text())
                w = sum(r.get("episode_wall_s") or 0 for r in s8.get("runs") or [])
                if w:
                    eps.append(w)
            except (OSError, ValueError):
                pass
        t = {"L_units": len(us), "median_wall_s": med("wall_s"), "median_job_s": med("job_s"), "median_slot_s": med("slot_s"),
             "median_sync_back_s": med("sync_s"), "median_oracle_episode_s": round(statistics.median(eps)) if eps else None}
        if self.pools:
            st = [w["ready"] - w["launch"] for w in self.all_workers().values() if w.get("ready") and w.get("launch")]
            t["worker_start_to_ready_s"] = [round(x, 1) for x in st]
        if len(self.hosts) > 1:
            t["per_host"] = {h: {"L_units": sum(u.get("host") == h for u in us),
                                 "median_slot_s": (round(statistics.median([u["slot_s"] for u in us if u.get("host") == h and u.get("slot_s")]))
                                                   if any(u.get("host") == h and u.get("slot_s") for u in us) else None)}
                             for h in self.hosts}
        if t["median_oracle_episode_s"]:
            t["slot_per_episode"] = round((t["median_slot_s"] or t["median_wall_s"] or 0) / t["median_oracle_episode_s"], 2)
        return t

    def feedback_report(self) -> dict:
        """flush this batch's oracle outcomes to the feedback records; the budgets that were applied"""
        fb = self.feedback()
        if not fb.enabled:
            return {"enabled": False}
        for u in self.units.values():
            if u["kind"] == "L" and u["state"] == "done" and u.get("verdict", verdict(self.out, u)) in ("success", "oracle_fail"):
                fb.note(u["task"], u["layout"])
        try:
            n = fb.flush()
        except OSError as e:
            n = f"error {e}"
        return {**fb.report(), "appended": n}

    def probe_report(self) -> dict:
        """per task: the layouts that ran as probes (rank order of their start), the most probes in flight at once,
        the gate at the end"""
        rep = {}
        for t in dict.fromkeys(u["task"] for u in self.units.values() if u["kind"] == "L"):
            pr = sorted((u for u in self.units.values() if u["kind"] == "L" and u["task"] == t and u.get("probe")),
                        key=lambda u: u.get("started") or 0)
            if not pr:
                continue
            ev = sorted([(u["started"], 1) for u in pr if u.get("started")] + [(u["ended"], -1) for u in pr if u.get("ended")])
            cur = peak = 0
            for _, d in ev:
                cur += d
                peak = max(peak, cur)
            rep[t] = {"probes": [{"layout": u["layout"], "parallel": bool(u.get("probe_spec")), "verdict": u.get("verdict"),
                                  "wall_s": u.get("wall_s")} for u in pr],
                      "max_in_flight": peak, "gate": self.task_gate(t)[0]}
        return rep

    def s9_report(self) -> dict:
        """per task with a null phase: when it ran relative to the task's last layout, and whether T reused it"""
        rep = {}
        for u in self.units.values():
            if u["kind"] != "N":
                continue
            t = u["task"]
            last_l = max((x.get("ended") or 0 for x in self.units.values() if x["kind"] == "L" and x["task"] == t), default=0)
            tu = self.units.get(f"T__{t}") or {}
            reused = None
            try:
                reused = bool((json.loads((self.out / "artifacts" / "s9_judge" / "tasks" / f"{t}.json").read_text())
                               .get("null_phase") or {}).get("reused"))
            except (OSError, ValueError):
                pass
            rep[t] = {"state": u["state"], "reason": u.get("reason"), "target": (u.get("pick") or [[None, None]])[0][1],
                      "wall_s": u.get("wall_s"), "T_wall_s": tu.get("wall_s"), "T_reused_nulls": reused,
                      "null_end_before_last_layout_s": round(last_l - u["ended"]) if u.get("ended") and last_l else None}
        return {"on": self.s9_early, "tasks": rep}

    def finish(self):
        lay_st = [s for s in self.stages if s in PER_LAYOUT]
        done_l = [u for u in self.units.values() if u["kind"] == "L" and u["state"] == "done"]
        if lay_st and done_l and self.a.consolidate and self.mode != "worker":
            u = {"name": "consolidate", "kind": "C", "task": "", "pick": [x for d in done_l for x in d["pick"]],
                 "stages": lay_st, "expected_s": 300.0, "state": "queued", "attempts": 0}
            self.log(f"consolidation run over {len(done_l)} layouts (reused, no episodes)")
            self.start(u)
            pr = self.procs.pop("consolidate")
            while pr.poll() is None:
                self.scan_log(u)
                if self.stopping and u.get("run_id"):
                    subprocess.run([str(self.code / self.runner), "--stop", u["run_id"]], cwd=self.code, env=self.base_env())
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
        summ = {"batch": str(self.dir), "mode": self.mode, "host": self.host, "elapsed_min": round((time.time() - self.t0) / 60, 1),
                "units": len(us), "done": sum(u["state"] == "done" for u in us),
                "broken": [u["name"] for u in us if u["state"] == "failed"],
                "s7_ok": sum("s7:ok" in (u.get("outcome") or "") for u in us),
                "s8_ok": sum("s8:ok" in (u.get("outcome") or "") for u in us),
                "s8_failed": [u["name"] for u in us if "s8:fail" in (u.get("outcome") or "")],
                "s9_ok": sum(u["kind"] == "T" and u.get("outcome") == "ok" for u in us),
                "s9_failed": [u["task"] for u in us if u["kind"] == "T" and u.get("outcome") == "failed"],
                "probe_first": {"on": self.probe_first, "max_failed_probes": self.probe_max, "continue_on": self.probe_continue,
                                "parallel": self.probe_parallel},
                "probes": self.probe_report(),
                "feedback": self.feedback_report(),
                "s9_early": self.s9_report(),
                "code_snapshot": getattr(self, "snap", None),
                "sim_version": getattr(self, "simv", None),
                "skipped": [{"unit": u["name"], "reason": u.get("reason")} for u in us if u["state"] == "skipped"],
                "timing": self.timing(),
                "per_gpu": json.loads((self.dir / "progress.json").read_text())["per_gpu"]}
        (self.dir / "summary.json").write_text(json.dumps(summ, indent=1))
        self.log("summary: " + json.dumps({k: v for k, v in summ.items() if k not in ("per_gpu", "skipped")}) +
                 f"; skipped {len(summ['skipped'])}")


def make_snapshot(repo: Path, dst: Path, patch_dir=None) -> dict:
    """the batch's code: git HEAD of repo exported to dst (git archive), then the *.patch files of patch_dir in name
    order (git apply, fails loudly); a repo without git falls back to a copy of the tree (recorded as such)"""
    import hashlib
    info = {"repo": str(repo), "patches": []}
    r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    if r.returncode == 0:
        info.update(commit=r.stdout.strip(), source="git archive HEAD")
        info["dirty"] = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                                            capture_output=True, text=True).stdout.strip())
        dst.mkdir(parents=True)
        arc = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", "HEAD"], capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", str(dst)], input=arc.stdout, check=True)
        # robot plugin submodules (robots/<repo>, bmkgen/robot_api.py): git archive leaves submodules empty; export
        # each checked-out one at its own HEAD (the oracle / planner of a plugin robot or hand needs them on the hosts)
        info["submodules"] = {}
        for sm in sorted((repo / "robots").glob("*/.git")) if (repo / "robots").is_dir() else []:
            smd = sm.parent
            rr = subprocess.run(["git", "-C", str(smd), "rev-parse", "HEAD"], capture_output=True, text=True)
            if rr.returncode != 0:
                continue
            a2 = subprocess.run(["git", "-C", str(smd), "archive", "--format=tar", "HEAD"], capture_output=True, check=True)
            (dst / "robots" / smd.name).mkdir(parents=True, exist_ok=True)
            subprocess.run(["tar", "-x", "-C", str(dst / "robots" / smd.name)], input=a2.stdout, check=True)
            info["submodules"][f"robots/{smd.name}"] = rr.stdout.strip()
    else:
        info.update(commit=None, source="copy of the working tree (no git)")
        shutil.copytree(repo, dst, ignore=shutil.ignore_patterns(".git", ".venv", "out", "__pycache__", "._*"))
    if patch_dir:
        for pf in sorted(Path(patch_dir).glob("*.patch")):
            a = subprocess.run(["git", "apply", "--whitespace=nowarn", str(pf)], cwd=dst, capture_output=True, text=True)
            if a.returncode != 0:
                raise RuntimeError(f"snapshot patch {pf} does not apply on {info.get('commit')}: {a.stderr[-400:]}")
            info["patches"].append({"name": pf.name, "path": str(pf), "sha256": hashlib.sha256(pf.read_bytes()).hexdigest()[:16]})
    (dst / "SNAPSHOT.json").write_text(json.dumps(info, indent=1))
    return info


def batch_id(d: Path) -> str:
    """the batch's id on the sim hosts (worker names w_<id>_<k>, $SIM/bmkgen/batches/<id>): <dir name>_<random>, made
    once and kept in <dir>/batch_id so a resumed driver reuses it; unique even for batches started in the same second
    (the id used to be the dir name alone: two batches of the same second mixed their workers)"""
    f = d / "batch_id"
    if f.exists() and f.read_text().strip():
        return f.read_text().strip()
    bid = f"{d.name}_{secrets.token_hex(3)}"
    tmp = d / f".batch_id.{os.getpid()}"
    tmp.write_text(bid)
    try:
        os.link(tmp, f)                    # atomic: the first writer wins, a concurrent one reads its id
    except FileExistsError:
        pass
    finally:
        tmp.unlink(missing_ok=True)
    return f.read_text().strip()


def batch_owner(d: Path) -> str:
    """who owns a batch id on the sim hosts (sim_host_run.sh --sync refuses an id another owner claimed)"""
    return f"{socket.gethostname()}:{Path(d).resolve()}"


def newest(p: dict, batch_dir=None) -> Path:
    if batch_dir:
        return Path(batch_dir)
    ds = sorted([*(Path(p["out"]) / "batches").glob("*/progress.json"), *(Path(p["out"]) / "p110_batch").glob("*/progress.json")],
                key=lambda f: f.parent.name)
    if not ds:
        sys.exit("no batch")
    return ds[-1].parent


def add_run_args(r):
    r.add_argument("--stages", nargs="+", default=["s7", "s8", "s9"])
    r.add_argument("--tasks", nargs="*")
    r.add_argument("--host", default=os.environ.get("BMKGEN_SIMHOST") or sitecfg.accept_host(),
                   help="site host name(s), e.g. gpu8 | gpu4 | gpu8,gpu4 (one queue over both hosts' slots, worker mode)")
    r.add_argument("--host-gpus", action="append", default=[], metavar="HOST=GPUS",
                   help="GPUs of one host when several are used, e.g. --host-gpus 'gpu4=0 1' (default: --gpus for the "
                   "first host, the host's default for the others)")
    r.add_argument("--host-slots", action="append", default=[], metavar="HOST=N", help="slots per GPU of one host (default --slots)")
    r.add_argument("--mode", choices=["worker", "container"], default="worker",
                   help="worker: persistent worker per slot (default); container: one container per unit (earlier mode)")
    r.add_argument("--gpus", help="default SIM_GPUS or the host's GPUs (8-GPU host: 0 2 3 6 7, 4-GPU devbox: 0 1 2 3)")
    r.add_argument("--slots", type=int, default=int(os.environ.get("SIM_SLOTS_PER_GPU") or os.environ.get("P110_SLOTS_PER_GPU") or "1"))
    r.add_argument("--slot-ids", default=os.environ.get("SIM_SLOT_IDS") or os.environ.get("P110_SLOT_IDS"),
                   help="slot numbers to use (default 0..slots-1), e.g. '3 4' next to a batch that holds 0..2")
    r.add_argument("--runner", default="tools/sim_host_run.sh",
                   help="container mode: unit runner (repo-relative): tools/sim_host_run.sh (8-GPU host) or tools/devbox_run.sh (driver on the devbox)")
    r.add_argument("--parallel", type=int, help="units in flight / workers (default GPUs x slots)")
    r.add_argument("--stagger", type=float, default=30.0, help="seconds between unit / worker starts (Kit cold starts are thread bursts; 30 s keeps them apart on the 4-GPU devbox)")
    r.add_argument("--poll-s", type=float, default=5.0, help="worker mode: seconds between polls of the workers")
    r.add_argument("--probe-first", action=argparse.BooleanOptionalAction, default=True,
                   help="one layout per task first; the rest only after a probe's oracle succeeded (default on)")
    r.add_argument("--probe-max", type=int, default=3, help="failed probes (oracle ran and failed) before a task's "
                   "remaining layouts are skipped (default 3)")
    r.add_argument("--probe-continue", choices=["success", "infra"], default="success",
                   help="infra: a probe that broke on infrastructure (no result, plan timeout, unit broken) opens the task too")
    r.add_argument("--probe-parallel", action=argparse.BooleanOptionalAction, default=True,
                   help="idle workers start a probing task's next probe layouts while its first probe runs (at most "
                   "--probe-max minus the failures so far in flight; same layouts / skips as one at a time; default on)")
    r.add_argument("--videos-early", action=argparse.BooleanOptionalAction, default=True,
                   help="render a layout's replay video in the background as soon as it passes, beside the rest of "
                        "the batch (the accept run's videos step then finds it rendered)")
    r.add_argument("--s9-early-parallel", action=argparse.BooleanOptionalAction, default=True,
                   help="start a task's null phase on an idle worker beside its running layout (simulator policies "
                        "only; the offline ones are judged from s7 in the final s9 run)")
    r.add_argument("--s9-early", action=argparse.BooleanOptionalAction, default=True,
                   help="s9 null policies of a task start after its first oracle success (unit N), next to the remaining "
                   "layouts' s8; the final s9 run reuses them (default on)")
    r.add_argument("--batch-dir", help="resume this batch (finished units are kept, running runs / workers reattached)")
    r.add_argument("--consolidate", action="store_true", help="after the queue, one run of the per-layout stages over "
                   "all finished layouts so state.json covers the batch; only with BMKGEN_REUSE=1 (otherwise it reruns every episode)")
    r.add_argument("--no-tmax", action="store_true")
    r.add_argument("--patch-dir", default=os.environ.get("BMKGEN_SNAPSHOT_PATCHES"),
                   help="dir of *.patch files applied to the git-HEAD code snapshot (explicit whitelist of uncommitted changes)")
    r.add_argument("--genie-version", choices=["auto", "shared"], default="auto",
                   help="auto: export the genie_sim version (committed tree + robot dir) to a per-version dir on each sim "
                   "host and verify its digest (default); shared: the hosts' shared copies, unverified (old behaviour)")
    r.add_argument("--allow-dirty-genie", action="store_true",
                   help="ship uncommitted changes in the genie_sim version paths (recorded as dirty) instead of refusing")
    r.add_argument("--dry-run", action="store_true")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sim_batch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("project")
    add_run_args(r)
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
        os.kill(pid, signal.SIGTERM)      # the driver stops its remote runs / workers (sim_host_run.sh --stop <ids>) and exits
        print(f"sent SIGTERM to driver {pid}; follow {d / 'driver.log'}")
        return 0
    hosts = [sitecfg.canon_host(h) for h in a.host.split(",") if h]   # old host names through site host_aliases
    a.host = ",".join(hosts)
    bad = [h for h in hosts if h not in DEFAULT_GPUS]
    if bad or not hosts or len(set(hosts)) != len(hosts):
        sys.exit(f"--host {a.host}: hosts are {', '.join(DEFAULT_GPUS)} (comma-separated, each once)")
    kind = {h: sitecfg.host(h).get("kind") for h in hosts}
    on_devbox = (len(hosts) == 1 and kind[hosts[0]] == "hostenv") or not a.runner.endswith("sim_host_run.sh")
    devbox_gpus = DEFAULT_GPUS[hosts[0]] if kind[hosts[0]] == "hostenv" else DEFAULT_GPUS.get(sitecfg.devbox_host() or "", "0 1 2 3")
    a.gpus = a.gpus or ((os.environ.get("SIM_GPUS") or os.environ.get("P110_GPUS")) if kind[hosts[0]] == "ctr" else None) or \
        (devbox_gpus if on_devbox else DEFAULT_GPUS[hosts[0]])
    a.gpus = a.gpus.replace(",", " ").replace(";", " ")   # --gpus 1,2,3 is a natural spelling; the GPU list is
                                                         # space-separated everywhere below and on the host (12-11)
    a.host_gpus_map = {hosts[0]: a.gpus}
    for x in a.host_gpus:
        h, _, g = x.partition("=")
        g = g.replace(",", " ").replace(";", " ")
        h = sitecfg.canon_host(h)
        if h not in hosts:
            sys.exit(f"--host-gpus {x}: {h} is not in --host {a.host}")
        a.host_gpus_map[h] = g.replace(",", " ")
    for h in hosts:
        a.host_gpus_map.setdefault(h, DEFAULT_GPUS[h])
    a.host_slots_map = {}
    for x in a.host_slots:
        h, _, n = x.partition("=")
        h = sitecfg.canon_host(h)
        if h not in hosts:
            sys.exit(f"--host-slots {x}: {h} is not in --host {a.host}")
        a.host_slots_map[h] = int(n)
    for h in hosts:
        if h in DEFAULT_HOST_SLOTS and h not in a.host_slots_map:
            a.host_slots_map[h] = min(DEFAULT_HOST_SLOTS[h], a.slots)
    for h in hosts:                            # site forbidden_gpus (8-GPU host: 1, 4, 5)
        fb = sitecfg.forbidden_gpus(h)
        if fb and not (on_devbox and len(hosts) == 1) and any(g in a.host_gpus_map[h].split() for g in fb):
            sys.exit(f"GPUs {', '.join(fb)} of {h.upper()} belong to other people")
    if (len(hosts) != 1 or kind[hosts[0]] != "ctr") and a.mode != "worker":
        sys.exit(f"--host {a.host} supports --mode worker only (no containers there)")
    n_ids = len(a.slot_ids.split()) if a.slot_ids else None
    a.parallel = a.parallel or sum(len(a.host_gpus_map[h].split()) * (n_ids or a.host_slots_map.get(h, a.slots)) for h in hosts)
    a.project = str(Path(a.project).resolve())
    b = Batch(a, p)
    if a.dry_run:
        b.plan()
        b.gate()
        for u in b.queue() + [u for u in b.units.values() if not b.ready(u)]:
            print(f"{u['expected_s']:7.0f} s  {u['name']}  {'probe' if b.is_probe(u) and b.ready(u) else ('ready' if b.ready(u) else 'waits')}")
        if not a.batch_dir:
            shutil.rmtree(b.dir, ignore_errors=True)
        return 0
    return b.run()


if __name__ == "__main__":
    sys.exit(main())
