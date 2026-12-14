"""Unattended acceptance run (bmkgen.cli accept; replaced tools/accept_unattended.sh, removed 2026-11-29): no Claude, no Mac, nothing asks.

    python -m bmkgen.cli accept projects/kosmo_teahouse.yaml --detach                  # 8-GPU host, persistent workers
    python -m bmkgen.cli accept P.yaml --slots 3 --host gpu8|gpu4|gpu8,gpu4 [--host-gpus gpu4=0 1] [--host-slots gpu4=4]
                               [--mode container] [--no-probe-first] --detach
    python -m bmkgen.cli accept P.yaml --resume --detach      # after a workstation reboot / a killed driver: continue the
                                                              # newest acceptance (finished steps skipped, batch resumed)
Steps (each logged; a failed step is recorded and the next one still runs when it can):
  0. recovery: state.json that does not parse is rebuilt from the artifacts (state_tools.rebuild); a state.json from
     before the cache-key scheme change gets its unchanged upstream stages adopted once (state_tools.adopt)
  v. version: the genie_sim / G2 control version (bmkgen/sim_version.py) of this acceptance and the one the newest
     earlier, not failed acceptance recorded
  1. s0..s6 on the workstation (s4 tasks, s5 layouts, s6 genie tasks)
  k. keep (--keep-passed, default on; 12-05): layouts whose reference solution passed in an earlier acceptance
     (ledger artifacts/accept_passed.json) are not run again when the layout itself (placements, stance, params, seed,
     task bindings / card) and the genie_sim version are unchanged - even when the code changed. Their s8 summary
     is restored; the batch runs only the other layouts, with oracle.enough = the passing layouts still missing per
     task (sim_batch stops a task there and keeps the surplus layouts as reserves). s5 draws rules.LAYOUTS_SAMPLED
     (8) layouts per task by default, so a failing layout is replaced without a new s5 round. --no-keep-passed runs
     every layout as before. Picking (select / export) only counts s8 summaries of this acceptance (run or restored).
  r. regress (bmkgen/sim_regress.py; --regress auto = only when the version differs from the previous one): s7 + s8 on
     each kept task's probe layout with the new version, compared with the previous oracle results; a success-rate drop
     above --regress-max-drop / accept.regress.max_drop (default 0.2) stops the acceptance here (no batch, no s10/s11,
     the comparison in the summary); plus the s5 host planner replica vs genie expand agreement (report only)
  2. s7 physics, s8 oracle, s9 judge self-check on the sim host (tools/sim_batch.py with the batch options below), on
     <out>/sim_accept.yaml (older runs: p110_accept.yaml) = the project + accept overrides (project section `accept: {oracle: {...}}` merged over the
     defaults ACCEPT_ORACLE; isaac.cmd -> tools/sim_host_run.sh; confirm_runs false; repair off)
  s. select (--bmk-layouts N, default the project's accept.bmk_layouts or 5; 0 = off): a BMK is N layouts whose
     reference solution succeeded. Per kept task the first N passing layouts (L index order) become oracle.pick of
     <out>/sim_bmk.yaml and s9 runs again on just those (sim_batch --stages s9, then its bmkgen.cli tmax), so failed
     or surplus layouts no longer fail s9 and the calibrated t_max is applied. Skipped when s9 is already ok and every
     run layout passed (<= N of them). 12-05: these were 4 manual steps per BMK (pick yaml, s9 batch, tmax, export) and
     the fridge package went out once without its t_max
  3. s10 variants, s11 freeze + report on the workstation
  4. summary: <out>/accept/<ts>/{run.log, status.json, summary.txt, summary.json}
  e. export (with select on): bmkgen.cli export --max-layouts N (--per-task when the project keeps several tasks):
     the evaluation package(s) with only passing layouts; tasks with fewer than N passing layouts are listed in
     summary.txt as not deliverable (their package has fewer layouts)
  6. report: bmkgen/bmk_report.py -> <out>/bmk_report/index.html (instruction, success / failure rules, a reference
     video per BMK layout, install / run commands of the package), path appended to summary.txt
  5. videos: replay videos of the BMK's own layouts (12-05: the successful reference episode of every picked layout;
     until then 1 success + every failure of every layout, 7.4 h of the 27-BMK batch) -> <out>/videos/index.html
     (bmkgen/videos.py; --videos-failures adds the failed episodes, --no-videos skips it; nothing is rendered when no
     task has a passing layout; a render failure does not change the acceptance result)
--detach starts itself with setsid nohup (survives the ssh session; SSH_AUTH_SOCK unset: the workstation's own key) and
prints the log path. Resume after a reboot is the --resume command above; it is not installed as a cron / systemd entry.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from . import sitecfg, state_tools

REPO = Path(__file__).resolve().parents[1]
# oracle settings of the acceptance batch (the former tools/accept_unattended.sh, 11-27), overridable by the project's accept.oracle
# runs: one episode cannot tell a reliable reference solution from a lucky one (12-12: dfm2_fold_towel passed accept
# on its single episode, then scored 1/3 on the same layout). The episodes share the Isaac process and the scene, and
# oracle.stop_on_fail ends the process on a first-episode failure, so a layout that never works still costs one.
ACCEPT_ORACLE = {"runs": 3, "null_policies": ["stand_still", "declare_done", "flail"], "gpu_free_mb": 9500, "port_base": 19440}
STEPS = ["recover", "version", "workstation", "mechgate", "regress", "keep", "sim", "doctor", "select", "freeze", "summary", "mechanism", "export", "videos", "report"]
BMK_LAYOUTS = 5                      # layouts per BMK (accept --bmk-layouts / project accept.bmk_layouts)



ACCEPT_YAML = "sim_accept.yaml"      # older runs wrote p110_accept.yaml
BATCH_DIR = "batches"                # <out>/batches/<id>/ (older runs: <out>/p110_batch/<id>/)
LEDGER = "accept_passed.json"        # <out>/artifacts/: layouts whose reference solution passed (keep step)
SIG_KEYS = ("task_id", "robot_xy", "robot_yaw_deg", "placements", "stance_xy", "stance_yaw_deg", "params", "seed")
SIG_MAN_KEYS = ("template", "bindings", "card_id", "contract", "arm", "instruction")


def layout_sig(out: Path, e: dict) -> Optional[str]:
    """what a passed reference solution depends on besides the code: the s5 layout (placements, stance, params, seed)
    and the task as s6 built it (template, bindings, judge card); None when the layout file is missing"""
    import hashlib
    f = Path(out) / "artifacts" / "s5_layout" / e["task_id"] / f"{e['layout']}.json"
    try:
        L = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    d = {"layout": {k: L.get(k) for k in SIG_KEYS}, "task": {k: e.get(k) for k in SIG_MAN_KEYS},
         # the episode's scene as s6 wrote it and the objects' start poses / assets: a scene-level change (12-09: table
         # plates, scene.flat_supports) kept the earlier passes although every episode now ran in a different scene
         "objects": [{k: o.get(k) for k in ("name", "asset_id", "usd", "xyz", "yaw", "roll", "physics")} for o in e.get("objects") or []],
         "scene": _scene_sha(Path(out), e.get("scene_usd") or "")}
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _scene_sha(out: Path, rel: str) -> str:
    """sha256 of the episode scene layer (relative to the assets root: a parent of the out dir, or absolute)"""
    import hashlib
    if not rel:
        return ""
    cands = [Path(rel)] if Path(rel).is_absolute() else [p / rel for p in Path(out).resolve().parents]
    f = next((c for c in cands if c.is_file()), None)
    return hashlib.sha256(f.read_bytes()).hexdigest()[:16] if f else ""


def _manifest(out: Path) -> list:
    out = Path(out)
    try:
        man = json.loads((out / "manifest_g2m.json").read_text())
    except (OSError, ValueError):
        return []
    kp = out / "artifacts" / "s5_layout" / "kept_tasks.json"
    kept = set(json.loads(kp.read_text()).get("kept", [])) if kp.exists() else None
    return [e for e in man if kept is None or e["task_id"] in kept]


def load_ledger(out: Path) -> dict:
    try:
        return json.loads((Path(out) / "artifacts" / LEDGER).read_text())
    except (OSError, ValueError):
        return {}


def keep_passed(out: Path, sim_id, reference_off: bool = False) -> dict:
    """{task: [layout, ...]} of the current manifest whose reference solution passed before with the same layout sig
    and sim version; their s8 summary is written back (fresh mtime: this acceptance counts it). A layout that passed
    only the cheap checks (s8 summary reference "off") is kept only by an acceptance that also runs without
    reference solutions: one with them must solve it."""
    out = Path(out)
    led = load_ledger(out)
    res = {}
    for e in _manifest(out):
        t, lay = e["task_id"], e["layout"]
        r = (led.get(t) or {}).get(lay) if t != "_s9" else None
        if not r or not r.get("ok") or r.get("sim") != sim_id or r.get("sig") != layout_sig(out, e):
            continue
        if (r.get("s8") or {}).get("reference") == "off" and not reference_off:
            continue
        f = out / "artifacts" / "s8_oracle" / t / f"{lay}_summary.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(dict(r["s8"], kept_from=r.get("accept")), indent=1, ensure_ascii=False))
        res.setdefault(t, []).append(lay)
    return {t: sorted(v, key=_lay_idx) for t, v in res.items()}


def update_ledger(out: Path, since: float, sim_id, accept: str, code: str = "") -> dict:
    """record the s8 results of this acceptance (summaries written since `since`) of the current manifest: passed
    layouts in, failed ones out; returns {"added": n, "removed": n}"""
    out = Path(out)
    led = load_ledger(out)
    n_add = n_rm = 0
    for e in _manifest(out):
        t, lay = e["task_id"], e["layout"]
        f = out / "artifacts" / "s8_oracle" / t / f"{lay}_summary.json"
        try:
            if f.stat().st_mtime < since:
                continue
            s = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if s.get("kept_from"):
            continue
        if s.get("ok"):
            led.setdefault(t, {})[lay] = {"ok": True, "sig": layout_sig(out, e), "sim": sim_id, "accept": accept,
                                          "code": code, "s8": s}
            n_add += 1
        elif lay in (led.get(t) or {}):
            led[t].pop(lay)
            n_rm += 1
    p = out / "artifacts" / LEDGER
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(led, indent=1, ensure_ascii=False))
    os.replace(tmp, p)
    return {"added": n_add, "removed": n_rm}


def accept_yaml(out: Path) -> Path:
    """<out>/sim_accept.yaml, or the old p110_accept.yaml of a run made before the rename"""
    p = Path(out) / ACCEPT_YAML
    old = Path(out) / "p110_accept.yaml"
    return old if not p.exists() and old.exists() else p

def _load(path):
    """the project with the site variables expanded (as pipeline.Project.load), so the copies written for the sim
    hosts carry absolute paths"""
    import yaml
    return sitecfg.expand_project(yaml.safe_load(Path(path).read_text()))


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def sim_project(project: str, out: Path, local: bool = False, reference: Optional[bool] = None) -> Path:
    """<out>/sim_accept.yaml: the project with the acceptance overrides, isaac through tools/sim_host_run.sh (local: the
    project's own isaac.cmd, default tools/run_in_isaac.sh = the local container)"""
    import yaml
    p = _load(project)
    acc = p.pop("accept", None) or {}
    p["oracle"] = _merge(_merge(p.get("oracle") or {}, ACCEPT_ORACLE), acc.get("oracle") or {})
    if reference is not None:          # accept --reference-solution / --no-reference-solution over the project's value
        p["oracle"]["reference_solution"] = bool(reference)
    if local:
        p.setdefault("isaac", {}).setdefault("cmd", "tools/run_in_isaac.sh")
    else:
        p.setdefault("isaac", {})["cmd"] = "tools/sim_host_run.sh"
    p["confirm_runs"] = False
    p["repair"] = {"enabled": False}
    dst = out / ACCEPT_YAML
    dst.write_text("# written by bmkgen.cli accept from " + str(Path(project).resolve()) + "\n" +
                   yaml.safe_dump(p, sort_keys=False, allow_unicode=True))
    return dst


def _posture_here(out: Path, task: str, summ: dict) -> Optional[dict]:
    """bmkgen/posture.check_run on the workstation copy of the layout's first oracle run (<out>/runs/<genie task>/<tag>)"""
    from . import posture as PO
    try:
        rd = (summ.get("runs") or [{}])[0].get("run_dir")
        if not rd:
            return None
        local = out / "runs" / Path(rd).parent.name / Path(rd).name
        art = out / "artifacts"
        pf = art / "s8_oracle" / task / f"{summ.get('layout')}_plan.json"
        pf = pf if pf.exists() else art / "s6_build" / task / f"{summ.get('layout')}_plan.json"
        card = json.loads((art / "s3_robot" / "robot_card.json").read_text())
        return PO.check_run(local, json.loads(pf.read_text()), card)
    except Exception as e:  # noqa: BLE001 - a report line, never a reason to fail the summary
        return {"ok": None, "source": "error", "text": f"posture recheck failed: {type(e).__name__}: {e}"[:300]}


def _lay_idx(lay: str) -> int:
    m = re.fullmatch(r"L(\d+)", lay)
    return int(m.group(1)) if m else -1


def task_layouts(out: Path, since: Optional[float] = None) -> dict:
    """{kept task: {layout: s8 ok}} of the base layouts (L<i>) with an s8 summary (since: only summaries written at or
    after this time and of layouts in the current manifest = this acceptance's results; older ones may be of another
    draw under the same layout name)"""
    art = Path(out) / "artifacts"
    kp = art / "s5_layout" / "kept_tasks.json"
    kept = json.loads(kp.read_text()).get("kept", []) if kp.exists() else []
    cur = {(e["task_id"], e["layout"]) for e in _manifest(out)} if since is not None else set()
    res = {}
    for t in kept:
        lays = {}
        for f in glob.glob(str(art / "s8_oracle" / t / "L*_summary.json")):
            lay = Path(f).name[:-len("_summary.json")]
            if _lay_idx(lay) < 0:
                continue
            if since is not None and (Path(f).stat().st_mtime < since or (t, lay) not in cur):
                continue
            try:
                lays[lay] = bool(json.loads(Path(f).read_text()).get("ok"))
            except (OSError, ValueError):
                lays[lay] = False
        res[t] = dict(sorted(lays.items(), key=lambda kv: _lay_idx(kv[0])))
    return res


def bmk_pick(out: Path, n: int, since: Optional[float] = None) -> dict:
    """{task: [layout, ...]}: the first n passing base layouts (L index order) of each kept task with a success"""
    picks = {}
    for t, lays in task_layouts(out, since).items():
        ok = [lay for lay, v in lays.items() if v][:n]
        if ok:
            picks[t] = ok
    return picks


def s9_needs_pick(out: Path, n: int, since: Optional[float] = None) -> bool:
    """False when s9 is already ok for every task with a success and each of those ran only passing layouts (<= n):
    the acceptance's own s9 then is the BMK's s9"""
    art = Path(out) / "artifacts"
    rp = art / "s9_judge" / "report.json"
    rep = json.loads(rp.read_text()) if rp.exists() else {}
    if since is not None:
        try:
            if rp.stat().st_mtime < since:
                return True            # s9 of an earlier acceptance
        except OSError:
            return True
    for t, lays in task_layouts(out, since).items():
        if not any(lays.values()):
            continue
        r = rep.get(t) if isinstance(rep.get(t), dict) else {}
        if not r.get("ok") or not all(lays.values()) or len(lays) > n:
            return True
    return False


def summarize(out: Path, since: Optional[float] = None) -> dict:
    """since: only this acceptance's s8 summaries (run or kept, layouts of the current manifest)"""
    art = out / "artifacts"
    cur = {(e["task_id"], e["layout"]) for e in _manifest(out)} if since is not None else set()
    kp = art / "s5_layout" / "kept_tasks.json"
    kept = json.loads(kp.read_text()).get("kept", []) if kp.exists() else []
    rep = json.loads((art / "s9_judge" / "report.json").read_text()) if (art / "s9_judge" / "report.json").exists() else {}
    rows, tot_ok, tot = [], 0, 0
    for t in kept:
        sums = []
        for f in sorted(glob.glob(str(art / "s8_oracle" / t / "L*_summary.json"))):
            if since is not None and (Path(f).stat().st_mtime < since or (t, Path(f).name.split("_")[0]) not in cur):
                continue
            try:
                sums.append(json.loads(Path(f).read_text()))
            except (OSError, ValueError):
                pass
        ok = sum(1 for s in sums if s.get("ok"))
        tot_ok += ok
        tot += len(sums)
        s9 = rep.get(t, {}) if isinstance(rep.get(t), dict) else {}
        # s8 posture check (bmkgen/posture.py) of the recorded arm joints: layouts whose oracle moves non-human;
        # where s8 could not check (sim host without the URDF / card, older s8), recheck the synced-back run here
        for s in sums:
            if (s.get("posture") or {}).get("source") in (None, "error", "none"):
                s["posture"] = _posture_here(out, t, s) or s.get("posture")
        bad_post = {s.get("layout"): (s.get("posture") or {}).get("text") for s in sums
                    if (s.get("posture") or {}).get("ok") is False}
        rows.append({"task": t, "ok": ok, "layouts": len(sums), "s9_ok": s9.get("ok"),
                     "nulls": {k: v.get("ok") for k, v in (s9.get("null_policies") or {}).items()},
                     "posture_bad": bad_post,
                     "posture_checked": sum(1 for s in sums if (s.get("posture") or {}).get("source") in ("recorded", "reference"))})
    return {"tasks": len(kept), "oracle_ok": tot_ok, "oracle_layouts": tot,
            "tasks_with_success": sum(1 for r in rows if r["ok"] > 0),
            "tasks_all_ok": sum(1 for r in rows if r["layouts"] and r["ok"] == r["layouts"]),
            "s9_ok": sum(1 for r in rows if r["s9_ok"]),
            "posture_bad_layouts": sum(len(r["posture_bad"]) for r in rows),
            "posture_checked_layouts": sum(r["posture_checked"] for r in rows), "rows": rows}


class Accept:
    def __init__(self, a):
        self.a = a
        self.local = str(getattr(a, "host", "") or "") == "local"     # no remote sim host: the local container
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
        self.status.setdefault("t0", time.time())      # s8 summaries written since then are this acceptance's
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

    def mechgate(self):
        """the ring's cheap veto, between the workstation stages and the first second of simulator time.

        s4 and s5 have run, so this sees both the registry (is there a primitive, a predicate, a zone rule,
        knobs and a gate for this family?) and the s5 yield (did it find its layouts, or brute-force them?).
        It refuses only what it is sure of: a judge card that does not exist, or an assumption the cloth
        builder itself contradicts. Everything else is logged and the run goes on -- a false veto costs
        somebody a run they were right to want. --mech-gate off skips it, strict also vetoes brute force."""
        if self.a.mech_gate == "off":
            self.log("mechgate: off")
            return 0
        from . import mechanism as mech
        try:
            g = mech.gate(self.out, want=self._bmk_n() or 3, strict=self.a.mech_gate == "strict")
            mech.write(self.out, g, "gate")
        except Exception as e:  # noqa: BLE001 - a gate that breaks must not stop an acceptance
            self.log(f"mechgate: skipped ({type(e).__name__}: {e})")
            return 0
        for r in g["tasks"]:
            if r["verdict"] != "covered":
                self.log(f"mechgate: {r['task']} {r['verdict']}"
                         + (" (confident)" if r.get("confident") else "")
                         + (f" missing={','.join(r['missing'])}" if r.get("missing") else ""))
                for w in r["why"][:3]:
                    self.log(f"mechgate:   {w}")
        self.log(f"mechgate: {g['verdict']}")
        if g["veto"]:
            self.log("mechgate: stopping before the simulator. Build the family's missing slot, or re-run "
                     "with --mech-gate off if you mean to spend the sim time anyway.")
            return 3
        return 0

    def _keep_on(self) -> bool:
        return bool(getattr(self.a, "keep_passed", True)) and self._bmk_n() > 0

    def _since(self) -> Optional[float]:
        return self.status.get("t0") if self._keep_on() else None

    def _fresh(self) -> Optional[float]:
        """results of THIS acceptance only, whether passed layouts are kept or not. With --no-keep-passed every layout
        reruns, but bmk_pick / summarize read every s8 summary on disk when since is None: 12-14 LIQ-3 ran L0-L2 under
        new (water) physics, L0 failed, and the pick filled the third slot with L3s paste-physics pass of 12-11."""
        return self.status.get("t0")

    def keep(self):
        """layouts that passed before (ledger) are not run again; the batch gets the rest (see the module doc, step k)"""
        if not self._keep_on():
            self.log("keep: off (--no-keep-passed / --bmk-layouts 0): every layout runs")
            return 0
        if self.status["steps"].get("workstation", {}).get("rc") not in (0, None):
            self.log("skipped: the workstation stages failed")
            return 99
        sim_id = (self.status.get("sim_version") or {}).get("id")
        kept = keep_passed(self.out, sim_id, reference_off=Accept._reference_off(self))
        n = self._bmk_n()
        man = _manifest(self.out)
        todo, enough = [], {}
        for t in sorted({e["task_id"] for e in man}):
            have = len(kept.get(t, []))
            if have >= n:
                continue
            enough[t] = n - have
            todo += [[t, e["layout"]] for e in man if e["task_id"] == t and e["layout"] not in kept.get(t, [])]
        from . import plan_check
        bad = plan_check.failed(self.out)
        drop = [x for x in todo if tuple(x) in bad] if bad else []
        if drop:
            todo = [x for x in todo if tuple(x) not in bad]
            self.log("keep: not dispatched, the static geometry checks reject them (plan_check.json): "
                     + ", ".join(f"{t}/{l}" for t, l in drop))
        self.status.update(kept_passed=kept, keep_todo=todo, keep_enough=enough)
        self.save()
        self.log(f"keep: {sum(len(v) for v in kept.values())} layouts passed before and are unchanged ("
                 + "; ".join(f"{t} {','.join(v)}" for t, v in kept.items()) + f"); to run: {len(todo)} layouts of "
                 f"{len(enough)} tasks, enough {enough}")
        return 0

    def _apply_keep(self, y: Path):
        """oracle.pick = the layouts still to run, oracle.enough = passing layouts still missing per task"""
        if not self._keep_on() or "keep_todo" not in self.status:
            return
        import yaml
        p = yaml.safe_load(y.read_text())
        o = p.setdefault("oracle", {})
        todo = self.status["keep_todo"]
        if o.get("pick"):
            todo = [x for x in todo if x in [list(v) for v in o["pick"]]]
        elif o.get("layouts"):
            todo = [x for x in todo if x[1] in o["layouts"]]
        o.pop("layouts", None)
        o["pick"], o["enough"] = todo, self.status["keep_enough"]
        y.write_text("# written by bmkgen.cli accept (keep): layouts to run + oracle.enough\n" +
                     yaml.safe_dump(p, sort_keys=False, allow_unicode=True))

    def sim(self):
        if self._keep_on() and "keep_todo" in self.status and not self.status["keep_todo"]:
            self.log("sim: nothing to run - every task has enough layouts that passed before")
            return 0
        if self.status["steps"].get("workstation", {}).get("rc") not in (0, None):
            self.log("skipped: the workstation stages failed")
            return 99
        if self.status["steps"].get("mechgate", {}).get("rc") not in (0, None):
            self.log("skipped: the mechanism gate refused this project (artifacts/mechanism/gate.md); "
                     "--mech-gate off runs it anyway")
            return 99
        if not (self.out / "artifacts" / "s5_layout" / "kept_tasks.json").exists():
            self.log("skipped: no kept_tasks.json (the batch would run the whole manifest)")
            return 99
        if (self.status.get("regress") or {}).get("stop"):
            self.log(f"skipped: {self.status.get('failed')}")
            return 99
        if self.local:                    # no remote sim host: s7 / s8 / s9 through the project's isaac.cmd, every layout
            y = sim_project(self.project, self.out, local=True, reference=self._ref_arg())
            self._apply_keep(y)
            return self.sh([sys.executable, "-m", "bmkgen.cli", "run", y, "--only", "s7_physics", "s8_oracle", "s9_judge", "--yes"])
        y = sim_project(self.project, self.out, reference=self._ref_arg())
        self._apply_keep(y)
        self._preflight_bg()
        cmd = [sys.executable, REPO / "tools" / "sim_batch.py", "run", y, "--stages", "s7", "s8", "s9",
               "--probe-max", self.a.probe_max, "--probe-continue", self.a.probe_continue,
               "--probe-first" if self.a.probe_first else "--no-probe-first",
               "--probe-parallel" if getattr(self.a, "probe_parallel", True) else "--no-probe-parallel",
               "--s9-early" if getattr(self.a, "s9_early", True) else "--no-s9-early", *self._batch_opts()]
        bd = self.status.get("batch_dir")
        if bd and Path(bd, "progress.json").exists() and not json.loads(Path(bd, "progress.json").read_text()).get("final"):
            cmd += ["--batch-dir", bd]             # resume the unfinished batch of an earlier start
        else:
            bd = str(self.out / BATCH_DIR / time.strftime("%Y%m%d_%H%M%S"))
            cmd += ["--batch-dir", bd]
        self.status["batch_dir"] = bd
        self.save()
        return self.sh(cmd)

    def _bmk_n(self) -> int:
        n = getattr(self.a, "bmk_layouts", None)
        if n is None:
            n = (_load(self.project).get("accept") or {}).get("bmk_layouts", BMK_LAYOUTS)
        return int(n)

    def doctor(self):
        """exec doctor (bmkgen.exec_doctor) on the tasks whose reference solution failed every layout in this
        acceptance: failure evidence -> rule classifier -> rule patches, then LLM patches, each verified in the
        simulator before it is kept (artifacts/repair/oracle_overrides). A fixed task's passing s8 summary is in the
        ledger at select. Project accept.doctor {enabled, rounds, per_round, runs, max_tasks, llm}; --no-doctor."""
        import yaml
        cfg = ((yaml.safe_load(Path(self.project).read_text()) or {}).get("accept") or {}).get("doctor") or {}
        if cfg is False or (isinstance(cfg, dict) and cfg.get("enabled") is False) or not self.a.doctor:
            self.log("skipped: doctor off")
            return 0
        if self.local:
            self.log("skipped: local acceptance (the doctor verifies on a batch host)")
            return 0
        rc = self.status["steps"].get("sim", {}).get("rc")
        if rc not in (0, None):
            self.log(f"skipped: the sim step failed (exit {rc})")
            return 0
        from . import exec_doctor
        res = exec_doctor.doctor_failed(Path(self.project), self.a.host.split(",")[0], min(int(self.a.slots), 2),
                                        cfg if isinstance(cfg, dict) else {}, self._since(), log=self.log)
        self.status["doctor"] = res
        self.save()
        return 0

    def select(self):
        n = self._bmk_n()
        if n <= 0:
            self.log("skipped: --bmk-layouts 0")
            return 0
        rc = self.status["steps"].get("sim", {}).get("rc")
        if rc not in (0, None):
            self.log(f"skipped: the sim step failed (exit {rc})")
            return 99
        since = self._since()
        if since is not None:
            code = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
            led = update_ledger(self.out, since, (self.status.get("sim_version") or {}).get("id"), self.dir.name, code)
            self.log(f"ledger {LEDGER}: {led['added']} passed layouts recorded, {led['removed']} failed ones removed")
        picks = bmk_pick(self.out, n, self._fresh())
        self.status["bmk_pick"] = picks
        self.save()
        short = {t: v for t, v in picks.items() if len(v) < n}
        self.log(f"BMK layouts (first {n} passing per task): " + "; ".join(f"{t} {','.join(v)}" for t, v in picks.items())
                 + (f"; fewer than {n}: {', '.join(short)}" if short else ""))
        if not picks:
            self.log("no task has a passing layout: nothing to judge")
            return 1
        if not s9_needs_pick(self.out, n, since):
            self.log("s9 already ok on passing layouts only: no s9 rerun")
            self._record_s9(picks)
            return 0
        if since is not None and self._s9_reusable(picks):
            self.log("s9: every BMK layout was kept and s9 passed on exactly these layouts before (same sim version): "
                     "no s9 rerun")
            return 0
        import yaml
        p = yaml.safe_load(accept_yaml(self.out).read_text())
        p.setdefault("oracle", {})["pick"] = [[t, lay] for t, v in picks.items() for lay in v]
        p["oracle"].pop("layouts", None)
        y = self.out / "sim_bmk.yaml"
        y.write_text("# written by bmkgen.cli accept (select): sim_accept.yaml + oracle.pick of the BMK layouts\n" +
                     yaml.safe_dump(p, sort_keys=False, allow_unicode=True))
        if self.local:
            return self.sh([sys.executable, "-m", "bmkgen.cli", "run", y, "--only", "s9_judge", "--force", "s9_judge", "--yes"])
        bd = str(self.out / BATCH_DIR / (time.strftime("%Y%m%d_%H%M%S") + "_bmk"))
        self.status["bmk_batch_dir"] = bd
        self.save()
        rc = self.sh([sys.executable, REPO / "tools" / "sim_batch.py", "run", y, "--stages", "s9", "--no-probe-first",
                      "--batch-dir", bd, *self._batch_opts()])
        if rc == 0:
            self._record_s9(picks)
        return rc

    def _record_s9(self, picks: dict):
        """ledger "_s9": per task the layouts s9 passed on (null policies all failed) and the sim version"""
        if self._since() is None:
            return
        rp = self.out / "artifacts" / "s9_judge" / "report.json"
        try:
            rep = json.loads(rp.read_text())
        except (OSError, ValueError):
            return
        led = load_ledger(self.out)
        s9 = led.setdefault("_s9", {})
        sim_id = (self.status.get("sim_version") or {}).get("id")
        for t, v in picks.items():
            r = rep.get(t) if isinstance(rep.get(t), dict) else {}
            if r.get("ok"):
                s9[t] = {"picks": list(v), "sim": sim_id, "accept": self.dir.name, "report": r}
            else:
                s9.pop(t, None)
        p = self.out / "artifacts" / LEDGER
        p.write_text(json.dumps(led, indent=1, ensure_ascii=False))

    def _s9_reusable(self, picks: dict) -> bool:
        """every picked layout was kept from the ledger (none ran now) and s9 passed on exactly these before"""
        kept = self.status.get("kept_passed") or {}
        s9 = load_ledger(self.out).get("_s9") or {}
        sim_id = (self.status.get("sim_version") or {}).get("id")
        for t, v in picks.items():
            if not set(v) <= set(kept.get(t) or []):
                return False
            r = s9.get(t) or {}
            if r.get("picks") != list(v) or r.get("sim") != sim_id:
                return False
        return bool(picks)

    def export(self):
        n = self._bmk_n()
        if n <= 0:
            self.log("skipped: --bmk-layouts 0")
            return 0
        if self.status["steps"].get("select", {}).get("rc") not in (0, None):
            self.log("skipped: the select step failed (s9 on the BMK layouts)")
            return 99
        picks = self.status.get("bmk_pick") or bmk_pick(self.out, n, self._since())
        many = len(task_layouts(self.out)) > 1
        pf = self.dir / "bmk_pick.json"
        pf.write_text(json.dumps(picks, indent=1))
        rc = self.sh([sys.executable, "-m", "bmkgen.cli", "export", self.project, "--max-layouts", n, "--pick", pf,
                      *(["--per-task"] if many else [])])
        rp = self.out / "artifacts" / "s9_judge" / "report.json"
        rep = json.loads(rp.read_text()) if rp.exists() else {}
        lines = [f"BMK export (--max-layouts {n}{', per task' if many else ''}): rc {rc}"]
        for t, v in picks.items():
            ok9 = (rep.get(t) or {}).get("ok") if isinstance(rep.get(t), dict) else None
            lines.append(f"  {t}: {len(v)}/{n} layouts {','.join(v)}  s9 {ok9}"
                         + ("" if len(v) >= n and ok9 else "  NOT DELIVERABLE"))
        with open(self.dir / "summary.txt", "a") as f:
            f.write("\n".join(lines) + "\n")
        self.log("\n".join(lines))
        return rc

    def freeze(self):
        rc = self.status["steps"].get("sim", {}).get("rc")
        if rc not in (0, None):           # s10/s11 on the previous s8 results would look like this acceptance's outcome
            self.status["failed"] = f"sim step exit {rc}: no s10/s11, summary from no new oracle results"
            self.save()
            self.log(f"skipped: the sim step failed (exit {rc}); s10/s11 not run")
            return 99
        picks = self.status.get("bmk_pick")
        n = self._bmk_n() if picks is not None else 0
        if picks is not None and n > 0 and not any(len(v) >= n for v in picks.values()):
            # no deliverable BMK in this round: the variants (s10, 1-10 min) would be regenerated again next round
            self.log(f"freeze: s10 skipped - no task has {n} passing layouts; s11 only")
            return self.sh([sys.executable, "-m", "bmkgen.cli", "run", self.project, "--only", "s11_freeze", "--yes"])
        return self.sh([sys.executable, "-m", "bmkgen.cli", "run", self.project, "--only", "s10_variants", "s11_freeze", "--yes"])

    def summary(self):
        s = summarize(self.out, self._fresh())
        st = {k: v.get("rc") for k, v in self.status["steps"].items()}
        bsum = {}
        if self.status.get("batch_dir") and Path(self.status["batch_dir"], "summary.json").exists():
            bsum = json.loads(Path(self.status["batch_dir"], "summary.json").read_text())
        s.update(steps=st, batch=self.status.get("batch_dir"), batch_timing=bsum.get("timing"),
                 skipped_units=len(bsum.get("skipped") or []), code_snapshot=bsum.get("code_snapshot"))
        sv = {"accept": self.status.get("sim_version"), "previous": self.status.get("prev_sim_version"),
              "batch": bsum.get("sim_version")}
        reg = self.status.get("regress")
        sim_rc = st.get("sim")
        if sim_rc not in (0, None):
            # the s8 / s9 files on disk are from an earlier batch: no oracle numbers in this acceptance's summary
            s = {"failed": True, "reason": self.status.get("failed") or bsum.get("failed") or f"sim step exit {sim_rc}",
                 "batch_log": str(Path(self.status["batch_dir"], "driver.log")) if self.status.get("batch_dir") else None,
                 "steps": st, "batch": self.status.get("batch_dir"), "code_snapshot": bsum.get("code_snapshot"),
                 "sim_version": sv, "regress": reg}
            (self.dir / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
            txt = (f"accept {self.dir.name}  FAILED: {s['reason']}\n"
                   "exit codes: " + ", ".join(f"{k} {v}" for k, v in st.items()) + "\n" + self._version_lines(sv, reg) +
                   f"batch {s['batch']} (log {s['batch_log']}); s10/s11 not run; the s8/s9 results on disk are from an "
                   "earlier batch and are not summarized\n")
            (self.dir / "summary.txt").write_text(txt)
            self.log(txt.strip())
            return 1
        s.update(sim_version=sv, regress=reg)
        (self.dir / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
        code = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        st_txt = subprocess.run([sys.executable, "-m", "bmkgen.cli", "status", self.project], cwd=REPO,
                                capture_output=True, text=True).stdout
        lines = [f"accept {self.dir.name}  code {code}  host {self.a.host} mode {self.a.mode}",
                 "exit codes: " + ", ".join(f"{k} {v}" for k, v in st.items()), st_txt,
                 *(["reference solution: OFF (oracle.reference_solution false) - layouts below passed only the cheap "
                    "checks (s5 reach + collision, s7 settle, s8 offline IK plan, offline null policies per layout)"]
                   if Accept._reference_off(self) else []),
                 f"oracle: {s['oracle_ok']}/{s['oracle_layouts']} layouts succeeded over {s['tasks']} kept tasks "
                 f"({s['skipped_units']} batch units skipped by probe-first / s9 gating)",
                 f"tasks with >=1 success: {s['tasks_with_success']}; all run layouts ok: {s['tasks_all_ok']}; s9 ok: {s['s9_ok']}",
                 self._version_lines(sv, reg).rstrip("\n")]
        lines.append(f"posture (s8 recorded arm joints, bmkgen/posture.py): {s['posture_bad_layouts']} of "
                     f"{s['posture_checked_layouts']} checked layouts NON-HUMAN")
        for r in sorted(s["rows"], key=lambda r: (-r["ok"], r["task"])):
            lines.append(f"  {r['ok']}/{r['layouts']}  {r['task']}  s9 {r['s9_ok']} nulls {r['nulls']}")
            for lay, txt in (r.get("posture_bad") or {}).items():
                lines.append(f"      POSTURE {lay}: {txt}")
        if s.get("batch_timing"):
            lines.append("batch timing: " + json.dumps(s["batch_timing"]))
        (self.dir / "summary.txt").write_text("\n".join(lines) + "\n")
        self.log("\n".join(lines[:6]))
        return 0

    # ------------------------------------------------------------------ genie_sim version + regression probe
    def _ref_arg(self) -> Optional[bool]:
        return getattr(self.a, "reference_solution", None)

    def _reference_off(self) -> bool:
        """oracle.reference_solution off for this acceptance (flag, else the project / its accept section)"""
        from . import episode_plan
        arg = getattr(self.a, "reference_solution", None)
        if arg is not None:
            return not arg
        proj = getattr(self, "project", None)
        if not proj:
            return False
        try:
            p = _load(proj)
        except OSError:                 # no project file (tests with a bare Accept): the default, reference on
            return False
        o = _merge(p.get("oracle") or {}, ((p.get("accept") or {}).get("oracle")) or {})
        return not episode_plan.reference_on(o)

    def _videos_cmd(self):
        """(command, None) for the videos step, or (None, why it is skipped)"""
        if getattr(self.a, "no_videos", False):
            return None, "videos: skipped (--no-videos)"
        if Accept._reference_off(self):
            return None, "videos: none (reference solution off: no oracle episode to replay)"
        args = []
        if not getattr(self.a, "videos_failures", False):
            picks = self.status.get("bmk_pick")
            if self._bmk_n() > 0 and not picks:
                return None, "videos: skipped - no task has a passing layout (--videos-failures renders the failures)"
            if picks:
                pf = self.dir / "bmk_pick.json"
                pf.write_text(json.dumps(picks, indent=1))
                args = ["--pick", pf, "--no-failures", "--per-task", str(self._bmk_n())]   # every BMK layout (bmk_report)
        return [sys.executable, "-m", "bmkgen.cli", "videos", self.project, *args], None

    def _videos_start(self):
        """start the videos right after select: they need only the oracle episodes and the BMK picks, and run on the
        sim host while freeze (s10 1-2 min) / summary / export run here (12-08 PLC-1: videos 3.6 min after freeze 1.6 min)"""
        self._vproc = None
        st = self.status["steps"].get("videos") or {}
        if (st.get("done") and getattr(self.a, "resume", False)) or getattr(self.a, "videos_serial", False):
            return
        if self.status["steps"].get("sim", {}).get("rc") not in (0, None):
            return
        cmd, why = self._videos_cmd()
        if cmd is None:
            return
        self._vlog = self.dir / "videos.log"
        self.log("videos: started in the background ($ " + " ".join(str(c) for c in cmd) + f"), log {self._vlog}")
        self._vproc = subprocess.Popen([str(c) for c in cmd], cwd=REPO, stdout=open(self._vlog, "w"),
                                       stderr=subprocess.STDOUT)

    def mechanism(self):
        """mechanism axis: did this acceptance need a new mechanism, or was it one more instance of a family?

        Runs after summary, on the artifacts the run already wrote: no sim, no LLM, under a second. It also
        appends one ledger row per task, which is the only way to see whether a family is getting cheaper
        (instance N should cost at most a third of instance 1; if it does not, the family was not factored)."""
        from . import mechanism as mech
        try:
            res = mech.audit(self.out, want=self._bmk_n() or 3)
            md = mech.write(self.out, res, "audit")
            t0 = (self.status["steps"].get("recover") or {}).get("started") or ""
            wall = max(0.0, time.time() - (time.mktime(time.strptime(t0, "%Y-%m-%d %H:%M:%S")) if t0 else time.time()))
            for tid, tv in (res.get("tasks") or {}).items():
                mech.record(self.out, tv["card"], tid, wall, accepted=not tv["signals"],
                            project=str(self.project), signals=tv["signals"])
            self.log(f"mechanism: {res['verdict']}")
            for sig in res["signals"]:
                if sig.get("systematic") or sig["signal"] == "family_maturity":
                    self.log(f"mechanism: {sig['task' if 'task' in sig else 'card']} {sig['signal']} "
                             f"slot={sig.get('slot', '-')}: {sig.get('note', '')[:160]}")
            self.log(f"mechanism: {md}")
            return 0
        except Exception as e:  # noqa: BLE001 - a diagnosis must never fail an acceptance
            self.log(f"mechanism: skipped ({type(e).__name__}: {e})")
            return 0

    def videos(self):
        """replay videos of the accepted episodes (bmkgen/videos.py): per task 1 success + every failure, <out>/videos/index.html;
        a failure here does not change the acceptance result (summary is written before)"""
        p = getattr(self, "_vproc", None)
        if p is not None:
            rc = p.wait()
            self.log(f"videos: background run ended (exit {rc}); its log:")
            self.logf.write(self._vlog.read_text(errors="replace"))
            self.logf.flush()
        else:
            cmd, why = self._videos_cmd()
            if cmd is None:
                self.log(why)
                return 0
            rc = self.sh(cmd)
        self._video_line(rc)
        return rc

    def _video_line(self, rc: int):
        """append the video outcome to summary.txt / summary.json: until 12-03 a failed render (devbox host mode) only
        left 'videos: exit 1' in run.log and every accept since 11-30 shipped without videos unnoticed"""
        idx = self.out / "videos" / "index.json"
        try:
            items = json.loads(idx.read_text())
        except (OSError, ValueError):
            items = []
        n = len(items)
        have = sum(1 for it in items if Path(it.get("video", "")).exists())
        if rc == 0 and n == 0:
            line = "videos: none (no oracle episode ran in this acceptance)"
        elif rc == 0 and have == n:
            line = f"videos: {have}/{n} episodes with video -> {self.out / 'videos' / 'index.html'}"
        else:
            line = (f"videos: FAILED (exit {rc}, {have}/{n} episodes with video) - see run.log; "
                    f"rerun: python -m bmkgen.cli videos {self.project}")
        self.log(line)
        try:
            with open(self.dir / "summary.txt", "a") as f:
                f.write(line + "\n")
            sj = self.dir / "summary.json"
            s = json.loads(sj.read_text()) if sj.exists() else {}
            s["videos"] = {"exit": rc, "episodes": n, "with_video": have, "index": str(self.out / "videos" / "index.html")}
            sj.write_text(json.dumps(s, indent=1, ensure_ascii=False))
        except (OSError, ValueError) as e:
            self.log(f"videos: could not update the summary ({e})")

    def report(self):
        """BMK report of this project's packages (bmkgen/bmk_report.py); never changes the acceptance result"""
        rc = self.sh([sys.executable, "-m", "bmkgen.cli", "bmk-report", self.project])
        line = (f"BMK report: {self.out / 'bmk_report' / 'index.html'}" if rc == 0 else
                f"BMK report: FAILED (exit {rc}) - rerun: python -m bmkgen.cli bmk-report {self.project}")
        self.log(line)
        try:
            with open(self.dir / "summary.txt", "a") as f:
                f.write(line + "\n")
        except OSError:
            pass
        return rc

    def version(self):
        from . import sim_version
        raw = _load(self.project)
        info = sim_version.describe(raw, fresh=True)
        self.status["sim_version"] = sim_version.short(info)
        self.status["prev_sim_version"] = self.previous_version()
        self.save()
        prev = self.status["prev_sim_version"]
        self.log(f"sim version {info.get('id')} (genie {str((info.get('genie') or {}).get('commit'))[:12]}"
                 f"{', dirty ' + str(info['genie'].get('dirty_hash')) if (info.get('genie') or {}).get('dirty') else ''}); "
                 f"previous acceptance: {prev['id'] + ' (' + prev['accept'] + ')' if prev else 'none recorded'}")
        return 0 if info.get("id") != "unavailable" else 1

    def previous_version(self):
        """sim version of the newest earlier acceptance that did not fail (a run stopped by the regression probe
        recorded the new version but does not count: the next run probes again)"""
        for f in sorted((self.out / "accept").glob("*/summary.json"), reverse=True):
            if f.parent == self.dir:
                continue
            try:
                s = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if s.get("failed"):
                continue
            v = ((s.get("sim_version") or {}).get("batch") or {}).get("id") or ((s.get("sim_version") or {}).get("accept") or {}).get("id")
            if v:
                return {"id": v, "accept": f.parent.name}
        return None

    def regress(self):
        from . import sim_regress
        mode = getattr(self.a, "regress", "auto")
        raw = _load(self.project)
        rcfg = (raw.get("accept") or {}).get("regress") or {}
        max_drop = float(self.a.regress_max_drop if getattr(self.a, "regress_max_drop", None) is not None
                         else rcfg.get("max_drop", sim_regress.MAX_DROP))
        cur = (self.status.get("sim_version") or {}).get("id")
        prev = self.status.get("prev_sim_version") or {}
        rep = {"mode": mode, "version": cur, "previous": prev.get("id"), "max_drop": max_drop}
        if mode == "off" or (mode == "auto" and (not prev or prev.get("id") == cur)):
            rep["skipped"] = "off" if mode == "off" else ("no earlier version recorded" if not prev else "version unchanged")
            self.status["regress"] = rep
            self.save()
            self.log(f"regression probe skipped: {rep['skipped']}")
            return 0
        if self.status["steps"].get("workstation", {}).get("rc") not in (0, None):
            rep["skipped"] = "the workstation stages failed"
            self.status["regress"] = rep
            self.save()
            return 99
        picks = sim_regress.probe_layouts(self.out)
        rdir = self.dir / "regress"
        n_prev = sim_regress.snapshot_prev(self.out, picks, rdir / "prev")
        self.log(f"regression probe: sim version {prev.get('id')} -> {cur}: {len(picks)} probe layouts ({n_prev} with a "
                 f"previous oracle result)")
        y = sim_project(self.project, self.out, local=self.local, reference=self._ref_arg())
        bd = str(self.out / BATCH_DIR / (time.strftime("%Y%m%d_%H%M%S") + "_regress"))
        if self.local:                    # the probe layouts (BMKGEN_ORACLE pick) in the local container
            cmd = [sys.executable, "-m", "bmkgen.cli", "run", y, "--only", "s7_physics", "s8_oracle", "--yes"]
        else:
            cmd = [sys.executable, REPO / "tools" / "sim_batch.py", "run", y, "--stages", "s7", "s8", "--no-probe-first",
                   "--no-tmax", "--batch-dir", bd, *self._batch_opts()]
        env = dict(os.environ)
        o = json.loads(env.get("BMKGEN_ORACLE") or "{}")
        o["pick"] = picks
        env["BMKGEN_ORACLE"] = json.dumps(o)
        t0 = time.time()
        rep.update(batch=bd, probes=picks)
        rc = self.sh(cmd, env=env)
        rep["batch_rc"] = rc
        bsum = {}
        if Path(bd, "summary.json").exists():
            bsum = json.loads(Path(bd, "summary.json").read_text())
        bid = (bsum.get("sim_version") or {}).get("id") or cur
        c = sim_regress.compare(rdir / "prev", self.out, picks, bid, t_start=t0, max_drop=max_drop)
        rep["compare"] = c
        rep["text"] = sim_regress.text(c)
        if not getattr(self.a, "no_replica_check", False):
            rf = rdir / "replica.json"
            rrc = self.sh([sys.executable, "-m", "bmkgen.cli", "replica-check", self.project, "--n",
                           str(int(rcfg.get("replica_n", 16))), "--out", rf])
            try:
                r = json.loads(rf.read_text())
                rep["replica"] = {k: v for k, v in r.items() if k != "rows"}
            except (OSError, ValueError):
                rep["replica"] = {"error": f"replica-check exit {rrc}, no result"}
        (rdir / "regress.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
        self.status["regress"] = rep
        self.log(rep["text"] + (f"; replica agreement {rep['replica'].get('agree')}/{rep['replica'].get('layouts')}"
                                if (rep.get("replica") or {}).get("layouts") is not None else ""))
        if rc != 0:
            rep["stop"] = True
            self.status["failed"] = f"regression probe batch exit {rc} ({bd})"
        elif c["stop"]:
            rep["stop"] = True
            self.status["failed"] = (f"regression after the sim version change {prev.get('id')} -> {cur}: " + rep["text"])
        self.save()
        return 1 if rep.get("stop") else 0

    def _batch_opts(self) -> list:
        o = ["--slots", self.a.slots, "--host", self.a.host, "--mode", self.a.mode]
        if self.a.gpus:
            o += ["--gpus", self.a.gpus]
        if self.a.slot_ids:
            o += ["--slot-ids", self.a.slot_ids]
        for x in getattr(self.a, "host_gpus", None) or []:
            o += ["--host-gpus", x]
        for x in getattr(self.a, "host_slots", None) or []:
            o += ["--host-slots", x]
        if getattr(self.a, "allow_dirty_genie", False):
            o += ["--allow-dirty-genie"]
        return o

    @staticmethod
    def _version_lines(sv: dict, reg) -> str:
        a, p, b = (sv or {}).get("accept") or {}, (sv or {}).get("previous") or {}, (sv or {}).get("batch") or {}
        ln = (f"sim version {a.get('id')} (genie {a.get('commit')}{' dirty ' + str(a.get('dirty_hash')) if a.get('dirty') else ''}, "
              f"genie digest {a.get('genie_digest')}, robot {a.get('assets_digest')}); previous acceptance "
              f"{(p.get('id') + ' (' + p.get('accept') + ')') if p else 'none'}")
        if b.get("id"):
            hosts = ", ".join(f"{h} {'ok' if v.get('ok') else 'MISMATCH'}" for h, v in (b.get("hosts") or {}).items())
            ln += f"; batch ran {b['id']} on {hosts or '-'}"
        elif b.get("mode") == "shared":
            ln += "; batch ran on the hosts' shared genie_sim copies (unverified)"
        ln += "\n"
        if reg and reg.get("skipped"):
            ln += f"regression probe skipped: {reg['skipped']}\n"
        elif reg:
            ln += (reg.get("text") or "regression probe: no result") + "\n"
            for r in (reg.get("compare") or {}).get("rows") or []:
                ln += f"  {r['task']}/{r['layout']}: prev {r['prev_ok']} -> new {r['new']}\n"
            rp = reg.get("replica") or {}
            if rp.get("layouts") is not None:
                ln += (f"replica agreement (s5 host planner vs genie expand): {rp.get('agree')}/{rp.get('layouts')} "
                       f"({rp.get('agreement')}), replica-ok genie-fail {len(rp.get('host_ok_genie_fail') or [])}, "
                       f"replica-fail genie-ok {len(rp.get('host_fail_genie_ok') or [])}\n")
        return ln

    def _preflight_bg(self) -> None:
        """geometry preflight beside the batch: seconds of work against minutes of simulation, so it is never
        worth deciding in advance whether to run it (12-11). The doctor reads <out>/preflight.json."""
        import subprocess
        import threading

        def work():
            out = {}
            try:
                from .pipeline import Project
                pr = Project.load(self.project)
                caps = [c for c in ((pr.tasks or {}).get("capability") or []) if (c.get("bind") or {}).get("art")]
                by_id = {a_.get("id"): a_.get("path") for a_ in (pr.assets or [])}
                usds, items = [], {}
                for c in caps:                      # only the containers a task opens, and the item it puts away
                    b_ = c["bind"]
                    u = by_id.get(b_["art"])
                    if u and Path(u).exists() and u not in usds:
                        usds.append(u)
                        oa = by_id.get(b_.get("obj"))
                        items[u] = oa
                if usds:
                    cmd = [sys.executable, "-m", "bmkgen.cli", "door-check", "--json", *usds]
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, cwd=str(REPO))
                    out["door"] = json.loads(r.stdout) if r.stdout.strip().startswith("[") else {"stderr": r.stderr[-400:]}
                    for x in out["door"] if isinstance(out["door"], list) else []:
                        if x.get("verdict") == "reject":
                            self.log(f"[preflight] {Path(x['usd']).parent.name}: REJECT - "
                                     f"{(x.get('why') or [''])[0][:170]}")
                for c in caps:                      # the design question: arm, opening angle, sweep, reach
                    r = subprocess.run([sys.executable, "-m", "bmkgen.cli", "layout-check", self.project,
                                        "--task", c["id"], "--json"],
                                       capture_output=True, text=True, timeout=1800, cwd=str(REPO))
                    if not r.stdout.strip().startswith("{"):
                        continue
                    d = json.loads(r.stdout)
                    out.setdefault("layout", {})[c["id"]] = d
                    am = d.get("arm") or {}
                    if am.get("best_stances") is not None:
                        self.log(f"[preflight] {c['id']}: {d.get('verdict')}, best arm {am.get('best')} at "
                                 f"{am.get('best_open_deg')} deg ({am.get('best_stances')} stances); "
                                 f"scan {d.get('stances_by_arm_angle')}")
                    for wmsg in (d.get("why") or [])[:2]:
                        self.log(f"[preflight] {c['id']}: {wmsg[:170]}")
            except Exception as e:  # noqa: BLE001 - a preflight must never stop an acceptance
                self.log(f"[preflight] skipped: {type(e).__name__}: {e}")
            finally:
                if out:
                    Path(self.out, "preflight.json").write_text(json.dumps(out, indent=1, default=str))
        threading.Thread(target=work, daemon=True).start()

    def run(self) -> int:
        (self.dir / "driver.pid").write_text(str(os.getpid()))
        self.log(f"accept {self.project} -> {self.out}  host {self.a.host} mode {self.a.mode} slots {self.a.slots} "
                 f"probe-first {self.a.probe_first}{' (resume)' if self.a.resume else ''}")
        for n in STEPS:
            self.step(n, getattr(self, n))
            if n == "select":
                self._videos_start()
        self.log("done")
        return 0


def add_args(ap):
    ap.add_argument("project")
    ap.add_argument("--no-videos", action="store_true", help="skip the last step (replay videos, bmkgen.cli videos)")
    ap.add_argument("--videos-serial", action="store_true",
                    help="render the videos in their own step after export (default: in the background from select on)")
    ap.add_argument("--videos-failures", action="store_true",
                    help="videos of every layout: 1 success + every failure per task (default: the BMK's layouts only)")
    ap.add_argument("--bmk-layouts", type=int, default=None,
                    help="layouts per BMK: after the batch, s9 again on the first N passing layouts per task, t_max, "
                    "export --max-layouts N (default project accept.bmk_layouts or 5; 0 = off)")
    # 5: 11-28 on the 4-GPU devbox (same CPU load, one GPU each): 3 / 4 / 5 slots -> 28 / 33 / 44 oracle units per GPU-hour,
    # median episode 319 / 364 / 339 s (within 1.15x of 3 slots)
    ap.add_argument("--slots", type=int, default=int(os.environ.get("SLOTS", "5")), help="slots per GPU (default 5)")
    ap.add_argument("--host", default=sitecfg.accept_host(),
                    help="a site sim host or several comma-separated (gpu8 | gpu4 | gpu8,gpu4: one batch queue), or "
                    "local: s7-s9 in the local container, no batch (default: site accept_host, local when the site has no such host)")
    ap.add_argument("--host-gpus", action="append", default=[], metavar="HOST=GPUS", help="sim_batch --host-gpus")
    ap.add_argument("--host-slots", action="append", default=[], metavar="HOST=N", help="sim_batch --host-slots")
    ap.add_argument("--mode", choices=["worker", "container"], default="worker")
    ap.add_argument("--gpus")
    ap.add_argument("--slot-ids")
    ap.add_argument("--probe-first", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--probe-max", type=int, default=3)
    ap.add_argument("--probe-continue", choices=["success", "infra"], default="success")
    ap.add_argument("--probe-parallel", action=argparse.BooleanOptionalAction, default=True,
                    help="sim_batch --probe-parallel: idle workers probe a task's next layouts while its first probe runs")
    ap.add_argument("--s9-early", action=argparse.BooleanOptionalAction, default=True,
                    help="sim_batch --s9-early: s9 null policies start after a task's first oracle success")
    ap.add_argument("--regress", choices=["auto", "always", "off"], default="auto",
                    help="regression probe before the batch: auto = when the sim version differs from the previous "
                    "acceptance's (default), always, off")
    ap.add_argument("--regress-max-drop", type=float, default=None,
                    help="success-rate drop on the probe layouts that stops the acceptance (default accept.regress.max_drop or 0.2)")
    ap.add_argument("--no-replica-check", action="store_true", help="skip the host-replica vs genie expand agreement")
    ap.add_argument("--allow-dirty-genie", action="store_true",
                    help="sim_batch --allow-dirty-genie: ship uncommitted changes of the genie_sim version paths")
    ap.add_argument("--reference-solution", action=argparse.BooleanOptionalAction, default=None,
                    help="every layout gets a full reference-solution (oracle) run (default: the project's "
                         "oracle.reference_solution, true when unset); --no-reference-solution: cheap checks only "
                         "(reach + collision, settle, offline IK plan, null policies per layout), no oracle episode, "
                         "no videos, t_max stays the card's")
    ap.add_argument("--keep-passed", action=argparse.BooleanOptionalAction, default=True,
                    help="do not run layouts again whose reference solution passed in an earlier acceptance and that are "
                    "unchanged (ledger artifacts/accept_passed.json); stop a task once it has --bmk-layouts passing ones")
    ap.add_argument("--mech-gate", choices=["on", "strict", "off"], default="on",
                    help="mechanism gate before the simulator (bmkgen/mechanism.py): on = refuse only what the "
                    "registry is sure of (a card that does not exist, an assumption the asset contradicts), "
                    "strict = also refuse a brute-forced s5, off = skip (default on)")
    ap.add_argument("--doctor", action=argparse.BooleanOptionalAction, default=True,
                    help="exec doctor on tasks that failed every layout: rule + LLM repairs verified in the simulator "
                    "(project accept.doctor; default on)")
    ap.add_argument("--resume", action="store_true", help="continue the newest acceptance of this project")
    ap.add_argument("--detach", action="store_true", help="start detached (setsid nohup) and return")
    ap.add_argument("--stop", action="store_true",
                    help="stop the newest detached acceptance of this project: its whole process group (pipeline and "
                         "s5 / s1b workers) and the remote batch (sim_batch stop); --resume continues it later")


def stop(a) -> int:
    """SIGTERM (then SIGKILL after 20 s) to the process group of the newest detached acceptance, then the batch stop.
    Killing only the accept pid leaves the pipeline's worker processes running as orphans (11-29: 22 s5 workers)."""
    import signal
    a.resume = True
    acc = Accept(a)
    pf = acc.dir / "pid"
    if pf.exists():
        pg = int(pf.read_text().strip())
        try:
            os.killpg(pg, signal.SIGTERM)
            for _ in range(20):
                time.sleep(1)
                os.killpg(pg, 0)
            os.killpg(pg, signal.SIGKILL)
            print(f"process group {pg}: killed after 20 s")
        except ProcessLookupError:
            print(f"process group {pg}: stopped")
    else:
        print(f"{acc.dir}: no pid file (not started with --detach); stop it by its pid")
    if not acc.local:
        r = subprocess.run([sys.executable, str(REPO / "tools/sim_batch.py"), "stop", str(accept_yaml(acc.out))],
                           cwd=REPO)
        print(f"sim_batch stop: exit {r.returncode}")
    acc.log("stopped by accept --stop")
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="bmkgen accept")
    add_args(ap)
    a = ap.parse_args(argv)
    if a.stop:
        return stop(a)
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
        (acc.dir / "pid").write_text(str(p.pid))     # its own session: pgid == pid (accept --stop kills the group)
        print(f"accept started detached: pid {p.pid}\n  log      {log}\n  summary  {acc.dir / 'summary.txt'}\n"
              + ("" if acc.local else f"  batch    python tools/sim_batch.py status {accept_yaml(acc.out)}\n") +
              f"  resume   python -m bmkgen.cli accept {a.project} --resume --detach   (after a reboot / kill)")
        return 0
    return Accept(a).run()
