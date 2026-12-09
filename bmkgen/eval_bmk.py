"""Evaluate a BMK this repository built, in one command: no package path, no MANIFEST to type.

    python -m bmkgen.cli eval projects/P.yaml                       # package -> install -> evaluate_sim_bmk `bmk.sh run`
    python -m bmkgen.cli eval projects/P.yaml --report              # report of the last evaluation run of this project
    python -m bmkgen.cli eval projects/P.yaml --report <run_id>     # ... of that run

What it finds by itself (all from the project file):
  out dir         project `out:` (the site's assets root)
  package         <out>/eval_package/ of the last export (accept exports the passing layouts); none, or --export:
                  exported now with the layouts of the last acceptance (<out>/accept/<newest>/bmk_pick.json) or the
                  passing ones (--max-layouts, default 5)
  evaluate_sim_bmk  external.bmk_repo (the git submodule by default); the package is installed there with its own
                  installer (tools/bmk_package.py), skipped when that exact package is already installed
  MANIFEST        configs/bmkgen/<project name>/manifest.json
  run ids         <out>/eval_runs.json (newest last): --report without an id takes the newest
Options pass through to `bmk.sh run`: --deadline (default now + --hours, 8 h), --filter (task regex), --site
(BMK_SITE), --policy (POLICY), --max-parallel (MAX_PARALLEL). --dry-run prints the commands only.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

RUNS = "eval_runs.json"
INSTALLED = ".installed_sha256"      # in the package dir: sha of BMK_PACKAGE.json + SHA256SUMS when it was installed


def _project(path: str):
    from .pipeline import Project
    p = Project.load(path)
    return p, Path(p.out), Path(p.external.get("bmk_repo") or "")


def _pkg_sha(d: Path) -> str:
    h = hashlib.sha256()
    for n in ("BMK_PACKAGE.json", "SHA256SUMS"):
        f = d / n
        h.update(f.read_bytes() if f.exists() else b"")
    return h.hexdigest()[:16]


def _last_pick(out: Path) -> Optional[Path]:
    acc = sorted((out / "accept").glob("*/bmk_pick.json"), key=lambda f: f.stat().st_mtime)
    return acc[-1] if acc else None


def package(project: str, out: Path, export: bool, max_layouts: int, log=print) -> dict:
    """the package dir info (BMK_PACKAGE.json + dir), exported now when there is none or export=True"""
    from . import export_eval
    d = out / "eval_package"
    if export or not (d / "BMK_PACKAGE.json").exists():
        pf = _last_pick(out)
        pick = json.loads(pf.read_text()) if pf else None
        log(f"[eval] exporting the package ({'layouts of ' + str(pf) if pf else 'passing layouts'}, at most {max_layouts} per task)")
        info = export_eval.build(project, select="passed", max_layouts=max_layouts, pick=pick)
        d = Path(info["dir"])
    info = json.loads((d / "BMK_PACKAGE.json").read_text())
    info["dir"] = str(d)
    return info


def install(project: str, info: dict, force: bool, log=print) -> int:
    from . import export_eval
    d = Path(info["dir"])
    sha = _pkg_sha(d)
    mark = d / INSTALLED
    if not force and mark.exists() and mark.read_text().strip() == sha:
        log(f"[eval] package already installed ({sha})")
        return 0
    rc = export_eval.install_local(project, info, log=log)
    if rc == 0:
        mark.write_text(sha + "\n")
    return rc


def _env(a, manifest: str) -> dict:
    env = dict(os.environ, MANIFEST=manifest)
    for k, v in (("BMK_SITE", a.site), ("POLICY", a.policy), ("MAX_PARALLEL", a.max_parallel)):
        if v:
            env[k] = str(v)
    return env


def run(a) -> int:
    p, out, repo = _project(a.project)
    bmk = repo / "tools" / "bmk.sh"
    if not bmk.exists():
        print(f"[eval] {bmk} missing: external.bmk_repo must be an evaluate_sim_bmk checkout", file=sys.stderr)
        return 2
    manifest = f"configs/bmkgen/{p.name}/manifest.json"
    if a.report is not None:
        rid = a.report or ""
        if not rid:
            runs = json.loads((out / RUNS).read_text()) if (out / RUNS).exists() else []
            if not runs:
                print(f"[eval] no evaluation run recorded in {out / RUNS}: pass a run id", file=sys.stderr)
                return 1
            rid, manifest = runs[-1]["run_id"], runs[-1].get("manifest") or manifest
        cmd = ["bash", str(bmk), "report", p.name, rid]
        print("[eval] " + f"MANIFEST={manifest} " + " ".join(cmd))
        return 0 if a.dry_run else subprocess.run(cmd, cwd=str(repo), env=_env(a, manifest)).returncode
    info = package(a.project, out, a.export, a.max_layouts)
    manifest = info.get("manifest") or manifest           # what the package says it installs
    print(f"[eval] package {info['dir']}: {info.get('tasks', '?')} task(s), {info.get('layouts', info.get('entries', '?'))} layout(s)")
    if not a.no_install:
        if a.dry_run:
            print(f"[eval] would install {info['dir']} into {repo}")
        elif install(a.project, info, a.reinstall):
            print("[eval] install failed", file=sys.stderr)
            return 1
    if not (repo / manifest).exists() and not a.dry_run:
        print(f"[eval] {repo / manifest} missing after the install", file=sys.stderr)
        return 1
    deadline = a.deadline or (_dt.datetime.now() + _dt.timedelta(hours=a.hours)).strftime("%Y-%m-%d %H:%M")
    cmd = ["bash", str(bmk), "run", deadline, a.filter]
    print("[eval] " + f"MANIFEST={manifest} " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    if a.dry_run:
        return 0
    r = subprocess.run(cmd, cwd=str(repo), env=_env(a, manifest), capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    if r.returncode != 0:
        return r.returncode
    rid = (r.stdout.strip().splitlines() or [""])[-1].strip()
    runs = json.loads((out / RUNS).read_text()) if (out / RUNS).exists() else []
    runs.append({"run_id": rid, "started": _dt.datetime.now().isoformat(timespec="seconds"), "manifest": manifest,
                 "package": info["dir"], "deadline": deadline, "filter": a.filter, "site": a.site, "policy": a.policy})
    (out / RUNS).write_text(json.dumps(runs, indent=1, ensure_ascii=False) + "\n")
    print(f"[eval] run {rid} recorded in {out / RUNS}; report: python -m bmkgen.cli eval {a.project} --report")
    return 0


def add_parser(sub) -> None:
    e = sub.add_parser("eval", help="evaluate this project's BMK with evaluate_sim_bmk (package, install, run / report)")
    e.add_argument("project")
    e.add_argument("--report", nargs="?", const="", default=None, metavar="RUN_ID",
                   help="report of RUN_ID (default: the last run of this project) instead of a new run")
    e.add_argument("--export", action="store_true", help="export the package again first")
    e.add_argument("--max-layouts", type=int, default=5)
    e.add_argument("--no-install", action="store_true", help="the package is installed already (or on another machine)")
    e.add_argument("--reinstall", action="store_true")
    e.add_argument("--deadline", help='bmk.sh run deadline "YYYY-mm-dd HH:MM" (default now + --hours)')
    e.add_argument("--hours", type=float, default=8.0)
    e.add_argument("--filter", default=".", help="task regex (bmk.sh run)")
    e.add_argument("--site", help="BMK_SITE for bmk.sh (evaluate_sim_bmk docs/INSTALL.md)")
    e.add_argument("--policy", help="POLICY for bmk.sh (default: its own, Agent2Act + Gemini)")
    e.add_argument("--max-parallel", type=int)
    e.add_argument("--dry-run", action="store_true")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m bmkgen.eval_bmk")
    add_parser(ap.add_subparsers(dest="cmd", required=True))
    sys.exit(run(ap.parse_args()))
