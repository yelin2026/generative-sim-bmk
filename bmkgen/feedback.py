"""Outcome feedback from the oracle (s8) to the acceptance batch (RoboGen / GenSim style: simulation outcomes filter
what gets generated and run next, instead of every failed layout only being dropped).

What the data said (583 historical oracle episodes, 11-26..11-30, /data/yelin/feas_logs/fb_hist.jsonl):
  - inside one task, failed and successful layouts do not differ in layout geometry: object position / distance /
    yaw in the stance frame, stance clearance (nearest-neighbour permutation test, p 0.4-0.98). A geometric s5 prior
    (down-weight candidates near failed layouts) has nothing to learn; the IRM sampler already removed the side /
    midline classes found by hand (rules.IRM_MIDLINE_*).
  - outcome is decided by the object asset (approach and grasp are fixed per asset: block 0/11, screwdriver 1/15,
    orange2 1/6 over all projects) and by the goal support (pen -> stool seat, bottle -> stool, cola / orange ->
    side cabinet top: 0/3 each, all failing at `placed`), under a given oracle code version.
So the feedback is a per-task prior from earlier outcomes of the same object asset (failures in grasp / lifted /
carried, any task or project) and of the same goal support in the same scene (failures in placed), recorded with the
oracle code version: a task whose object was never carried, or whose goal support never accepted a placement, in at
least `min_n` earlier layouts of the same code version gets the probe budget `dead_budget` (default 1) instead of
--probe-max. A success of that one probe opens the task as before. Online: finished layouts of other tasks in the
running batch count too (two tasks with the same pen: the first one's failures shorten the second one's probing).

Records: <bmkgen_out>/_feedback/outcomes.jsonl (shared by the projects of a site; project `feedback.db` overrides),
one line per oracle layout result, appended by the batch when it ends (tools/sim_batch.py) and by
`python -m bmkgen.feedback harvest <batch_dir>...` for earlier batches. Code version = hash of the oracle code
(CODE_FILES) + the genie_sim version id: a fix of the oracle starts with no prior (old failures do not close tasks
the fix may have repaired).

Project config (off by default):
  feedback: {enabled: true, min_n: 3, dead_budget: 1, online: true, use_dst: true, db: null}
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
CODE_FILES = ("bmkgen/primitives.py", "bmkgen/oracle_server.py")
DEFAULTS = {"enabled": False, "min_n": 3, "dead_budget": 1, "online": True, "use_dst": True, "db": None}
OBJ_STAGES = ("grasp", "lifted", "carried")       # failures of the object (it was not carried to the goal)
PASSED_OBJ = ("ok", "placed")                     # the object reached the goal (placement may still fail)


def cfg(p: dict) -> dict:
    c = dict(DEFAULTS)
    c.update((p or {}).get("feedback") or {})
    return c


def db_path(out: Path, c: dict) -> Path:
    return Path(c["db"]) if c.get("db") else Path(out).parent / "_feedback" / "outcomes.jsonl"


def code_key(code_dir: Path = REPO, simver: Optional[str] = None) -> str:
    h = hashlib.sha1()
    for f in CODE_FILES:
        try:
            h.update(Path(code_dir, f).read_bytes())
        except OSError:
            h.update(b"-")
    h.update(str(simver or "").encode())
    return h.hexdigest()[:12]


def stage_of(summary: dict) -> str:
    """ok | infra | grasp | lifted | carried | placed | other for one s8 layout summary"""
    if summary.get("ok"):
        return "ok"
    runs = summary.get("runs") or []
    if summary.get("plan_error") or not runs:
        return "infra"
    r = runs[-1]
    tags = r.get("failure_tags") or []
    if r.get("end_reason") is None or "no_result" in tags or r.get("sim_exit") not in (0, None):
        return "infra"
    ff = next((t.split(":", 1)[1] for t in tags if t.startswith("first_fail:")), None)
    return ff if ff in OBJ_STAGES + ("placed",) else "other"


def _jl(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def task_meta(out: Path, p: dict) -> Dict[str, dict]:
    """{task_id: {template, obj (asset key), dst, scene}} from s4 tasks.json + the project's assets (the asset key is
    its path, so the same id in two projects with different files is not mixed)"""
    def akey(path: str) -> str:            # site independent: from objects/ on (expanded or not)
        path = str(path or "")
        return "objects/" + path.split("/objects/", 1)[1] if "/objects/" in path else path.split("/")[-1]
    paths = {a.get("id"): akey(a.get("path")) for a in (p.get("assets") or []) if isinstance(a, dict)}
    scene = str(((p.get("scene") or {}).get("usd")) or p.get("name") or "")
    scene = scene.split("/background/")[-1] if "/background/" in scene else scene
    out_m = {}
    tasks = _jl(Path(out) / "artifacts" / "s4_tasks" / "tasks.json") or []
    if isinstance(tasks, dict):
        tasks = tasks.get("tasks") or list(tasks.values())
    for t in tasks if isinstance(tasks, list) else []:
        if not isinstance(t, dict) or not t.get("task_id"):
            continue
        b = t.get("bindings") or {}
        obj = b.get("obj")
        out_m[t["task_id"]] = {"template": t.get("template"), "obj": paths.get(obj) or obj, "dst": b.get("dst"),
                               "scene": scene}
    return out_m


def meta_from_id(task_id: str, scene: str = "") -> dict:
    """fallback when tasks.json is missing: <template>__<obj>__<src>__<dst>"""
    parts = task_id.split("__")
    return {"template": parts[0], "obj": parts[1] if len(parts) > 1 else None,
            "dst": parts[3] if len(parts) > 3 else None, "scene": scene}


def record(out: Path, project: str, meta: dict, task: str, layout: str, ck: str,
           window: Optional[Tuple[float, float]] = None) -> Optional[dict]:
    """one layout's outcome; window (t0, t1): only a summary written then (harvest: a later batch with other code may
    have overwritten the file)"""
    sp = Path(out) / "artifacts" / "s8_oracle" / task / f"{layout}_summary.json"
    s = _jl(sp)
    if not isinstance(s, dict):
        return None
    if window and not (window[0] - 60 <= sp.stat().st_mtime <= window[1] + 600):
        return None
    lay = _jl(Path(out) / "artifacts" / "s5_layout" / task / f"{layout}.json") or {}
    m = meta.get(task) or meta_from_id(task)
    return {"project": project, "task": task, "layout": layout, "seed": lay.get("seed"), "code": ck,
            "template": m.get("template"), "obj": m.get("obj"), "dst": m.get("dst"), "scene": m.get("scene"),
            "stage": stage_of(s), "ok": bool(s.get("ok")), "t": time.strftime("%F %T")}


def load(db: Path) -> List[dict]:
    """records, the last one per (project, task, layout, seed, code)"""
    keep = {}
    try:
        for line in Path(db).read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            keep[(r.get("project"), r.get("task"), r.get("layout"), r.get("seed"), r.get("code"))] = r
    except OSError:
        pass
    return list(keep.values())


def append(db: Path, recs: Iterable[dict]) -> int:
    recs = [r for r in recs if r]
    if not recs:
        return 0
    db.parent.mkdir(parents=True, exist_ok=True)
    with open(db, "a") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(recs)


def evidence(m: dict, ck: str, recs: Iterable[dict], exclude_task=None) -> dict:
    """object: layouts of the same template + object asset (any project) that got past the infra, and how many
    carried the object to the goal; dst: layouts that reached the goal support of this scene, and how many succeeded"""
    on = op = dn = dk = 0
    for r in recs:
        if exclude_task is not None and (r.get("project"), r.get("task")) == tuple(exclude_task):
            continue                # the task's own layouts in this project: --probe-max handles them
        if r.get("code") != ck or r.get("stage") in ("infra", "other", None):
            continue
        if r.get("template") == m.get("template") and r.get("obj") and r.get("obj") == m.get("obj"):
            on += 1
            op += r["stage"] in PASSED_OBJ
        if (r.get("dst") and r.get("dst") == m.get("dst") and r.get("scene") == m.get("scene")
                and r["stage"] in PASSED_OBJ):
            dn += 1
            dk += r["stage"] == "ok"
    return {"obj_n": on, "obj_carried": op, "dst_n": dn, "dst_ok": dk}


def budget(m: dict, ck: str, recs: Iterable[dict], c: dict, exclude_task=None) -> Tuple[Optional[int], str, dict]:
    """(probe budget or None = the batch's --probe-max, reason, evidence); exclude_task = (project, task_id)"""
    ev = evidence(m, ck, recs, exclude_task)
    n = int(c.get("min_n", 3))
    if ev["obj_n"] >= n and ev["obj_carried"] == 0:
        return int(c.get("dead_budget", 1)), f"feedback: object {m.get('obj')} never carried in {ev['obj_n']} earlier layouts", ev
    if c.get("use_dst", True) and ev["dst_n"] >= n and ev["dst_ok"] == 0:
        return int(c.get("dead_budget", 1)), f"feedback: goal {m.get('dst')} never accepted a placement in {ev['dst_n']} earlier layouts", ev
    return None, "", ev


class BatchFeedback:
    """what tools/sim_batch.py asks: per-task probe budget (history + this batch's other tasks), records at the end"""

    def __init__(self, p: dict, out: Path, code_dir: Path = REPO, simver: Optional[str] = None):
        self.c = cfg(p)
        self.enabled = bool(self.c.get("enabled"))
        self.out = Path(out)
        self.project = str(p.get("name") or self.out.name)
        self.db = db_path(self.out, self.c)
        self.ck = code_key(code_dir, simver)
        self.meta = task_meta(self.out, p) if self.enabled else {}
        self.hist = load(self.db) if self.enabled else []
        self.live: Dict[Tuple[str, str], dict] = {}     # (task, layout) -> record of this batch
        self.used: Dict[str, dict] = {}                 # task -> {budget, reason, evidence} as last applied

    def m(self, task: str) -> dict:
        return self.meta.get(task) or meta_from_id(task, next(iter(self.meta.values()), {}).get("scene", ""))

    def note(self, task: str, layout: str):
        """a finished L unit of this batch (its s8 summary is on disk)"""
        if self.enabled and (task, layout) not in self.live:
            r = record(self.out, self.project, self.meta, task, layout, self.ck)
            if r:
                self.live[(task, layout)] = r

    def probe_max(self, task: str, default: int) -> Tuple[int, str]:
        if not self.enabled:
            return default, ""
        recs = self.hist + (list(self.live.values()) if self.c.get("online", True) else [])
        b, why, ev = budget(self.m(task), self.ck, recs, self.c, exclude_task=(self.project, task))
        if b is None or b >= default:
            self.used.pop(task, None)
            return default, ""
        self.used[task] = {"budget": b, "reason": why, "evidence": ev}
        return b, why

    def flush(self) -> int:
        """append this batch's records to the shared file (once per layout and code version)"""
        if not self.enabled:
            return 0
        have = {(r.get("project"), r.get("task"), r.get("layout"), r.get("seed"), r.get("code")): r.get("stage") for r in load(self.db)}
        new = [r for r in self.live.values() if have.get((r["project"], r["task"], r["layout"], r["seed"], r["code"])) != r["stage"]]
        return append(self.db, new)

    def report(self) -> dict:
        return {"enabled": self.enabled, "code": self.ck, "db": str(self.db), "history_records": len(self.hist),
                "batch_records": len(self.live), "budgets": self.used}


# ----------------------------------------------------------------------------- CLI: harvest earlier batches
def harvest_batch(batch_dir: Path, db: Optional[Path] = None) -> int:
    """records of a finished batch dir (its code snapshot and sim version give the code key)"""
    import yaml
    from . import sitecfg
    bd = Path(batch_dir)
    prog = _jl(bd / "progress.json") or {}
    try:
        p = sitecfg.expand_project(yaml.safe_load(Path(prog["project"]).read_text()))
    except (KeyError, OSError, ValueError):
        return 0
    out = Path(p.get("out") or bd.parents[1])
    if not out.exists():
        out = bd.parents[1]
    simv = (_jl(bd / "sim_version.json") or {}).get("id")
    ck = code_key(bd / "code" if (bd / "code" / "bmkgen").exists() else REPO, simv)
    meta = task_meta(out, p)
    name = str(p.get("name") or out.name)
    st = [u["started"] for u in prog.get("units") or [] if isinstance(u.get("started"), (int, float))]
    t0 = min(st) if st else 0.0
    win = (t0, (bd / "progress.json").stat().st_mtime)
    recs = [record(out, name, meta, u["task"], u["layout"], ck, win) for u in prog.get("units") or []
            if u.get("kind") == "L" and u.get("state") in ("done", "failed")]
    db = Path(db) if db else db_path(out, cfg(p))
    have = {(r.get("project"), r.get("task"), r.get("layout"), r.get("seed"), r.get("code")) for r in load(db)}
    return append(db, [r for r in recs if r and (r["project"], r["task"], r["layout"], r["seed"], r["code"]) not in have])


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m bmkgen.feedback")
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("harvest", help="append the oracle outcomes of finished batch dirs to the feedback records")
    h.add_argument("batch_dirs", nargs="+")
    h.add_argument("--db", default=None)
    s = sub.add_parser("show", help="the probe budgets a project would get now")
    s.add_argument("project")
    s.add_argument("--simver", default=None, help="genie_sim version id (default: the newest batch's sim_version.json "
                   "of any project next to this one)")
    a = ap.parse_args(argv)
    if a.cmd == "harvest":
        for d in a.batch_dirs:
            print(d, harvest_batch(Path(d), a.db), "records")
    else:
        from .pipeline import Project, to_local
        import yaml
        from . import sitecfg
        p = sitecfg.expand_project(yaml.safe_load(Path(a.project).read_text()))
        pr = Project.load(a.project)
        out = Path(to_local(pr.out, pr.path_map))
        p["feedback"] = {**(p.get("feedback") or {}), "enabled": True}
        simv = a.simver
        if not simv:
            vs = sorted([*out.parent.glob("*/batches/*/sim_version.json"), *out.parent.glob("*/p110_batch/*/sim_version.json")], key=lambda f: f.stat().st_mtime)
            simv = (_jl(vs[-1]) or {}).get("id") if vs else None
        fb = BatchFeedback(p, out, REPO, simv)
        for t in sorted(fb.meta):
            b, why = fb.probe_max(t, 3)
            print(f"{b}  {t}  {why}")
        print(json.dumps({k: v for k, v in fb.report().items() if k != "budgets"}))


if __name__ == "__main__":
    sys.exit(main())
