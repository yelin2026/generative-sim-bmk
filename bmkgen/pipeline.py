"""Project config, run context and the stage pipeline.

A project file (YAML or JSON) names the inputs; every stage reads artifacts of earlier stages from
<out>/artifacts and writes its own. A stage is skipped when
  (a) the project already provides its output (`provided(ctx)` -> True: e.g. a delivered scene_meta.json), or
  (b) the hash of its inputs (upstream artifacts + its own code and the package modules it imports + the values of the rules constants they reference + project section) is unchanged.
So changing one thing reruns exactly what depends on it (report: "one change -> downstream reruns automatically").

Stages that need Isaac Sim declare `needs_isaac = True`; the pipeline runs them through `isaac_cmd`
(e.g. the geniesim4 container) unless it is already running inside Isaac's python.
"""
from __future__ import annotations

import dataclasses as dc
import hashlib
import re
import importlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import provided, robot_presets
from .llm import DEFAULT_MODELS, LLM
from .llm import settings as llm_settings
from .review import Review

PKG = Path(__file__).resolve().parent

# order matters: a stage may only read artifacts of stages listed before it
STAGES = [
    "s0_ingest",       # assets -> normalized USD + physics defaults
    "s3_robot",        # robot capability card + reach maps (before s1: grasps are filtered by the gripper width)
    "s1_annotate",     # category, grasps, stable poses, articulation, container cavity
    "s1b_physics",     # physics parameters: estimate when missing (code + LLM), verify + calibrate in simulation
    "s2_scene",        # scene_meta.json: surfaces, free area, walkable floor, furniture
    "s4_tasks",        # task templates x scene -> task specs + judge cards
    "s5_layout",       # layouts + static checks (reach, clearance, t=0 judge, robustness)
    "s6_build",        # task USDs (pxr only)
    "s7_physics",      # Isaac settle / interpenetration / stability check of every layout USD
    "s8_oracle",       # generic reference solution (plan offline, execute in Isaac, 3x determinism)
    "s9_judge",        # judge self-check: oracle -> success, null policies -> expected failure tags
    "s10_variants",    # per-layout perturbations + physics check + train/eval split
    "s11_freeze",      # manifest (sha256 of every dependency) + HTML report
]


@dc.dataclass
class Project:
    name: str
    out: str                                   # output dir (artifacts, task USDs, report)
    scene: Dict[str, Any]                      # {"usd": ..., "collision_usd": ..., "scene_meta": optional provided json}
    assets: List[Dict[str, Any]]               # [{"id":..., "path":..., "meta": optional provided json/fields}]
    robot: Dict[str, Any]                      # {"id":..., "usd":..., "urdf":..., "card": optional provided json, "mobile": bool}
    tasks: Dict[str, Any] = dc.field(default_factory=dict)       # {"templates": [...], "max_tasks": n, "include": [...]}
    llm: Dict[str, Any] = dc.field(default_factory=lambda: {"enabled": True})
    isaac: Dict[str, Any] = dc.field(default_factory=dict)       # {"cmd": "tools/run_in_isaac.sh", "python": "/isaac-sim/python.sh"}
    external: Dict[str, Any] = dc.field(default_factory=dict)    # {"bmk_repo": evaluate_sim_bmk, "bmk_mirror": its mirror in genie_sim/output, "genie_sim": genie_sim root}
    path_map: List[List[str]] = dc.field(default_factory=list)  # [[host_prefix, container_prefix], ...]; project paths are host paths
    raw: Dict[str, Any] = dc.field(default_factory=dict)

    @classmethod
    def load(cls, path) -> "Project":
        text = Path(path).read_text()
        try:
            import yaml
            d = yaml.safe_load(text)
        except ImportError:
            d = json.loads(text)
        from . import robot_presets, sitecfg
        d["robot"] = robot_presets.expand(d.get("robot"))    # robot.preset g2 (default) / a plugin's (g1, r1pro, ...) filled in
        d = sitecfg.expand_project(d)    # {genie_sim} {assets_root} {bmk_repo} {bmk_mirror} {home} + path_map / external defaults
        from . import robot_api
        plug = robot_api.plugin_for(d.get("robot"))    # None for the core robots (G2 default, G1, own URDF)
        if plug is not None:     # robot plugin (robots/<repo>): hand presets fill robot_cfg / usd / urdf / card, forces
            d = plug.finalize_project(d)
        base = Path(path).resolve().parent
        d.setdefault("out", str(base / "out" / d["name"]))   # project paths stay host paths; Ctx.local() maps them
        fields = {f.name for f in dc.fields(cls)}
        p = cls(**{k: v for k, v in d.items() if k in fields})
        p.raw = d
        return p


def to_local(path: str, path_map: List[List[str]]) -> str:
    """project paths are written as host paths; inside the Isaac container translate them with path_map.
    BMKGEN_GENIE_ROOT (a sim host without containers, 4-GPU devbox: the batch's genie_sim version dir, see
    bmkgen/sim_version.py) replaces the /workspace prefix, which there is a symlink to the shared genie_sim copy."""
    if not path or not _in_isaac():
        return path
    for host, ctr in path_map:
        if str(path).startswith(host):
            return genie_path(ctr + str(path)[len(host):])
    return genie_path(path)


def genie_path(path: str) -> str:
    """/workspace/... -> $BMKGEN_GENIE_ROOT/... when set (the genie_sim version dir of a host-mode batch)"""
    root = os.environ.get("BMKGEN_GENIE_ROOT", "").rstrip("/")
    p = str(path)
    if root and root != "/workspace" and (p == "/workspace" or p.startswith("/workspace/")):
        return root + p[len("/workspace"):]
    return path


def to_container(path: str, path_map: List[List[str]]) -> str:
    """host path -> the same file as the container sees it (for USD references and genie_sim configs)"""
    for host, ctr in path_map:
        if str(path).startswith(host):
            return ctr + str(path)[len(host):]
    return path


# Task families whose BMKs are routinely rescued by the agents (bmkgen/s5_doctor.py on a task s5 cannot lay out,
# bmkgen/exec_doctor.py on a reference solution the simulator fails). A cloth, a liquid or a hinge gives a narrow,
# coupled feasible set -- the cloth and its container share one shallow strip, a pour couples tilt to spill, a hinge
# couples the stance to the swept door -- and the knobs that open it are not the ones a default guesses right. Both
# doctors are LLM-driven, so a project of these families with the LLM off has no repair path at all, and 12-11 found
# 39 of 190 projects carrying `llm: {enabled: false}` as boilerplate, liquid and hinge ones among them.
LLM_FAMILIES = {
    "deformable": lambda caps, tmpl: any(c.startswith("dfm_") for c in caps),
    "liquid": lambda caps, tmpl: "pour" in tmpl or any(c.startswith("liq_") for c in caps),
    "articulated": lambda caps, tmpl: bool({"open_articulated", "open_then_pick"} & tmpl)
    or any(c.startswith("art_") for c in caps),
}


def llm_families(raw: dict) -> list:
    """the families of LLM_FAMILIES this project's tasks fall in"""
    t = (raw or {}).get("tasks") or {}
    tmpl = set(t.get("templates") or [])
    caps = {str((c or {}).get("template") or "") for c in (t.get("capability") or [])}
    return sorted(k for k, f in LLM_FAMILIES.items() if f(caps, tmpl))


class Ctx:
    """what a stage gets: project, paths, llm, review queue, logger, artifact helpers"""

    def __init__(self, project: Project, llm_enabled: Optional[bool] = None):
        self.p = project
        self.local = lambda path: to_local(path, project.path_map)
        self.ctr = lambda path: to_container(path, project.path_map)
        self.out = Path(self.local(project.out))
        self.art = self.out / "artifacts"
        self.art.mkdir(parents=True, exist_ok=True)
        self.logf = open(self.out / "pipeline.log", "a")
        ls = llm_settings(project.llm)          # env > project llm > site llm > backend default (bmkgen/llm.py)
        en = ls.get("enabled", True) if llm_enabled is None else llm_enabled
        fam = llm_families(project.raw) if (llm_enabled is None and not en) else []
        if fam:            # only the project file said off, and only these families: --llm off still wins
            en = True
        self.llm = LLM(self.out / "llm_cache", enabled=en, model=ls["model"], effort=ls.get("effort", "high"),
                       backend=ls["backend"], oauth_token_file=ls.get("oauth_token_file", ""),
                       fallback_models=ls["fallback_models"], gcp=project.llm.get("gcp"), openai=ls.get("openai"),
                       log=self.log,
                       **{k: ls[k] for k in ("max_concurrent", "call_timeout_s", "attempts", "hedge_s", "thinking") if k in ls})
        if fam:
            self.log(f"[llm] on for this project although its file says enabled: false: {', '.join(fam)} tasks need "
                     "the s5 / exec doctors (bmkgen/pipeline.py LLM_FAMILIES). Pass --llm off to force it off.")
        self.review = Review(self.out / "review.json")
        self.state_path = self.out / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self._ensure_provided_card()

    def _ensure_provided_card(self):
        """a project whose robot ships a RobotCard (`robot.provided.card`) writes artifacts/s3_robot/robot_card.json
        only while s3 actually runs: an out dir where s3 was cached, copied or built elsewhere has none, and every
        reader of the card (s1/s4/s5/s6/s8, accept's posture check, tools/posture_stats.py) then dies with
        FileNotFoundError. 12-12 liq1/liq2/liq3 ran whole acceptances with the posture check silently erroring out.
        So: whenever the file is missing and the project provides a card, copy it in."""
        dst = self.art / "s3_robot" / "robot_card.json"
        if dst.exists():
            return
        try:
            from . import provided as _pv
            src = (_pv.robot(self) or {}).get("card")
            if isinstance(src, dict):
                data = dict(src)
            elif src and Path(self.local(src)).is_file():
                data = json.loads(Path(self.local(src)).read_text())
            else:
                return
            if isinstance(data.get("source"), dict):
                data["source"]["card"] = "provided"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(data, indent=1))
            self.log(f"[ctx] robot card copied from the provided card -> {dst}")
        except Exception as e:  # noqa: BLE001 - a convenience, never a reason to fail a run
            self.log(f"[ctx] provided robot card not copied: {type(e).__name__}: {e}")

    def log(self, msg: str):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        self.logf.write(line + "\n")
        self.logf.flush()

    def path(self, *parts) -> Path:
        p = self.art.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def save_state(self):
        self.state_path.write_text(json.dumps(self.state, indent=1))


_NOT_INPUTS = {"pipeline.py", "cli.py", "llm.py", "provided.py", "review.py", "s1b_remote.py", "s5_remote.py",
               "sitecfg.py", "robot_presets.py", "robot_api.py"}   # orchestration / LLM + remote-run transport (answers cached by prompt; remote results = local) + where things are (site), not stage logic
_RULES_REF = re.compile(r"\b(?:rules|RULES)\.([A-Z][A-Z0-9_]*)")
_REL_IMPORT = re.compile(r"^\s*from\s+(\.+)([\w.]*)\s+import\s+([\w, ()]+)", re.M)
_ABS_IMPORT = re.compile(r"^\s*from\s+bmkgen(?:\.([\w.]+))?\s+import\s+([\w, ()]+)", re.M)


def _resolve(base: Path, mod: str) -> Optional[Path]:
    q = base.joinpath(*mod.split(".")) if mod else base
    for c in (q.with_suffix(".py"), q / "__init__.py"):
        if c.is_file():
            return c
    return None


def _code_closure(stage_file: Path, extra: List[str]) -> List[Path]:
    """the stage file + package modules it imports (relative or bmkgen.*), transitively, plus CODE_DEPS.
    rules.py itself is excluded: the constants a stage references are hashed by value (_rules_digest), so editing
    an unrelated rule no longer invalidates every stage (it used to rerun s0..s11 incl. the Isaac stage s1b)."""
    root = PKG.resolve()
    rules_py = (root / "rules.py")
    todo = [stage_file] + [PKG / d for d in extra]
    seen: Dict[Path, None] = {}
    while todo:
        f = Path(todo.pop()).resolve()
        if f in seen or not f.is_file() or f == rules_py or root not in f.parents or (
                f.parent == root and f.name in _NOT_INPUTS):
            continue
        seen[f] = None
        src = f.read_text(errors="ignore")
        for dots, mod, names in _REL_IMPORT.findall(src):
            base = f.parent
            for _ in range(len(dots) - 1):
                base = base.parent
            cands = [mod] if mod else []
            cands += [(mod + "." + n) if mod else n for n in re.split(r"[,()\s]+", names) if n and n != "*"]
            for c in cands:
                r = _resolve(base, c.split(" as ")[0])
                if r:
                    todo.append(r)
        for mod, names in _ABS_IMPORT.findall(src):
            cands = [mod] if mod else []
            cands += [(mod + "." + n) if mod else n for n in re.split(r"[,()\s]+", names) if n and n not in ("*", "as")]
            for c in cands:
                r = _resolve(root, c)
                if r:
                    todo.append(r)
    return sorted(seen, key=str)


def _rules_defaults() -> dict:
    """rules constants as rules.py defines them: stages set some at run time (s5: LAYOUTS_PER_TASK from the project's
    layout.per_task), and a digest of the live values made the next process's key differ (12-05: s5 / s6 / s10 reran
    every acceptance of a project with per_task). The project values are hashed through PROJECT_KEYS instead."""
    global _RULES0
    if _RULES0 is None:
        import importlib.util
        from . import rules
        spec = importlib.util.spec_from_file_location("_bmkgen_rules_pristine", rules.__file__)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _RULES0 = {k: v for k, v in vars(m).items() if k.isupper()}
    return _RULES0


_RULES0 = None


def _rules_digest(files: List[Path]) -> str:
    r0 = _rules_defaults()
    used = sorted({n for f in files for n in _RULES_REF.findall(f.read_text(errors="ignore"))})
    return json.dumps({n: repr(r0.get(n, "<missing>")) for n in used}, sort_keys=True)


RUN_LOCATION_KEYS = ("host", "verify_host", "remote")   # where a stage runs (physics / layout host): results equal


def _hash_section(v):
    """a project section as a stage input: without the keys that only say which machine runs it"""
    return {k: x for k, x in v.items() if k not in RUN_LOCATION_KEYS} if isinstance(v, dict) else v


def _hash_inputs(ctx: Ctx, mod, name: str) -> str:
    h = hashlib.sha256()
    files = _code_closure(Path(mod.__file__), getattr(mod, "CODE_DEPS", []))
    for f in files:                                       # the stage + every package module it imports (transitively)
        h.update(str(f.relative_to(PKG.resolve())).encode())
        h.update(f.read_bytes())
    h.update(_rules_digest(files).encode())                # only the rules constants these files reference, by value
    section = getattr(mod, "PROJECT_KEYS", [])
    h.update(json.dumps({k: _hash_section(ctx.p.raw.get(k)) for k in section}, sort_keys=True, default=str).encode())
    if getattr(mod, "USES_LLM", False):            # an answer with the LLM on differs from the code fallback
        h.update(f"llm={ctx.llm.backend}".encode())
        m = getattr(ctx.llm, "model", "")
        if getattr(ctx.llm, "enabled", False) and m and m != DEFAULT_MODELS.get(ctx.llm.backend, ("",))[0]:
            h.update(f":{m}".encode())     # another model reruns the LLM stages (default model: key unchanged)
    if getattr(mod, "PROVIDED", None):             # information the inputs ship (bmkgen/provided.py); '' = none given
        pd = provided.digest(ctx, mod.PROVIDED)
        if pd:
            h.update(f"provided={pd}".encode())
    if getattr(mod, "SIM_VERSION", False):         # genie_sim / G2 control + robot files (bmkgen/sim_version.py)
        h.update(f"sim={_sim_id(ctx)}".encode())
    pd = _plugin_digest(ctx)                       # robot plugin code (bmkgen/robot_api.py); '' for core robots
    if pd:
        h.update(f"plugin={pd}".encode())
    if getattr(mod, "REPAIR_INPUTS", False):       # per-layout repair overrides (bmkgen/repair.py, exec_doctor.py)
        od = Path(getattr(ctx, "art", "") or "/nonexistent") / "repair" / "oracle_overrides"
        for f in sorted(od.glob("*/*.json")) if od.exists() else []:
            h.update(str(f.relative_to(od)).encode())
            h.update(f.read_bytes())
    for up in STAGES[:STAGES.index(name)]:
        h.update(ctx.state.get(up, {}).get("out_hash", "").encode())
    return h.hexdigest()[:16]


def _plugin_digest(ctx) -> str:
    from . import robot_api
    return robot_api.digest_for(getattr(ctx.p, "robot", None))


def _sim_id(ctx) -> str:
    from . import sim_version
    return sim_version.stage_id(ctx)


PER_LAYOUT = ("s5_layout", "s6_build", "s7_physics", "s8_oracle")    # stages whose outputs are per layout


def reuse_key(ctx, name: str) -> str:
    """per-layout reuse key of a stage (s6 / s7 / s8 skip a layout whose previous result carries the same key plus the
    same layout / plan content): the stage's code closure, rules values and project keys, and the outputs of the
    upstream stages that are not per layout. A repair round that resamples one layout therefore rebuilds and reruns
    that layout only; any code / rules / upstream change still recomputes everything.
    OFF by default (2026-11-27: only unit-tested, not yet exercised by a repair round with s7 / s8): BMKGEN_REUSE=1
    turns it on; off, every key is unique and s6 / s7 / s8 recompute every layout as before."""
    if os.environ.get("BMKGEN_REUSE", "0") in ("0", ""):
        return f"noreuse-{time.time()}"
    mod = importlib.import_module(f"bmkgen.stages.{name}")
    h = hashlib.sha256()
    files = _code_closure(Path(mod.__file__), getattr(mod, "CODE_DEPS", []))
    for f in files:
        h.update(str(f.relative_to(PKG.resolve())).encode())
        h.update(f.read_bytes())
    h.update(_rules_digest(files).encode())
    h.update(json.dumps({k: _hash_section(ctx.p.raw.get(k)) for k in getattr(mod, "PROJECT_KEYS", [])}, sort_keys=True, default=str).encode())
    if getattr(mod, "SIM_VERSION", False):
        h.update(f"sim={_sim_id(ctx)}".encode())
    pd = _plugin_digest(ctx)
    if pd:
        h.update(f"plugin={pd}".encode())
    for up in STAGES[:STAGES.index(name)]:
        if up not in PER_LAYOUT:
            h.update(ctx.state.get(up, {}).get("out_hash", "").encode())
    return h.hexdigest()[:16]


def content_hash(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode() if not isinstance(p, (bytes, str)) else
                 (p if isinstance(p, bytes) else p.encode()))
    return h.hexdigest()[:16]


def _hash_outputs(ctx: Ctx, name: str) -> str:
    h = hashlib.sha256()
    d = ctx.art / name
    if d.exists():
        for f in sorted(d.rglob("*")):
            if f.is_file():
                h.update(str(f.relative_to(d)).encode())
                h.update(f.read_bytes())
    return h.hexdigest()[:16]


def run(project_path: str, only: Optional[List[str]] = None, force: Optional[List[str]] = None,
        llm: Optional[bool] = None, until: Optional[str] = None, yes: bool = False) -> Dict[str, Any]:
    """run the stages in order; verifying stages (s7/s8/s9) may trigger repair rounds that rerun from an earlier stage"""
    from . import repair
    ctx = Ctx(Project.load(project_path), llm_enabled=llm)
    ctx.log(f"=== bmkgen {ctx.p.name} -> {ctx.out} (llm {'on' if ctx.llm.enabled else 'off'})")
    rep_cfg = ctx.p.raw.get("repair", {}) or {}
    max_rounds = int(rep_cfg.get("max_rounds", repair.MAX_ROUNDS)) if rep_cfg.get("enabled", True) else 0
    summary: Dict[str, str] = {}
    start, forced = 0, set(force or [])
    for rnd in range(max_rounds + 1):
        summary, stopped_at = _run_stages(ctx, project_path, start, only, forced, until, yes)
        if rnd == max_rounds or stopped_at == "needs_confirm" or not _verifying_ran(summary):
            break
        fails = [f for st in ("s7_physics", "s8_oracle", "s9_judge") if summary.get(st) in ("ok", "failed")
                 for f in repair.collect(ctx, st)]
        if not fails:
            break
        acts = repair.plan_repairs(ctx, fails, rnd + 1)
        frm = repair.rerun_from(acts)
        ctx.log(f"=== repair round {rnd + 1}: {len(fails)} failures -> " +
                ", ".join(f"{k} {len(v)}" for k, v in acts.items() if v) + (f"; rerun from {frm}" if frm else ""))
        ctx.review.save()
        if not frm:
            break
        start = STAGES.index(frm)
        forced = set(STAGES[start:])      # rerun the affected stage and everything after it
    blocking = ctx.review.open_items(blocking_only=True)
    ctx.log(f"=== done: {summary}; open review items {len(ctx.review.open_items())} (blocking {len(blocking)}); llm calls {ctx.llm.calls} {ctx.llm.stats}")
    return summary


def _verifying_ran(summary) -> bool:
    return any(summary.get(s) in ("ok", "failed") for s in ("s7_physics", "s8_oracle", "s9_judge"))


def run_manifest(ctx) -> dict:
    """pre-launch summary (ASPIRE): what the simulator stages will run and roughly what it costs"""
    kept = []
    kp = ctx.art / "s5_layout" / "kept_tasks.json"
    if kp.exists():
        kept = json.loads(kp.read_text()).get("kept", [])
    from .repair import pending_rejections
    rej = pending_rejections(ctx.art)
    n_lay = sum(1 for t in kept for f in (ctx.art / "s5_layout" / t).glob("L*.json") if f.stem not in rej.get(t, {}))
    o = ctx.p.raw.get("oracle", {}) or {}
    runs = int(o.get("runs", 3))
    nulls = len(ctx.p.raw.get("judge", {}).get("null_policies", ["stand_still", "flail", "declare_done"]))
    var = ctx.p.raw.get("variants", {}) or {}
    eval_eps = 20 * len(kept) if var.get("oracle_eval") else 0
    eps = {"s7_physics": n_lay, "s8_oracle": n_lay * runs, "s9_judge": len(kept) * nulls, "s10_eval_oracle": eval_eps}
    minutes = float(o.get("minutes_per_episode", 25))
    gpus = max(1, int(ctx.p.isaac.get("parallel", 1)))
    m = {"tasks": len(kept), "layouts": n_lay, "episodes": eps, "episodes_total": sum(eps.values()),
         "est_gpu_hours": round(sum(eps.values()) * minutes / 60, 1),
         "est_wall_hours": round(sum(eps.values()) * minutes / 60 / gpus, 1), "parallel_gpus": gpus,
         "llm_backend": ctx.llm.backend, "isaac_cmd": os.environ.get("BMKGEN_ISAAC_CMD") or ctx.p.isaac.get("cmd")}
    m["hash"] = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()[:12]
    (ctx.out / "run_manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
    return m


def _run_stages(ctx, project_path, start, only, forced, until, yes):
    summary, stopped_at = {}, None
    for name in STAGES[start:]:
        if only and name not in only:
            continue
        if (name in robot_presets.SIM_STAGES and robot_presets.level(ctx.p.robot) != "sim"
                and not robot_presets.builds_here(ctx.p.robot, name)):
            why = robot_presets.why_kinematic(ctx.p.robot)
            ctx.review.add("pipeline.kinematic_only", "pipeline", why, blocking=False)
            ctx.log(f"[{name}] skipped: {why}")
            ctx.state[name] = {"status": "skipped_kinematic", "reason": why}
            ctx.save_state()
            ctx.review.save()
            summary[name] = "skipped_kinematic"
            stopped_at = "kinematic_only"
            break
        mod = importlib.import_module(f"bmkgen.stages.{name}")
        t0 = time.time()
        in_hash = _hash_inputs(ctx, mod, name)
        st = ctx.state.get(name, {})
        is_forced = name in forced or "all" in forced
        try:
            if not is_forced and hasattr(mod, "provided") and mod.provided(ctx):
                status = "provided"
            elif not is_forced and st.get("in_hash") == in_hash and st.get("status") in ("ok", "provided"):
                status = "cached"
            else:
                if getattr(mod, "needs_isaac", False) and not _in_isaac():
                    m = run_manifest(ctx)
                    confirmed = yes or not ctx.p.raw.get("confirm_runs", True) or ctx.state.get("_confirmed_manifest") == m["hash"]
                    if not confirmed:
                        ctx.log(f"[{name}] needs confirmation: {m['episodes_total']} episodes, ~{m['est_gpu_hours']} GPU h "
                                f"(~{m['est_wall_hours']} h on {m['parallel_gpus']} GPU) -> see {ctx.out / 'run_manifest.json'}; "
                                f"rerun with --yes to start")
                        summary[name] = "needs_confirm"
                        stopped_at = "needs_confirm"
                        break
                    ctx.state["_confirmed_manifest"] = m["hash"]
                    res = _run_in_isaac(ctx, name, project_path)
                else:
                    res = mod.run(ctx) or {}
                if hasattr(mod, "post_host") and not _in_isaac():
                    # host-side follow-up of a stage whose results came back from Isaac (s9: calibrated t_max ->
                    # cards / manifest / genie StepOut; the isaac side may be another machine whose files do not sync back)
                    try:
                        res["post_host"] = mod.post_host(ctx)
                    except Exception as e:  # noqa: BLE001 - the stage result stands; the follow-up is reported
                        res["post_host_error"] = f"{type(e).__name__}: {e}"[:300]
                        ctx.log(f"[{name}] post_host failed: {res['post_host_error']}")
                status = "ok" if res.get("ok", True) else "failed"
                st = {"status": status, "result": res}
                if getattr(mod, "SIM_VERSION", False):
                    st["sim_version"] = _sim_id(ctx)
            st.update(in_hash=in_hash, out_hash=_hash_outputs(ctx, name), status=status if status != "cached" else st["status"],
                      sec=round(time.time() - t0, 1))
        except Exception as e:  # a stage crash stops the pipeline; the state records why
            st = {"status": "error", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-4000:],
                  "in_hash": in_hash}
            status = "error"
        ctx.state[name] = st
        ctx.save_state()
        ctx.review.save()
        summary[name] = status
        ctx.log(f"[{name}] {status} ({st.get('sec', 0)} s){'  ' + st.get('error', '') if status == 'error' else ''}")
        if status in ("error", "failed"):
            stopped_at = name
            break
        if until and name == until:
            break
    return summary, stopped_at


def _in_isaac() -> bool:
    try:
        import isaacsim  # noqa: F401
        return True
    except ImportError:
        return False


def _run_in_isaac(ctx: Ctx, name: str, project_path: str) -> dict:
    # BMKGEN_ISAAC_CMD overrides the project for one run (e.g. tools/sim_host_run.sh: the cloud GPU host 8-GPU host)
    cmd = os.environ.get("BMKGEN_ISAAC_CMD") or ctx.p.isaac.get("cmd")
    if not cmd:
        raise RuntimeError(f"{name} needs Isaac Sim: set isaac.cmd in the project (see tools/run_in_isaac.sh)")
    # the container sees neither the host repo path nor ~/: hand it a copy of the project inside the out dir
    # (on the shared assets mount), addressed by its container path
    pcopy = ctx.out / "project.used.json"
    pcopy.write_text(json.dumps(ctx.p.raw, ensure_ascii=False, indent=1, default=str))
    full = f"{cmd} -m bmkgen.cli run {ctx.ctr(str(pcopy))} --only {name} --force {name}"
    ctx.log(f"[{name}] -> isaac: {full}")
    t_hop = time.time()
    r = subprocess.run(full, shell=True)
    ctx.review = Review(ctx.review.path)       # keep the items the isaac run added (saved before the hop, so nothing is lost)
    fresh = ctx.state_path.exists() and ctx.state_path.stat().st_mtime >= t_hop - 1
    st = json.loads(ctx.state_path.read_text()).get(name, {}) if fresh else {}
    # the isaac-side cli exits 1 for a stage that ran and reported failed (e.g. an oracle episode failed):
    # keep its result instead of turning it into an error without results
    if r.returncode != 0 and not (st.get("status") == "failed" and "result" in st):
        raise RuntimeError(f"isaac run of {name} exited {r.returncode}")
    return st.get("result", {"ok": st.get("status") == "ok"})
