"""s7 hold episode + s8 oracle episodes in ONE Isaac process (project oracle.s7_s8_one_process, default true).

A layout unit of the batch (tools/sim_batch.py "L": s7_physics, then s8_oracle) used to start Isaac twice: once for the
s7 hold episode (stand_still policy, short StepOut, no card) and once for the s8 oracle episodes. With this switch s7
runs one genie process (--benchmark.num_episode = 1 + s8's episodes, scene reset in between):
  episode 0      stand_still (oracle_server --policy oracle --episode-policies stand_still,oracle), no card, no
                 snapshots, genie's StepOut / TimeOut limits scaled like BMK_STEPOUT_SCALE in the separate s7 run
                 (sim_launch BMKGEN_EPISODE_ENV: per-episode environment, read by the hook when the episode starts)
  episode 1..    s8's oracle episodes (runs + physics extremes, BMKGEN_PHYS_EPISODES shifted by one), judged as in s8
As soon as episode 0's hook result exists, s7 judges it (same analyze / rate check as the separate run); a layout that
fails s7 stops the process there (the pipeline skips s8 for it, as before). A passing layout's oracle episodes are
written to artifacts/s8_oracle/<task_id>/<layout>_prerun.json; s8 takes that file (consumed: renamed *.used.json) when
its token matches (layout build, plan file, repair overrides, oracle config) instead of starting Isaac again, and builds
its summary exactly as from its own episodes. Anything else (no prerun, token mismatch, plan error) -> s8 runs as before.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

HOLD_SCALE_ENV = "BMKGEN_EP_STEPOUT_SCALE"   # read by sim_launch's StepOut / TimeOut wrapper while an episode runs


def episode_policy(spec: str, n: int, default: str) -> str:
    """policy of the process's n-th episode (0-based) from a comma list; the last entry holds for later episodes"""
    pols = [p.strip() for p in (spec or "").split(",") if p.strip()]
    if not pols:
        return default
    return pols[min(n, len(pols) - 1)]


def enabled(cfg: dict) -> bool:
    """the switch, and the s8 modes it is built on (persistent episodes in one process, no s10 variants as layouts)"""
    return bool(cfg.get("s7_s8_one_process", True)) and bool(cfg.get("persistent", True)) and not cfg.get("variants") \
        and reference_on(cfg)


def reference_on(cfg: dict) -> bool:
    """oracle.reference_solution (default true): every layout gets a full reference-solution run in s8. false / "off":
    s8 runs no oracle episode, a layout passes on the cheap checks only (s5 reach + collision, s7 settle, s8 offline IK
    plan, per-layout offline null policies), see s8_oracle.cheap_summary"""
    v = cfg.get("reference_solution", True)
    return not (v is False or str(v).strip().lower() in ("false", "off", "none", "no", "0"))


def hold_episode_env(scale: float) -> dict:
    """per-episode environment of the s7 hold episode inside the oracle process: no card (judge off), no snapshots,
    genie's limits scaled (what s7's separate run sets with judge=False, BMK_SNAPSHOT=0, BMK_STEPOUT_SCALE)"""
    return {"BMK_SPEC": None, "BMK_BINDINGS": None, "BMK_SNAPSHOT": "0", HOLD_SCALE_ENV: str(scale)}


def shift_phys(phys: dict, by: int) -> dict:
    """BMKGEN_PHYS_EPISODES indices of s8's episodes moved behind `by` leading episodes"""
    return {str(int(k) + by): v for k, v in phys.items()}


def token(ctx, e: dict, cfg: dict) -> str:
    """what s8's episodes depend on besides the code: layout build, plan, repair overrides, oracle config"""
    from .pipeline import content_hash
    pf = Path(ctx.local(e["plan"]))
    ov = ctx.art / "repair" / "oracle_overrides" / e["task_id"] / f"{e['layout']}.json"
    c = {k: v for k, v in cfg.items() if k not in ("pick", "layouts")}
    return content_hash(e.get("build_hash") or "", pf.read_bytes() if pf.exists() else b"",
                        ov.read_bytes() if ov.exists() else b"", json.dumps(c, sort_keys=True, default=str), _code_id())


def _code_id() -> str:
    """s8's code closure (a prerun left by other code is not taken)"""
    import importlib
    from .pipeline import PKG, _code_closure, content_hash
    mod = importlib.import_module("bmkgen.stages.s8_oracle")
    files = _code_closure(Path(mod.__file__), getattr(mod, "CODE_DEPS", []) + ["episode_plan.py"])
    return content_hash(*[str(f.relative_to(PKG.resolve())).encode() + b"\0" + f.read_bytes() for f in files])


def prerun_path(ctx, e: dict) -> Path:
    return ctx.art / "s8_oracle" / e["task_id"] / f"{e['layout']}_prerun.json"


def write_prerun(ctx, e: dict, cfg: dict, data: dict, writer) -> Path:
    p = prerun_path(ctx, e)
    writer(p, json.dumps(dict(data, token=token(ctx, e, cfg), pid=os.getpid()), indent=1, ensure_ascii=False))
    return p


def take_prerun(ctx, e: dict, cfg: dict) -> Optional[dict]:
    """the prerun s7 left for this layout when its token matches (the file is renamed *.used.json either way, so a
    later s8 run never takes it again); None otherwise"""
    p = prerun_path(ctx, e)
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    try:
        os.replace(p, p.with_name(p.name[:-len(".json")] + ".used.json"))
    except OSError:
        return None
    return d if d.get("token") == token(ctx, e, cfg) else None
