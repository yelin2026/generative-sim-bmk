"""state.json recovery (bmkgen.cli state ...; also run by bmkgen.cli accept before it starts).

    python -m bmkgen.cli state check   P.yaml                 # does state.json parse; which stages are ok / stale
    python -m bmkgen.cli state rebuild P.yaml [stages...]     # state.json does not parse: rebuild it from the artifacts
    python -m bmkgen.cli state adopt   P.yaml [stages...]     # cache-key scheme changed: keep the outputs, store new in_hash

rebuild (formerly tools/rebuild_state.py, removed; 11-27 a sync from a full 8-GPU host disk truncated state.json): for each named stage
  (default s0..s6) in pipeline order whose artifacts exist: status ok, out_hash from the artifacts on disk, in_hash from
  the current code. Stages not named / without artifacts are left out (they will run). The broken file is kept as
  state.json.corrupt_<ts>. Nothing happens when state.json parses.
adopt (formerly tools/rehash_stages.py, removed; dfc5b10 changed the stage cache key from "whole rules.py" to "imported modules + the
  rules constants they use", which made every stored in_hash stale once): for each named stage that last finished
  ok / provided, store the in_hash of the current code, keeping its outputs. Adopting hides real code changes of those
  stages, so `accept` adopts only once per scheme: state.json records "_hash_scheme" (HASH_SCHEME); a state whose
  stages already carry a rehash / rebuild mark counts as migrated.
"""
from __future__ import annotations

import importlib
import json
import time
from pathlib import Path

from . import pipeline as P

HASH_SCHEME = "closure+rules-values/dfc5b10"
UPSTREAM = ["s0_ingest", "s3_robot", "s1_annotate", "s1b_physics", "s2_scene"]        # adopted by accept (no LLM / sim)
WS_STAGES = ["s0_ingest", "s3_robot", "s1_annotate", "s1b_physics", "s2_scene", "s4_tasks", "s5_layout", "s6_build"]


def _out(project) -> Path:
    proj = P.Project.load(project)
    return Path(P.to_local(proj.out, proj.path_map))


def parses(project) -> bool:
    sp = _out(project) / "state.json"
    if not sp.exists():
        return True
    try:
        json.loads(sp.read_text())
        return True
    except ValueError:
        return False


def rebuild(project, names=None, log=print) -> dict:
    names = list(names or WS_STAGES)
    out = _out(project)
    sp = out / "state.json"
    if sp.exists():
        try:
            json.loads(sp.read_text())
            log("state.json parses fine; nothing to do")
            return {}
        except ValueError:
            bad = out / f"state.json.corrupt_{time.strftime('%Y%m%d_%H%M%S')}"
            sp.rename(bad)
            log(f"state.json does not parse: kept as {bad.name}, rebuilding from the artifacts")
    sp.write_text("{}")
    ctx = P.Ctx(P.Project.load(project), llm_enabled=None)
    ctx.state = {"_hash_scheme": HASH_SCHEME}
    done = {}
    for name in P.STAGES:
        if name not in names:
            continue
        if not (ctx.art / name).exists():
            log(f"{name}: no artifacts -> left out (will run)")
            continue
        mod = importlib.import_module(f"bmkgen.stages.{name}")
        st = {"status": "ok", "in_hash": P._hash_inputs(ctx, mod, name), "out_hash": P._hash_outputs(ctx, name),
              "rebuilt": f"bmkgen.cli state rebuild {time.strftime('%Y-%m-%d %H:%M')}"}
        ctx.state[name] = st
        done[name] = st
        log(f"{name}: in {st['in_hash']} out {st['out_hash']}")
    ctx.save_state()
    return done


def migrated(state: dict) -> bool:
    """state.json is on the current cache-key scheme (marked, or stages rehashed / rebuilt under it)"""
    if state.get("_hash_scheme") == HASH_SCHEME:
        return True
    return any(isinstance(v, dict) and (v.get("rehashed") or v.get("rebuilt")) for k, v in state.items() if not k.startswith("_"))


def adopt(project, names=None, log=print, only_if_unmigrated=False) -> dict:
    names = list(names or UPSTREAM)
    ctx = P.Ctx(P.Project.load(project), llm_enabled=None)
    if only_if_unmigrated and migrated(ctx.state):
        if ctx.state.get("_hash_scheme") != HASH_SCHEME:
            ctx.state["_hash_scheme"] = HASH_SCHEME
            ctx.save_state()
        log(f"state.json already on cache-key scheme {HASH_SCHEME}: nothing adopted (changed stages rerun)")
        return {}
    done = {}
    for name in P.STAGES:                      # in pipeline order: a stage's key includes upstream out_hash
        if name not in names:
            continue
        st = ctx.state.get(name) or {}
        if st.get("status") not in ("ok", "provided"):
            log(f"{name}: status {st.get('status')} -> left alone (will rerun)")
            continue
        mod = importlib.import_module(f"bmkgen.stages.{name}")
        new = P._hash_inputs(ctx, mod, name)
        log(f"{name}: in_hash {st.get('in_hash')} -> {new} (outputs kept, out_hash {st.get('out_hash')})")
        st["in_hash"] = new
        st["rehashed"] = f"bmkgen.cli state adopt ({HASH_SCHEME})"
        ctx.state[name] = st
        done[name] = new
    ctx.state["_hash_scheme"] = HASH_SCHEME
    ctx.save_state()
    return done


def check(project, log=print) -> int:
    out = _out(project)
    if not parses(project):
        log(f"{out / 'state.json'}: does NOT parse -> bmkgen.cli state rebuild {project}")
        return 1
    ctx = P.Ctx(P.Project.load(project), llm_enabled=None)
    log(f"state.json parses; cache-key scheme: {ctx.state.get('_hash_scheme') or ('migrated (marks)' if migrated(ctx.state) else 'unmarked')}")
    for name in P.STAGES:
        st = ctx.state.get(name)
        if not st:
            log(f"  {name:14s} -")
            continue
        try:
            cur = P._hash_inputs(ctx, importlib.import_module(f"bmkgen.stages.{name}"), name)
        except Exception as e:  # noqa: BLE001
            cur = f"? ({type(e).__name__})"
        log(f"  {name:14s} {st.get('status', '-'):9s} {'cached' if cur == st.get('in_hash') else 'stale (reruns)'}")
    return 0


def main(argv) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="bmkgen state")
    ap.add_argument("action", choices=["check", "rebuild", "adopt"])
    ap.add_argument("project")
    ap.add_argument("stages", nargs="*")
    a = ap.parse_args(argv)
    if a.action == "check":
        return check(a.project)
    if a.action == "rebuild":
        rebuild(a.project, a.stages or None)
        return 0
    adopt(a.project, a.stages or None)
    return 0
