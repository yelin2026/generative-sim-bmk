"""s9_judge: 判定自检（maxinsights_sim_self bmk 规格 + 在线判定 hook）
Input : judge cards (s4), <out>/contract.yaml + manifest (s6), oracle summaries (s8)
Output: artifacts/s9_judge/tasks/<task_id>.json (per task) and report.json (merge of all task files)  {task_id: {"ok", "validate", "compile", "oracle", "null_policies", "t_max_s",
                                                   "t_max_proposed_s"}}
  `python -m bmk.cli validate <card>` and `compile <card> --contract <out>/contract.yaml` (bmk mirror, container python)
  oracle: every s8 summary of the task ok (hook result.json success, all checkpoints)
  null policies (project oracle.null_policies, default rules.NULL_POLICIES) through the same runner on the first selected
  layout: must not succeed and must carry the expected failure tag (pick family never_grasped, containers not_all_in /
  never_grasped, doors never_touched)
  t_max proposal = oracle duration x T_MAX_FACTOR rounded up to 10 s -> review item when it differs from the card
  (applying it = edit the TaskSpec / card and rerun s6; not done automatically to avoid loops)
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

from .. import genie_task, rules
from ..schema import *  # noqa: F401,F403
from .s8_oracle import _write_shared, ocfg, run_episode, selected

needs_isaac = True
PROJECT_KEYS: list = ["oracle", "external"]
CODE_DEPS: list = ["genie_task.py", "oracle_server.py", "stages/s8_oracle.py"]

EXPECTED = {
    "pick_place": ["never_grasped"], "fetch_from_shelf": ["never_grasped"], "open_then_pick": ["door_not_opened", "never_grasped"],
    "put_in_container": ["not_all_in"], "push_then_load": ["cart_not_at_counter", "not_all_in"],
    "open_articulated": ["never_touched"],
}


def provided(ctx) -> bool:
    return False


def bmk_cli(ctx, *args) -> dict:
    mss = ctx.local(ctx.p.external["bmk_mirror"])
    r = subprocess.run(["python3", "-m", "bmk.cli", *args], cwd=mss, capture_output=True, text=True, timeout=600)
    return {"ok": r.returncode == 0, "out": (r.stdout + r.stderr)[-1200:]}


def null_ok(template: str, r: dict) -> bool:
    tags = set(r.get("failure_tags") or [])
    return (not r.get("success")) and r.get("end_reason") not in ("plan_error", "no_result") and \
        any(t in tags for t in EXPECTED.get(template, ["never_grasped"]))


def run(ctx) -> dict:
    man = genie_task.load_manifest(ctx)
    sel = selected(ctx, man)
    cfg = ocfg(ctx)
    nulls = cfg.get("null_policies", list(rules.NULL_POLICIES))
    contract = ctx.local(str(ctx.out / "contract.yaml"))
    report = {}
    by_task = {}
    for e in man:
        if any(x["task_id"] == e["task_id"] for x in sel):      # only tasks with a selected layout
            by_task.setdefault(e["task_id"], []).append(e)
    for tid, es in by_task.items():
        e0 = es[0]
        card = ctx.local(e0["spec"])
        rep = {"card": e0["spec"], "card_id": e0.get("card_id")}
        rep["validate"] = bmk_cli(ctx, "validate", card)
        rep["compile"] = bmk_cli(ctx, "compile", card, "--contract", contract, "--out", str(ctx.path("s9_judge", "compile", tid, "x").parent), "--seeds", "0")
        orc = {}
        for e in es:
            f = ctx.art / "s8_oracle" / tid / f"{e['layout']}_summary.json"
            if f.exists():
                orc[e["layout"]] = json.loads(f.read_text())
        rep["oracle"] = {k: {"ok": v["ok"], "duration_s": v.get("duration_s"), "steps": v.get("steps_used")} for k, v in orc.items()}
        oracle_ok = bool(orc) and all(v["ok"] for v in orc.values())
        nres = {}
        target = next((e for e in es if e in sel), None)
        if target is not None:
            for k, pol in enumerate(nulls):
                r = run_episode(ctx, target, pol, tag=f"null_{pol}", offset=50 + k)
                nres[pol] = {"ok": null_ok(e0["template"], r), "expected_any": EXPECTED.get(e0["template"]),
                             **{x: r.get(x) for x in ("success", "end_reason", "failure_tags", "steps_used", "run_dir")}}
        rep["null_policies"] = nres
        durs = [v["duration_s"] for v in orc.values() if v.get("ok") and v.get("duration_s")]
        t_card = round(e0["t_max_steps"] / float(e0.get("control_hz", 30.0)), 1)
        rep["t_max_s"] = t_card
        if durs:
            prop = math.ceil(max(durs) * rules.T_MAX_FACTOR / 10.0) * 10
            rep["t_max_proposed_s"] = prop
            if abs(prop - t_card) > 0.5:
                ctx.review.add(f"s9.t_max.{tid}", "s9_judge", f"t_max {t_card} s -> {prop} s (oracle {max(durs)} s x {rules.T_MAX_FACTOR})",
                               proposed=prop, source="code")
        rep["ok"] = bool(rep["validate"]["ok"] and rep["compile"]["ok"] and oracle_ok and nres and all(v["ok"] for v in nres.values()))
        report[tid] = rep
        _write_shared(ctx.path("s9_judge", "tasks", f"{tid}.json"), json.dumps(rep, indent=1, ensure_ascii=False))
        if not rep["ok"]:
            ctx.review.add(f"s9.{tid}", "s9_judge", "judge self-check failed: " + json.dumps(
                {"validate": rep["validate"]["ok"], "compile": rep["compile"]["ok"], "oracle": oracle_ok,
                 "null": {k: v["ok"] for k, v in nres.items()}}), source="code", blocking=True)
    # report.json = this run's tasks merged over the per-task files of earlier / concurrent runs (several s9 runs on
    # different GPUs share the out dir)
    import fcntl
    base = ctx.path("s9_judge", "report.json").parent
    try:
        with open(base / ".report.lock", "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            merged = {}
            for f in sorted((base / "tasks").glob("*.json")):
                try:
                    merged[f.stem] = json.loads(f.read_text())
                except (OSError, ValueError):
                    pass
            merged.update(report)
            _write_shared(base / "report.json", json.dumps(merged, indent=1, ensure_ascii=False))
    except OSError as ex:
        ctx.log(f"[s9] report.json merge skipped ({type(ex).__name__}: {ex})")
    return {"ok": bool(report) and all(r["ok"] for r in report.values()), "tasks": {k: v["ok"] for k, v in report.items()}}


