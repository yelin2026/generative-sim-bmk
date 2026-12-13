"""s9_judge: 判定自检（evaluate_sim_bmk bmk 规格 + 在线判定 hook）
Input : judge cards (s4), <out>/contract.yaml + manifest (s6), oracle summaries (s8)
Output: artifacts/s9_judge/tasks/<task_id>.json (per task) and report.json (merge of all task files)  {task_id: {"ok", "validate", "compile", "oracle", "null_policies", "t_max_s",
                                                   "t_max_proposed_s"}}
  `python -m bmk.cli validate <card>` and `compile <card> --contract <out>/contract.yaml` (bmk mirror, container python)
  oracle: every s8 summary of the task ok (hook result.json success, all checkpoints)
  null policies (project oracle.null_policies, default rules.NULL_POLICIES) through the same runner on the first selected
  layout: must not succeed and must carry the expected failure tag (pick family never_grasped, containers not_all_in /
  never_grasped, doors never_touched)
  offline null policies (oracle.offline_nulls, default true): stand_still and declare_done never move anything, so they
  are judged from the s7 hold run of the same layout (stand_still policy, recorded states.jsonl) through the same judge
  (bmkgen/judge_replay.py): the recorded frames, then the last frame held static to the judge's end; declare_done = the
  same frames with the task_done claim from frame 0. Used only when the s7 run passed and its last second is static;
  otherwise (and always for flail) the episode runs in the simulator. Result "source": "offline_s7" | "sim".
  t_max calibration (11-26 batch: oracles 45-96 s of control steps vs a flat 120 s s4 guess): t_max = max successful
  oracle duration (steps_used / control_hz, every s8 run of the task) x T_MAX_FACTOR, rounded up to T_MAX_ROUND_S,
  >= T_MAX_MIN_S; no successful oracle -> the card's s4 guess stays. s9 writes the calibrated card copy
  artifacts/s9_judge/cards/<task_id>.yaml, validates it (bmk.cli validate) and records artifacts/s9_judge/t_max.json;
  apply_t_max() (host side, run by the pipeline after s9, or `bmkgen.cli tmax <project>`) writes the validated t_max into
  the s4 card the manifest points at, manifest_g2m.json t_max_steps and each layout's genie problems.json final StepOut.
  Null phase first (oracle.s9_phase = "nulls", tools/sim_batch.py unit "N", 2026-11-29): the null policies do not
  depend on the s8 results (they run with the card's current t_max on the first selected layout), so the batch starts
  them as soon as the task has one oracle success and its first layout ran, while the other layouts' s8 still run. That
  run only writes artifacts/s9_judge/nulls/<task_id>.json (target layout, policies, card sha256, sim version, the batch's
  token oracle.s9_nulls_token, results). The final s9 run (all layouts done) reuses those results when every key matches
  and its oracle.s9_nulls_token is the same, otherwise it runs the null policies itself; validate / compile / oracle /
  t_max are always computed there. Without a token (plain pipeline runs) nothing is reused.
  A simulated null episode runs for the CALIBRATED t_max, not the card's s4 guess (oracle.null_tmax_from_oracle,
  default on, null_stepout_scale(): BMK_STEPOUT_SCALE = oracle t_max / card t_max). By the time any null runs
  there is at least one oracle success, so the number apply_t_max will write is already known. 12-13 dt_cloth_in:
  flail ran 7201 steps against a 240 s guess while the card calibrated to 50 s -- 759 s of a 1200 s batch.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

from .. import genie_task, rules, sim_version
from ..schema import *  # noqa: F401,F403
from .s8_oracle import _write_shared, ocfg, run_episode, selected

needs_isaac = True
SIM_VERSION = True                  # the input hash includes the genie_sim / G2 control version (bmkgen/sim_version.py)
PROJECT_KEYS: list = ["oracle", "external"]
CODE_DEPS: list = ["cloth.py", "genie_task.py", "oracle_server.py", "stages/s8_oracle.py", "sim_launch.py", "judge_replay.py", "cap_tasks.py"]
OFFLINE_NULLS = ("stand_still", "declare_done")

EXPECTED = {
    "pick_place": ["never_grasped"], "fetch_from_shelf": ["never_grasped"], "open_then_pick": ["door_not_opened", "never_grasped"],
    "put_in_container": ["not_all_in"], "push_then_load": ["cart_not_at_counter", "not_all_in"],
    "open_articulated": ["never_touched"], "pour": ["never_grasped", "nothing_poured"],
}
from ..cap_tasks import CAP_TEMPLATES as _CAP   # noqa: E402
EXPECTED.update({k: v["null"] for k, v in _CAP.items()})
# bim_cart_push with bind.grip_only is judged by the cart_grip card (GRASP.CART_HANDLE): its nulls end never_gripped
EXPECTED["bim_cart_push"] = list(EXPECTED.get("bim_cart_push", [])) + ["never_gripped"]


def provided(ctx) -> bool:
    return False


def bmk_cli(ctx, *args) -> dict:
    mss = ctx.local(ctx.p.external["bmk_mirror"])
    # bmk cli with the bmkgen predicates registered (bmkgen/bmk_ext.py: fluid_ge / fluid_le ...)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([mss, str(Path(__file__).resolve().parents[2])] + [x for x in [os.environ.get("PYTHONPATH", "")] if x]))  # keep host-mode image site paths (jsonschema)
    r = subprocess.run(["python3", "-m", "bmkgen.bmk_ext", *args], cwd=mss, capture_output=True, text=True, timeout=600, env=env)
    return {"ok": r.returncode == 0, "out": (r.stdout + r.stderr)[-1200:]}


# ----------------------------------------------------------------------------- t_max calibration
_TMAX_RE = None


def _tmax_re():
    global _TMAX_RE
    if _TMAX_RE is None:
        import re
        _TMAX_RE = re.compile(r"^t_max:[ \t]*[0-9.eE+-]+[ \t]*$", re.M)
    return _TMAX_RE


def card_with_t_max(text: str, t_max_s: float) -> str:
    """card yaml text with the top-level t_max replaced (the rest of the file byte-identical)"""
    new, n = _tmax_re().subn(f"t_max: {float(t_max_s)}", text, count=1)
    if n != 1:
        raise ValueError("card has no top-level 't_max: <number>' line")
    return new


def card_t_max(text: str):
    m = _tmax_re().search(text)
    return float(m.group(0).split(":", 1)[1]) if m else None


def oracle_t_max(summaries: list, hz: float):
    """(t_max_s, max oracle duration s) from s8 layout summaries; (None, None) without a successful run"""
    durs = [float(r["steps_used"]) / hz for sm in summaries for r in (sm.get("runs") or [])
            if r.get("success") and r.get("steps_used")]
    if not durs:
        return None, None
    m = max(durs)
    t = math.ceil(m * rules.T_MAX_FACTOR / rules.T_MAX_ROUND_S) * rules.T_MAX_ROUND_S
    return float(max(rules.T_MAX_MIN_S, t)), round(m, 1)


def _host_path(ctx, path: str) -> str:
    """a manifest / genie path as this process sees it (container prefix <-> host prefix via path_map)"""
    import os
    for cand in (ctx.local(path), path):
        if os.path.exists(cand):
            return cand
    for h, c in ctx.p.path_map:
        if path.startswith(c) and os.path.exists(h + path[len(c):]):
            return h + path[len(c):]
    return ctx.local(path)


def apply_t_max(ctx) -> dict:
    """write the validated calibrated t_max (artifacts/s9_judge/t_max.json) into the s4 card, the manifest and the genie
    problems.json StepOut of every layout of the task; idempotent. Returns {task_id: t_max_s applied}"""
    f = ctx.art / "s9_judge" / "t_max.json"
    if not f.exists():
        return {}
    cal = json.loads(f.read_text())
    man = genie_task.load_manifest(ctx)
    done = {}
    for tid, c in cal.items():
        if not c.get("validated") or c.get("t_max_s") is None:
            continue
        es = [e for e in man if e["task_id"] == tid]
        if not es:
            continue
        card = Path(_host_path(ctx, es[0]["spec"]))
        txt = card.read_text()
        if card_t_max(txt) != float(c["t_max_s"]):
            card.write_text(card_with_t_max(txt, c["t_max_s"]))
        for e in es:
            steps = int(round(float(c["t_max_s"]) * float(e.get("control_hz", 30.0))))
            e["t_max_steps"] = steps
            for g in e.get("files") or []:
                if g.endswith("/problems.json"):
                    pp = Path(_host_path(ctx, g))
                    if not pp.exists():
                        continue
                    pj = json.loads(pp.read_text())
                    for prob in pj.values():
                        for act in prob.get("Acts") or []:
                            al = act.get("ActionList") or []
                            if al and isinstance(al[-1], dict) and "StepOut" in al[-1]:
                                al[-1]["StepOut"] = steps       # the final StepOut = t_max x hz (the card ends it)
                    pp.write_text(json.dumps(pj, indent=2))
        done[tid] = float(c["t_max_s"])
    if done:
        (ctx.out / "manifest_g2m.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
        ctx.log(f"[s9] t_max applied to {len(done)} cards: " + ", ".join(f"{k.split('__', 1)[-1][:40]} {v:.0f} s" for k, v in done.items()))
    return done


post_host = apply_t_max        # pipeline: run on the host after the stage (also after an isaac hop)


def null_ok(template: str, r: dict, policy: str = "") -> bool:
    if policy == "declare_done":                    # cards declare task_done (s4.CLAIM_ANSWER): a claim at t0 is false
        return (not r.get("success")) and r.get("end_reason") == "false_claim"
    tags = set(r.get("failure_tags") or [])
    return (not r.get("success")) and r.get("end_reason") not in ("plan_error", "no_result") and \
        any(t in tags for t in EXPECTED.get(template, ["never_grasped"]))


def offline_null(ctx, e: dict, policy: str):
    """judge a null policy from the layout's s7 hold-run frames (judge_replay.null_from_states); None when the s7 run
    is missing (another machine), failed or not static at its end -> run the episode instead"""
    import glob
    from .. import judge_replay as JR
    f = ctx.art / "s7_physics" / e["task_id"] / f"{e['layout']}.json"
    if policy not in OFFLINE_NULLS or not f.exists():
        return None
    rep = json.loads(f.read_text())
    st = sorted(glob.glob(str(Path(ctx.local(rep.get("run_dir") or "/nonexistent")) / "hook" / "*" / "states.jsonl")))
    if rep.get("states"):              # s7 in one process with s8 (bmkgen/episode_plan.py): the hold episode's own file
        st = [p for p in [ctx.local(rep["states"])] if Path(p).exists()]
    if not rep.get("ok") or not st:
        return None
    frames = JR.load_states(st[-1])
    if not JR.is_static(frames):
        return None
    meta = Path(st[-1]).with_name("meta.json")
    hz = (json.loads(meta.read_text()).get("control_hz") if meta.exists() else None) or float(e.get("control_hz", 30.0))
    JR.bmk_path(ctx.local(ctx.p.external["bmk_mirror"]))
    r = JR.null_from_states(frames, policy, ctx.local(e["spec"]), e["bindings"], ctx.local(e["contract"]), hz)
    return {"success": bool(r.get("success")), "end_reason": r.get("end_reason"), "failure_tags": r.get("failure_tags") or [],
            "steps_used": r.get("steps_used"), "run_dir": rep.get("run_dir"), "source": "offline_s7",
            "frames": r.get("_offline")}


def _nulls_key(ctx, tid: str, target: dict, nulls: list, cfg: dict, card: str) -> dict:
    """what a null-phase result was computed from (all must match for the final s9 run to reuse it). The policy list
    is part of it only as a record: the final run reuses the policies the file holds, one by one, and computes the
    rest - an early null phase runs the policies that need the simulator before the layout's s7 frames exist, and
    leaves the offline ones (OFFLINE_NULLS) to the final run (12-11: the flail episode alone was 12 of 43 min)"""
    try:
        sha = hashlib.sha256(Path(card).read_bytes()).hexdigest()[:16]
    except OSError:
        sha = None
    return {"task_id": tid, "target": target["layout"], "policies": list(nulls), "offline_nulls": bool(cfg.get("offline_nulls", True)),
            "card_sha256": sha, "sim_version": sim_version.short(sim_version.describe(ctx.p.raw, ctx.local)),
            "token": cfg.get("s9_nulls_token"), "null_tmax_from_oracle": bool(cfg.get("null_tmax_from_oracle", True))}


def null_stepout_scale(ctx, e0: dict, summaries: list, cfg: dict):
    """StepOut scale for the null episodes, so they run for the t_max this BMK will ship with instead of the s4 guess
    (oracle.null_tmax_from_oracle, default on).

    The null phase already waits for one oracle success (s9_phase = "nulls"), and the final s9 run has every summary,
    so the calibrated t_max -- oracle duration x T_MAX_FACTOR, the same number apply_t_max writes into the card -- is
    known before a null episode starts. It was simply not used: 12-13 dt_cloth_in ran flail for 7201 steps (240 s, the
    s4 guess) and the card calibrated to 50 s, which made that one unit 759 s of a 1200 s batch. The nulls' verdict
    does not depend on the length (null_ok wants a failure tag, not a timeout), so the shorter episode is the honest
    one: a null policy that cannot finish inside the BMK's own limit is what we are checking for."""
    if not cfg.get("null_tmax_from_oracle", True) or not summaries:
        return None
    hz = float(e0.get("control_hz", 30.0))
    t_card = float(e0.get("t_max_steps") or 0) / hz
    prop, _omax = oracle_t_max(summaries, hz)
    if not prop or not t_card or prop >= t_card * 0.95:
        return None
    return round(prop / t_card, 4)


def _task_summaries(ctx, tid: str) -> list:
    """every s8 layout summary of the task that exists on this host (the null phase has at least one)"""
    d = ctx.art / "s8_oracle" / tid
    out = []
    for f in sorted(d.glob("*_summary.json")) if d.exists() else []:
        try:
            out.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            pass
    return out


def _null_results(ctx, e0: dict, target: dict, nulls: list, cfg: dict, scale=None) -> dict:
    nres = {}
    for k, pol in enumerate(nulls):
        r = None
        if cfg.get("offline_nulls", True):
            try:
                r = offline_null(ctx, target, pol)
            except Exception as ex:  # noqa: BLE001 - fall back to the simulator
                ctx.log(f"[s9] offline {pol} failed ({type(ex).__name__}: {ex}), running the episode")
        if r is None:
            env = {"BMK_STEPOUT_SCALE": str(scale)} if scale else None
            if scale:
                hz = float(e0.get("control_hz", 30.0))
                ctx.log(f"[s9] null {pol}: episode capped at the calibrated t_max "
                        f"({round(float(e0.get('t_max_steps') or 0) / hz * scale, 1)} s of "
                        f"{round(float(e0.get('t_max_steps') or 0) / hz, 1)} s, scale {scale})")
            r = {**run_episode(ctx, target, pol, tag=f"null_{pol}", offset=50 + k, extra_env=env), "source": "sim"}
        nres[pol] = {"ok": null_ok(e0["template"], r, pol), "expected_any": EXPECTED.get(e0["template"]),
                     **{x: r.get(x) for x in ("success", "end_reason", "failure_tags", "steps_used", "run_dir", "source")}}
    return nres


def _reuse_nulls(ctx, key: dict):
    """the null phase's results for this key (same token, target, policies, card, sim version), else None"""
    if not key.get("token"):
        return None
    f = ctx.art / "s9_judge" / "nulls" / f"{key['task_id']}.json"
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    k0 = dict(d.get("key") or {})
    pol = k0.pop("policies", None)
    if k0 != {k: v for k, v in key.items() if k != "policies"} or not isinstance(d.get("results"), dict):
        ctx.log(f"[s9] null phase result of {key['task_id']} not reused: key differs ({d.get('key')} vs {key})")
        return None
    return dict(d, results={k: v for k, v in d["results"].items() if k in key["policies"]}, policies=pol)


def _s8_ran(ctx, tid: str, layout: str) -> bool:
    """the layout went past s7 (an s7 failure skips s8, so no summary is expected then)"""
    f = ctx.art / "s7_physics" / tid / f"{layout}.json"
    try:
        return bool(json.loads(f.read_text()).get("ok"))
    except (OSError, ValueError):
        return True     # no s7 result here either: count it as missing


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
    if cfg.get("s9_phase") == "nulls":
        return run_nulls(ctx, by_task, sel, nulls, cfg)
    for tid, es in by_task.items():
        e0 = es[0]
        card = ctx.local(e0["spec"])
        rep = {"card": e0["spec"], "card_id": e0.get("card_id"),
               "sim_version": sim_version.short(sim_version.describe(ctx.p.raw, ctx.local))}
        rep["validate"] = bmk_cli(ctx, "validate", card)
        rep["compile"] = bmk_cli(ctx, "compile", card, "--contract", contract, "--out", str(ctx.path("s9_judge", "compile", tid, "x").parent), "--seeds", "0")
        orc = {}
        for e in es:
            if e not in sel:     # oracle.layouts / oracle.pick: only the selected layouts make up the BMK (as `missing` below)
                continue
            f = ctx.art / "s8_oracle" / tid / f"{e['layout']}_summary.json"
            if f.exists():
                orc[e["layout"]] = json.loads(f.read_text())
        missing = [e["layout"] for e in es if e in sel and e["layout"] not in orc and _s8_ran(ctx, tid, e["layout"])]
        if missing:   # a judged layout's oracle result is not on this host: the verdict would depend on which host ran it
            raise RuntimeError(f"s9 {tid}: s8 summary missing for selected layouts {missing} (results of another host not synced?)")
        rep["oracle"] = {k: {"ok": v["ok"], "duration_s": v.get("duration_s"), "steps": v.get("steps_used"),
                             **({"reference": v["reference"]} if v.get("reference") else {})} for k, v in orc.items()}
        if orc and all(v.get("reference") == "off" for v in orc.values()):
            rep["reference"] = "off"       # oracle.reference_solution off: layouts accepted on the cheap checks (s8)
        oracle_ok = bool(orc) and all(v["ok"] for v in orc.values())
        nres = {}
        target = next((e for e in es if e in sel), None)
        if target is not None:
            prev = _reuse_nulls(ctx, _nulls_key(ctx, tid, target, nulls, cfg, card))
            if prev is not None:
                nres = dict(prev["results"])
                rest = [p for p in nulls if p not in nres]
                rep["null_phase"] = {"reused": sorted(nres), "target": target["layout"], "wall_s": prev.get("wall_s"),
                                     "finished": prev.get("finished"), "here": rest}
                ctx.log(f"[s9] {tid}: null policies from the null phase ({target['layout']}, {prev.get('wall_s')} s): "
                        f"{', '.join(sorted(nres)) or 'none'}" + (f"; here: {', '.join(rest)}" if rest else ""))
                if rest:
                    nres.update(_null_results(ctx, e0, target, rest, cfg))
            else:
                nres = _null_results(ctx, e0, target, nulls, cfg,
                                     null_stepout_scale(ctx, e0, list(orc.values()), cfg))
        rep["null_policies"] = nres
        hz = float(e0.get("control_hz", 30.0))
        t_card = round(e0["t_max_steps"] / hz, 1)
        rep["t_max_s"] = t_card
        prop, omax = oracle_t_max(list(orc.values()), hz)
        cal = {"t_max_s": None, "source": "s4_guess" + (" (reference solution off)" if rep.get("reference") == "off" else ""),
               "card_t_max_s": t_card, "oracle_max_s": omax}
        if prop is not None:
            rep["t_max_proposed_s"] = prop
            try:
                txt = Path(card).read_text()
                if card_t_max(txt) is not None:
                    cal["card_t_max_s"] = card_t_max(txt)
                cp = ctx.path("s9_judge", "cards", f"{tid}.yaml")
                cp.write_text(card_with_t_max(txt, prop))
                v = bmk_cli(ctx, "validate", str(cp))
                cal.update(t_max_s=prop, source=f"oracle {omax} s x {rules.T_MAX_FACTOR}", validated=v["ok"],
                           validate_out=v["out"][-300:], card=str(cp))
            except (OSError, ValueError) as ex:
                cal.update(error=f"{type(ex).__name__}: {ex}"[:200])
        rep["t_max_calibration"] = cal
        if prop is not None and not cal.get("validated"):
            ctx.review.add(f"s9.t_max.{tid}", "s9_judge", f"calibrated t_max {prop} s not applied: card copy invalid "
                           f"({cal.get('error') or cal.get('validate_out', '')[-160:]})", proposed=prop, source="code")
        rep["ok"] = bool(rep["validate"]["ok"] and rep["compile"]["ok"] and oracle_ok and nres and all(v["ok"] for v in nres.values()))
        report[tid] = rep
        _write_shared(ctx.path("s9_judge", "tasks", f"{tid}.json"), json.dumps(rep, indent=1, ensure_ascii=False))
        if not rep["ok"]:
            ctx.review.add(f"s9.{tid}", "s9_judge", "judge self-check failed: " + json.dumps(
                {"validate": rep["validate"]["ok"], "compile": rep["compile"]["ok"], "oracle": oracle_ok,
                 "null": {k: v["ok"] for k, v in nres.items()}}), source="code", blocking=True)
    # report.json = this run's tasks merged over the per-task files of earlier / concurrent runs (several s9 runs on
    # different GPUs share the out dir); t_max.json = the calibrations of all task files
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
            _write_shared(base / "t_max.json", json.dumps({k: v["t_max_calibration"] for k, v in merged.items()
                                                           if v.get("t_max_calibration")}, indent=1, ensure_ascii=False))
    except OSError as ex:
        ctx.log(f"[s9] report.json merge skipped ({type(ex).__name__}: {ex})")
    return {"ok": bool(report) and all(r["ok"] for r in report.values()), "tasks": {k: v["ok"] for k, v in report.items()}}




def run_nulls(ctx, by_task: dict, sel: list, nulls: list, cfg: dict) -> dict:
    """null phase (oracle.s9_phase = "nulls"): only the null policies of each task's first selected layout ->
    artifacts/s9_judge/nulls/<task_id>.json; no task report, no t_max (the final s9 run does those)"""
    out = {}
    for tid, es in by_task.items():
        target = next((e for e in es if e in sel), None)
        if target is None:
            continue
        t0 = time.time()
        key = _nulls_key(ctx, tid, target, nulls, cfg, ctx.local(es[0]["spec"]))
        nres = _null_results(ctx, es[0], target, nulls, cfg,
                             null_stepout_scale(ctx, es[0], _task_summaries(ctx, tid), cfg))
        d = {"key": key, "results": nres, "wall_s": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        _write_shared(ctx.path("s9_judge", "nulls", f"{tid}.json"), json.dumps(d, indent=1, ensure_ascii=False))
        out[tid] = bool(nres) and all(v["ok"] for v in nres.values())
        ctx.log(f"[s9] null phase {tid} on {target['layout']}: " + ", ".join(f"{k} {'ok' if v['ok'] else 'FAIL'}" for k, v in nres.items()))
    return {"ok": True, "phase": "nulls", "tasks": out}
