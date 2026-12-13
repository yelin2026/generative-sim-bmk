"""s8_oracle: 通用参考解（websocket 策略服务 + genie_sim）
Input : <out>/manifest_g2m.json + plans of s6 (skills bound to poses), genie tasks, judge cards, contract
Output: artifacts/s8_oracle/<task_id>/<layout>_plan.json   plan + expanded executor steps summary
        artifacts/s8_oracle/<task_id>/<layout>_summary.json {"ok": all runs succeeded and agree, "runs": [...], "duration_s"}
        <out>/runs/<genie task>/<tag>/  server.log, server_log.jsonl, sim.log, hook/<stamp>/result.json, states.jsonl
  planner : bmkgen.primitives (build_plan in s6, expand here: IK = genie HardIKFKSolver + WaistChain, JOINT_ABS trajectories)
  server  : bmkgen/oracle_server.py (websocket + msgpack, answers genie --infer-host), ground truth from BMK_TARGET_FILE,
            zero wheels / stance hold during arm motion, gripper force 4, large steps per inference
  runner  : <external.bmk_mirror>/tools/bmk_bench.sh <task> with BMK_SPEC / BMK_BINDINGS / BMK_CONTRACT / BMK_CARD_END=1;
            one episode at a time (shared GPU: waits for GPU_FREE_MB), ports oracle.port_base (19400) + offset
  project : oracle: {runs: n (default rules.ORACLE_RUNS), stop_on_fail (default True: the episodes after a failed
            one are skipped, since a layout needs every episode to succeed), layouts: [L0, ...] subset, port_base, timeout_s, gripper_force,
            scene_clearance (default true: oracle_server --scene <scene.usd>, carry pose chosen by clearance along the drive),
            speed-ups (bmkgen/sim_launch.py, all default true): no_render (no camera render products / images),
            overlap_plan (Isaac starts while the server plans), early_stop (judged episodes end once the policy idles in a static scene; the judge is fast-forwarded to
            its own end), abort_on_drop (oracle stops its plan when the grasped object left the hand), abort_on_miss (default
            true: oracle stops its plan when the grip closed on the grasp object with an empty hand and no later grasp
            follows, bmkgen/grasp_miss.py), persistent (the
            `runs` repeats of a layout run back to back in one Isaac process, scene reset in between),
            s7_s8_one_process (default true, bmkgen/episode_plan.py: s7's hold episode is episode 0 of the process that
            runs the layout's oracle episodes; s8 takes them from <layout>_prerun.json instead of starting Isaac again),
            physics_extremes (default true): on the first layout of each task (the probe layout, lowest L index of the
            task in the manifest) two more oracle episodes run with every bound object's mass + friction at the lower
            and at the upper end of its s1b range (sim_launch BMKGEN_PHYS_EPISODES, same Isaac process when
            persistent); recorded as summary["physics_extremes"], a failure is a non-blocking review item and s10
            samples that asset only on the passing side of its nominal values,
            reuse_trajectories (default true, bmkgen/traj_reuse.py): a successful episode stores its grasp branch / carry
            choice as artifacts/s8_oracle/<task_id>/<layout>_traj.json; later episodes and the offline IK check of
            the task's layouts try those first (object-centric transform + the planner's checks), the normal planner
            otherwise; recorded as summary["reuse"]; reuse_self (default true) false leaves out the layout's own entry,
            variants (default false): also the s10 eval variants of manifest_variants.json,
            fast_hook (default true: judge hook reads an object's pose / AABB only when its transforms changed, frames
            unchanged; bmkgen/sim_speed.py BMKGEN_FAST_HOOK), settle_stall_s (default SETTLE_STALL_S sim seconds, null = off:
            genie's free-base settle wait before each inference also ends once nothing has moved for that long,
            sim_speed BMKGEN_SETTLE)
            reference_solution (default true): false / "off" = no oracle episode at all (bmkgen/episode_plan.py
            reference_on); a layout is then accepted on the cheap checks only: s5 reach + collision, s7 settle, the
            offline IK plan of the oracle's own planner (ik_check, forced on) and the offline null policies
            (stand_still / declare_done from the s7 hold frames) of EVERY layout; summary {"ok", "reference": "off",
            "checks": {"ik_plan", "nulls"}, "runs": []}; s9 keeps the card's t_max (no oracle duration to calibrate)
run_episode() is shared with s7 (hold policy) and s9 (null policies). The sim runs through tools/bmkgen_bench.sh
(maxinsights bmk_bench.sh with GENIESIM_PY_CMD = tools/bmkgen_python -> bmkgen/sim_launch.py).
"""
from __future__ import annotations

import glob
import re
import shlex
import json
import os

import socket
import subprocess
import time
from pathlib import Path
from typing import Optional

from .. import episode_plan, genie_task, rules, sim_version, traj_reuse
from ..schema import *  # noqa: F401,F403

needs_isaac = True
SIM_VERSION = True                  # the input hash includes the genie_sim / G2 control version (bmkgen/sim_version.py)
PROJECT_KEYS: list = ["oracle", "external"]
CODE_DEPS: list = ["cloth.py", "primitives.py", "oracle_server.py", "genie_task.py", "sim_launch.py", "sim_speed.py", "judge_replay.py", "traj_reuse.py",
             "grasp_miss.py", "posture.py"]
GPU_FREE_MB = 20000
# genie's free-base settle wait (PiEnv._wait_robot_settled, before every inference): ~40 % of the waits on the G2 never
# converge (arm held off target by contact, chassis parked 0.1-0.2 deg off) and run genie's full 2.0 sim-s timeout,
# 50-60 % of an oracle episode's sim time; end them once nothing moves (bmkgen/sim_speed.py, docs/USAGE.md 1.2)
SETTLE_STALL_S = 0.25
PKG = Path(__file__).resolve().parents[1]


def provided(ctx) -> bool:
    return False


def ocfg(ctx) -> dict:
    """project `oracle:` section, overridden by the env var BMKGEN_ORACLE (JSON) for one-off runs"""
    c = dict(ctx.p.raw.get("oracle") or {})
    c.update(json.loads(os.environ.get("BMKGEN_ORACLE") or "{}"))
    return c


def layout_key(ctx, stage: str, e: dict, with_plan: bool = False) -> str:
    """per-layout reuse key: the stage's pipeline reuse key + the layout's s6 build hash (+ plan file and the repair
    loop's oracle overrides for s8)"""
    from ..pipeline import content_hash, reuse_key
    parts = [reuse_key(ctx, stage), e.get("build_hash") or f"nobuild-{time.time()}"]
    if with_plan:
        pf = Path(ctx.local(e["plan"]))
        parts.append(pf.read_bytes() if pf.exists() else b"")
        ov = ctx.art / "repair" / "oracle_overrides" / e["task_id"] / f"{e['layout']}.json"
        parts.append(ov.read_bytes() if ov.exists() else b"")
    return content_hash(*parts)


def reusable(path: Path, key: str) -> Optional[dict]:
    """the previous per-layout result at path when it carries the same reuse key"""
    try:
        r = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return r if r.get("reuse_key") == key else None


def selected(ctx, man):
    """oracle.layouts: [L0, ...] and/or oracle.pick: [[task_id, layout], ...] restrict the Isaac stages"""
    c = ocfg(ctx)
    lays, pick = c.get("layouts"), c.get("pick")
    if pick:
        return [e for e in man if [e["task_id"], e["layout"]] in [list(x) for x in pick]]
    return [e for e in man if not lays or e["layout"] in lays]


# ----------------------------------------------------------------------------- shared episode runner
def _port_free(p: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("0.0.0.0", p))
            return True
        except OSError:
            return False


def pick_port(ctx, offset: int = 0) -> int:
    base = int(ocfg(ctx).get("port_base", 19400))
    for k in range(100):
        p = base + (offset + k) % 100
        if _port_free(p):
            return p
    raise RuntimeError("no free port in the oracle range")


from ..gpu import gpu_wait  # noqa: E402,F401  (moved; kept importable from here)


def _kill_group(p: subprocess.Popen):
    """stop a sim started with start_new_session (bash -> timeout -> geniesim -> Kit): its whole process group"""
    import signal
    for sig, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 10)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        try:
            p.wait(wait)
            return
        except subprocess.TimeoutExpired:
            pass


def _summ(res_path: Optional[Path]) -> dict:
    if not res_path or not res_path.exists():
        return {"result_json": None, "success": False, "end_reason": "no_result"}
    r = json.loads(res_path.read_text())
    j = r.get("result") or {}
    return {"result_json": str(res_path), "success": bool(j.get("success")), "end_reason": j.get("end_reason"),
            "steps_used": j.get("steps_used"), "t_max_steps": j.get("t_max_steps"), "progress": j.get("progress"),
            "failure_tags": j.get("failure_tags") or [], "step_failure_tags": j.get("step_failure_tags") or [],
            "checkpoints": {c["id"]: c.get("achieved_t") for c in j.get("checkpoints") or []},
            "violations": j.get("violations") or [], "goal_first_t": j.get("goal_first_t"),
            "hook_errors": (r.get("errors") or [])[:5], "control_steps": (r.get("diag") or {}).get("control_steps"),
            "early_stop": r.get("bmkgen_early_stop"), "physics_ticks": (r.get("diag") or {}).get("ticks"),
            "sim_s": round(((r.get("diag") or {}).get("sim_time_last") or 0) - ((r.get("diag") or {}).get("sim_time_first") or 0), 2),
            "episode_wall_s": round(((r.get("diag") or {}).get("wall_end") or 0) - ((r.get("diag") or {}).get("wall_start") or 0), 1)}


def run_posture(ctx, run: Optional[dict], plan: dict) -> Optional[dict]:
    """bmkgen/posture.check_run on the first oracle episode (recorded arm joints of server_log.jsonl, else
    steps.json). Paths through ctx.local (s8 runs on the sim host). Never fails s8: errors -> ok None"""
    from .. import posture as PO
    if not run or not run.get("run_dir"):
        return None
    try:
        card = json.loads(Path(ctx.local(str(ctx.art / "s3_robot" / "robot_card.json"))).read_text())
        return PO.check_run(Path(ctx.local(run["run_dir"])), plan, card)
    except Exception as ex:  # noqa: BLE001 - a report, never a reason to fail s8
        return {"ok": None, "source": "error", "text": f"posture check failed: {type(ex).__name__}: {ex}"[:300]}


def run_episode(ctx, e: dict, policy: str = "oracle", tag: str = "", judge: bool = True, extra_env: Optional[dict] = None,
                timeout_s: Optional[float] = None, offset: int = 0) -> dict:
    """one genie_sim episode of manifest entry e with a policy of bmkgen/oracle_server.py; returns the run summary"""
    return run_episodes(ctx, e, policy, [tag], judge, extra_env, timeout_s, offset)[0]


def run_episodes(ctx, e: dict, policy: str = "oracle", tags: Optional[list] = None, judge: bool = True,
                 extra_env: Optional[dict] = None, timeout_s: Optional[float] = None, offset: int = 0,
                 episode_policies: Optional[list] = None, episode_env: Optional[dict] = None, watch=None) -> list:
    """len(tags) episodes of manifest entry e in ONE Isaac process (genie --benchmark.num_episode; the scene is reset
    between episodes, the policy server resets on the payload's episode_idx); one summary per episode, all sharing the
    run dir (hook/<stamp>_<task>/ per episode, summaries.json).
    episode_policies: policy per episode (oracle_server --episode-policies; `policy` must then be "oracle" so the
    server plans), episode_env: {k: {VAR: value | None}} per-episode environment (sim_launch BMKGEN_EPISODE_ENV),
    watch(run_dir) -> reason | None: polled while the sim runs; a reason stops the process (the episodes not yet run
    get no result) - bmkgen/episode_plan.py (s7 hold episode + s8 oracle episodes)"""
    tags = list(tags or [""])
    n_ep = len(tags)
    tag = tags[0]
    cfg = ocfg(ctx)
    ext = ctx.p.external
    mss = ctx.local(ext["bmk_mirror"])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    W = ctx.out / "runs" / e["task"] / (f"{stamp}_{tag or policy}" + (f"_x{n_ep}" if n_ep > 1 else ""))
    W.mkdir(parents=True, exist_ok=True)
    os.chmod(W, 0o777)
    port = pick_port(ctx, offset)
    plan = ctx.local(e["plan"])
    tf = W / "targets.json"
    srv_cmd = ["python3", str(PKG / "oracle_server.py"), "--plan", plan, "--policy", policy, "--port", str(port),
               "--targets-file", str(tf), "--log", str(W / "server_log.jsonl"), "--steps-out", str(W / "steps.json")]
    scene_usd = (ctx.p.raw.get("scene") or {}).get("usd")
    if policy == "oracle" and scene_usd and cfg.get("scene_clearance", True):     # carry pose vs static scene colliders
        srv_cmd += ["--scene", ctx.local(scene_usd)]
    early = bool(judge and cfg.get("early_stop", True))
    if early:
        srv_cmd += ["--idle-file", str(W / "idle")]
    if episode_policies:
        srv_cmd += ["--episode-policies", ",".join(episode_policies)]
    if policy == "oracle" and cfg.get("abort_on_drop", True):
        srv_cmd += ["--abort-on-drop"]
    if policy == "oracle" and cfg.get("abort_on_miss", True):
        srv_cmd += ["--abort-on-miss"]
    # grasp rehearsal (bmkgen/rehearse.py): stop at the lift. oracle.rehearse, or BMKGEN_REHEARSE=1 to measure it
    # against a project that was run without it.
    if policy == "oracle" and (cfg.get("rehearse") or os.environ.get("BMKGEN_REHEARSE") == "1"):
        srv_cmd += ["--rehearse"]
    flail_s = float(cfg.get("flail_s", rules.FLAIL_S) or 0) if (policy == "flail" and early) else 0.0
    if flail_s > 0:
        srv_cmd += ["--flail-s", str(flail_s)]
    if cfg.get("steps_in") and (policy == "oracle" or "oracle" in (episode_policies or [])):
        srv_cmd += ["--steps-in", ctx.local(cfg["steps_in"])]     # debug / sub-tests: scripted executor steps
    lib = traj_reuse.write_lib(ctx, e, W / "traj_lib.json", cfg) if policy == "oracle" else None
    if lib:
        srv_cmd += ["--reuse-lib", str(lib)]
    t0 = time.time()
    srv = subprocess.Popen(srv_cmd, stdout=open(W / "server.log", "w"), stderr=subprocess.STDOUT)
    overlap = bool(cfg.get("overlap_plan", True))   # Isaac starts (~20 s) while the server plans; genie retries the
    plan_s = None                                   # connection with backoff until the server listens

    def plan_state():
        """'ok' once the server listens, else None; a dict = the episode result when planning failed"""
        nonlocal plan_s
        if plan_s is not None:
            return "ok"
        txt = (W / "server.log").read_text() if (W / "server.log").exists() else ""
        if "listening on" in txt:
            plan_s = round(time.time() - t0, 1)
            return "ok"
        if srv.poll() is not None:
            return {"run_dir": str(W), "policy": policy, "success": False, "end_reason": "plan_error",
                    "error": txt[-1500:], "port": port}
        if time.time() - t0 > 1800:
            srv.kill()
            return {"run_dir": str(W), "policy": policy, "success": False, "end_reason": "plan_timeout", "port": port}
        return None

    while not overlap:                              # IK planning happens before the server listens
        ps = plan_state()
        if ps == "ok":
            break
        if ps is not None:
            return ps
        time.sleep(3)
    # clean login environment: this process imported isaacsim (pipeline._in_isaac), which puts Kit's pip_prebundle
    # (old `coverage`) on the inherited PYTHONPATH; genie then dies importing numba (2026-11-26)
    # GENIESIM_ROOTFS: 4-GPU devbox host mode (tools/devbox_isaac.sh); its login profile restores the image env.
    # BMKGEN_GPU / ROS_DOMAIN_ID: the slot plan of tools/devbox_run.sh / sim_host_run.sh (one GPU and ROS domain per slot)
    # BMKGEN_GENIE_ROOT: the batch's genie_sim version dir on a host without containers (tools/bmkgen_bench.sh puts its
    # packages first on PYTHONPATH and runs there; 8-GPU host mounts it at /workspace instead)
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "TERM", "GENIESIM_ROOTFS", "BMKGEN_GPU", "ROS_DOMAIN_ID",
                                      "BMKGEN_GENIE_ROOT") if k in os.environ}
    env["PATH"] = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    env.update({"BMK_OUT": str(W / "hook"), "BMK_TARGET_FILE": str(tf), "BMK_CONTRACT": ctx.local(e["contract"]),
                "BMK_GRIP_DELTA": str(rules.JUDGE_GRIP_DELTA)})
    if judge:
        env.update({"BMK_SPEC": ctx.local(e["spec"]), "BMK_BINDINGS": json.dumps(e["bindings"]), "BMK_CARD_END": "1"})
    env["BMKGEN_BMK_ROOT"] = mss
    if early:
        env["BMKGEN_IDLE_FILE"] = str(W / "idle")
    if flail_s:                 # the sim side ends the sweep: it counts SIM seconds (oracle_server.flail_over)
        env["BMKGEN_FLAIL_S"] = str(flail_s)
    if n_ep > 1:
        env["BMKGEN_FRESH_FILES"] = os.pathsep.join([str(tf), str(W / "idle"), str(W / "idle") + ".stop"])
    if episode_env:
        (W / "episode_env.json").write_text(json.dumps(episode_env, indent=1))
        env["BMKGEN_EPISODE_ENV"] = str(W / "episode_env.json")
    no_render = bool(cfg.get("no_render", True))
    if no_render:
        env["BMKGEN_NO_RENDER"] = "1"
    fast_hook = bool(cfg.get("fast_hook", True))
    if fast_hook:
        env["BMKGEN_FAST_HOOK"] = "1"
    settle = cfg.get("settle_stall_s", SETTLE_STALL_S)
    if settle is not None:
        env["BMKGEN_SETTLE"] = json.dumps({"stall_s": float(settle)})
    env.update(e.get("hook_env") or {})         # layout-level hook config (BMK_HUMAN: hand-over person)
    env.update(extra_env or {})
    gf = str(cfg.get("gripper_force", rules.GRIPPER_FORCE_DEFAULT))
    try:                                            # repair override of this layout (bmkgen/repair.py KNOBS)
        _ovf = ctx.art / "repair" / "oracle_overrides" / e["task_id"] / f"{e['layout']}.json"
        _gf = (json.loads(_ovf.read_text()).get("overrides") or {}).get("gripper_force") if _ovf.exists() else None
        if _gf is not None:
            gf = str(float(_gf))
    except (OSError, ValueError):
        pass
    cmd = [str(PKG.parent / "tools" / "bmkgen_bench.sh"), e["task"], "--infer-host", f"localhost:{port}", "--",
           "--benchmark.instance_ids=0", f"--benchmark.gripper_drive_max_force={gf}", "--benchmark.record=false",
           f"--benchmark.output_dir={W / 'geniesim'}", "--benchmark.pause_physics_during_inference=true", "--app.headless=true"]
    if n_ep > 1:
        cmd.append(f"--benchmark.num_episode={n_ep}")
    tmo = float(timeout_s or cfg.get("timeout_s", 7200)) * n_ep
    gpu_wait(ctx, int(cfg.get("gpu_free_mb", GPU_FREE_MB)))
    ps = plan_state()
    if isinstance(ps, dict):                        # failed while waiting for the GPU: no Isaac start
        return ps
    ctx.log(f"[run] {e['task']} {policy} port {port} -> {W}")
    t1 = time.time()
    plan_fail = None
    stopped = None
    groot = os.environ.get("BMKGEN_GENIE_ROOT") or "/workspace"
    # timeout -k: Isaac installs its own SIGTERM handler and can hang inside it, and plain `timeout` then waits for
    # ever (12-11: a stand_still episode held a mm-dev4 slot for 35 h, every other batch queued behind it)
    inner = "cd %s && timeout -k 60 %d %s 2>&1" % (shlex.quote(groot), int(tmo), " ".join(shlex.quote(c) for c in cmd))
    if cfg.get("log_collapse", True):
        inner = "set -o pipefail; " + inner + " | " + LOG_COLLAPSE + " > " + shlex.quote(str(W / "sim.log"))
        sim = subprocess.Popen(["bash", "-lc", inner], env=env, cwd=groot, stdout=subprocess.DEVNULL,
                               stderr=subprocess.STDOUT, start_new_session=True)
    else:
        sim = subprocess.Popen(["bash", "-lc", "exec " + inner], env=env, cwd=groot,
                               stdout=open(W / "sim.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    try:
        while sim.poll() is None:
            ps = plan_state()
            if isinstance(ps, dict):                # planning failed while Isaac started: stop the sim (own group)
                plan_fail = ps
                _kill_group(sim)
                break
            why = watch(W) if watch is not None else None
            if why:                                 # the caller has what it needs (e.g. s7 failed): stop the sim
                stopped = why
                ctx.log(f"[run] {e['task']}: stopping the sim ({why})")
                _kill_group(sim)
                break
            if time.time() - t1 > tmo + 300:        # belt and braces: the timeout process can hang with the sim
                stopped = "timeout"
                ctx.log(f"[run] {e['task']}: over its {int(tmo)} s budget, killing the sim")
                _kill_group(sim)
                break
            time.sleep(2)
        rc = sim.wait()
    finally:
        if sim.poll() is None:
            _kill_group(sim)
        srv.terminate()
        try:
            srv.wait(10)
        except subprocess.TimeoutExpired:
            srv.kill()
    if plan_fail is not None:
        plan_fail.update(wall_s=round(time.time() - t1, 1), total_s=round(time.time() - t0, 1))
        (W / "summary.json").write_text(json.dumps(plan_fail, indent=1, ensure_ascii=False))
        return [dict(plan_fail, tag=t) for t in tags]
    res = sorted(glob.glob(str(W / "hook" / "*" / "result.json")))      # one hook dir per episode, time-stamped
    wall, total = round(time.time() - t1, 1), round(time.time() - t0, 1)
    out = []
    for k, t in enumerate(tags):
        s = _summ(Path(res[k]) if k < len(res) else None) if n_ep > 1 else _summ(Path(res[-1]) if res else None)
        s.update(run_dir=str(W), policy=(episode_policies[min(k, len(episode_policies) - 1)] if episode_policies else policy),
                 port=port, sim_exit=rc, plan_s=plan_s, wall_s=wall, total_s=total,
                 task=e["task"], layout=e["layout"], tag=t, episode=k, episodes=n_ep,
                 speed={"no_render": no_render, "early_stop": early, "overlap_plan": overlap,
                        "fast_hook": fast_hook, "settle_stall_s": settle})
        if stopped:
            s["stopped"] = stopped
        out.append(s)
        ctx.log(f"[run] {e['task']} {s['policy']} {t}: success={s['success']} end={s['end_reason']} steps={s.get('steps_used')} "
                f"tags={s.get('failure_tags')} ({s.get('episode_wall_s')} s episode, {wall} s process)")
    (W / "summary.json").write_text(json.dumps(out[0] if n_ep == 1 else out, indent=1, ensure_ascii=False))
    return out


# ----------------------------------------------------------------------------- stage
def _write_shared(path: Path, text: str):
    """write a file other runs may also write (concurrent s8 / s9 runs on several GPUs share the out dir): unique temp
    file + atomic rename, world-writable so a run under another uid can replace it later"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(text)
    try:
        os.chmod(tmp, 0o666)
    except OSError:
        pass
    os.replace(tmp, path)


def ik_check(ctx, man) -> dict:
    """offline (CPU) plan expansion of the selected layouts: which ones the genie IK + constraints can execute at all.
    Cheap feedback for s5, whose reach model is not the oracle's planner. One file per layout
    (s8_oracle/<task_id>/<layout>_ik_check.json); ik_check.json is the merge of all of them, rewritten under a lock
    (two concurrent runs both rewrote ik_check.json and the later one failed with a permission error)."""
    import fcntl
    out = {}
    scene_usd = (ctx.p.raw.get("scene") or {}).get("usd")
    scene = ["--scene", ctx.local(scene_usd)] if scene_usd and ocfg(ctx).get("scene_clearance", True) else []
    for e in man:
        # same planner input as the episode (oracle_server --scene): the carry pose choice depends on the scene
        lib = traj_reuse.write_lib(ctx, e, ctx.out / "runs" / e["task"] / f"traj_lib_check_{os.getpid()}.json", ocfg(ctx))
        r = subprocess.run(["python3", str(PKG / "oracle_server.py"), "--plan", ctx.local(e["plan"]), "--check"] + scene
                           + (["--reuse-lib", str(lib)] if lib else []), capture_output=True, text=True, timeout=900)
        if lib:
            Path(lib).unlink(missing_ok=True)
        last = [ln for ln in r.stdout.splitlines() if '"event": "plan' in ln]
        v = {"ok": r.returncode == 0, "msg": (last[-1] if last else r.stderr[-300:])[:400]}
        ru = [ln for ln in r.stdout.splitlines() if '"event": "reuse"' in ln]
        if ru:
            v["reuse"] = json.loads(ru[-1])
        out[f"{e['task_id']}/{e['layout']}"] = v
        _write_shared(ctx.path("s8_oracle", e["task_id"], f"{e['layout']}_ik_check.json"), json.dumps(v, indent=1, ensure_ascii=False))
    base = ctx.path("s8_oracle", "ik_check.json").parent
    try:
        with open(base / ".ik_check.lock", "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            merged = {}
            for f in sorted(base.glob("*/*_ik_check.json")):
                try:
                    merged[f"{f.parent.name}/{f.name[:-len('_ik_check.json')]}"] = json.loads(f.read_text())
                except (OSError, ValueError):
                    pass
            _write_shared(base / "ik_check.json", json.dumps(merged, indent=1, ensure_ascii=False))
    except OSError as ex:                       # the per-layout files are the record; the merge is a convenience
        ctx.log(f"[s8] ik_check.json merge skipped ({type(ex).__name__}: {ex})")
    ctx.log(f"[s8] offline IK: {sum(v['ok'] for v in out.values())}/{len(out)} selected layouts plannable")
    return out


def probe_layouts(allm) -> set:
    """(task_id, layout) of the first layout of every task in the whole manifest (the probe layout)"""
    first = {}
    for e in allm:
        m = re.match(r"L(\d+)", e["layout"])
        k = (int(m.group(1)) if m else 10 ** 6, e["layout"])
        if e["task_id"] not in first or k < first[e["task_id"]][0]:
            first[e["task_id"]] = (k, e["layout"])
    return {(t, v[1]) for t, v in first.items()}


def extreme_values(ctx, e: dict) -> dict:
    """{"lo": {object name: values}, "hi": {...}} for the movable objects of e with a mass / friction range in their
    s1b card (articulated assets and objects without ranges are left at the task's values)"""
    from .. import phys_ranges as PR
    out = {"lo": {}, "hi": {}}
    for ob in e.get("objects") or []:
        f = ctx.art / "s1b_physics" / f"{ob['asset_id']}.json"
        if not f.exists():
            continue
        card = json.loads(f.read_text())
        P = card.get("params") or {}
        if "mass_kg" not in P:                     # articulated (no body mass on the root)
            continue
        names = ("mass_kg", "static_friction", "dynamic_friction")
        if not any(P.get(n, {}).get("range") and P[n]["range"][0] < P[n]["range"][1] for n in names):
            continue
        for side in ("lo", "hi"):
            v = PR.corner(P, side, names)
            out[side][ob["name"]] = {k: round(v[k], 5) for k in names + ("restitution",) if k in v}
    return out


# sim.log is written through this: consecutive lines that differ only in their numbers become one line and
# a count. Isaac repeats a single physx warning once per contact - 12-12: 3.36 M of 3.39 M lines across eight
# large logs were "PxShape::getMaterialFromInternalFaceIndex received ...", one 287 MB log was 98.5 % that one
# line, and .log files were 90.7 % of the 10.9 GB synced back over two days, across a link doing 37 KB/s.
# Nothing is dropped: the count says how often it happened. oracle.log_collapse = false writes the raw stream.
LOG_COLLAPSE = r"""awk '{s=$0; gsub(/[0-9]+/,"#",s); if (s==p && NR>1) {n++; next}
  if (n) {printf "    ... the line above, %d more times\n", n; n=0}
  p=s; print; fflush()}
  END {if (n) printf "    ... the line above, %d more times\n", n}'"""


def stop_on_fail_watch(ctx, e: dict, n_want: int):
    """watch for run_episodes: stop the Isaac process as soon as one oracle episode has failed.

    s8 only accepts a layout when every oracle episode succeeds, so the episodes after the first failure decide
    nothing and the doctor reads its evidence from the failed one. A failing episode usually runs its whole t_max,
    so each one skipped is minutes (12-12: oracle episodes averaged 0.125 s a step).

    A failure AFTER a success is a different thing and does not stop the process: the reference solution is flaky,
    and how flaky decides what to do with the layout (a patch cannot fix randomness), so the rest of the episodes
    are worth their minutes. 12-12: dfm2_fold_towel passed accept on its single episode and then scored 1/3 on the
    same layout in one process."""
    seen = {"n": 0, "ok": 0}

    def watch(W):
        res = sorted(glob.glob(str(Path(W) / "hook" / "*" / "result.json")))
        for f in res[seen["n"]:]:
            try:
                r = _summ(Path(f))
            except ValueError:                        # still being written
                return None
            seen["n"] += 1
            if r["success"]:
                seen["ok"] += 1
                continue
            if r["end_reason"] == "no_result":
                continue
            if seen["ok"]:
                ctx.log(f"[s8] {e['task_id']}/{e['layout']}: episode {seen['n']} failed ({r['end_reason']}) after "
                        f"{seen['ok']} passed: flaky, running the {n_want - seen['n']} after it to measure it")
                continue
            ctx.log(f"[s8] {e['task_id']}/{e['layout']}: episode {seen['n']} failed ({r['end_reason']}), "
                    f"skipping the {n_want - seen['n']} after it")
            return "oracle episode failed"
        return None

    return watch


def oracle_episodes(ctx, e: dict, n_runs: int, probes: set):
    """s8's episodes of layout e in one process: tags, BMKGEN_PHYS_EPISODES values ({episode index: values}), the
    physics-extreme sides and their values (shared with s7's one-process mode, bmkgen/episode_plan.py)"""
    ext = extreme_values(ctx, e) if (e["task_id"], e["layout"]) in probes else {"lo": {}, "hi": {}}
    sides = [s_ for s_ in ("lo", "hi") if ext[s_]]
    tags = [f"oracle_r{r + 1}" for r in range(n_runs)] + [f"oracle_phys_{s_}" for s_ in sides]
    return tags, {str(n_runs + i): ext[s_] for i, s_ in enumerate(sides)}, sides, ext


def cheap_summary(ctx, e: dict, ik: Optional[dict]) -> dict:
    """s8 summary of layout e with oracle.reference_solution off: ok = the oracle's planner can plan it offline (ik_check)
    and every offline null policy (stand_still / declare_done judged on the s7 hold frames, the simulator only when
    those frames are not usable) fails as expected, i.e. the task is not already done / judged done at the start.
    s7 (settle) ran before: the pipeline skips s8 for a layout whose s7 failed."""
    from . import s9_judge as S9
    cfg = ocfg(ctx)
    pols = [p for p in cfg.get("null_policies", list(rules.NULL_POLICIES)) if p in S9.OFFLINE_NULLS]
    nulls = {}
    for k, pol in enumerate(pols):
        r = None
        try:
            r = S9.offline_null(ctx, e, pol)
        except Exception as ex:  # noqa: BLE001 - fall back to the simulator
            ctx.log(f"[s8] offline {pol} on {e['task']} failed ({type(ex).__name__}: {ex}), running the episode")
        if r is None:
            r = {**run_episode(ctx, e, pol, tag=f"null_{pol}", offset=50 + k), "source": "sim"}
        nulls[pol] = {"ok": S9.null_ok(e.get("template") or "", r, pol),
                      **{x: r.get(x) for x in ("success", "end_reason", "failure_tags", "source")}}
    ik_ok = bool(ik and ik.get("ok"))
    why = ([] if ik_ok else [f"offline IK plan: {(ik or {}).get('msg', 'not run')}"[:200]]) + \
        [f"null {k}: {v.get('end_reason')} {v.get('failure_tags')}" for k, v in nulls.items() if not v["ok"]]
    return {"ok": not why, "reference": "off", "task": e["task"], "layout": e["layout"], "runs": [], "agree": None,
            "reuse_key": e.get("_key"), "sim_version": sim_version.short(sim_version.describe(ctx.p.raw, ctx.local)),
            "duration_s": None, "steps_used": [], "checks": {"ik_plan": ik, "nulls": nulls}, "why": why}


def run(ctx) -> dict:
    allm = genie_task.load_manifest(ctx)
    if ocfg(ctx).get("variants"):                  # s10 eval variants as further layouts of their tasks
        vf = ctx.out / "manifest_variants.json"
        for v in (json.loads(vf.read_text()) if vf.exists() else []):
            v.setdefault("contract", str(ctx.out / "contract.yaml"))
            allm.append(v)
    man = selected(ctx, allm)
    if not man:
        return {"ok": False, "error": "no manifest_g2m.json entries (run s6_build)"}
    out, todo = {}, []
    for e in man:                      # unchanged layouts (same build, plan, overrides, code): keep their summary
        key = layout_key(ctx, "s8_oracle", e, with_plan=True)
        e["_key"] = key
        r = reusable(ctx.art / "s8_oracle" / e["task_id"] / f"{e['layout']}_summary.json", key)
        if r is not None:
            out[f"{e['task_id']}/{e['layout']}"] = bool(r.get("ok"))
        else:
            todo.append(e)
    if len(todo) < len(man):
        ctx.log(f"[s8] reusing {len(man) - len(todo)}/{len(man)} unchanged layouts")
    man = todo
    ref_on = episode_plan.reference_on(ocfg(ctx))
    ik = ik_check(ctx, man) if (ocfg(ctx).get("ik_check", True) or not ref_on) and man else {}
    if not ref_on:                     # oracle.reference_solution off: cheap checks only, no oracle episode
        for e in man:
            summ = cheap_summary(ctx, e, ik.get(f"{e['task_id']}/{e['layout']}"))
            _write_shared(ctx.path("s8_oracle", e["task_id"], f"{e['layout']}_summary.json"),
                          json.dumps(summ, indent=1, ensure_ascii=False))
            out[f"{e['task_id']}/{e['layout']}"] = summ["ok"]
            if not summ["ok"]:
                ctx.review.add(f"s8.{e['task']}", "s8_oracle", f"cheap checks failed on {e['task']} (reference solution "
                               f"off): {json.dumps(summ['why'], ensure_ascii=False)[:300]}", source="code", blocking=True)
        ctx.log(f"[s8] reference solution off: {sum(out.values())}/{len(out)} layouts pass the cheap checks")
        return {"ok": all(out.values()), "layouts": out, "physics_extreme_episodes": 0, "reference": "off",
                "ik_plannable": f"{sum(v['ok'] for v in ik.values())}/{len(ik)}" if ik else None}
    n_runs = int(ocfg(ctx).get("runs", rules.ORACLE_RUNS))
    probes = probe_layouts(allm) if ocfg(ctx).get("physics_extremes", True) else set()
    n_ext = 0
    for k, e in enumerate(man):
        d = ctx.path("s8_oracle", e["task_id"], "x").parent
        runs, ext_runs = [], []
        tags, phys, sides, ext = oracle_episodes(ctx, e, n_runs, probes)
        pre = episode_plan.take_prerun(ctx, e, ocfg(ctx)) if episode_plan.enabled(ocfg(ctx)) else None
        if pre is not None and len(pre.get("runs") or []) == n_runs:  # episodes ran in s7's Isaac process
            runs, ext_runs, sides, ext = pre["runs"], pre.get("ext_runs") or [], pre.get("sides") or [], pre.get("ext") or ext
            ctx.log(f"[s8] {e['task_id']}/{e['layout']}: {len(runs) + len(ext_runs)} oracle episodes from the s7 process "
                    f"({runs[0].get('run_dir')})")
        elif ocfg(ctx).get("persistent", True) and (n_runs > 1 or sides):  # all episodes in one Isaac process
            env = None
            if sides:
                pf = ctx.out / "runs" / e["task"] / f"phys_episodes_{os.getpid()}_{k}.json"
                pf.parent.mkdir(parents=True, exist_ok=True)
                pf.write_text(json.dumps(phys, indent=1))
                env = {"BMKGEN_PHYS_EPISODES": str(pf)}
            wf = stop_on_fail_watch(ctx, e, len(tags)) if ocfg(ctx).get("stop_on_fail", True) else None
            allr = run_episodes(ctx, e, "oracle", tags, offset=10 * k, extra_env=env, watch=wf)
            runs, ext_runs = allr[:n_runs], allr[n_runs:]
            if runs[0]["end_reason"] in ("plan_error", "plan_timeout"):
                runs, ext_runs = runs[:1], []
        else:
            for r in range(n_runs):
                runs.append(run_episode(ctx, e, "oracle", tag=f"oracle_r{r + 1}", offset=10 * k + r))
                if runs[-1]["end_reason"] in ("plan_error", "plan_timeout"):
                    break
                if not runs[-1]["success"] and ocfg(ctx).get("stop_on_fail", True):
                    ctx.log(f"[s8] {e['task_id']}/{e['layout']}: episode {r + 1} failed "
                            f"({runs[-1]['end_reason']}), skipping the {n_runs - r - 1} after it")
                    break
            if runs and runs[-1]["end_reason"] not in ("plan_error", "plan_timeout"):
                for i, s_ in enumerate(sides):
                    pf = ctx.out / "runs" / e["task"] / f"phys_episodes_{os.getpid()}_{k}_{s_}.json"
                    pf.parent.mkdir(parents=True, exist_ok=True)
                    pf.write_text(json.dumps({"0": ext[s_]}, indent=1))
                    ext_runs.append(run_episode(ctx, e, "oracle", tag=f"oracle_phys_{s_}", offset=10 * k + n_runs + i,
                                                extra_env={"BMKGEN_PHYS_EPISODES": str(pf)}))
        steps_f = Path(runs[0]["run_dir"]) / "steps.json"
        plan = json.loads(Path(ctx.local(e["plan"])).read_text())
        if steps_f.exists():
            st = json.loads(steps_f.read_text())
            plan["executor"] = [{"kind": s["kind"], **({"name": s["name"], "n": len(s["traj"])} if s["kind"] == "jt" else
                                                        {k2: v for k2, v in s.items() if k2 != "kind"})} for s in st]
        _write_shared(d / f"{e['layout']}_plan.json", json.dumps(plan, indent=1))
        ok = all(r["success"] for r in runs) and len(runs) == n_runs    # a stop_on_fail run is short: never ok
        steps = [r.get("steps_used") or 0 for r in runs]
        agree = ok and len({r["end_reason"] for r in runs}) == 1 and (max(steps) - min(steps) <= 0.1 * max(steps) if steps else True)
        hz = float(e.get("control_hz", 30.0))
        n_ok = sum(bool(r["success"]) for r in runs)
        # an episode that never reported (Isaac died / was stopped: end_reason no_result) says nothing about how
        # reliable the reference solution is; counting it made an infrastructure failure read as "flaky" (12-14)
        real = [r for r in runs if r.get("end_reason") != "no_result"]
        rel = {"ok": n_ok, "ran": len(real), "of": n_runs, "flaky": bool(n_ok and n_ok < len(real))}
        summ = {"ok": bool(ok and agree), "reliability": rel, "task": e["task"], "layout": e["layout"], "runs": runs, "agree": agree,
                "reuse_key": e["_key"], "sim_version": sim_version.short(sim_version.describe(ctx.p.raw, ctx.local)),
                "duration_s": round(max(steps) / hz, 1) if steps else None, "steps_used": steps}
        ru = traj_reuse.reuse_info(runs[0]["run_dir"]) if runs and runs[0].get("run_dir") else None
        summ["reuse"] = dict(ru or {}, enabled=traj_reuse.enabled(ocfg(ctx)), plan_s=runs[0].get("plan_s") if runs else None)
        summ["posture"] = run_posture(ctx, runs[0] if runs else None, plan)
        if summ["posture"] and not summ["posture"].get("ok", True):
            ctx.review.add(f"s8.{e['task']}.posture", "s8_oracle", f"oracle of {e['task']} moves the arm through "
                           f"non-human postures: {summ['posture'].get('text')}", source="code",
                           evidence={"run": runs[0].get("run_dir")}, blocking=False)
        if summ["ok"] and traj_reuse.enabled(ocfg(ctx)):
            summ["reuse"]["stored"] = traj_reuse.store(ctx, e, runs[0], _write_shared)
        n_ext += len(ext_runs)
        if ext_runs:
            summ["physics_extremes"] = {s_: {"values": ext[s_], "success": r_["success"], "end_reason": r_["end_reason"],
                                             "failure_tags": r_.get("failure_tags"), "steps_used": r_.get("steps_used"),
                                             "episode_wall_s": r_.get("episode_wall_s")}
                                        for s_, r_ in zip(sides, ext_runs)}
            for s_, x in summ["physics_extremes"].items():
                rid = f"s8.{e['task']}.phys_{s_}"
                if not x["success"]:
                    ctx.review.add(rid, "s8_oracle", f"oracle fails on {e['task']} with mass / friction at the {s_} end of "
                                   f"the s1b ranges ({x['end_reason']}, {x['failure_tags']}); s10 keeps variants on the "
                                   "other side of the nominal values", source="code", evidence={"values": x["values"]})
                elif rid in ctx.review.items and not ctx.review.decided(rid):
                    ctx.review.items.pop(rid)
        _write_shared(d / f"{e['layout']}_summary.json", json.dumps(summ, indent=1, ensure_ascii=False))
        out[f"{e['task_id']}/{e['layout']}"] = summ["ok"]
        if not summ["ok"]:
            why = (f"reference solution of {e['task']} is flaky on {e['layout']}: {n_ok}/{len(runs)} episodes passed "
                   f"in one process, same scene and same plan - the physics decides, so a patch cannot fix it"
                   if rel["flaky"] else
                   f"oracle failed on {e['task']}: {[(r['end_reason'], r.get('failure_tags')) for r in runs]}")
            ctx.review.add(f"s8.{e['task']}", "s8_oracle", why, source="code",
                           evidence={"runs": [r["run_dir"] for r in runs], "reliability": rel}, blocking=True)
    return {"ok": all(out.values()), "layouts": out, "physics_extreme_episodes": n_ext,
            "ik_plannable": f"{sum(v['ok'] for v in ik.values())}/{len(ik)}" if ik else None}


