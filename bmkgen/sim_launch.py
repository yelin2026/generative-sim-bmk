"""bmkgen launcher for genie_sim's app.py: the evaluate_sim_bmk judge hook (bmk/adapters/geniesim_launch.py, unchanged)
plus bmkgen's speed-ups, all opt-in by environment variable. genie_sim and evaluate_sim_bmk files are not modified.

tools/bmkgen_python is the GENIESIM_PY_CMD (like maxinsights tools/bmk_python):
  bmkgen_python <.../app/app.py> [args]  -> geniesim_launch patches + the ones below, then app.py
  bmkgen_python <anything else>          -> python3.12 unchanged (genie_sim subprocesses inherit GENIESIM_PY_CMD)

BMKGEN_NO_RENDER=1
  s7 / s8 / s9 never use camera images (the oracle and null policies read ground truth from BMK_TARGET_FILE):
  the robot cameras get no render products (no RTX rendering of 3 cameras per Kit update), the viewport stops
  updating, observations carry 8x8 black placeholder images to the policy server. Kit's loop is otherwise unchanged.

BMKGEN_IDLE_FILE=<path>  (early stop; needs BMK_SPEC + BMK_CARD_END)
  The policy server creates this file once it only holds still (oracle: plan done or aborted; stand_still /
  declare_done: from the start). From then on, once the hook's frames show a static scene for
  judge_replay.STATIC_WINDOW_S and the judge is not inside a success hold, the judge is fast-forwarded on copies of the
  last frame (judge_replay.static_extend: sim time at the judge rate, control steps at the measured rate) to its own
  end (timeout / t_hold) - the verdict a full run of the idle remainder gives - and the episode ends through
  BMK_CARD_END. result.json gets "bmkgen_early_stop" {t, step, frames_extended, idle_t}.
  BMKGEN_IDLE_GRACE_S (default 1.0): sim seconds after the idle signal before the scene may count as static.
  A judge inside a hold window (the goal holds and is being timed) is fast-forwarded only from a static scene: a
  hold must not be granted while things still move (BMKGEN_HOLD_FASTFORWARD=0 restores the old behaviour). Before
  12-12 it was never fast-forwarded at all, so a failing
  carry episode ran its whole t_max (9 such episodes averaged 23.7 min).
  BMKGEN_IDLE_MAX_S (default 15; 0 = off): a scene that is still not static this many sim seconds after the idle signal
  (fluid particles, a human idling, an object rocking) is fast-forwarded the same way from its last frame
  ("forced": true in the note). Until 12-05 such episodes ran to t_max at sim speed: liq3 L5 604 sim-s = 50 min wall,
  hri3 L3 242 sim-s = 10 min, while the oracle had stopped moving at 99 / 42 s.

BMKGEN_FLAIL_S=<seconds>  (null policy "flail": end the sweep after this many SIM seconds and write
  <BMKGEN_IDLE_FILE>.stop, which makes oracle_server hold the posture and signal idle. The server cannot time
  its own sweep: it counts the control rows it sends, and genie may spend several control steps on one row
  (12-12: 1800 rows = 120 sim-seconds), so its 60 s cap swept 120 s and every flail null cost twice its budget.)

BMKGEN_PHYS_EPISODES=<json file>  (s8 physics-extreme oracle episodes)
  {"<episode index>": {"<object name>": {"mass_kg": .., "static_friction": .., "dynamic_friction": .., "restitution": ..}}}
  genie resets the episodes of one process in place (no scene reload: APICore._reset_env, once per episode on the
  thread that steps Kit), so right after the reset of episode k its values are set live on /Workspace/Objects/<name> (phys_ranges.live_override: mass of the
  rigid body, friction / restitution of the bound physics materials; attribute values only, no schema changes) and
  the previous episode's changes are restored. The log line "phys episode k" carries the mass PhysX reports.
BMKGEN_GPU=<index>  (4-GPU devbox, tools/devbox_run.sh: several slots share one host with all GPUs visible)
  SimulationApp gets active_gpu = physics_gpu = <index>, multi_gpu = False (genie_sim's AppLauncher passes no GPU
  keys). CUDA_VISIBLE_DEVICES cannot do this: Isaac's RTX then matches no graphics device and renders nothing.

BMKGEN_FRESH_FILES=<path>:<path>...  (several episodes per Isaac process, --benchmark.num_episode)
  removed at every episode's hook start (BMK_TARGET_FILE, the idle signal): nothing stale reaches the next episode.

BMKGEN_EPISODE_ENV=<json file>  (s7 hold episode + s8 oracle episodes in one process, bmkgen/episode_plan.py)
  {"<episode index>": {"<VAR>": "<value>" | null}}: when episode k's hooks are created (task_benchmark.get_hook_callbacks,
  once per episode, before the judge hook reads its environment) these variables are set (null = unset); variables an
  episode does not list go back to the process's values. BMKGEN_EP_STEPOUT_SCALE=<k> in an episode's set scales genie's
  StepOut / TimeOut limits for that episode only (what BMK_STEPOUT_SCALE does for a whole process; the limits are
  applied when they are checked, so StepOut objects built before the episode's hooks are covered too).

BMK_CLOTH=<json>  (FEM cloth tasks, layout hook_env): cloth judge signals in WorldState.coverage + cloth pin device fix
  (bmkgen/cloth.py)

BMKGEN_FAST_HOOK=1|verify, BMKGEN_SETTLE=<json>  (per-process speed-ups: bmkgen/sim_speed.py)
  judge hook reads objects only when their transforms change (frames unchanged); genie's free-base settle wait timeout.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import deque

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BMK_ROOT = os.environ.get("BMKGEN_BMK_ROOT") or "/workspace/output/evaluate_sim_bmk"
BLACK = None


def log(msg: str) -> None:
    print(f"[bmkgen] {msg}", flush=True)


# ----------------------------------------------------------------------------- no rendering
def _black():
    global BLACK
    if BLACK is None:
        import numpy as np
        BLACK = np.zeros((8, 8, 3), dtype=np.uint8)
    return BLACK


def patch_no_render() -> None:
    """no camera render products (genie's RobotInterface.register_camera keeps only the camera parameters), no viewport
    updates, observations without images. Kit keeps stepping exactly as before (world.step(render=True) every loop):
    genie's own on_demand_render mode steps PhysX outside app.update() and raced the benchmark thread on this robot
    (PhysX 'Concurrent API write ... setDriveVelocity ... call will be ignored', 2026-11-27 test), so it is not used."""
    from geniesim_benchmark.app.ros_publisher import robot_interface as ri
    from geniesim_benchmark.benchmark.envs import pi_env

    R = ri.RobotInterface if hasattr(ri, "RobotInterface") else next(
        v for v in vars(ri).values() if isinstance(v, type) and hasattr(v, "register_camera"))

    def register_camera(self, camera_prim, resolution, every_n_frame):
        camera_id = camera_prim.split("/")[-1].lower()
        self.parameters[camera_id] = {"path": camera_prim, "every_n_frame": every_n_frame,
                                      "resolution": {"width": resolution[0], "height": resolution[1]},
                                      "topic_name": {"rgb": f"genie_sim/{camera_id}_rgb", "depth": f"genie_sim/{camera_id}_depth"},
                                      "bmkgen_no_render": True}
        log(f"camera {camera_prim}: no render product (BMKGEN_NO_RENDER)")
        _viewport_off()

    R.register_camera = register_camera

    g0 = pi_env.PiEnv.get_observation

    def get_observation(self, fetch_images=True):
        obs = g0(self, fetch_images=False)
        ims = obs.get("images") or {}
        for k in ("head", "left_hand", "right_hand"):
            if ims.get(k) is None:
                ims[k] = _black()
        obs["images"] = ims
        return obs

    pi_env.PiEnv.get_observation = get_observation
    _viewport_off()
    log("no rendering: no camera render products, viewport updates off, observations without images")


_VP = []


def _viewport_off() -> None:
    if _VP:
        return
    try:
        from omni.kit.viewport.utility import get_active_viewport
        vp = get_active_viewport()
        if vp is None:
            return
        vp.updates_enabled = False
        _VP.append(vp)
        log("viewport updates disabled")
    except Exception as e:  # noqa: BLE001 - headless builds may have no viewport at all
        _VP.append(None)
        log(f"viewport not changed ({type(e).__name__}: {e})")


# ----------------------------------------------------------------------------- early stop
IDLE_MAX_S = 15.0       # BMKGEN_IDLE_MAX_S default: sim seconds after the idle signal before a non-static scene is cut


def idle_cap(t: float, idle_t, idle_max: float) -> bool:
    """True when a scene that is not static may still be fast-forwarded: idle_max (> 0) sim seconds after the idle signal"""
    return idle_t is not None and idle_max > 0 and t >= idle_t + idle_max


def may_stop(held: bool, static: bool, t: float, idle_t, grace: float, idle_max: float, hold_ff: bool = True) -> bool:
    """may the judge be fast-forwarded from here? (the early-stop decision, free of Isaac so it can be tested)

    held: the judge is inside a hold window (the goal holds and is being timed); static: the scene has settled.
    A moving scene is cut only idle_max sim seconds after the idle signal (idle_cap), and a hold window is never
    cut while the scene moves - replaying a static frame is what a settled hold would have seen anyway, a moving
    one is not. hold_ff False restores the pre-12-12 behaviour: a hold window is never fast-forwarded."""
    if idle_t is None or t < idle_t + grace:
        return False
    if held:
        return static and hold_ff
    return static or idle_cap(t, idle_t, idle_max)


def patch_early_stop(idle_file: str) -> None:
    sys.path.insert(0, PKG_ROOT)
    from bmkgen import judge_replay as JR
    from bmk.adapters import geniesim_hook as gh
    from bmk.state import state_to_dict

    grace = float(os.environ.get("BMKGEN_IDLE_GRACE_S") or 1.0)
    idle_max = float(os.environ.get("BMKGEN_IDLE_MAX_S") or IDLE_MAX_S)
    hold_ff = (os.environ.get("BMKGEN_HOLD_FASTFORWARD") or "1") != "0"   # 0 = the pre-12-12 behaviour, for A/B
    flail_s = float(os.environ.get("BMKGEN_FLAIL_S") or 0)   # end the flail sweep after this many SIM seconds
    H = gh.BmkJudgeHook
    start0, end0 = H.start_callback, H.end_callback

    def in_hold(j) -> bool:
        if hasattr(j, "goal_seg"):                     # CompositeJudge
            return j.goal_seg is not None
        return getattr(j, "seg_start", None) is not None

    def start_callback(self, env, x):
        start0(self, env, x)
        self._bmkgen_es = None
        j = self.judge
        if j is None or not os.environ.get("BMK_CARD_END"):
            return
        frames = deque(maxlen=int(40 * float((self.spec or {}).get("judge_hz", 20))))   # ~40 s of frames
        st = {"idle_t": None, "stopped": None, "flail_stop": False}
        step0 = j.step

        def step(s):
            done = step0(s)
            if done or st["stopped"]:
                return done
            frames.append(state_to_dict(s))
            if flail_s and not st["flail_stop"] and s.t >= flail_s:
                st["flail_stop"] = True          # the policy server ends its sweep and holds (oracle_server.flail_over)
                open(idle_file + ".stop", "w").close()
                log(f"flail sweep capped at t={s.t:.2f} s (step {s.step})")
            if st["idle_t"] is None:
                if os.path.exists(idle_file):
                    st["idle_t"] = s.t
                    log(f"policy idle from t={s.t:.2f} (step {s.step})")
                return done
            if s.t < st["idle_t"] + grace:
                return done
            fl = list(frames)
            forced = not JR.is_static(fl)
            if not may_stop(in_hold(j), not forced, s.t, st["idle_t"], grace, idle_max, hold_ff):
                return done
            rate = JR.steps_per_s(fl, default=float(getattr(j, "control_hz", None) or 30.0))
            t0 = time.time()
            n = JR.static_extend(j, fl[-1], rate, float(self.spec.get("judge_hz", 20)), step=step0)
            st["stopped"] = {"t": round(s.t, 3), "step": s.step, "idle_t": round(st["idle_t"], 3),
                             "frames_extended": n, "steps_per_s": round(rate, 2), "end_reason": j.end_reason,
                             "extend_wall_s": round(time.time() - t0, 2), "forced": forced}
            log(f"early stop at t={s.t:.2f} step {s.step}: {'not static after ' + str(idle_max) + ' s idle (forced)' if forced else 'static scene'}, "
                f"judge fast-forwarded {n} frames -> {j.end_reason}")
            return True

        j.step = step
        self._bmkgen_es = st

    def end_callback(self, env, x, reason=None):
        first = not getattr(self, "ended", True)
        end0(self, env, x, reason=reason)
        st = getattr(self, "_bmkgen_es", None)
        if first and st is not None:
            try:
                p = self.out_dir / "result.json"
                r = json.loads(p.read_text(encoding="utf-8"))
                r["bmkgen_early_stop"] = st["stopped"] or {"idle_t": st["idle_t"], "stopped": False}
                p.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception as e:  # noqa: BLE001 - never lose the episode over the note
                log(f"early-stop note not written: {type(e).__name__}: {e}")

    H.start_callback, H.end_callback = start_callback, end_callback
    log(f"early stop: idle signal {idle_file}, grace {grace} s, static window {JR.STATIC_WINDOW_S} s, idle cap {idle_max} s")


# ----------------------------------------------------------------------------- several episodes per process
def patch_fresh_files(paths) -> None:
    """--benchmark.num_episode > 1 (persistent Isaac, s8 repeats): files the previous episode left behind (targets,
    idle signal) are removed when the next episode's hook starts, so the policy server never acts on stale ground
    truth and early stop never sees the previous episode's idle signal"""
    from bmk.adapters import geniesim_hook as gh
    H = gh.BmkJudgeHook
    start0 = H.start_callback

    def start_callback(self, env, x):
        for p in paths:
            try:
                os.remove(p)
            except FileNotFoundError:
                pass
        return start0(self, env, x)

    H.start_callback = start_callback
    log(f"per-episode fresh files: {paths}")


# ----------------------------------------------------------------------------- physics values per episode
def patch_phys_episodes(path: str) -> None:
    """per-episode physics values (s8 physics extremes): genie resets the episodes of one process in place
    (APICore._reset_env, once per episode incl. the first, on the thread that steps Kit), so the values are set live
    right after that reset (phys_ranges.live_override: attribute values only) and restored at the next reset.
    Writing the stage from the judge hook's thread instead deadlocked the episode (2026-11-28)."""
    sys.path.insert(0, PKG_ROOT)
    from bmkgen import phys_ranges as PR
    from geniesim_benchmark.app.controllers import api_core
    eps = json.loads(open(path).read())
    C = next(v for v in vars(api_core).values() if isinstance(v, type) and hasattr(v, "_reset_env"))
    r0 = C._reset_env
    st = {"n": -1, "prev": []}

    def _reset_env(self, *a, **k):
        out = r0(self, *a, **k)
        st["n"] += 1
        vals = eps.get(str(st["n"])) or {}
        try:
            import omni.usd
            stage = omni.usd.get_context().get_stage()
            for prev in st["prev"]:
                PR.restore_override(stage, prev)
            st["prev"] = []
            for name, v in vals.items():
                p = f"/Workspace/Objects/{name}"
                if not stage.GetPrimAtPath(p).IsValid():
                    log(f"phys episode {st['n']}: {p} not on the stage")
                    continue
                prev = PR.live_override(stage, p, v)
                st["prev"].append(prev)
                now = {f"{pp.rsplit('/', 1)[-1]}.{an.split(':')[-1]}": stage.GetPrimAtPath(pp).GetAttribute(an).Get()
                       for pp, at in prev.items() for an in at}
                log(f"phys episode {st['n']}: {name} {v} -> {now}")
            if not vals:
                log(f"phys episode {st['n']}: task values")
        except Exception as e:  # noqa: BLE001 - the episode then runs with the task's values; the log says so
            log(f"phys episode {st['n']}: override failed {type(e).__name__}: {e}")
        return out

    C._reset_env = _reset_env
    log(f"physics values per episode: {path} ({sorted(eps)})")

# ----------------------------------------------------------------------------- environment per episode
def patch_episode_env(path: str, mod) -> None:
    """per-episode environment (s7 hold episode first, then the s8 oracle episodes): set when genie asks for the
    episode's hook callbacks, i.e. before BmkJudgeHook() reads BMK_SPEC / BMK_BINDINGS and its start reads BMK_SNAPSHOT"""
    eps = json.loads(open(path).read())
    keys = sorted({k for v in eps.values() for k in v})
    base = {k: os.environ.get(k) for k in keys}
    st = {"n": -1}
    g0 = mod.get_hook_callbacks

    def get_hook_callbacks(policy):
        st["n"] += 1
        ov = eps.get(str(st["n"])) or {}
        for k in keys:
            v = ov[k] if k in ov else base[k]
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        log(f"episode {st['n']} environment: {ov or 'process values'}")
        return g0(policy)

    mod.get_hook_callbacks = get_hook_callbacks
    _episode_limits()
    log(f"environment per episode: {path} ({sorted(eps)})")


def scaled(raw, now, scale_env):
    """a StepOut / TimeOut limit while an episode runs: raw (the task's value) x BMKGEN_EP_STEPOUT_SCALE when the
    episode sets it, else the value the limit was built with (now)"""
    k = scale_env.get("BMKGEN_EP_STEPOUT_SCALE")
    if not k or raw is None:
        return now
    return type(now)(round(raw * float(k))) if isinstance(now, int) else float(raw) * float(k)


def _episode_limits() -> None:
    """outermost StepOut / TimeOut wrappers (installed after the hook's BMK_CARD_END / BMK_STEPOUT_SCALE ones): keep the
    task's raw limit, apply the episode's scale on every check"""
    from geniesim_benchmark.plugins.ader.action import common_actions as ca

    def wrap(cls, attr):                 # genie builds them as StepOut(env, max_step=...) / TimeOut(env, time_out=...)
        init0, upd0 = cls.__init__, cls.update

        def init(self, *args, **kw):
            init0(self, *args, **kw)
            limit = kw[attr] if attr in kw else (args[1] if len(args) > 1 else None)
            self._bmkgen_raw, self._bmkgen_built = limit, getattr(self, attr)

        def update(self, *args, **kw):
            if hasattr(self, "_bmkgen_raw"):
                setattr(self, attr, scaled(self._bmkgen_raw, self._bmkgen_built, os.environ))
            return upd0(self, *args, **kw)

        cls.__init__, cls.update = init, update

    wrap(ca.StepOut, "max_step")
    wrap(ca.TimeOut, "time_out")


def patch_gpu(gpu: int) -> None:
    import isaacsim
    cls = isaacsim.SimulationApp
    init0 = cls.__init__

    def __init__(self, launch_config=None, *a, **k):
        cfg = dict(launch_config or {})
        cfg.update(active_gpu=gpu, physics_gpu=gpu, multi_gpu=False)
        log(f"SimulationApp pinned to GPU {gpu}")
        init0(self, cfg, *a, **k)
        _world_device(gpu)             # Kit is up: isaacsim.core.api imports now

    cls.__init__ = __init__


def _world_device(gpu: int) -> None:
    """genie's app.py builds World(device="cuda:0") in deformable mode (FEM cloth): with physics pinned to GPU k the
    articulation tensors live on cuda:k and the first joint write died with 'Expected all tensors to be on the same
    device, cuda:3 and cuda:0' (12-05 nine_dfm2). The World gets cuda:k instead."""
    try:
        from isaacsim.core.api import World
    except Exception as e:  # noqa: BLE001 - imported later by app.py; patch on the class it uses
        log(f"World device patch skipped ({type(e).__name__}: {e})")
        return
    init0 = World.__init__

    def __init__(self, *a, **k):
        if str(k.get("device") or "").startswith("cuda"):
            k["device"] = f"cuda:{gpu}"
            log(f"World device -> cuda:{gpu}")
            _tensor_array_on_cpu()
        init0(self, *a, **k)

    World.__init__ = __init__


def _tensor_array_on_cpu() -> None:
    """a cuda World makes the Isaac core articulation API return torch tensors on the GPU; genie (written for the numpy
    backend) does np.asarray(articulation.get_joint_velocities()) etc. on the G2 WBC paths -> 'can't convert cuda:3
    device type tensor to numpy' at the first observation (12-05). np.asarray(<cuda tensor>) now copies to the host.
    A World(device=None) with GPU dynamics instead stalled at > 5 s per physics step (tools/cloth_scene_probe.py
    --world-cpu)."""
    import torch
    T = torch.Tensor
    if getattr(T, "_bmkgen_cpu_array", False):
        return
    arr0 = T.__array__

    def __array__(self, *a, **k):
        if self.device.type != "cpu":
            return arr0(self.detach().cpu(), *a, **k)
        return arr0(self, *a, **k)

    T.__array__ = __array__
    T._bmkgen_cpu_array = True
    log("torch.Tensor.__array__ copies GPU tensors to the host (numpy-backend genie code on a cuda World)")


# ----------------------------------------------------------------------------- launcher
def patch_episode_traceback(mod) -> None:
    """genie logs only str(error) of an episode that raised ("fatal episode error: ..."): print the traceback too"""
    import traceback
    ev0 = mod.TaskBenchmark.evaluate_episode

    def evaluate_episode(self, *a, **k):
        try:
            return ev0(self, *a, **k)
        except Exception:
            log("episode raised:\n" + traceback.format_exc())
            raise

    mod.TaskBenchmark.evaluate_episode = evaluate_episode


def install_ext() -> None:
    """bmkgen judge predicates (bmkgen/bmk_ext.py) + fluid signals when BMK_BINDINGS carries geo.fluid
    (bmkgen/fluid.py); before geniesim_launch's patch builds the judge hook, which validates the card"""
    sys.path.insert(0, PKG_ROOT)
    try:
        from bmkgen import fluid
        fluid.install()
    except Exception as e:  # noqa: BLE001 - a card using them then fails to load: reported by the hook
        log(f"bmkgen predicates / fluid signals not installed: {type(e).__name__}: {e}")
    try:
        from bmkgen import hook_compat
        hook_compat.install()              # held latch for old bmk mirrors (evaluate_sim_bmk 4128911 has it natively)
    except Exception as e:  # noqa: BLE001
        log(f"bmkgen hook compat not installed: {type(e).__name__}: {e}")


def bmkgen_patches(mod) -> None:
    patch_episode_traceback(mod)
    if os.environ.get("BMKGEN_EPISODE_ENV"):
        patch_episode_env(os.environ["BMKGEN_EPISODE_ENV"], mod)
    if os.environ.get("BMKGEN_PHYS_EPISODES"):
        patch_phys_episodes(os.environ["BMKGEN_PHYS_EPISODES"])
    if os.environ.get("BMKGEN_FRESH_FILES"):
        patch_fresh_files([p for p in os.environ["BMKGEN_FRESH_FILES"].split(os.pathsep) if p])
    if os.environ.get("BMKGEN_NO_RENDER") == "1":
        patch_no_render()
    if os.environ.get("BMKGEN_IDLE_FILE") and os.environ.get("BMK_SPEC"):
        patch_early_stop(os.environ["BMKGEN_IDLE_FILE"])
    if any(os.environ.get(k) for k in ("BMKGEN_FAST_HOOK", "BMKGEN_SETTLE")):
        sys.path.insert(0, PKG_ROOT)
        from bmkgen import sim_speed       # BMKGEN_FAST_HOOK / BMKGEN_SETTLE (bmkgen/sim_speed.py)
        sim_speed.install()
    if os.environ.get("BMK_CLOTH"):        # after sim_speed (it inspects StateReader.read's source)
        sys.path.insert(0, PKG_ROOT)
        from bmkgen import cloth           # FEM cloth judge signals + pin device fix (bmkgen/cloth.py)
        cloth.install()


def main():
    args = sys.argv[1:]
    if not args or not args[0].endswith(os.path.join("app", "app.py")):
        os.execv(sys.executable, [sys.executable] + args)
    if os.environ.get("BMKGEN_GPU", "").isdigit():
        patch_gpu(int(os.environ["BMKGEN_GPU"]))
    sys.path.insert(0, BMK_ROOT)
    from bmk.adapters import geniesim_launch as gl
    patch0 = gl._patch

    def _patch(mod):
        install_ext()
        patch0(mod)
        bmkgen_patches(mod)

    gl._patch = _patch                 # _Loader.exec_module looks the name up at import time of task_benchmark
    gl.main()


if __name__ == "__main__":
    main()
