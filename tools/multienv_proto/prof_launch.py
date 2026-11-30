"""Timing profiler for one genie_sim episode (multi-env feasibility study, tools/multienv_proto).
GENIESIM_PY_CMD wrapper: wraps bmkgen/sim_launch.py; when the task_benchmark module loads (bmkgen_patches), it
wraps key genie functions with wall-clock accumulators and dumps them every 15 s to $MEP_OUT/prof_<pid>.json.
No genie_sim / maxinsights / bmkgen file is modified (class attributes are patched in this process only)."""
import atexit, json, os, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PKG, "bmkgen"))
sys.path.insert(0, PKG)
OUT = os.environ.get("MEP_OUT") or "/tmp"
ST = {}
LK = threading.Lock()
T0 = time.time()


def add(key, dt):
    with LK:
        s = ST.get(key)
        if s is None:
            s = ST[key] = [0, 0.0, 0.0]
        s[0] += 1; s[1] += dt
        if dt > s[2]:
            s[2] = dt


def wrap(cls, name, key=None):
    f = getattr(cls, name, None)
    if f is None:
        print(f"[mep] no {cls.__name__}.{name}", flush=True); return
    key = key or f"{cls.__name__}.{name}"
    def w(*a, **k):
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            add(key, time.perf_counter() - t)
    w.__wrapped__ = f
    setattr(cls, name, w)


def dump():
    with LK:
        d = {k: {"n": v[0], "total_s": round(v[1], 3), "mean_ms": round(1e3 * v[1] / max(v[0], 1), 3), "max_ms": round(1e3 * v[2], 1)}
             for k, v in sorted(ST.items())}
    d["_wall_s"] = round(time.time() - T0, 1)
    tmp = os.path.join(OUT, f".prof_{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1)
    os.replace(tmp, os.path.join(OUT, f"prof_{os.getpid()}.json"))


def loop():
    while True:
        time.sleep(15)
        try:
            dump()
        except Exception as e:
            print(f"[mep] dump failed {e}", flush=True)


def install():
    from isaacsim.core.api import World, SimulationContext
    from geniesim_benchmark.app.controllers.api_core import APICore
    from geniesim_benchmark.benchmark.envs.pi_env import PiEnv
    from geniesim_benchmark.benchmark.policy.corobotpolicy import CoRobotPolicy
    from geniesim_benchmark.utils.data_courier import DataCourier
    from geniesim_benchmark.benchmark import task_benchmark as tb
    from bmk.adapters.geniesim_hook import BmkJudgeHook, StateReader
    for c in {World, SimulationContext}:
        if "step" in vars(c):
            wrap(c, "step", f"{c.__name__}.step(kit_update)")
    for n in ("physics_step", "on_ros_tick", "run_on_physics_loop", "set_joint_positions_batched", "get_obs_bundle",
              "get_link_world_pose", "_reset_env", "render_step"):
        wrap(APICore, n)
    for n in ("step", "get_observation", "reset", "_wait_robot_settled", "_wait_arm_settled", "_chassis_servo_tick",
              "apply_chassis_target"):
        wrap(PiEnv, n)
    for n in ("act", "infer"):
        wrap(CoRobotPolicy, n)
    wrap(DataCourier, "sleep")
    wrap(BmkJudgeHook, "_on_tick")
    wrap(BmkJudgeHook, "step_callback")
    wrap(StateReader, "read")
    wrap(tb.TaskBenchmark, "evaluate_episode")
    threading.Thread(target=loop, daemon=True).start()
    atexit.register(dump)
    print(f"[mep] profiler installed -> {OUT}", flush=True)


import sim_launch as SL  # noqa: E402  (bmkgen/sim_launch.py)
_bp0 = SL.bmkgen_patches


def bmkgen_patches(mod):
    _bp0(mod)
    try:
        install()
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"[mep] install failed {e}", flush=True)


SL.bmkgen_patches = bmkgen_patches
if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or not args[0].endswith(os.path.join("app", "app.py")):
        os.execv(sys.executable, [sys.executable] + args)
    SL.main()
