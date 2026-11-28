"""Wall-clock profiler for one genie_sim episode (GENIESIM_PY_CMD wrapper around bmkgen/sim_launch.py).

tools/profile/prof_python is the GENIESIM_PY_CMD; tools/profile/run_episode.py --profile sets it up. When genie's
task_benchmark module loads (sim_launch.bmkgen_patches), the functions in TARGETS are wrapped with accumulators
(count, total, max; per thread-independent key) and dumped every 15 s and at exit to $BMKGEN_PROF_OUT/prof_<pid>.json.
Only class / module attributes of this process are replaced: no genie_sim, maxinsights or bmkgen file changes.

Extra: every PiEnv._wait_robot_settled call is logged to $BMKGEN_PROF_OUT/settle.jsonl (sim time spent, result, and
which of genie's settle criteria still fail at the end: arm error, gripper motion, chassis xy / yaw / speed).
BMKGEN_PROF_TARGETS="mod:Class.attr,mod:func,..." adds targets; BMKGEN_PROF_SETTLE=0 turns the settle log off (it
costs two extra observation round trips per settle wait). BMKGEN_GPU pins Isaac to that GPU if sim_launch does not."""
import atexit
import importlib
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PKG, "bmkgen"))
sys.path.insert(0, PKG)
OUT = os.environ.get("BMKGEN_PROF_OUT") or "/tmp"
ST = {}
LK = threading.Lock()
T0 = time.time()
GB = "geniesim_benchmark."
TARGETS = [
    ("isaacsim.core.api", "World.step", "kit_update(World.step)"),
    (GB + "app.controllers.api_core", "APICore.physics_step", None),
    (GB + "app.controllers.api_core", "APICore.on_ros_tick", None),
    (GB + "app.controllers.api_core", "APICore.render_step", None),
    (GB + "app.controllers.api_core", "APICore.run_on_physics_loop", "worker:run_on_physics_loop(wait)"),
    (GB + "app.controllers.api_core", "APICore.set_joint_positions_batched", None),
    (GB + "app.controllers.api_core", "APICore.get_obs_bundle", None),
    (GB + "app.controllers.api_core", "APICore._reset_env", None),
    (GB + "app.controllers.api_core", "APICore.get_obj_world_pose", None),
    (GB + "app.controllers.api_core", "APICore._get_joint_state_dict", None),
    (GB + "benchmark.envs.pi_env", "PiEnv.step", "worker:PiEnv.step"),
    (GB + "benchmark.envs.pi_env", "PiEnv.get_observation", None),
    (GB + "benchmark.envs.pi_env", "PiEnv.reset", None),
    (GB + "benchmark.envs.pi_env", "PiEnv._wait_robot_settled", "worker:PiEnv._wait_robot_settled"),
    (GB + "benchmark.envs.pi_env", "PiEnv._chassis_servo_tick", None),
    (GB + "benchmark.envs.pi_env", "PiEnv.apply_chassis_target", None),
    (GB + "benchmark.policy.corobotpolicy", "CoRobotPolicy.infer", "worker:policy_round_trip(infer)"),
    (GB + "benchmark.policy.corobotpolicy", "CoRobotPolicy.act", None),
    (GB + "benchmark.task_benchmark", "TaskBenchmark.evaluate_episode", None),
    ("bmk.adapters.geniesim_hook", "BmkJudgeHook._on_tick", "hook:_on_tick"),
    ("bmk.adapters.geniesim_hook", "ContactCollector.poll", "hook:contacts.poll"),
    ("bmk.adapters.geniesim_hook", "StateReader.read", "hook:StateReader.read"),
    ("bmk.adapters.geniesim_hook", "StateReader.write_targets", "hook:write_targets"),
    ("bmk.adapters.geniesim_hook", "StateReader._joint_state", "hook:_joint_state"),
    ("bmk.adapters.geniesim_signals", "SignalReader.augment", "hook:signals.augment"),
    ("bmk.adapters.geniesim_hook", "state_to_dict", "hook:state_to_dict"),
    ("isaacsim.core.utils.bounds", "compute_aabb", "hook:compute_aabb"),
    ("isaacsim.core.utils.bounds", "create_bbox_cache", "hook:create_bbox_cache"),
]


def add(key, dt):
    with LK:
        s = ST.get(key)
        if s is None:
            s = ST[key] = [0, 0.0, 0.0]
        s[0] += 1
        s[1] += dt
        if dt > s[2]:
            s[2] = dt


def wrap(owner, name, key):
    f = getattr(owner, name, None)
    if f is None or getattr(f, "_bmkgen_prof", False):
        return False

    def w(*a, **k):
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            add(key, time.perf_counter() - t)
    w.__wrapped__ = f
    w._bmkgen_prof = True
    if isinstance(owner, type) and isinstance(owner.__dict__.get(name), staticmethod):
        w = staticmethod(w)
    setattr(owner, name, w)
    return True


def dump():
    with LK:
        d = {k: {"n": v[0], "total_s": round(v[1], 3), "mean_ms": round(1e3 * v[1] / max(v[0], 1), 3),
                 "max_ms": round(1e3 * v[2], 1)} for k, v in sorted(ST.items())}
    d["_wall_s"] = round(time.time() - T0, 1)
    if THR:
        with LK:
            d["_threads"] = json.loads(json.dumps(THR))
    tmp = os.path.join(OUT, f".prof_{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1)
    os.replace(tmp, os.path.join(OUT, f"prof_{os.getpid()}.json"))


def _loop():
    while True:
        time.sleep(15)
        try:
            dump()
        except Exception as e:  # noqa: BLE001
            print(f"[prof] dump failed: {e}", flush=True)


def settle_diag():
    """log why genie's free-base settle wait ends (criteria copied from PiEnv._wait_robot_settled)"""
    import numpy as np
    from geniesim_benchmark.benchmark.envs import pi_env as P
    f0 = P.PiEnv._wait_robot_settled
    fh = open(os.path.join(OUT, "settle.jsonl"), "a")

    def w(self, *, arm=None, waist=None, head=None, gripper=None):
        b0 = self.data_courier.get_obs_bundle(fetch_images=False, link_names=("base_link",))
        t0, w0 = float(b0["simulation_time"]), time.perf_counter()
        eps = float(self.cfg.get("infer_settle_eps", 1e-2))
        tj = {}
        for g, vals in (("arm", arm), ("waist", waist), ("head", head)):
            if vals is not None:
                tj.update(zip(self.cfg[g + "_joints"], map(float, vals)))
        fingers = list(self.cfg["gripper_joints"]) if gripper is not None else []
        cnt = {"samples": 0, "joint_err": 0, "joint_moving": 0, "finger_moving": 0, "xy": 0, "yaw": 0, "v": 0, "w": 0}
        prev = [None]
        dc = self.data_courier
        g0 = dc.get_obs_bundle

        def probe(*a, **k):          # same criteria as genie's loop, counted per sample
            b = g0(*a, **k)
            try:
                js = b.get("joint_state") or {}
                cnt["samples"] += 1
                cur = {n: js.get(n) for n in list(tj) + fingers}
                if any(abs(js[n] - v) >= eps for n, v in tj.items() if n in js):
                    cnt["joint_err"] += 1
                if prev[0] is not None:
                    if any(abs(cur[n] - prev[0][n]) >= eps * 0.1 for n in tj if cur[n] is not None and prev[0][n] is not None):
                        cnt["joint_moving"] += 1
                    if any(abs(cur[n] - prev[0][n]) >= eps * 0.1 for n in fingers if cur[n] is not None and prev[0][n] is not None):
                        cnt["finger_moving"] += 1
                prev[0] = cur
                tg, m = self._chassis_prev_target, b.get("chassis_motion")
                if tg is not None and m is not None:
                    cnt["xy"] += int(float(np.linalg.norm(np.asarray(tg[:2]) - m["position"][:2])) >= 0.002)
                    cnt["yaw"] += int(abs(P._normalize_angle(tg[2] - P._quat_wxyz_to_yaw(m["orientation"]))) >= np.deg2rad(0.1))
                    cnt["v"] += int(float(np.linalg.norm(m["linear_velocity"][:2])) >= 0.005)
                    cnt["w"] += int(abs(float(m["angular_velocity"][2])) >= 0.005)
            except Exception:
                pass
            return b
        dc.get_obs_bundle = probe
        try:
            ok = f0(self, arm=arm, waist=waist, head=head, gripper=gripper)
        finally:
            del dc.get_obs_bundle
        b = self.data_courier.get_obs_bundle(fetch_images=False, link_names=("base_link",))
        js = b.get("joint_state") or {}
        rec = {"step": int(getattr(self, "current_step", -1)), "ok": bool(ok), "sim_s": round(float(b["simulation_time"]) - t0, 3),
               "wall_s": round(time.perf_counter() - w0, 3), "timeout": float(self.cfg.get("infer_settle_timeout", 2.0))}
        errs = {}
        for g, vals in (("arm", arm), ("waist", waist), ("head", head)):
            if vals is not None:
                e = [abs(js[n] - float(v)) for n, v in zip(self.cfg[g + "_joints"], vals) if n in js]
                if e:
                    errs[g] = round(max(e), 4)
        rec["joint_err"] = errs
        rec["fail_counts"] = cnt
        tgt, m = self._chassis_prev_target, b.get("chassis_motion")
        if tgt is not None and m is not None:
            rec["chassis_xy_mm"] = round(1e3 * float(np.linalg.norm(np.asarray(tgt[:2]) - m["position"][:2])), 2)
            rec["chassis_yaw_deg"] = round(float(np.degrees(abs(P._normalize_angle(tgt[2] - P._quat_wxyz_to_yaw(m["orientation"]))))), 3)
            rec["chassis_v_mm_s"] = round(1e3 * float(np.linalg.norm(m["linear_velocity"][:2])), 2)
            rec["chassis_w"] = round(abs(float(m["angular_velocity"][2])), 4)
        fh.write(json.dumps(rec, default=float) + "\n")
        fh.flush()
        return ok
    w._bmkgen_prof = True
    P.PiEnv._wait_robot_settled = w


THR = {}


def thread_audit():
    """BMKGEN_PROF_THREADS=1: count PhysX-writing calls per thread (Isaac core prims / controllers); for calls off the
    Kit main thread keep the genie call site. Writes threads.json next to the timings (dumped with them)."""
    import traceback
    from isaacsim.core import prims as CP
    from isaacsim.core.api.controllers import articulation_controller as AC
    main = threading.main_thread()
    names = {"SingleArticulation": ["set_joint_positions", "set_joint_velocities", "set_joint_efforts", "apply_action",
                                    "set_world_pose", "set_linear_velocity", "set_angular_velocity"],
             "Articulation": ["set_joint_position_targets", "set_joint_velocity_targets", "set_joint_positions",
                              "set_joint_velocities", "set_joint_efforts", "set_world_poses", "set_velocities", "apply_action"],
             "SingleRigidPrim": ["set_world_pose", "set_linear_velocity", "set_angular_velocity"],
             "RigidPrim": ["set_world_poses", "set_velocities", "set_linear_velocities", "set_angular_velocities"],
             "SingleXFormPrim": ["set_world_pose", "set_local_pose"]}
    targets = [(getattr(CP, c), m) for c, ms in names.items() if hasattr(CP, c) for m in ms]
    targets += [(AC.ArticulationController, "apply_action")]
    for cls, m in targets:
        f = cls.__dict__.get(m)
        if f is None:
            continue

        def w(*a, __f=f, __k=f"{cls.__name__}.{m}", **k):
            t = threading.current_thread()
            key = f"{__k} @ {'main' if t is main else t.name}"
            with LK:
                r = THR.setdefault(key, {"n": 0})
                r["n"] += 1
                if t is not main and "site" not in r:
                    fr = [x for x in traceback.extract_stack()[:-1] if "geniesim" in x.filename or "bmk" in x.filename]
                    r["site"] = [f"{os.path.basename(x.filename)}:{x.lineno} {x.name}" for x in fr[-4:]]
            return __f(*a, **k)
        setattr(cls, m, w)


def install():
    extra = [x for x in (os.environ.get("BMKGEN_PROF_TARGETS") or "").split(",") if x]
    tg = TARGETS + [(x.split(":")[0], x.split(":")[1], None) for x in extra]
    n = 0
    for mod, attr, key in tg:
        try:
            m = importlib.import_module(mod)
            owner, name = m, attr
            if "." in attr:
                cls, name = attr.split(".", 1)
                owner = getattr(m, cls)
            n += wrap(owner, name, key or attr)
        except Exception as e:  # noqa: BLE001
            print(f"[prof] skip {mod}:{attr} ({type(e).__name__}: {e})", flush=True)
    if os.environ.get("BMKGEN_PROF_SETTLE", "1") == "1":
        try:
            settle_diag()
        except Exception as e:  # noqa: BLE001
            print(f"[prof] settle diag not installed: {e}", flush=True)
    if os.environ.get("BMKGEN_PROF_THREADS") == "1":
        try:
            thread_audit()
        except Exception as e:  # noqa: BLE001
            print(f"[prof] thread audit not installed: {e}", flush=True)
    threading.Thread(target=_loop, daemon=True).start()
    atexit.register(dump)
    print(f"[prof] {n} functions wrapped -> {OUT}", flush=True)


import sim_launch as SL  # noqa: E402  (bmkgen/sim_launch.py)

_bp0 = SL.bmkgen_patches


def bmkgen_patches(mod):
    _bp0(mod)
    try:
        install()
    except Exception as e:  # noqa: BLE001 - never break the episode for the profiler
        print(f"[prof] install failed: {type(e).__name__}: {e}", flush=True)


SL.bmkgen_patches = bmkgen_patches

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or not args[0].endswith(os.path.join("app", "app.py")):
        os.execv(sys.executable, [sys.executable] + args)
    gpu = os.environ.get("BMKGEN_GPU", "")
    if gpu.isdigit() and not hasattr(SL, "patch_gpu"):     # sim_launch without the devbox GPU pin: same pin here
        import isaacsim
        _init0 = isaacsim.SimulationApp.__init__

        def _init(self, launch_config=None, *a, **k):
            cfg = dict(launch_config or {})
            cfg.update(active_gpu=int(gpu), physics_gpu=int(gpu), multi_gpu=False)
            print(f"[prof] SimulationApp pinned to GPU {gpu}", flush=True)
            _init0(self, cfg, *a, **k)
        isaacsim.SimulationApp.__init__ = _init
    SL.main()
