"""Per-process speed-ups for bmkgen's genie_sim episodes (opt-in by environment variable, installed by sim_launch.py
when genie's task_benchmark module loads). genie_sim and evaluate_sim_bmk files are not modified: class / module
attributes of this process are replaced. Measured effect: docs/USAGE.md section 1.2 (2026-11-28, 4-GPU devbox).

BMKGEN_FAST_HOOK=1 | verify
  The bmk judge hook (maxinsights bmk/adapters/geniesim_hook.py) reads every tracked object at the judge rate (20 Hz):
  get_obj_world_pose + compute_aabb, for every child of /World/Objects - 33 objects in the kosmo teahouse, most of them
  resting (PhysX sleeping bodies keep their transforms unchanged). Per object, a signature is read first: the USD local
  transform of the object root and of every rigid body under it (the transforms PhysX writes; the subtree's geometry is
  fixed). Pose and AABB are recomputed only when the signature changed since the last read, else the previous values are
  returned (copies). Both functions read the same USD transforms, so an unchanged signature gives the same result:
  frames stay identical to the original reader's. Only calls on the Kit / physics thread use the cache (genie's
  benchmark worker thread reads object poses too, concurrently with PhysX writing transforms: a torn read there must
  not be cached; in verify runs it showed as 2 pose mismatches in 34.7 M checks before this rule). Robot links (geniesim_signals) and every other caller are untouched.
  The PhysX contact report (polled every physics step) converts each actor id to a path string; those conversions are
  cached per episode (PhysicsSchemaTools.intToSdfPath is a pure function of the id). Caches are dropped at every
  episode start (StateReader.setup).
  `verify`: on every cache hit the value is also computed the original way and compared (exact equality); the original
  value is returned, and the counts go to <hook out dir>/bmkgen_fast_hook.json
  ({"aabb": [hits, mismatches], "pose": [...], "contact_paths": [...], "aabb_miss": n, "pose_miss": n}).
  Not used (original reader kept) when the hook runs features that move objects outside physics
  (BMK_HUMAN, BMK_NAV_ACTORS, BMK_PERTURB, BMK_RESTORE, BMK_SELFTEST, BMK_INIT) or when the hook code it relies on
  changed (source checks below; logged).

BMKGEN_SETTLE=<json>  e.g. {"stall_s": 0.25}
  genie's free-base settle wait (PiEnv._wait_robot_settled, before every inference) waits until the arm is within
  infer_settle_eps of its targets and the chassis within 2 mm / 0.1 deg of its servo target, else until its timeout
  (2.0 sim s). On the G2 40 % of the waits never converge (arm held 0.034 rad off target by contact, chassis parked
  0.1-0.2 deg off) and run the full 2 s: 50-60 % of an oracle episode's sim time (2026-11-28, docs/USAGE.md 1.2).
  "stall_s": additionally end the wait once nothing moves any more - every target joint changes by less than
  SETTLE_STALL_EPS rad between samples (fingers: SETTLE_STALL_FINGER_EPS, a held object makes them jitter) and the chassis is below genie's own speed limits (5 mm/s, 0.005 rad/s) - for
  stall_s sim seconds. Convergence, timeout and the warning stay genie's; a base still driving to its target keeps the
  wait going (a plain shorter timeout cut those and the G2 fell over: 1 of 3 test episodes). genie's function is
  replicated with that one addition (source check SETTLE_SHA; not installed if genie's version differs).
  "timeout" / "eps" / "stable_time" set genie's own robot config entries infer_settle_timeout / infer_settle_eps /
  infer_settle_stable_time (ROBOT_CONFIGS, read by PiEnv at env creation).
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import threading

MOVERS = ("BMK_HUMAN", "BMK_NAV_ACTORS", "BMK_PERTURB", "BMK_RESTORE", "BMK_SELFTEST", "BMK_INIT")
ON_REPORT_SHA = "44fa153a3cd7"   # 12-05: + contact normals (self.normals, gh._unit)
MAIN = threading.main_thread()      # Kit / physics thread: the hook reads there; other threads (genie's benchmark worker
                                    # also reads poses, racing PhysX's USD writes) always get the original computation      # ContactCollector._on_report as replicated in _on_report below


def log(msg: str) -> None:
    print(f"[bmkgen] {msg}", flush=True)


def _src_sha_file(path: str, cls_name: str, name: str) -> str:
    """short sha1 of a method's source text (as written in the file)"""
    src = open(path).read()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.ClassDef) and n.name == cls_name:
            for f in n.body:
                if isinstance(f, ast.FunctionDef) and f.name == name:
                    return hashlib.sha1(ast.get_source_segment(src, f).encode()).hexdigest()[:12]
    return ""


def _src_sha(cls, name: str) -> str:
    return _src_sha_file(inspect.getsourcefile(cls), cls.__name__, name)


# ----------------------------------------------------------------------------- fast hook
class _Cache:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.bodies = {}          # object root -> [Xformable of the root and of each rigid body under it]
        self.root_of = {}         # pose path -> object root
        self.aabb, self.pose, self.paths = {}, {}, {}
        self.stats = {"aabb": [0, 0], "pose": [0, 0], "contact_paths": [0, 0], "aabb_miss": 0, "pose_miss": 0}

    def sig(self, root):
        return tuple(x.GetLocalTransformation() for x in self.bodies[root])


C = _Cache()


def _same(a, b) -> bool:
    import numpy as np
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return np.array_equal(np.asarray(a), np.asarray(b))


def _copy(v):
    import copy
    return copy.deepcopy(v)


def _gated(store, key, root, compute, verify, stat):
    """value of compute() unless the object's transform signature is unchanged since it was stored"""
    sig = C.sig(root)
    hit = store.get(key)
    if hit is not None and hit[0] == sig:
        C.stats[stat][0] += 1
        if verify:
            v = compute()
            C.stats[stat][1] += not _same(v, hit[1])
            return v
        return _copy(hit[1])
    v = compute()
    store[key] = (sig, _copy(v))
    C.stats[stat + "_miss"] += 1
    return v


def patch_fast_hook(mode: str) -> None:
    verify = mode == "verify"
    movers = [k for k in MOVERS if os.environ.get(k)]
    if movers:
        log(f"fast hook off: {movers} may move objects outside physics")
        return
    from bmk.adapters import geniesim_hook as gh
    from isaacsim.core.utils import bounds as B
    from geniesim_benchmark.app.controllers.api_core import APICore

    rsrc = inspect.getsource(gh.StateReader.read)
    if "compute_aabb(cache, prim_path=root)" not in rsrc or "self.api.get_obj_world_pose(self._pose_path(root))" not in rsrc \
            or not hasattr(gh.StateReader, "_pose_path"):
        log("fast hook off: StateReader.read no longer reads objects the way this patch assumes")
        return

    setup0 = gh.StateReader.setup

    def setup(self):
        setup0(self)
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import Usd, UsdGeom, UsdPhysics
        stage = get_current_stage()
        with C.lock:
            C.reset()
            for oid, root in self.objects.items():
                rp = stage.GetPrimAtPath(root)
                if not rp or not rp.IsValid():
                    continue
                xs = [UsdGeom.Xformable(p) for p in Usd.PrimRange(rp)
                      if p == rp or p.HasAPI(UsdPhysics.RigidBodyAPI)]
                if all(x for x in xs):
                    C.bodies[root] = xs
                    C.root_of[self._pose_path(root)] = root
        log(f"fast hook{' (verify)' if verify else ''}: {len(C.bodies)} of {len(self.objects)} objects read only when "
            f"their transforms change ({sum(len(v) for v in C.bodies.values())} transforms per signature read)")

    gh.StateReader.setup = setup

    aabb0 = B.compute_aabb

    def compute_aabb(bbox_cache, prim_path, include_children=False):
        root = str(prim_path)
        if root not in C.bodies or threading.current_thread() is not MAIN:
            return aabb0(bbox_cache, prim_path, include_children)
        return _gated(C.aabb, (root, bool(include_children)), root,
                      lambda: aabb0(bbox_cache, prim_path, include_children), verify, "aabb")

    B.compute_aabb = compute_aabb

    pose0 = APICore.get_obj_world_pose

    def get_obj_world_pose(self, prim_path, *a, **k):
        root = C.root_of.get(prim_path) if isinstance(prim_path, str) and not a and not k \
            and threading.current_thread() is MAIN else None
        if root is None:
            return pose0(self, prim_path, *a, **k)
        return _gated(C.pose, prim_path, root, lambda: pose0(self, prim_path), verify, "pose")

    APICore.get_obj_world_pose = get_obj_world_pose

    if _src_sha(gh.ContactCollector, "_on_report") == ON_REPORT_SHA:
        gh.ContactCollector._on_report = _on_report_factory(verify)
        contacts = "contact paths cached"
    elif hasattr(gh.ContactCollector, "_path"):      # evaluate_sim_bmk since 12-17: per collider sums, paths cached by the hook itself
        contacts = "contact report: the hook's own (it caches the paths)"
    else:
        contacts = "contact report unchanged (ContactCollector._on_report differs from the replicated version)"

    end0 = gh.BmkJudgeHook.end_callback

    def end_callback(self, env, _, reason=None):
        try:
            od = getattr(self, "out_dir", None)
            if od is not None and not getattr(self, "ended", True):
                (od / "bmkgen_fast_hook.json").write_text(json.dumps({"mode": mode, **C.stats}))
                log(f"fast hook stats {C.stats}")
        except Exception as e:  # noqa: BLE001
            log(f"fast hook stats not written: {e}")
        return end0(self, env, _, reason=reason)

    gh.BmkJudgeHook.end_callback = end_callback
    log(f"fast hook installed ({mode}): object pose / AABB gated by their transforms; {contacts}")


def _on_report_factory(verify: bool):
    """geniesim_hook.ContactCollector._on_report (sha ON_REPORT_SHA) with the actor id -> path conversion cached"""
    import math
    from pxr import PhysicsSchemaTools
    from bmk.adapters import geniesim_hook as gh
    _unit = gh._unit

    def path_of(i):
        p = C.paths.get(i)
        if p is None or verify:
            v = str(PhysicsSchemaTools.intToSdfPath(i))
            if p is None:
                C.paths[i] = v
            else:
                C.stats["contact_paths"][0] += 1
                C.stats["contact_paths"][1] += v != p
            return v
        C.stats["contact_paths"][0] += 1
        return p

    def _on_report(self, headers, data):
        with self.lock:
            for h in headers:
                a = path_of(h.actor0)
                b = path_of(h.actor1)
                key = (a, b) if a < b else (b, a)
                t = int(h.type)
                if t == 1:
                    self.pairs.pop(key, None)
                    self.normals.pop(key, None)
                    continue
                ix = iy = iz = 0.0
                nx = ny = nz = 0.0
                sgn = 1.0 if key[0] == a else -1.0
                for d in data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]:
                    imp = d.impulse
                    ix += float(getattr(imp, "x", imp[0])); iy += float(getattr(imp, "y", imp[1]))
                    iz += float(getattr(imp, "z", imp[2]))
                    nv = getattr(d, "normal", None)
                    if nv is not None:
                        u = _unit((float(getattr(nv, "x", nv[0])), float(getattr(nv, "y", nv[1])), float(getattr(nv, "z", nv[2]))))
                        if u is not None:
                            nx += sgn * u[0]; ny += sgn * u[1]; nz += sgn * u[2]
                m = math.sqrt(ix * ix + iy * iy + iz * iz)
                self.pairs[key] = m
                if h.num_contact_data:
                    self.normals[key] = (nx, ny, nz)
                self.peak[key] = max(self.peak.get(key, 0.0), m)
    return _on_report


# ----------------------------------------------------------------------------- settle wait
SETTLE_KEYS = {"timeout": "infer_settle_timeout", "eps": "infer_settle_eps", "stable_time": "infer_settle_stable_time"}
SETTLE_SHA = "2726ad9935a3"          # PiEnv._wait_robot_settled as replicated in _settle_factory
SETTLE_STALL_EPS = 1e-3               # rad between samples = genie's own "stable sample" bound (eps * 0.1)
SETTLE_STALL_FINGER_EPS = 1e-2        # fingers holding an object jitter above 1e-3 rad per sample; closing moves ~3e-2


def patch_settle(spec: str) -> None:
    from geniesim_benchmark.utils import name_utils as N
    d = json.loads(spec)
    bad = sorted(set(d) - set(SETTLE_KEYS) - {"stall_s"})
    if bad:
        raise ValueError(f"BMKGEN_SETTLE: unknown keys {bad} (known: {sorted(SETTLE_KEYS) + ['stall_s']})")
    for name, cfg in N.ROBOT_CONFIGS.items():
        for k, v in d.items():
            if k in SETTLE_KEYS:
                cfg[SETTLE_KEYS[k]] = float(v)
    msg = [f"{SETTLE_KEYS[k]}={v}" for k, v in d.items() if k in SETTLE_KEYS]
    if d.get("stall_s") is not None:
        from geniesim_benchmark.benchmark.envs import pi_env as P
        if _src_sha(P.PiEnv, "_wait_robot_settled") == SETTLE_SHA:
            P.PiEnv._wait_robot_settled = _settle_factory(P, float(d["stall_s"]))
            msg.append(f"stall exit after {d['stall_s']} sim s without motion")
        else:
            msg.append("stall exit NOT installed (PiEnv._wait_robot_settled differs from the replicated version)")
    log(f"settle wait: {', '.join(msg)}")


def _settle_factory(P, stall_s: float):
    """genie PiEnv._wait_robot_settled (sha SETTLE_SHA) + the stall exit (marked below)"""
    import time
    import numpy as np
    logger = P.logger
    _normalize_angle, _quat_wxyz_to_yaw = P._normalize_angle, P._quat_wxyz_to_yaw

    def _wait_robot_settled(self, *, arm=None, waist=None, head=None, gripper=None):
        eps = float(self.cfg.get("infer_settle_eps", 1e-2))
        timeout = float(self.cfg.get("infer_settle_timeout", 2.0))
        stable_for = float(self.cfg.get("infer_settle_stable_time", 0.1))
        targets = {}
        for group, values in (("arm", arm), ("waist", waist), ("head", head)):
            if values is not None:
                targets.update(zip(self.cfg[group + "_joints"], map(float, values)))
        fingers = self.cfg["gripper_joints"] if gripper is not None else []
        previous = None
        stable_since = None
        prev_all, still_since = None, None                                  # bmkgen stall exit
        stall_eps = np.array([SETTLE_STALL_EPS] * len(targets) + [SETTLE_STALL_FINGER_EPS] * len(fingers))
        deadline = time.monotonic() + float(self.cfg.get("infer_settle_wall_timeout", 30.0))
        start_sim = None
        while time.monotonic() < deadline:
            self.api_core.check_chassis_servo()
            bundle = self.data_courier.get_obs_bundle(fetch_images=False, link_names=("base_link",))
            js = bundle.get("joint_state") or {}
            now = float(bundle["simulation_time"])
            if start_sim is None:
                start_sim = now
            if now - start_sim >= timeout:
                break
            names = list(targets) + list(fingers)
            ready = all(n in js and np.isfinite(js[n]) for n in names)
            # ---- bmkgen stall exit: joints and chassis no longer move
            have = all(n in js and np.isfinite(js[n]) for n in names)
            cur_all = np.array([js[n] for n in names]) if have else None
            still = have and prev_all is not None and bool(np.all(np.abs(cur_all - prev_all) < stall_eps))
            prev_all = cur_all
            # ----
            if ready:
                joint_errors = (abs(js[n] - target) for n, target in targets.items())
                ready = all(e < eps for e in joint_errors)
                current = np.array([js[n] for n in names])
                ready = ready and previous is not None and np.all(np.abs(current - previous) < eps * 0.1)
                previous = current
            motion = bundle.get("chassis_motion")
            target = self._chassis_prev_target
            if target is not None:
                if motion is None:
                    ready = False
                    still = False                                           # bmkgen stall exit
                else:
                    xy = np.linalg.norm(np.asarray(target[:2]) - motion["position"][:2])
                    yaw = abs(_normalize_angle(target[2] - _quat_wxyz_to_yaw(motion["orientation"])))
                    ready = ready and xy < 0.002 and yaw < np.deg2rad(0.1)
                    ready = ready and np.linalg.norm(motion["linear_velocity"][:2]) < 0.005
                    ready = ready and abs(motion["angular_velocity"][2]) < 0.005
                    still = still and np.linalg.norm(motion["linear_velocity"][:2]) < 0.005 \
                        and abs(motion["angular_velocity"][2]) < 0.005             # bmkgen stall exit
            stable_since = (stable_since if stable_since is not None else now) if ready else None
            if stable_since is not None and now - stable_since >= stable_for:
                return True
            # ---- bmkgen stall exit
            still_since = (still_since if still_since is not None else now) if still else None
            if still_since is not None and now - still_since >= stall_s:
                return False
            # ----
            time.sleep(0.01)
        logger.warning(f"robot did not settle within {timeout:.2f} simulation seconds before observation")
        return False

    return _wait_robot_settled


def install() -> None:
    if os.environ.get("BMKGEN_SETTLE"):
        patch_settle(os.environ["BMKGEN_SETTLE"])
    mode = os.environ.get("BMKGEN_FAST_HOOK", "")
    if mode in ("1", "verify"):
        patch_fast_hook(mode)
