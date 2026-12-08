"""cuRobo motion planner process for the R1 Pro reference solution (bmkgen/oracle_server_r1pro.py): whole joint
trajectories (torso_joint1-3 + right arm) with world + self collision, seeded with the robot's actual joints, instead
of per-point IK + interpolation. Runs in the cuRobo venv (bmkgen.curobo_env.default_curobo_python()); the oracle talks
to it over stdin / stdout, one JSON object per line (PlannerClient). cuRobo v0.7.8 MotionGen (MESH collision checker:
oriented boxes + triangle meshes from the task USD, bmkgen.curobo_env.SceneGeom).

  <curobo python> -m bmkgen.curobo_planner          # server (stdin / stdout); log on stderr

requests
  {"cmd": "init", "urdf", "usd", "lock": {joint: rad}}                       -> {"ok", "t", "scene": summary}
  {"cmd": "plan", "start": {joint: rad}, "base_T": 4x4 world base_link, "obj_T": {name: 4x4},
   "exclude": [obj names], "goal": {"T": 4x4 link7 in base} | {"q": {joint: rad}},
   "constraint": null | {"type": "linear", "axis": 0|1|2, "frame": "goal"|"base"} | {"type": "orient"},
   "disable": [link names] (no world collision for them), "attach": [[x,y,z,r] ...] | null | "keep",
   "check_start": bool, "attempts": int}
     -> {"ok", "status", "names", "q": rows (interpolation_dt), "dt", "t_plan"}
  {"cmd": "quit"}
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INTERP_DT = 1.0 / 30.0


# ---------------------------------------------------------------------------------------------------- server
class Server:
    def __init__(self):
        self.mg = None

    def init(self, req):
        import torch
        from curobo.geom.types import WorldConfig
        from curobo.types.base import TensorDeviceType
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig
        from bmkgen import curobo_env as CE
        t0 = time.time()
        self.CE = CE
        self.torch = torch
        self.ta = TensorDeviceType()
        self.sg = CE.SceneGeom.from_usd(req["usd"]) if req.get("usd") else None
        self.lock = dict(CE.R1_LOCK_DEFAULT, **(req.get("lock") or {}))
        self.cfg = CE.r1pro_robot_cfg(req["urdf"], lock=self.lock)
        # empty world with room for the crop (boxes / meshes counted at init from a typical crop)
        w0 = WorldConfig.from_dict({"cuboid": {"dummy": {"dims": [0.01, 0.01, 0.01], "pose": [5, 5, -5, 1, 0, 0, 0]}}})
        mgc = MotionGenConfig.load_from_robot_config(
            self.cfg, w0, self.ta, collision_cache={"obb": int(req.get("n_obb", 1200)), "mesh": int(req.get("n_mesh", 120))},
            interpolation_dt=INTERP_DT, use_cuda_graph=False, num_trajopt_seeds=4, num_ik_seeds=48,
            num_graph_seeds=4, collision_activation_distance=0.015, self_collision_check=True,
            self_collision_opt=True, position_threshold=0.004, rotation_threshold=0.03,
            maximum_trajectory_dt=0.25, trajopt_tsteps=40, interpolation_steps=8000)
        self.mg = MotionGen(mgc)
        self.mg.warmup(enable_graph=False, warmup_js_trajopt=False)
        self.names = list(self.mg.kinematics.joint_names)
        self.world_key = None
        self.attached = None
        return {"ok": True, "t": round(time.time() - t0, 2), "names": self.names,
                "scene": self.sg.summary() if self.sg else None}

    def _world(self, req):
        from curobo.geom.types import WorldConfig
        if self.sg is None:
            return 0, 0
        base_T = np.asarray(req["base_T"], float)
        obj_T = {k: np.asarray(v, float) for k, v in (req.get("obj_T") or {}).items()}
        excl = sorted(req.get("exclude") or [])
        key = (np.round(base_T, 3).tobytes(), tuple(excl),
               tuple((k, np.round(v, 3).tobytes()) for k, v in sorted(obj_T.items())))
        if key != self.world_key:
            w = self.sg.world(base_T, obj_T, exclude=excl, radius=float(req.get("radius", 1.8)))
            self.mg.clear_world_cache()
            self.mg.update_world(WorldConfig.from_dict(w))
            self.world_key = key
            self.nw = (len(w["cuboid"]), len(w["mesh"]))
        return self.nw

    def _lock(self, start):
        new = {j: float(start.get(j, v)) for j, v in self.lock.items()}
        if any(abs(new[j] - self.lock[j]) > 0.02 for j in new):
            self.lock = new
            self.mg.update_locked_joints(new, self.cfg)
            self.attached = None

    def plan(self, req):
        import torch
        from curobo.rollout.cost.pose_cost import PoseCostMetric
        from curobo.types.math import Pose
        from curobo.types.robot import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig
        t0 = time.time()
        start = req["start"]
        self._lock(start)
        nw = self._world(req)
        att = req.get("attach")
        if att != "keep":
            if att:
                self.mg.attach_spheres_to_robot(sphere_tensor=self.ta.to_device(np.asarray(att, np.float32)))
                self.attached = True
            elif self.attached:
                self.mg.detach_spheres_from_robot()
                self.attached = None
        q0 = self.ta.to_device([[float(start.get(j, 0.0)) for j in self.names]])
        js = JointState.from_position(q0, joint_names=self.names)
        g = req["goal"]
        c = req.get("constraint")
        pc = MotionGenPlanConfig(max_attempts=int(req.get("attempts", 4)), enable_graph=False,
                                 enable_finetune_trajopt=True, check_start_validity=bool(req.get("check_start", True)),
                                 timeout=float(req.get("timeout", 8.0)))
        if c and c.get("type") == "linear":
            w = [1.0] * 6
            w[3 + int(c["axis"])] = 0.0
            pc.pose_cost_metric = PoseCostMetric(hold_partial_pose=True, hold_vec_weight=self.ta.to_device(w),
                                                 project_to_goal_frame=c.get("frame", "goal") == "goal")
        elif c and c.get("type") == "orient":
            pc.pose_cost_metric = PoseCostMetric(hold_partial_pose=True,
                                                 hold_vec_weight=self.ta.to_device([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
                                                 project_to_goal_frame=False)
        dis = list(req.get("disable") or [])
        self.mg.toggle_link_collision(dis, False)
        try:
            if "q" in g:
                qg = self.ta.to_device([[float(g["q"].get(j, start.get(j, 0.0))) for j in self.names]])
                r = self.mg.plan_single_js(js, JointState.from_position(qg, joint_names=self.names), pc)
            else:
                T = np.asarray(g["T"], float)
                p7 = self.CE.pose7(T)
                r = self.mg.plan_single(js, Pose.from_list(p7, self.ta), pc)
        finally:
            self.mg.toggle_link_collision(dis, True)
        ok = bool(r.success.item()) if r.success is not None else False
        out = {"ok": ok, "status": str(r.status), "t_plan": round(time.time() - t0, 3), "world": nw}
        if ok:
            tr = r.get_interpolated_plan()
            out.update(names=list(tr.joint_names), q=tr.position.cpu().numpy().round(5).tolist(),
                       dt=float(r.interpolation_dt))
        return out

    def serve(self):
        proto = os.fdopen(os.dup(1), "w")
        os.dup2(2, 1)                    # cuRobo / warp prints go to stderr
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                cmd = req.get("cmd")
                if cmd == "quit":
                    break
                res = getattr(self, cmd)(req)
            except Exception as e:   # noqa: BLE001
                import traceback
                traceback.print_exc()
                res = {"ok": False, "status": f"error {type(e).__name__}: {e}"}
            res["id"] = req.get("id") if isinstance(req, dict) else None
            proto.write(json.dumps(res) + "\n")
            proto.flush()


# ---------------------------------------------------------------------------------------------------- client
class PlannerClient:
    """the oracle's handle on the planner process (started at once, init runs in the background while Isaac loads)"""

    def __init__(self, python: str, urdf: str, usd: str, gpu=None, log_path=None, lock=None):
        # a clean environment: the sim host env (geniesim-host-env.rc) puts the image rootfs libraries first on
        # LD_LIBRARY_PATH, where warp's CUDA driver init fails (error 304)
        env = {k: v for k, v in os.environ.items() if k in ("HOME", "USER", "PATH", "LANG", "TMPDIR", "CUDA_VISIBLE_DEVICES")}
        env["PATH"] = "/usr/local/bin:/usr/bin:/bin"
        if gpu is not None and str(gpu) != "":
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONPATH"] = str(ROOT)
        env.pop("PYTHONHOME", None)
        self.err = open(log_path, "a") if log_path else subprocess.DEVNULL
        self.p = subprocess.Popen([python, "-u", "-m", "bmkgen.curobo_planner"], cwd=str(ROOT), env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1)
        self.lock = threading.Lock()
        self.n = 0
        self.ready = None
        self.init_res = None
        self._init_thread = threading.Thread(target=self._init, args=(urdf, usd, lock), daemon=True)
        self._init_thread.start()

    def _init(self, urdf, usd, lock):
        self.init_res = self.request({"cmd": "init", "urdf": urdf, "usd": usd, "lock": lock or {}}, timeout=600)
        self.ready = bool(self.init_res.get("ok"))

    def wait_ready(self, timeout=600):
        self._init_thread.join(timeout)
        return bool(self.ready)

    def request(self, req, timeout=120):
        with self.lock:
            if self.p.poll() is not None:
                return {"ok": False, "status": f"planner exited rc {self.p.returncode}"}
            self.n += 1
            req = dict(req, id=self.n)
            self.p.stdin.write(json.dumps(req, default=_js) + "\n")
            self.p.stdin.flush()
            res = [None]

            def rd():
                res[0] = self.p.stdout.readline()
            th = threading.Thread(target=rd, daemon=True)
            th.start()
            th.join(timeout)
            if res[0] is None:
                self.p.kill()
                return {"ok": False, "status": f"planner timeout {timeout} s"}
            try:
                return json.loads(res[0])
            except Exception:   # noqa: BLE001
                return {"ok": False, "status": f"bad reply {res[0][:200]!r}"}

    def close(self):
        try:
            self.p.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.p.stdin.flush()
            self.p.wait(5)
        except Exception:   # noqa: BLE001
            self.p.kill()


def _js(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    Server().serve()
