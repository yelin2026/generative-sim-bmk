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
def _patch_curobo():
    """cuRobo v0.7.8 MotionGenPlanConfig.clone() drops check_start_validity (plan_single clones the config before the
    start check, so False never took effect)"""
    from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig
    if getattr(MotionGenPlanConfig, "_bmk_patched", False):
        return
    orig = MotionGenPlanConfig.clone

    def clone(self):
        c = orig(self)
        c.check_start_validity = self.check_start_validity
        return c
    MotionGenPlanConfig.clone = clone
    MotionGenPlanConfig._bmk_patched = True


class Server:
    def __init__(self):
        self.mg = None

    def init(self, req):
        import torch
        from curobo.geom.types import WorldConfig
        from curobo.types.base import TensorDeviceType
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig
        from bmkgen import curobo_env as CE
        _patch_curobo()
        t0 = time.time()
        self.CE = CE
        self.torch = torch
        self.ta = TensorDeviceType()
        self.sg = CE.SceneGeom.from_usd(req["usd"]) if req.get("usd") else None
        self.lock = dict(CE.R1_LOCK_DEFAULT, **(req.get("lock") or {}))
        self.cfg = CE.r1pro_robot_cfg(req["urdf"], lock=self.lock, torso_limits=bool(req.get("torso_limits", False)))
        # empty world with room for the crop (boxes / meshes counted at init from a typical crop)
        w0 = WorldConfig.from_dict({"cuboid": {"dummy": {"dims": [0.01, 0.01, 0.01], "pose": [5, 5, -5, 1, 0, 0, 0]}}})
        mgc = MotionGenConfig.load_from_robot_config(
            self.cfg, w0, self.ta, collision_cache={"obb": int(req.get("n_obb", 1200)), "mesh": int(req.get("n_mesh", 120))},
            interpolation_dt=INTERP_DT, use_cuda_graph=False, num_trajopt_seeds=4, num_ik_seeds=48,
            num_graph_seeds=4, collision_activation_distance=0.015, self_collision_check=True,
            self_collision_opt=True, position_threshold=0.002, rotation_threshold=0.03,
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
            if self.attached is not None:
                self.mg.attach_spheres_to_robot(sphere_tensor=self.attached)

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
                self.attached = self.ta.to_device(np.asarray(att, np.float32))
                self.mg.attach_spheres_to_robot(sphere_tensor=self.attached)
            elif self.attached is not None:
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
            if "attached_object" in dis:          # enabling restores the reference (empty) spheres
                if self.attached is not None:
                    self.mg.attach_spheres_to_robot(sphere_tensor=self.attached)
                else:
                    self.mg.detach_spheres_from_robot()
        ok = bool(r.success.item()) if r.success is not None else False
        out = {"ok": ok, "status": str(r.status), "t_plan": round(time.time() - t0, 3), "world": nw}
        if ok:
            tr = r.get_interpolated_plan()
            out.update(names=list(tr.joint_names), q=tr.position.cpu().numpy().round(5).tolist(),
                       dt=float(r.interpolation_dt))
        return out

    def ik(self, req):
        """collision-aware batched IK of link7 poses (base frame) near the start joints:
        {"poses": [4x4], "start", "disable", "exclude", "attach", base_T, obj_T} -> {"ok": [bool], "q": [{..} | None]}"""
        from curobo.types.math import Pose
        start = req["start"]
        self._lock(start)
        nw = self._world(req)
        att = req.get("attach", "keep")
        if att != "keep":
            if att:
                self.attached = self.ta.to_device(np.asarray(att, np.float32))
                self.mg.attach_spheres_to_robot(sphere_tensor=self.attached)
            elif self.attached is not None:
                self.mg.detach_spheres_from_robot()
                self.attached = None
        P7 = np.array([self.CE.pose7(np.asarray(T, float)) for T in req["poses"]], np.float32)
        n = len(P7)
        pose = Pose(position=self.ta.to_device(P7[:, :3]), quaternion=self.ta.to_device(P7[:, 3:]))
        q0 = self.ta.to_device([[float(start.get(j, 0.0)) for j in self.names]]).repeat(n, 1)
        dis = list(req.get("disable") or [])
        self.mg.toggle_link_collision(dis, False)
        try:
            r = self.mg.ik_solver.solve_batch(pose, retract_config=q0)
        finally:
            self.mg.toggle_link_collision(dis, True)
            if "attached_object" in dis and self.attached is not None:
                self.mg.attach_spheres_to_robot(sphere_tensor=self.attached)
        ok = r.success.view(-1).cpu().tolist()
        sol = r.solution.view(n, -1).cpu().numpy()
        return {"ok": ok, "q": [dict(zip(self.names, map(float, sol[i]))) if ok[i] else None for i in range(n)],
                "world": nw}

    def scene(self, req):
        """switch the scene USD (another layout) without restarting"""
        t0 = time.time()
        self.sg = self.CE.SceneGeom.from_usd(req["usd"])
        self.world_key = None
        return {"ok": True, "t": round(time.time() - t0, 2), "scene": self.sg.summary()}

    def probe(self, req):
        """collisions of joint configurations against the current world: per q the deepest sphere penetrations
        [(link, obstacle, depth m)] (negative depth = clearance; spheres of disabled links skipped) + self-collision"""
        import trimesh
        from curobo.types.robot import JointState
        self._lock(req["qs"][0])
        nw = self._world(req)
        w = self.sg.world(np.asarray(req["base_T"], float),
                          {k: np.asarray(v, float) for k, v in (req.get("obj_T") or {}).items()},
                          exclude=req.get("exclude") or [], radius=float(req.get("radius", 1.8)))
        boxes = []
        for n, c in w["cuboid"].items():
            T = np.eye(4)
            q = c["pose"][3:]
            T[:3, :3] = trimesh.transformations.quaternion_matrix(q)[:3, :3]
            T[:3, 3] = c["pose"][:3]
            boxes.append((n, T, np.asarray(c["dims"]) / 2))
        meshes = [(n, trimesh.Trimesh(np.asarray(m["vertices"]), np.asarray(m["faces"]), process=False))
                  for n, m in w["mesh"].items()]
        kc = self.mg.kinematics.kinematics_config
        link_of = {}
        for ln, i in kc.link_name_to_idx_map.items():
            for k in (kc.link_sphere_idx_map == i).nonzero().flatten().tolist():
                link_of[k] = ln
        skip = set(req.get("disable") or [])
        out = []
        for qd in req["qs"]:
            q0 = self.ta.to_device([[float(qd.get(j, 0.0)) for j in self.names]])
            st = self.mg.kinematics.get_state(q0)
            sp = st.link_spheres_tensor.view(-1, 4).cpu().numpy()
            hits = []
            for k, (x, y, z, r) in enumerate(sp):
                ln = link_of.get(k, "?")
                if r <= 0 or ln in skip:
                    continue
                p = np.array([x, y, z])
                best = (1e9, None)
                for n, T, h in boxes:
                    lp = T[:3, :3].T @ (p - T[:3, 3])
                    dq = np.abs(lp) - h
                    d = np.linalg.norm(np.maximum(dq, 0)) + min(max(dq.max(), -1e9), 0)
                    if d - r < best[0]:
                        best = (d - r, n)
                for n, m in meshes:
                    cp, dist, _ = trimesh.proximity.closest_point(m, [p])
                    if dist[0] - r < best[0]:
                        best = (float(dist[0]) - r, n)
                if best[1] is not None and best[0] < float(req.get("report_below", 0.02)):
                    hits.append((ln, best[1][-60:], round(float(best[0]), 4)))
            hits.sort(key=lambda h: h[2])
            seen, uniq = set(), []
            for h in hits:
                if (h[0], h[1]) not in seen:
                    seen.add((h[0], h[1]))
                    uniq.append(h)
            sc = None
            try:
                sc = float(self.mg.kinematics.get_self_collision_distance(st.link_spheres_tensor.view(1, 1, -1, 4)).max())
            except Exception:   # noqa: BLE001
                pass
            out.append({"hits": uniq[:8], "self": sc})
        return {"ok": True, "world": nw, "probe": out}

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

    def __init__(self, python: str, urdf: str, usd: str, gpu=None, log_path=None, lock=None, torso_limits=False):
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
        self.torso_limits = torso_limits
        self._init_thread = threading.Thread(target=self._init, args=(urdf, usd, lock), daemon=True)
        self._init_thread.start()

    def _init(self, urdf, usd, lock):
        self.init_res = self.request({"cmd": "init", "urdf": urdf, "usd": usd, "lock": lock or {},
                                      "torso_limits": self.torso_limits}, timeout=600)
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
