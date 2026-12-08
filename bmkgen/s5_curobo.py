"""s5 pre-planning of the R1 Pro reference solution with cuRobo (12-08 opt-s5-prefilter): a layout is rejected before
any simulation when the reference solution's arm motion cannot be planned / is not collision free in the scene
(RoboCasa / BEHAVIOR style sample-and-reject).

Per layout (bmkgen/curobo_s5_env.py world: background colliders + the cart / layout objects as meshes, in the stance's
base frame; robot: R1 Pro torso 1-3 + right arm + Wuji hand spheres, held object as spheres on link7):
  1. kinematic replay of bmkgen/oracle_server_r1pro.Oracle against a perfect runner (joints / base reach their
     commands, the object follows the hand from the close to the release): every commanded configuration with its
     phase, base pose and the held-object state; the key poses pre-grasp, grasp, lift, carry, pre-place, place
  2. "plan": cuRobo MotionGen per segment of the reference solution, from the previous key configuration to the next
     key tool pose: start(tucked) -> pre-grasp (object in the world), pre-grasp -> grasp (object out), grasp -> lift
     -> carry (object held), [base to the place stance] carry -> pre-place -> place (object held)
  3. "path": the replayed configurations themselves checked against the same world (what the oracle will execute)
A layout fails when a segment has no plan (reason "plan:<segment>:<status>") or the replayed path penetrates the world
by more than PATH_PEN_M (reason "path:<phase>:<link>:<depth>").

12-08 baseline (75 layouts of PLC-3 / PLC-1 / PLC-2 / GRS-3 with reference-solution results, 20 successful): what
separates them is (a) the replay: no grasp plan or grasp-plan cost > GCOST_MAX, (b) the replayed approach from the tucked
arm to the pre-grasp (object still in the world) going > PATH_PEN_M into the cart / shelf / object (it knocks the item
before the grasp: never_grasped). (a) or (b): 0 of 20 successful layouts rejected, kept layouts 57 % successful (27 %
before). The MotionGen segment plans and the contact phases (grasp_in / lift / place) do not separate them (the sim's
position-controlled torso / forearm brush the shelf front and basket walls in successful runs too) -> mode "pre" = (a) + (b)
is the s5 default; plan / path / both stay available for the cuRobo trajectory work.

Use
  <curobo python> -m bmkgen.s5_curobo --manifest <out>/manifest_r1pro.json [--layouts L0,L3] --out res.json
        (baseline: the s6 plans / objects of an existing project)
  <curobo python> -m bmkgen.s5_curobo --serve      JSON lines on stdin / stdout for s5 (stages/s5_layout.py,
        cfg curobo_prefilter): {"plan": {...}, "objects": [...], "bg_usd": ..., "path_map": [...]} -> result
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # the oracle's small batched IK solves:
    os.environ.setdefault(_v, "1")                                          # threaded BLAS was 20x slower on a loaded host
import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CROP_M = 1.4                 # scene triangles within this (xy) of the stance
VOXEL_M = 0.025              # scene / objects as closed voxel shells (curobo_s5_env.voxel_shell)
PATH_PEN_M = 0.02            # replayed path: a sphere (already 1.5 cm shrunk, curobo_s5_env.SPHERE_BUFFER) deeper than this
GRASP_TOL_M = 0.03           # grasp_in / lift / place_in: contact phases (fingers at the support / neighbours)
GCOST_MAX = 0.015            # the oracle's own grasp-plan cost (IK + basket-wall penalties + straight approach / lift error,
                             # oracle_server_r1pro.plan_grasp) above its IK acceptance (0.015): the grasp it will execute
                             # is not clean (12-08 baseline: 0 of the successful layouts above it)
REPLAY_MAX_ACTIONS = 400
SUB = 3                      # every SUB-th row of an action is checked (30 Hz rows)


def quat_wxyz_yaw(yaw_rad):
    return [math.cos(yaw_rad / 2), 0.0, 0.0, math.sin(yaw_rad / 2)]


def T_from7(p7):
    from bmkgen.oracle_server_r1pro import pose_T
    return pose_T(p7)


def mat_to_p7(T):
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), float(q[3]), float(q[0]), float(q[1]), float(q[2])]


class Replay:
    """perfect-runner replay of the oracle: records [{phase, base [x,y,yaw_deg], q {joint: rad}, held, hand}]"""

    def __init__(self, plan: dict, truth: Dict[str, list]):
        from bmkgen.oracle_server_r1pro import Oracle, Robot
        from bmkgen.robots import r1pro_hand as H
        self.H = H
        self.o = Oracle(plan, None)
        self.logs = []
        self.o.log = lambda m, **k: self.logs.append(m)
        self.o.rob = _robot()
        self.truth = {k: list(map(float, v)) for k, v in truth.items()}
        self.obj = plan.get("obj")
        q = {f"{s}_arm_joint{k}": 0.0 for s in ("left", "right") for k in range(1, 8)}
        q.update({f"torso_joint{k}": 0.0 for k in range(1, 5)})
        q.update(H.TYPES["power"]["open"])
        self.q = q
        st = plan["start"]
        self.base = [float(st[0]), float(st[1]), float(st[2])]
        self.t = 0.0
        self.o.qcmd = dict(q)
        self.o.home = {k: v for k, v in q.items() if k.startswith(("torso_", "right_arm_", "left_arm_"))}
        self.o.plan_steps = self.o.build(self._obs())
        self.rec: List[dict] = []
        self.held = None                # T_tool_obj while held
        self.t = 0.0

    def _obs(self):
        yaw = math.radians(self.base[2])
        return {"joint_names": list(self.q), "q": list(self.q.values()), "base_pose": list(self.base),
                "base_link_pose": [self.base[0], self.base[1], 0.0] + quat_wxyz_yaw(yaw),
                "truth": {"objects": self.truth}, "t": self.t}

    def _tool(self):
        gt = getattr(self.o, "gt", None) or "power"
        from bmkgen.robots.r1pro_reach import planar_T
        Tb = planar_T(self.base[0], self.base[1], math.radians(self.base[2]))
        return Tb @ self.o.rob.fk(gt, self.q)

    def run(self):
        for _ in range(REPLAY_MAX_ACTIONS):
            obs = self._obs()
            phase_before = self.o.phase
            a = self.o.step(obs)
            phase = self.o.phase
            if not a:
                break
            if "base" in a:
                rows = a["base"]
                for i, r in enumerate(rows):
                    if i % SUB == 0 or i == len(rows) - 1:
                        self.base = [float(v) for v in r]
                        self._follow()
                        self._rec(phase, "base")
                self.t += len(rows) / 30.0
                if self.o.phase == "hold":
                    break
                continue
            names = a.get("joint_names") or []
            rows = a.get("q") or []
            is_hand = any(n.startswith("r_") for n in names)
            for i, r in enumerate(rows):
                self.q.update({n: float(v) for n, v in zip(names, r)})
                if not is_hand and (i % SUB == 0 or i == len(rows) - 1):
                    self._follow()
                    self._rec(phase, "arm")
            self.t += len(rows) / 30.0
            if is_hand:
                closed = self.q.get("r_index_finger_mcp_flex", 0) > 0.8 * self.H.TYPES[self.o.gt]["closed"]["r_index_finger_mcp_flex"] \
                    if getattr(self.o, "gt", None) else False
                if phase == "grasp_in" and closed and self.held is None and self.obj:
                    self.held = np.linalg.inv(self._tool()) @ T_from7(self.truth[self.obj])
                    self._rec(phase, "close")
                elif phase == "place_in" and self.held is not None:
                    self.held = None
                    self._rec(phase, "release")
            if self.o.policy != "oracle":
                break
            if self.o.k >= len(self.o.plan_steps) or (self.o.plan_steps[self.o.k][0] == "hold"):
                if not self.o.queue:
                    break
        err = next((l for l in self.logs if "oracle error" in l), None)
        return {"rec": self.rec, "logs": self.logs, "error": err}

    def _follow(self):
        if self.held is not None and self.obj:
            self.truth[self.obj] = mat_to_p7(self._tool() @ self.held)

    def _rec(self, phase, kind):
        self.rec.append({"phase": phase, "kind": kind, "base": list(self.base),
                         "q": {k: v for k, v in self.q.items() if k.startswith(("torso_", "right_arm_"))},
                         "held": self.held is not None, "obj": list(self.truth.get(self.obj, [])) if self.obj else None})


_ROB = None


def _robot():
    global _ROB
    if _ROB is None:
        from bmkgen.oracle_server_r1pro import Robot
        _ROB = Robot()
    return _ROB


def key_configs(rec: List[dict]):
    """(key, record) of the reference solution: pre (end of grasp), grasp (before close), lift (end of grasp_in),
    carry (end of carry), ppre (end of place), place (before release)"""
    keys = {}
    for i, r in enumerate(rec):
        if r["kind"] == "close":
            keys["grasp"] = rec[i - 1] if i else r
        if r["kind"] == "release":
            keys["place"] = rec[i - 1] if i else r
    last = {}
    for r in rec:
        if r["kind"] == "arm":
            last[r["phase"]] = r
    if "grasp" in last:
        keys["pre"] = last["grasp"]
    if "grasp_in" in last:
        keys["lift"] = last["grasp_in"]
    if "carry" in last:
        keys["carry"] = last["carry"]
    if "place" in last:
        keys["ppre"] = last["place"]
    return keys


class Checker:
    def __init__(self, urdf: str, bg_usd: str, path_map, log=print, fast: bool = False):
        from bmkgen import curobo_s5_env as CE
        self.CE = CE
        self.fast = fast
        self.log = log
        self.urdf, self.bg_usd, self.path_map = urdf, bg_usd, path_map
        self.W = self.scene = None

    def _ensure(self):
        """cuRobo + the scene, built on the first check that needs them (mode replay never does)"""
        if self.W is None:
            t0 = time.time()
            self.scene = self.CE.SceneMeshes(self.bg_usd, self.path_map)
            self.scene.occupancy(VOXEL_M)
            self.W = self.CE.R1World(self.urdf)
            self.log(f"[s5_curobo] scene {self.scene.n_tri} tris, cuRobo ready ({time.time() - t0:.0f} s)")

    def check(self, plan: dict, objects: List[dict], mode: str = "both") -> dict:
        """objects [{name, usd, xyz, yaw}] (the plan's object name = plan["obj"])"""
        t0 = time.time()
        out = {"ok": True, "reasons": [], "segments": {}, "path": {}}
        if plan.get("kind") != "pick_place":
            out["skipped"] = "not pick_place"
            return out
        truth = {o["name"]: [o["xyz"][0], o["xyz"][1], o["xyz"][2]] + quat_wxyz_yaw(math.radians(float(o.get("yaw", 0))))
                 for o in objects}
        rp = Replay(plan, truth)
        try:
            res = rp.run()
        except Exception as e:  # noqa: BLE001
            res = {"rec": rp.rec, "logs": rp.logs, "error": f"{type(e).__name__}: {e}"}
        rec = res["rec"]
        out["replay_s"] = round(time.time() - t0, 2)
        self.log(f"[s5_curobo] replay {out['replay_s']} s, {len(rec)} rows")
        if res.get("error"):
            out.update(ok=False)
            out["reasons"].append("replay:" + res["error"].splitlines()[0][:160])
            return out
        g = getattr(rp.o, "gplan", None) or {}
        out["oracle"] = {"gcost": round(float(g.get("cost", 99)), 4) if g else None, "mode": g.get("mode"), "yaw": g.get("yaw"),
                         "warnings": [l[:160] for l in res["logs"] if any(w in l for w in (
                             "not reachable", "joint jump", "jumps", "levelled", "moved"))][:8]}
        if g and float(g.get("cost", 0)) > GCOST_MAX:
            out.update(ok=False)
            out["reasons"].append(f"replay:grasp_cost {float(g['cost']):.4f} > {GCOST_MAX}")
            if self.fast:                       # s5: rejected already, skip the cuRobo part
                return out
        if mode == "replay":
            return out
        self._ensure()
        keys = key_configs(rec)
        miss = [k for k in ("pre", "grasp", "lift", "carry", "ppre", "place") if k not in keys]
        if miss:
            out.update(ok=False)
            out["reasons"].append("replay:missing " + ",".join(miss))
            return out
        meshes = {k: self.CE.voxel_shell(V, F, VOXEL_M) for k, (V, F) in self.CE.object_meshes(objects, self.path_map).items()}
        obj = plan["obj"]
        size = plan.get("size_m") or [0.06, 0.06, 0.1]
        st_g = next(s for s in plan["sites"] if s["key"] == "grasp")["stance"]
        st_p = next(s for s in plan["sites"] if s["key"] == "place")["stance"]
        gt = rp.o.gt
        off = rp.o.rob.offs[gt]
        Tl7 = lambda r: rp.o.rob.fk(gt, r["q"]) @ np.linalg.inv(off)          # link7 pose, base frame  # noqa: E731

        def world_at(st, with_obj_at=None):
            Tb = self.CE.planar(st[0], st[1], math.radians(st[2]))
            m = {"scene": self.scene.shell(st[:2], CROP_M, VOXEL_M)}
            for k, v in meshes.items():
                if k == obj:
                    continue
                m[k] = v
            if with_obj_at is not None:
                m[obj] = with_obj_at
            self._last_world = m
            self.W.set_world(m, Tb)
            return Tb

        # held object in link7 (bbox centre: origin + com-free; plan size_m about the object origin, bottom offset)
        def attach(r_grasp):
            from bmkgen.robots.r1pro_reach import planar_T
            Tb = planar_T(r_grasp["base"][0], r_grasp["base"][1], math.radians(r_grasp["base"][2]))
            To = T_from7(r_grasp["obj"])
            Tc = To.copy()
            Tc[:3, 3] = To[:3, 3] + To[:3, :3] @ np.array([0, 0, float(size[2]) / 2 - float(plan.get("bottom_offset_m") or 0)])
            T_l7_obj = np.linalg.inv(Tb @ Tl7(r_grasp)) @ Tc
            self.W.attach_box(size, T_l7_obj)

        t1 = time.time()
        # ---- grasp stance
        self.W.detach()
        tw = time.time()
        world_at(st_g, meshes.get(obj))
        self.log(f"[s5_curobo] world (grasp stance) {time.time() - tw:.1f} s, {sum(len(f) for _, f in [self._last_world.get(k, (0, [])) for k in self._last_world])} tris")
        q_tuck = {k: 0.0 for k in self.CE.ACTIVE}
        segs = [("pre", q_tuck, keys["pre"], True, True)]
        # path check of the reference solution at the grasp stance, object in the world (approach to pre-grasp)
        self._path(out, [r for r in rec if r["phase"] == "grasp" and r["kind"] == "arm"], "to_pre", PATH_PEN_M)
        if mode == "pre":                   # s5 default: replay gate + the approach to the pre-grasp only
            out["path_ok"] = not out["path"]["to_pre"]["hit"]
            if not out["path_ok"]:
                p_ = out["path"]["to_pre"]
                out["reasons"].append(f"path:to_pre:{p_.get('link', '')}:{p_['worst']:.3f}")
                out["ok"] = False
            out["check_s"] = round(time.time() - t1, 2)
            out["grasp_mode"] = rp.o.gplan.get("mode") if getattr(rp.o, "gplan", None) else None
            return out
        r = self.W.plan(q_tuck, Tl7(keys["pre"]))
        out["segments"]["pre"] = r
        self.log(f"[s5_curobo] plan pre {r}")
        q_cur = keys["pre"]["q"]
        self.W.enable(obj, False)
        r = self.W.plan(q_cur, Tl7(keys["grasp"]))
        out["segments"]["grasp"] = r
        self._path(out, [x for x in rec if x["phase"] == "grasp_in" and x["kind"] == "arm" and not x["held"]], "grasp_in",
                   GRASP_TOL_M)
        attach(keys["grasp"])
        r = self.W.plan(keys["grasp"]["q"], Tl7(keys["lift"]), check_start=False)
        out["segments"]["lift"] = r
        self._path(out, [x for x in rec if x["phase"] == "grasp_in" and x["held"]], "lift", GRASP_TOL_M)
        r = self.W.plan(keys["lift"]["q"], Tl7(keys["carry"]), check_start=False)
        out["segments"]["carry"] = r
        self._path(out, [x for x in rec if x["phase"] == "carry"], "carry", PATH_PEN_M)
        # ---- place stance (the object stays attached)
        world_at(st_p)
        r = self.W.plan(keys["carry"]["q"], Tl7(keys["ppre"]), check_start=False)
        out["segments"]["ppre"] = r
        self._path(out, [x for x in rec if x["phase"] == "place" and x["kind"] == "arm"], "to_ppre", PATH_PEN_M)
        r = self.W.plan(keys["ppre"]["q"], Tl7(keys["place"]), check_start=False)
        out["segments"]["place"] = r
        self._path(out, [x for x in rec if x["phase"] == "place_in" and x["held"]], "place_in", GRASP_TOL_M)
        self.W.detach()
        for k, s in out["segments"].items():
            if not s.get("ok"):
                out["ok"] = False
                out["reasons"].append(f"plan:{k}:{s.get('status')}")
            s.pop("q_end", None)
        for k, p in out["path"].items():
            if p["hit"]:
                out["reasons"].append(f"path:{k}:{p.get('link', '')}:{p['worst']:.3f}")
        out["path_ok"] = not any(p["hit"] for p in out["path"].values())
        out["plan_ok"] = all(s.get("ok") for s in out["segments"].values())
        out["check_s"] = round(time.time() - t1, 2)
        out["grasp_mode"] = rp.o.gplan.get("mode") if getattr(rp.o, "gplan", None) else None
        return out

    def _path(self, out, rows, name, tol):
        if not rows:
            out["path"][name] = {"n": 0, "worst": 0.0, "self": 0.0, "hit": False}
            return
        dw, link, ds = self.W.collide([r["q"] for r in rows])
        i = int(np.argmax(dw))
        out["path"][name] = {"n": len(rows), "worst": round(float(dw[i]), 4), "link": link[i] if link else "",
                             "self": round(float(ds.max()), 4), "hit": bool(dw[i] > tol), "at": i}


# ---------------------------------------------------------------------------------------------- s5 side
class Client:
    """s5 (main .venv) -> one persistent `<curobo python> -m bmkgen.s5_curobo --serve` process (cuRobo warm-up ~40-80 s
    once per s5 run); check() returns the worker's result dict, or {"ok": True, "error": ...} when the worker is
    unavailable (the prefilter never rejects on its own failure)"""

    def __init__(self, python: str, log_path: str, log=print):
        self.python, self.log_path, self.log = python, log_path, log
        self.p = None
        self.dead = False

    def _start(self):
        import subprocess
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        self.errf = open(self.log_path, "a")
        self.p = subprocess.Popen([self.python, "-m", "bmkgen.s5_curobo", "--serve"], cwd=ROOT, env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errf, text=True, bufsize=1)

    def check(self, req: dict) -> dict:
        if self.dead:
            return {"ok": True, "error": "cuRobo worker unavailable"}
        try:
            if self.p is None or self.p.poll() is not None:
                self._start()
            self.p.stdin.write(json.dumps(req, default=float) + "\n")
            self.p.stdin.flush()
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"worker exited (rc {self.p.poll()}), see {self.log_path}")
            return json.loads(line)
        except Exception as e:  # noqa: BLE001
            self.dead = True
            self.log(f"[s5] cuRobo prefilter off: {type(e).__name__}: {e}")
            return {"ok": True, "error": f"{type(e).__name__}: {e}"}

    def close(self):
        if self.p is not None and self.p.poll() is None:
            try:
                self.p.stdin.close()
                self.p.wait(timeout=10)
            except Exception:  # noqa: BLE001
                self.p.kill()


# ---------------------------------------------------------------------------------------------- CLI
def _manifest_jobs(manifest: str, layouts=None):
    M = json.load(open(manifest))
    for e in M:
        if layouts and e["layout"] not in layouts:
            continue
        plan = json.load(open(e["plan"]))
        plan["_path"] = e["plan"]
        yield e, plan, [{"name": o["name"], "usd": o["usd"], "xyz": o["xyz"], "yaw": o["yaw"]} for o in e["objects"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest")
    ap.add_argument("--layouts", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--bg", default="")
    ap.add_argument("--assets", default=os.path.expanduser("~/codes/genie_sim_assets"))
    ap.add_argument("--urdf", default="")
    ap.add_argument("--mode", default="both", help="pre | replay | plan | path | both (see Checker.check)")
    a = ap.parse_args()
    pm = [[a.assets, "/geniesim_assets"]]
    urdf = a.urdf or os.environ.get("R1PRO_URDF") or os.path.join(a.assets, "robot/galaxea_r1pro/r1pro/urdf/r1pro_original_mirror.urdf")
    os.environ.setdefault("R1PRO_URDF", urdf)
    os.environ.setdefault("ASSETS_ROOT", a.assets)
    if a.serve:
        ck = None
        log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
        for line in sys.stdin:
            if not line.strip():
                continue
            req = json.loads(line)
            try:
                if ck is None:
                    ck = Checker(urdf, req["bg_usd"], req.get("path_map") or pm, log=log, fast=True)
                r = ck.check(req["plan"], req["objects"], req.get("mode") or "both")
            except Exception as e:  # noqa: BLE001
                import traceback
                r = {"ok": True, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]}
            sys.stdout.write(json.dumps(r, default=float) + "\n")
            sys.stdout.flush()
        return
    lays = [x for x in a.layouts.split(",") if x]
    M = json.load(open(a.manifest))
    bg = a.bg
    if not bg:
        import yaml
        proj = json.load(open(M[0]["plan"])).get("project") or ""
        raise SystemExit("--bg <background usd (host path)> required")
    ck = Checker(urdf, bg, pm)
    res = {}
    for e, plan, objs in _manifest_jobs(a.manifest, lays):
        t0 = time.time()
        try:
            r = ck.check(plan, objs, a.mode)
        except Exception as ex:  # noqa: BLE001
            import traceback
            r = {"ok": True, "error": f"{type(ex).__name__}: {ex}", "trace": traceback.format_exc()[-1500:]}
        r["wall_s"] = round(time.time() - t0, 2)
        res[e["layout"]] = r
        print(e["layout"], r.get("plan_ok"), r.get("path_ok"), r.get("reasons"), r.get("wall_s"), r.get("error", ""), flush=True)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
