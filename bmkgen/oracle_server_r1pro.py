"""Reference-solution policy server for the Galaxea R1 Pro + Wuji Hand 2.2 (evaluate_sim_bmk tools/r1pro/run_episode.py
--truth): executes the plan of one layout (bmkgen/robots/r1pro_task.py, <layout>_plan_r1pro.json) from ground truth.
Not a policy: it only proves that a layout + assets + judge chain is solvable by the R1 Pro.

  python3 bmkgen/oracle_server_r1pro.py --plan <plan_r1pro.json> --port 24010 [--policy oracle] [--log f.jsonl]

Policies: oracle | stand_still (hold the start posture) | declare_done (claims done at once) | flail (arm sweeps).
Sequence (Galaxea GalaxeaManipSim expert solutions, Apache-2.0: pre-grasp back along the approach, straight in, close,
lift, above the target, down, release, up; OmniGibson StarterSemanticActionPrimitives: place = object bbox raised
PLACE_ABOVE over the target, hand-object transform kept from the grasp):
  nav      base rows along the plan route (or straight) to the stance, rate-limited by the runner
  plan_g   grasps of the plan (object frame) x hand type (r1pro_hand.choose) -> tool pose; arm + torso IK
           (bmkgen.kin chain base_link -> right_arm_link7, torso inside torso_search) for via / pre / grasp / lift; best
  via -> pre -> grasp (straight, IK per 1 cm) -> close -> lift -> carry (hand back near the body, torso kept)
  nav to the place stance -> place_pre (object over the target + PLACE_PRE) -> place (down to PLACE_ABOVE)
  -> release -> up -> home -> hold
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PRE_UP, LIFT, PLACE_PRE, PLACE_ABOVE, UP = 0.05, 0.12, 0.10, 0.015, 0.10
STEP_M = 0.01                     # straight segments: IK every STEP_M
CTRL_HZ = 30.0
SPEED = {"arm": 0.9, "straight": 0.12}       # rad/s of the largest joint move, m/s of straight tool moves
CLOSE_S, RELEASE_S, HOLD_S = 1.2, 0.8, 0.5
NAV_TOL = (0.03, 3.0)             # m, deg: base within this of a waypoint goes on
NAV_V = 0.5                       # m/s: the runner limits too; rows are spaced at this speed
CARRY_LOCAL = [0.35, -0.20, 0.25]  # tool point while driving, base_link frame (close to the body, above the base)


def qmat(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_T(p7):
    T = np.eye(4)
    T[:3, :3] = qmat(*p7[3:7])
    T[:3, 3] = p7[:3]
    return T


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def unit(v):
    v = np.asarray(v, float)
    return v / max(1e-9, np.linalg.norm(v))


class Robot:
    """kinematics of the right arm + torso (URDF) with the Wuji tool frame of a hand type"""

    def __init__(self):
        from bmkgen import kin
        from bmkgen.robots import r1pro_hand as H
        self.H = H
        cfg = json.load(open(os.path.join(ROOT, "tools/xrobot/robots/r1pro.json")))
        self.cfg = cfg
        urdf = os.environ.get("R1PRO_URDF") or os.path.join(
            os.environ.get("ASSETS_ROOT", "/mnt/training/robot_learning/users/yelin/sim/genie_sim_assets"),
            "robot/galaxea_r1pro", cfg["urdf"])
        self.U = kin.URDF(urdf)
        self.kin = kin
        self.arm = cfg["arm_joints"]
        self.torso = cfg["torso_joints"]
        self.tsr = {k: tuple(v) for k, v in cfg.get("torso_search", {}).items()}
        self.q_rest = dict(cfg.get("q_rest") or {})
        self.chains = {}

    def chain(self, gtype):
        if gtype not in self.chains:
            t = self.H.TYPES[gtype]
            az, cy = unit(t["approach"]), unit(t["closing"])
            cy = unit(cy - az * (cy @ az))
            Rt = np.column_stack([np.cross(cy, az), cy, az])     # tool: z = approach, y = closing
            off = np.eye(4)
            off[:3, :3], off[:3, 3] = Rt, t["tcp_xyz"]
            self.chains[gtype] = self.U.chain("base_link", "right_arm_link7", ee_offset=off, q_default=self.q_rest)
        return self.chains[gtype]

    def ik(self, gtype, T_base, q0, n_seeds=12):
        ch = self.chain(gtype)
        q, pe, re = ch.ik(T_base, q0=q0, joints=self.arm, extra_search=self.tsr, mode="pose", w_rot=0.3,
                          n_seeds=n_seeds, q_rest=self.q_rest)
        return q, pe, math.degrees(re)

    def fk(self, gtype, q):
        return self.chain(gtype).fk(q)


class Oracle:
    def __init__(self, plan, log, policy="oracle"):
        self.p, self.logf, self.policy = plan, log, policy
        self.phase, self.queue, self.k = "start", [], 0
        self.rob = None
        self.qcmd = None             # last commanded arm + torso + hand joints (dict)
        self.hand_q = None
        self.T_ho = None             # hand(tool) -> object, measured after the lift

    def log(self, msg, **kv):
        print(f"[ORACLE] {msg}", flush=True)
        if self.logf:
            self.logf.write(json.dumps({"t": time.time(), "phase": self.phase, "msg": msg, **kv}, default=str) + "\n")
            self.logf.flush()

    # ------------------------------------------------------------------ obs helpers
    def qnow(self, obs):
        return {n: float(v) for n, v in zip(obs["joint_names"], obs["q"])}

    def Tbase(self, obs):
        return pose_T(obs["base_link_pose"])

    def obj_T(self, obs):
        return pose_T(obs["truth"]["objects"][self.p["obj"]])

    def tool_world(self, obs, gtype):
        q = self.qnow(obs)
        return self.Tbase(obs) @ self.rob.fk(gtype, q)

    # ------------------------------------------------------------------ rows
    def joint_rows(self, q_from, q_to, speed=None, min_s=0.4):
        keys = sorted(set(q_to))
        a = np.array([q_from.get(k, q_to[k]) for k in keys])
        b = np.array([q_to[k] for k in keys])
        dur = max(min_s, float(np.abs(b - a).max()) / (speed or SPEED["arm"]))
        n = max(1, int(round(dur * CTRL_HZ)))
        rows = []
        for i in range(1, n + 1):
            s = i / n
            s = 3 * s * s - 2 * s ** 3                 # smooth start / stop
            rows.append((a + (b - a) * s).tolist())
        return keys, rows

    def emit_joints(self, q_to, speed=None, min_s=0.4):
        q_from = dict(self.qcmd)
        keys, rows = self.joint_rows(q_from, q_to, speed, min_s)
        self.qcmd.update(q_to)
        return {"joint_names": keys, "q": rows}

    def straight(self, obs, gtype, Tb_from, Tb_to, q0):
        """IK every STEP_M along a straight tool move (base frame poses); q dict list"""
        d = float(np.linalg.norm(Tb_to[:3, 3] - Tb_from[:3, 3]))
        n = max(1, int(math.ceil(d / STEP_M)))
        qs, q, worst = [], dict(q0), 0.0
        for i in range(1, n + 1):
            T = Tb_from.copy()
            T[:3, 3] = Tb_from[:3, 3] + (Tb_to[:3, 3] - Tb_from[:3, 3]) * i / n
            T[:3, :3] = Tb_to[:3, :3]
            q, pe, re = self.rob.ik(gtype, T, q, n_seeds=2)
            worst = max(worst, pe)
            qs.append({k: q[k] for k in self.rob.arm + self.rob.torso})
        return qs, worst

    def emit_path(self, qs, dist_m):
        keys = sorted(qs[0])
        dur = max(0.5, dist_m / SPEED["straight"])
        n = max(len(qs), int(round(dur * CTRL_HZ)))
        rows = []
        for i in range(1, n + 1):
            f = i / n * (len(qs) - 1)
            j = min(int(f), len(qs) - 2) if len(qs) > 1 else 0
            u = f - j if len(qs) > 1 else 1.0
            a = qs[j]
            b = qs[min(j + 1, len(qs) - 1)]
            rows.append([a[k] + (b[k] - a[k]) * u for k in keys])
        self.qcmd.update(qs[-1])
        return {"joint_names": keys, "q": rows}

    def hand(self, gtype, which, dur):
        t = self.rob.H.TYPES[gtype]
        q_to = dict(t[which])
        return self.emit_joints(q_to, speed=10.0, min_s=dur)

    def base_rows(self, obs, stance, route=None):
        pts = [list(map(float, w)) for w in (route or [])] + [list(map(float, stance))]
        cur = list(obs["base_pose"])
        rows = []
        for w in pts:
            if len(w) == 2:
                w = [w[0], w[1], math.degrees(math.atan2(w[1] - cur[1], w[0] - cur[0]))]
            d = math.hypot(w[0] - cur[0], w[1] - cur[1])
            dyaw = wrap_deg(w[2] - cur[2])
            n = max(1, int(math.ceil(max(d / NAV_V, abs(dyaw) / 60.0) * CTRL_HZ)))
            for i in range(1, n + 1):
                s = i / n
                rows.append([cur[0] + (w[0] - cur[0]) * s, cur[1] + (w[1] - cur[1]) * s, cur[2] + dyaw * s])
            cur = [w[0], w[1], cur[2] + dyaw]
        return rows

    # ------------------------------------------------------------------ grasp planning
    def plan_grasp(self, obs):
        To = self.obj_T(obs)
        Tb = self.Tbase(obs)
        Tbi = np.linalg.inv(Tb)
        size = self.p.get("size_m") or [0.06, 0.06, 0.1]
        q0 = {k: v for k, v in self.qnow(obs).items() if k in self.rob.arm + self.rob.torso}
        best = None
        for gi, g in enumerate(self.p.get("grasps") or []):
            gtype = self.rob.H.choose(float(g.get("width_m", min(size[:2]))), float(size[2]))
            t = self.rob.H.TYPES[gtype]
            pw = To[:3, :3] @ np.asarray(g["pos"], float) + To[:3, 3]
            ap = unit(To[:3, :3] @ np.asarray(g["approach"], float))
            for flip in (1.0, -1.0):
                cl = To[:3, :3] @ np.asarray(g["closing"], float) * flip
                cl = unit(cl - ap * (cl @ ap))
                Rg = np.column_stack([np.cross(cl, ap), cl, ap])
                Tg = np.eye(4)
                Tg[:3, :3], Tg[:3, 3] = Rg, pw
                Tp = Tg.copy()
                Tp[:3, 3] = pw - ap * float(t.get("pre_back_m", 0.12)) + np.array([0, 0, PRE_UP])
                Tl = Tg.copy()
                Tl[2, 3] += LIFT
                qp, pe_p, re_p = self.rob.ik(gtype, Tbi @ Tp, q0)
                qg, pe_g, re_g = self.rob.ik(gtype, Tbi @ Tg, qp, n_seeds=4)
                ql, pe_l, re_l = self.rob.ik(gtype, Tbi @ Tl, qg, n_seeds=4)
                cost = pe_p + pe_g + pe_l + 0.002 * (re_p + re_g + re_l) + 0.002 * g.get("score", 0) * 0
                if best is None or cost < best["cost"]:
                    best = {"cost": cost, "g": gi, "flip": flip, "type": gtype, "Tw": (Tg, Tp, Tl), "q": (qp, qg, ql),
                            "err": [round(pe_p, 4), round(pe_g, 4), round(pe_l, 4)]}
        if best is None:
            raise RuntimeError("no grasps in the plan")
        self.log(f"grasp plan: #{best['g']} {best['type']} flip {best['flip']:+.0f} cost {best['cost']:.4f} "
                 f"pos err pre/grasp/lift {best['err']}", cost=best["cost"])
        return best

    # ------------------------------------------------------------------ sequence
    def build(self, obs):
        """the whole sequence as a list of steps: ('rows', action) | ('nav', key) | ('fn', name)"""
        if self.p.get("kind") == "nav":
            goal = next(s for s in self.p["sites"] if s["key"] == "goal")
            return [("nav", goal), ("hold", None)]
        g = next(s for s in self.p["sites"] if s["key"] == "grasp")
        pl = next(s for s in self.p["sites"] if s["key"] == "place")
        return [("nav", g), ("grasp", None), ("nav", pl), ("place", pl), ("hold", None)]

    def do_grasp(self, obs):
        b = self.plan_grasp(obs)
        self.gt = b["type"]
        qp, qg, ql = (dict((k, v) for k, v in q.items() if k in self.rob.arm + self.rob.torso) for q in b["q"])
        out = [self.hand(self.gt, "pre", 0.3), self.emit_joints(qp)]
        Tbi = np.linalg.inv(self.Tbase(obs))
        Tg, Tp, Tl = (Tbi @ T for T in b["Tw"])
        qs, w = self.straight(obs, self.gt, Tp, Tg, qp)
        out.append(self.emit_path(qs, float(np.linalg.norm(Tg[:3, 3] - Tp[:3, 3]))))
        out.append(self.hand(self.gt, "closed", CLOSE_S))
        qs, w2 = self.straight(obs, self.gt, Tg, Tl, qs[-1])
        out.append(self.emit_path(qs, LIFT))
        self.log(f"grasp straight-line IK worst {max(w, w2):.4f} m")
        return out

    def do_carry(self, obs):
        """hand back near the body for driving; torso kept; measured hand -> object for the place"""
        Tt = self.tool_world(obs, self.gt)
        self.T_ho = np.linalg.inv(Tt) @ self.obj_T(obs)
        Tbi = np.linalg.inv(self.Tbase(obs))
        Tc = Tbi @ Tt
        Tc[:3, 3] = CARRY_LOCAL
        q, pe, re = self.rob.ik(self.gt, Tc, self.arm_q())
        self.log(f"carry pose IK err {pe:.4f} m, held object offset {np.round(self.T_ho[:3, 3], 3).tolist()}")
        return [self.emit_joints({k: q[k] for k in self.rob.arm + self.rob.torso})]

    def arm_q(self):
        return {k: v for k, v in self.qcmd.items() if k in self.rob.arm + self.rob.torso}

    def do_place(self, obs, site):
        To = self.obj_T(obs)
        tgt = np.asarray(site["xyz"], float)
        lift_z = float(self.p.get("bottom_offset_m") or 0.0)
        To_des = To.copy()
        To_des[:3, 3] = tgt + np.array([0, 0, lift_z + PLACE_ABOVE])
        if site.get("mode") == "drop":
            To_des[2, 3] += 0.06
        Tt = self.tool_world(obs, self.gt)
        T_ho = np.linalg.inv(Tt) @ To                   # re-measured: the object may have slipped while driving
        Tt_des = To_des @ np.linalg.inv(T_ho)
        Tt_pre = Tt_des.copy()
        Tt_pre[2, 3] += PLACE_PRE
        Tbi = np.linalg.inv(self.Tbase(obs))
        q_pre, pe, _ = self.rob.ik(self.gt, Tbi @ Tt_pre, self.arm_q())
        out = [self.emit_joints({k: q_pre[k] for k in self.rob.arm + self.rob.torso})]
        qs, w = self.straight(obs, self.gt, Tbi @ Tt_pre, Tbi @ Tt_des, q_pre)
        out.append(self.emit_path(qs, PLACE_PRE))
        out.append(self.hand(self.gt, "open", RELEASE_S))
        Tt_up = Tt_des.copy()
        Tt_up[2, 3] += UP
        qs2, w2 = self.straight(obs, self.gt, Tbi @ Tt_des, Tbi @ Tt_up, qs[-1])
        out.append(self.emit_path(qs2, UP))
        home = {k: v for k, v in self.home.items() if k in self.rob.arm + self.rob.torso}
        out.append(self.emit_joints(home))
        self.log(f"place: pre IK err {pe:.4f} m, down worst {w:.4f}, target {np.round(tgt, 3).tolist()}")
        return out

    def step(self, obs):
        if self.rob is None:
            self.rob = Robot()
            self.qcmd = {k: v for k, v in self.qnow(obs).items() if k.startswith(("torso_", "right_arm_", "r_"))}
            self.home = dict(self.qcmd)
            self.plan_steps = self.build(obs)
            self.log(f"plan {self.p.get('task_id')} {self.p.get('layout')}: {[s[0] for s in self.plan_steps]}")
        while True:
            if self.queue:
                return self.queue.pop(0)
            if self.k >= len(self.plan_steps):
                return {}
            kind, arg = self.plan_steps[self.k]
            self.phase = kind
            if kind == "nav":
                b = obs["base_pose"]
                st = arg["stance"]
                if math.hypot(st[0] - b[0], st[1] - b[1]) < NAV_TOL[0] and abs(wrap_deg(st[2] - b[2])) < NAV_TOL[1]:
                    self.log(f"at {arg['key']} stance: {np.round(b, 3).tolist()}")
                    self.k += 1
                    if arg["key"] == "grasp" or (self.k < len(self.plan_steps) and self.plan_steps[self.k][0] == "hold"):
                        pass
                    continue
                tries = getattr(self, "_nav_tries", {})
                tries[arg["key"]] = tries.get(arg["key"], 0) + 1
                self._nav_tries = tries
                if tries[arg["key"]] > 4:
                    self.log(f"nav to {arg['key']}: still {np.round(b, 3).tolist()} vs {st} after 4 tries, going on")
                    self.k += 1
                    continue
                route = arg.get("route") if tries[arg["key"]] == 1 else None
                rows = self.base_rows(obs, st, route)
                rows += [rows[-1]] * int(0.5 * CTRL_HZ)
                self.queue.append({"base": rows})
                continue
            self.k += 1
            if kind == "grasp":
                self.queue += self.do_grasp(obs)
                self.plan_steps.insert(self.k, ("carry", None))
            elif kind == "carry":
                self.queue += self.do_carry(obs)
            elif kind == "place":
                self.queue += self.do_place(obs, arg)
            elif kind == "hold":
                self.k -= 1
                return {"base": [list(obs["base_pose"])]} if self.p.get("kind") == "nav" else {}

    def act(self, obs):
        if self.policy == "stand_still":
            return {}
        if self.policy == "declare_done":
            return {"done": True}
        if self.policy == "flail":
            t = float(obs["t"])
            names = [f"right_arm_joint{k}" for k in range(1, 8)]
            row = [-1.0 + 0.4 * math.sin(1.3 * t), -0.8 + 0.3 * math.sin(0.9 * t), 0.0, -1.2 + 0.4 * math.sin(1.1 * t),
                   0.0, 0.0, 0.0]
            return {"joint_names": names, "q": [row]}
        try:
            return self.step(obs)
        except Exception as e:
            import traceback
            self.log(f"oracle error: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            self.policy = "stand_still"
            return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--port", type=int, default=24010)
    ap.add_argument("--policy", default="oracle", choices=["oracle", "stand_still", "declare_done", "flail"])
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    if plan.get("error") and a.policy == "oracle":
        print(f"[ORACLE] plan error: {plan['error']}", flush=True)
        sys.exit(2)
    import msgpack
    from websockets.sync.server import serve
    logf = open(a.log, "a") if a.log else None

    def handler(ws):
        o = Oracle(plan, logf, a.policy)
        for msg in ws:
            ws.send(msgpack.packb(o.act(msgpack.unpackb(msg, raw=False)), use_bin_type=True))

    with serve(handler, "0.0.0.0", a.port, max_size=None) as server:
        print(f"[ORACLE] listening on :{a.port} ({a.policy}, {plan.get('task_id')} {plan.get('layout')})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
