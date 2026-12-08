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
RETREAT = 0.10          # m back along the approach after a side release (before going up)
CLOSE_S, RELEASE_S, HOLD_S = 1.2, 0.8, 0.5
NAV_TOL = (0.03, 3.0)             # m, deg: base within this of a waypoint goes on
NAV_V = 0.5                       # m/s: the runner limits too; rows are spaced at this speed
CARRY_LOCAL = [0.28, -0.18, 1.05]  # tool point while driving, base_link frame (base_link is at the floor): high, near the chassis front (12-08 GRS-3 L1:
                                  # at 0.40 the can swept the shelf while turning in place)
                                  # over shelf / cart edges, near the body (12-07 o2: 0.25 m dragged the apple off)
CARRY_TORSO = {"torso_joint1": 0.45, "torso_joint2": -0.4, "torso_joint3": 0.0, "torso_joint4": 0.0}  # OmniGibson high
NAV_V_CARRY = 0.2                 # m/s and deg/s with an object in the hand (12-08: the Wuji top grasp let the can /
NAV_W_CARRY = 25.0                # apple slip out at 0.3 m/s, 60 deg/s: PLC-3 L1 b, GRS-1 accept)
VIA_UP, VIA_BACK = 0.20, 0.15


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
        self.chains, self.offs = {}, {}
        self.urdf = urdf
        self.sv = None

    def chain(self, gtype):
        if gtype not in self.chains:
            t = self.H.TYPES[gtype]
            az, cy = unit(t["approach"]), unit(t["closing"])
            cy = unit(cy - az * (cy @ az))
            Rt = np.column_stack([np.cross(cy, az), cy, az])     # tool: z = approach, y = closing
            off = np.eye(4)
            off[:3, :3], off[:3, 3] = Rt, t["tcp_xyz"]
            self.offs[gtype] = off
            self.chains[gtype] = self.U.chain("base_link", "right_arm_link7", ee_offset=off, q_default=self.q_rest)
        return self.chains[gtype]

    def ik(self, gtype, T_base, q0, n_seeds=12):
        ch = self.chain(gtype)
        q, pe, re = ch.ik(T_base, q0=q0, joints=self.arm, extra_search=self.tsr, mode="pose", w_rot=0.3,
                          n_seeds=n_seeds, q_rest=self.q_rest)
        return q, pe, math.degrees(re)

    def ik_safe(self, gtype, T_base, support_z=None, ceiling_z=None, q_free=None, wall_fn=None):
        """IK with the s5 body-clearance rules (bmkgen/robots/r1pro_reach.Solver: knee behind the chassis front, elbow
        above the support, torso / upper arm not sinking into the support, arm under the shelf board above).
        12-07 o6: the free IK leaned the torso into a cart (torso_joint3 pushed 1.4 rad off) and swept a shelf"""
        from bmkgen.robots import r1pro as R1
        from bmkgen.robots import r1pro_reach as RR
        if self.sv is None:
            self.sv = RR.Solver(self.urdf)
        self.chain(gtype)
        T7 = np.asarray(T_base, float) @ np.linalg.inv(self.offs[gtype])
        # the shelf board above: only the forearm / wrist / hand inside the shelf (within 0.25 m of the target along x)
        # count; r1pro_reach checks the whole arm ahead of the chassis, which made every low-shelf grasp of GRS-3
        # infeasible (shoulder 1.3-1.5 m, board 1.04 m, the upper arm stays in front of the shelf)
        Q, cost, pe, re = self.sv.solve([T7 @ R1.tool_offset()], support_z=support_z, ceiling_z=None,
                                        front_x=R1.FOOTPRINT_FB[0])
        cands = [(dict(self.q_rest, **self.sv.ch.dict(Q[0])), float(cost[0]), float(pe[0]))]
        if q_free is not None:                      # plain IK from the caller's seed (tucked + plan torso hint)
            qf, pef, ref = self.ik(gtype, T_base, q_free)
            cands.append((qf, pef + math.radians(ref) * 0.3, pef))
            if ceiling_z is not None:               # shelf: also from the squat poses (OmniGibson low / middle): the
                for tp in ("low", "middle"):        # s5 knee rule keeps the knee behind the chassis, which leaves no
                    seed = dict(q_free, **dict(zip(self.torso, R1.TORSO_POSES[tp])))   # low-shelf grasp (GRS-3)
                    qf, pef, ref = self.ik(gtype, T_base, seed)
                    cands.append((qf, pef + math.radians(ref) * 0.3, pef))
            if wall_fn is not None and wall_fn(cands[-1][0]) > 1e-4:
                # 12-08 PLC-3: the elbow sat at the cart rim height (0.80-0.86 m vs rim 0.81) in nearly every grasp, the
                # rim stopped the forearm (right_arm_joint4 1 rad behind): more seeds (torso pose x upper-arm roll) so
                # that a posture with the elbow above the rim / clear of the wall can be picked
                for tp in ("high", "table", "middle", "upright"):
                    for j3 in (0.0, -0.8, 0.8, -1.5, 1.5):
                        seed = dict(q_free, **dict(zip(self.torso, R1.TORSO_POSES[tp])))
                        seed["right_arm_joint3"] = j3
                        qf, pef, ref = self.ik(gtype, T_base, seed, n_seeds=4)
                        cands.append((qf, pef + math.radians(ref) * 0.3, pef))
        self._support_z = support_z
        scored = []
        for q, c, pe_ in cands:
            pen = self.self_near(q) + self.ceiling_pen(q, T_base, ceiling_z) + (wall_fn(q) if wall_fn else 0.0)
            if support_z is not None:
                # what lies below the support starts at the shelf front (~0.12 m before the target) on a shelf, at the
                # chassis front on a table / cart (GRS-3: the squat torso between chassis and shelf is free air)
                front = float(T_base[0, 3]) - 0.12 if ceiling_z is not None else R1.FOOTPRINT_FB[0]
                pen += self.sv.body_low(self.sv.ch.vec(q), support_z, front)
            scored.append((q, c + pen, pe_, pen))
        # the plain IK (seeded tucked + plan torso hint) when it is clean: its posture tracked without contacts in the
        # 12-07 o6 runs; the constrained solver's posture (o7) was blocked by the robot itself
        clean = [x for x in scored[1:] if x[2] < 0.005 and x[3] < 1e-4]
        if clean:
            return min(clean, key=lambda x: x[1])[:3]
        return min(scored, key=lambda x: x[1])[:3]

    BODY_SPH = None

    def self_near(self, q):
        """penetration (m) of the right arm (links 4-7 + hand, 0.06 m spheres) into the robot body spheres
        (tools/xrobot/robots/r1pro.json collision_spheres of base_link / torso links): 12-07 o7 the arm was stopped
        by the robot's own body"""
        if self.BODY_SPH is None:
            self.BODY_SPH = [(l, np.array([*o, 1.0]), r) for l, o, r in self.cfg.get("collision_spheres", [])
                             if l == "base_link" or l.startswith("torso")]
        ch = self.sv.ch
        body = []
        for l, o, r in self.BODY_SPH:
            T = np.eye(4) if l == "base_link" else ch.link_pose(q, l)
            body.append(((T @ o)[:3], r))
        pen = 0.0
        for l, off, r in (("right_arm_link4", (0, 0, 0), 0.06), ("right_arm_link5", (0, 0, 0), 0.06),
                          ("right_arm_link6", (0, 0, 0), 0.06), ("right_arm_link7", (-0.02, 0.05, -0.08), 0.07)):
            p = (ch.link_pose(q, l) @ np.array([*off, 1.0]))[:3]
            for c, rb in body:
                pen += max(0.0, rb + r - float(np.linalg.norm(p - c)))
        return pen

    def path_self_hit(self, q_from, q_to, n=12):
        """worst self penetration along the joint-space interpolation q_from -> q_to"""
        if self.sv is None:
            from bmkgen.robots import r1pro_reach as RR
            self.sv = RR.Solver(self.urdf)
        keys = [k for k in q_to if k in q_from]
        worst = 0.0
        for i in range(1, n + 1):
            u = i / n
            q = dict(self.q_rest, **{k: q_from[k] + (q_to[k] - q_from[k]) * u for k in keys})
            worst = max(worst, self.self_near(q))
        return worst

    def ceiling_pen(self, q, T_base, ceiling_z):
        c = 0.0
        if ceiling_z is not None and getattr(self, "_support_z", None) is not None:
            # shelf front ~0.12 m in front of the target: the torso and upper arm stay out of the shelf volume
            # (12-07 GRS-3 o5: the leaning chest hit the board above the low shelf, torso_joint3 pushed 0.79 rad)
            if self.BODY_SPH is None:
                self.self_near(q)
            x_e = float(T_base[0, 3]) - 0.12
            for l, o, r in self.BODY_SPH:
                if l == "base_link":
                    continue
                pc = (self.sv.ch.link_pose(q, l) @ o)[:3]
                if pc[0] + r > x_e:                  # the shelf front is solid floor to top: no torso part past it
                    c += pc[0] + r - x_e
            for l in ("right_arm_link2", "right_arm_link3", "right_arm_link4"):
                pc = self.sv.ch.link_pose(q, l)[:3, 3]
                if pc[2] + 0.06 > float(ceiling_z) - 0.03 and pc[0] + 0.06 > x_e:
                    c += pc[0] + 0.06 - x_e
        if ceiling_z is not None:
            x_in = float(T_base[0, 3]) - 0.25
            for link, r in (("right_arm_link5", 0.05), ("right_arm_link6", 0.05), ("right_arm_link7", 0.08)):
                pl = self.sv.ch.link_pose(q, link)[:3, 3]
                if pl[0] > x_in:
                    c += max(0.0, pl[2] + r - (float(ceiling_z) - 0.03))
        return c

    def ik_local(self, gtype, T_base, q_prev, with_torso=False):
        """continuation IK for straight tool moves: one seed (the previous joints), arm only, torso held, posture
        pulled to the previous joints -> no branch jumps (12-07 GRS-1 o4: random-seed IK every 1 cm jumped 1.2-1.8 rad
        and knocked the apple off the table)"""
        ch = self.chain(gtype)
        q, pe, re = ch.ik(T_base, q0=q_prev, joints=self.arm + (self.torso[:3] if with_torso else []),
                          extra_search=None, mode="pose", w_rot=0.3, n_seeds=1, q_rest=q_prev)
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

    def straight(self, obs, gtype, Tb_from, Tb_to, q0, max_jump=0.1, with_torso=False):
        """continuation IK every <= STEP_M along a straight tool move (base frame poses, orientation of Tb_to);
        a step whose joints move more than max_jump rad is split (up to 4 times)"""
        keys = self.rob.arm + self.rob.torso
        d = float(np.linalg.norm(Tb_to[:3, 3] - Tb_from[:3, 3]))
        n = max(1, int(math.ceil(d / STEP_M)))
        qs, q, worst, jump = [], {k: q0[k] for k in keys if k in q0}, 0.0, 0.0
        q = dict(self.rob.q_rest, **q)
        u_prev = 0.0
        for i in range(1, n + 1):
            u_to = i / n
            sub = 1
            while True:
                ok, qq, us = True, dict(q), []
                for k_ in range(1, sub + 1):
                    u = u_prev + (u_to - u_prev) * k_ / sub
                    T = Tb_to.copy()
                    T[:3, 3] = Tb_from[:3, 3] + (Tb_to[:3, 3] - Tb_from[:3, 3]) * u
                    qn, pe, re = self.rob.ik_local(gtype, T, qq, with_torso)
                    jmp = max(abs(qn[k] - qq[k]) for k in self.rob.arm + (self.rob.torso if with_torso else []))
                    if jmp > max_jump and sub < 16:
                        ok = False
                        break
                    worst, jump = max(worst, pe + math.radians(re) * 0.1), max(jump, jmp)   # 10 cm per rad
                    qq = qn
                    us.append({k: qn[k] for k in keys})
                if ok:
                    break
                sub *= 2
            qs += us
            q, u_prev = qq, u_to
        self.last_jump = jump
        if jump > max_jump:
            self.log(f"straight move: joint jump {jump:.3f} rad left after splitting")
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

    def base_rows(self, obs, stance, route=None, v=NAV_V, w_deg=60.0):
        pts = [list(map(float, w)) for w in (route or [])] + [list(map(float, stance))]
        cur = list(obs["base_pose"])
        rows = []
        for w in pts:
            if len(w) == 2:
                w = [w[0], w[1], math.degrees(math.atan2(w[1] - cur[1], w[0] - cur[0]))]
            d = math.hypot(w[0] - cur[0], w[1] - cur[1])
            dyaw = wrap_deg(w[2] - cur[2])
            n = max(1, int(math.ceil(max(d / v, abs(dyaw) / w_deg) * CTRL_HZ)))
            for i in range(1, n + 1):
                s = i / n
                rows.append([cur[0] + (w[0] - cur[0]) * s, cur[1] + (w[1] - cur[1]) * s, cur[2] + dyaw * s])
            cur = [w[0], w[1], cur[2] + dyaw]
        return rows

    # ------------------------------------------------------------------ grasp planning
    def grasp_mode(self):
        """top for low round items (apple: hand_subtests 9/10 top, side failed in the 12-07 L0 run), side for
        upright items (cans 10/10 side)"""
        sz = self.p.get("size_m") or [0.06, 0.06, 0.1]
        if self.p.get("grasp_mode_r1") in ("top", "side"):
            return self.p["grasp_mode_r1"]
        return "top" if sz[2] < 1.3 * max(sz[0], sz[1]) and sz[2] < 0.10 else "side"

    def plan_grasp(self, obs):
        """hand poses of tools/r1pro/hand_subtests.py (passing sub-tests 12-07): link7 y = palm normal = approach,
        link7 -z = fingers; power TCP at the object centre (r1pro_hand.tcp_for_width by the extent along the approach).
        top: palm down, fingers horizontal (yaw searched); side: approach horizontal (yaw searched around the robot's
        left, as in the sub-test: hand from the right side, fingers pointing away), thumb up."""
        H = self.rob.H
        To = self.obj_T(obs)
        Tb = self.Tbase(obs)
        Tbi = np.linalg.inv(Tb)
        sz = self.p.get("size_m") or [0.06, 0.06, 0.1]
        bottom = float(To[2, 3]) - float(self.p.get("bottom_offset_m") or 0.0)
        com = To[:3, :3] @ np.asarray(self.p.get("com") or [0, 0, 0], float)
        self.z_start = To[:3, 2].copy()
        rule = H.grasp_rule(sz)                      # r1pro_hand: passing sub-test configurations (12-07)
        mode, gtype = rule["mode"], rule["type"]
        width, depth = float(rule["width_m"]), float(rule["depth_m"])
        T = H.TYPES[gtype]
        byaw = math.atan2(Tb[1, 0], Tb[0, 0])
        centre = np.array([To[0, 3] + com[0], To[1, 3] + com[1], bottom + sz[2] * float(rule["zf"])])
        tcp_w = np.asarray(rule["tcp_xyz"], float)
        cont = self.container(obs, To[:3, 3])
        if cont is not None and mode != "top":
            # in a cart: only from above (a side approach goes through the basket wall; 12-07 PLC-3 o4-o6)
            mode = "top"
            depth = float(sz[2])
            centre[2] = bottom + sz[2] * 0.5
            tcp_w = np.asarray(H.tcp_for_width(gtype, depth, width), float)
        if mode == "top" and not rule.get("round"):
            ax = To[:3, rule["width_axis"]]          # fingers along the object's narrow axis
            a0 = math.degrees(math.atan2(ax[1], ax[0]) - byaw)
            yaws = [a0 + d for d in ((0, 180, 10, -10, 190, 170) if cont is None else
                                     (0, 180, 10, -10, 190, 170, 20, -20, 200, 160, 30, -30, 210, 150))]
        elif mode == "top":
            yaws = [0, 20, -20, 40, -40, 60, -60, 90] if cont is None else list(range(0, 360, 15))
        else:
            yaws = [0, 15, -15, 30, -30, 45, 60, 90, 120]    # front first (12-07 GRS-2 o1: from the side the hand swept the shelf)
        tcp0 = np.asarray(T["tcp_xyz"], float)
        q0 = {k: v for k, v in self.qnow(obs).items() if k in self.rob.arm + self.rob.torso}
        q0.update(self.torso_hint("grasp"))
        best = None
        ceil0 = next((st.get("ceiling_z") for st in self.p.get("sites", []) if st.get("key") == "grasp"), None)
        cands = [(mode, yd, centre, tcp_w, float(T.get("pre_back_m", 0.2)), 0.0) for yd in yaws]
        alt_top = False
        low_shelf = ceil0 is not None and float(ceil0) - (bottom + sz[2] * 0.5) < 0.41   # clearance board - can centre: GRS-3 0.39, GRS-2 0.43
        if low_shelf and mode == "side" and rule.get("round"):
            # upright can on a shelf: also from above, pre-grasp kept under the board (12-08 GRS-3: the diagonal side
            # approach put the thumb / wrist into the shelf post); preferred when reachable
            c_top = centre.copy()
            c_top[2] = bottom + sz[2] * 0.5
            # palm + wrist rise ~0.2 m above the grasp centre: keep the pre-grasp that far under the board
            pre_top = max(0.05, min(0.2, float(ceil0) - 0.30 - float(c_top[2])))
            tw = np.asarray(H.tcp_for_width(gtype, float(sz[2]), width), float)
            # side stays first choice when it comes in nearly straight (GRS-2 side yaw 30 succeeded in sim); a side
            # approach of 45 deg or more is ranked behind the top grasp
            cands = [(m_, y_, c_, t_, p_, 0.01 if abs(y_) >= 45 else 0.0) for m_, y_, c_, t_, p_, _ in cands] + \
                    [("top", yd, c_top, tw, pre_top, 0.004) for yd in range(0, 360, 30)]
            alt_top = True
        for mode, yd, centre, tcp_w, pre_back, mode_pen in cands:
            a = byaw + math.radians(yd)
            if mode == "top":
                ap = np.array([0, 0, -1.0])
                fing = np.array([math.cos(a), math.sin(a), 0.0])
            else:
                ap = np.array([math.cos(a), math.sin(a), 0.0])
                fing = np.array([math.cos(a - math.pi / 2), math.sin(a - math.pi / 2), 0.0])
            # link7 rotation: columns x = y cross z, y = approach, z = -fingers
            y7, z7 = ap, -fing
            R7 = np.column_stack([np.cross(y7, z7), y7, z7])
            Rg = np.column_stack([np.cross(fing, ap), fing, ap])          # tool frame of the chain (z ap, y closing)
            Tg = np.eye(4)
            Tg[:3, :3] = Rg
            Tg[:3, 3] = centre + R7 @ (tcp0 - tcp_w)                     # chain TCP (tcp0) where tcp_w meets the centre
            Tp = Tg.copy()
            Tp[:3, 3] = Tg[:3, 3] - ap * pre_back + (np.array([0, 0, PRE_UP]) if mode == "side" else 0)
            Tl = Tg.copy()
            Tl[2, 3] += LIFT
            # grasp pose first (arm + torso searched), then the approach / lift paths by continuation IK from it with
            # that torso (12-07 o5: pre first, then a torso-held straight-in fell 10-28 cm short on GRS-2/3, PLC-1/2)
            ceil = ceil0
            wall = self.wall_pen(cont, centre, fing, ap) if cont is not None else 0.0
            if wall > 0.02:
                continue
            wf = (lambda q, _c=cont, _T=Tb: self.seg_wall_pen(_c, q, _T)) if cont is not None else None
            qg, cost_g, pe_g = self.rob.ik_safe(gtype, Tbi @ Tg, support_z=bottom, ceiling_z=ceil, q_free=q0, wall_fn=wf)
            cost_g += wall
            if cont is not None:
                cost_g += self.arm_wall_pen(cont, qg, Tb)
            re_g = 0.0
            if cost_g > 0.015:
                pe_g = max(pe_g, cost_g)
                cost = 10 + pe_g
                path_b = path_u = None
                w_b = w_u = 9.9
            else:
                path_b, w_b = self.straight(obs, gtype, Tbi @ Tg, Tbi @ Tp, qg)       # grasp -> pre (reversed later)
                j_b = self.last_jump
                path_u, w_u = self.straight(obs, gtype, Tbi @ Tg, Tbi @ Tl, qg)
                # a branch jump left in the approach / lift swings the hand through the object (12-08 PLC-2 L2/L3)
                w_b += 0.05 * max(0.0, j_b - 0.15)
                w_u += 0.05 * max(0.0, self.last_jump - 0.15)
                # shelf (board above known): strongly prefer the front approach (12-07 GRS-3: a 60 deg diagonal
                # approach put the thumb / wrist into the shelf post)
                cost = cost_g + w_b + w_u + 0.0001 * abs(yd - yaws[0]) + mode_pen
            if best is None or cost < best["cost"]:
                best = {"cost": cost, "yaw": yd, "type": gtype, "mode": mode, "Tw": (Tg, Tp, Tl), "qg": qg,
                        "path_b": path_b, "path_u": path_u, "err": [round(w_b, 4), round(pe_g, 4), round(w_u, 4)]}
            if cost < 0.006 and not (alt_top and mode == "side" and abs(yd) >= 45):
                break
        if best is None:
            raise RuntimeError("no grasp direction keeps the fingers inside the container")
        self.log(f"grasp plan: {best['mode']} {best['type']} yaw {best['yaw']} cost {best['cost']:.4f} "
                 f"pos err pre/grasp/lift {best['err']} width {width:.3f} depth {depth:.3f}", cost=best["cost"])
        return best

    def container(self, obs, p_obj):
        """the cart the object stands in: (centre xy, yaw, half extents) from ground truth + its s1 annotation, or None"""
        objs = (obs.get("truth") or {}).get("objects") or {}
        name = next((n for n in objs if "cart" in n.lower() and n != self.p.get("obj")), None)
        if name is None:
            return None
        if not hasattr(self, "_cart_size"):
            self._cart_size = None
            import glob
            out = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(self.p.get("_path", "")))))
            for f in glob.glob(os.path.join(out, "artifacts", "s1_annotate", "*.json")):
                try:
                    d = json.load(open(f))
                except Exception:   # noqa: BLE001
                    continue
                if str(d.get("category", "")).lower() in ("cart", "shopping_cart") and d.get("size_m"):
                    self._cart_size = d["size_m"]
                    break
        if self._cart_size is None:
            return None
        c = objs[name]
        self._cart_cz = float(c[2])
        yaw = math.atan2(2 * (c[3] * c[6] + c[4] * c[5]), 1 - 2 * (c[5] ** 2 + c[6] ** 2))
        hx, hy = self._cart_size[0] / 2, self._cart_size[1] / 2
        d = np.asarray(p_obj[:2]) - np.asarray(c[:2])
        lx, ly = math.cos(-yaw) * d[0] - math.sin(-yaw) * d[1], math.sin(-yaw) * d[0] + math.cos(-yaw) * d[1]
        if abs(lx) > hx or abs(ly) > hy:
            return None
        return (np.asarray(c[:2], float), yaw, hx, hy, float(c[2]) + self._cart_size[2] / 2)

    def wall_pen(self, cont, centre, fing, ap, margin=0.04):
        """how far the hand (fingertips 10 cm along the fingers, heel 5 cm back, palm sides 4.5 cm) reaches past the
        basket walls (cart footprint shrunk by margin); 12-07 PLC-1: the fingers pushed the box against the wall"""
        c, yaw, hx, hy = cont[:4]
        side = np.cross(ap, fing)
        pts = [centre + fing * 0.10, centre - fing * 0.05, centre + side * 0.045, centre - side * 0.045,
               centre + fing * 0.10 + side * 0.04, centre + fing * 0.10 - side * 0.04]
        pen = 0.0
        for p in pts:
            d = p[:2] - c
            lx = math.cos(-yaw) * d[0] - math.sin(-yaw) * d[1]
            ly = math.sin(-yaw) * d[0] + math.cos(-yaw) * d[1]
            pen += max(0.0, abs(lx) - (hx - margin)) + max(0.0, abs(ly) - (hy - margin))
        return pen

    def cart_boxes(self):
        """the cart's s0 box colliders (asset.usda /<id>/bmkgen_colliders, cart frame: centre, half extents); parsed from
        the usda text (no pxr in the oracle process). 12-08 PLC-3: the basket walls end at 0.72 m, the handle box
        (part0) sits at 0.74-0.81 m across one end: the elbow leaned on the handle and tipped the cart"""
        if getattr(self, "_cart_boxes", None) is not None:
            return self._cart_boxes
        import glob
        import re
        self._cart_boxes = []
        out = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(self.p.get("_path", "")))))
        for f in glob.glob(os.path.join(out, "artifacts", "s0_ingest", "*cart*", "asset.usda")):
            txt = open(f).read()
            for m in re.finditer(r'def Cube "(\w+)"[^{]*\{[^}]*?xformOp:transform:bmkgen = \(([^\n]*)\)\n', txt):
                nums = [float(v) for v in re.findall(r"-?[0-9.]+(?:e-?[0-9]+)?", m.group(2))]
                if len(nums) != 16:
                    continue
                self._cart_boxes.append((m.group(1), np.array(nums[12:15]), np.array([abs(nums[0]), abs(nums[5]), abs(nums[10])]) / 2))
            break
        return self._cart_boxes

    def seg_wall_pen(self, cont, q, Tb, r=0.05):
        """worst penetration (m) of the right arm (links 3-7, sampled along the segments, radius r) into the cart's box
        colliders (cart_boxes); 0 without colliders"""
        boxes = self.cart_boxes()
        if not boxes:
            return 0.0
        c, yaw, hx, hy, rim = cont
        cz = float(getattr(self, "_cart_cz", rim - 0.41))
        qq = dict(self.rob.q_rest, **q)
        P = [(Tb @ self.rob.sv.ch.link_pose(qq, f"right_arm_link{i}"))[:3, 3] for i in range(3, 8)]
        cy, sy = math.cos(-yaw), math.sin(-yaw)
        worst = 0.0
        for a, b in zip(P[:-1], P[1:]):
            for u in (0.0, 0.25, 0.5, 0.75, 1.0):
                p = a + (b - a) * u
                d = p - np.array([c[0], c[1], cz])
                loc = np.array([cy * d[0] - sy * d[1], sy * d[0] + cy * d[1], d[2]])
                for _n, ctr, half in boxes:
                    dist = float(np.linalg.norm(np.maximum(np.abs(loc - ctr) - half, 0.0)))
                    worst = max(worst, r - dist)
        return worst

    def arm_wall_pen(self, cont, q, Tb, margin=0.03):
        """wrist / forearm (links 5-7) below the basket rim must be inside the basket (12-07 PLC-1 / PLC-3: the wrist
        went through the cart side wall, the box was pushed over)"""
        c, yaw, hx, hy, rim = cont
        pen = 0.0
        for l in ("right_arm_link5", "right_arm_link6", "right_arm_link7"):
            p = (Tb @ self.rob.sv.ch.link_pose(dict(self.rob.q_rest, **q), l))[:3, 3]
            if p[2] > rim + 0.03:
                continue
            d = p[:2] - c
            lx = math.cos(-yaw) * d[0] - math.sin(-yaw) * d[1]
            ly = math.sin(-yaw) * d[0] + math.cos(-yaw) * d[1]
            pen += max(0.0, abs(lx) - (hx - margin)) + max(0.0, abs(ly) - (hy - margin))
        return pen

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
        """to the pre-grasp (planned joints); the straight-in is planned closed loop at grasp_in"""
        b = self.plan_grasp(obs)
        self.gt = b["type"]
        if b["path_b"] is None:
            raise RuntimeError(f"no reachable grasp (best cost {b['cost']:.3f})")
        self.gplan = b
        self.g_obj0 = self.obj_T(obs)[:3, 3].copy()   # object where the grasp was planned (see do_grasp_in)
        Tg, Tp, Tl = b["Tw"]
        ap = Tg[:3, 2]
        Tv = Tp.copy()                        # via: above the pre-grasp (top) / further back (side), reached in joint
        ceil_g = next((st.get("ceiling_z") for st in self.p.get("sites", []) if st.get("key") == "grasp"), None)
        if b["mode"] == "top" and ceil_g is None:   # space, then a straight move to the pre-grasp (12-07 o9: the joint
            Tv[2, 3] += VIA_UP                # move straight to the pre-grasp knocked items in the cart / on the shelf)
        elif b["mode"] == "top":              # under a shelf board: back out horizontally towards the robot (12-08
            d = Tb_now = self.Tbase(obs)[:3, 3] - Tp[:3, 3]   # GRS-3 b: a via 0.2 m up hit the board)
            d[2] = 0.0
            Tv[:3, 3] += d / max(1e-6, np.linalg.norm(d)) * VIA_BACK
        else:
            Tv[:3, 3] -= ap * VIA_BACK
        Tbi = np.linalg.inv(self.Tbase(obs))
        q_pre = b["path_b"][-1]
        back, wv = self.straight(obs, self.gt, Tbi @ Tp, Tbi @ Tv, q_pre)
        if wv >= 0.01:                        # arm alone cannot: let the torso rise / lean back with it
            back, wv = self.straight(obs, self.gt, Tbi @ Tp, Tbi @ Tv, q_pre, with_torso=True)
        out = [self.hand(self.gt, "pre", 0.3)]
        if b["mode"] == "top" and ceil_g is None:
            # 12-08 PLC-3 L3/L6: from the tucked pose (hand at 0.75 m) the joint move to the via swept the hand forward
            # under the cart rim (0.81 m) and pushed the cart 11 cm: first straight up to the via height, in place
            # (a straight move up from the tucked pose has no IK: arms at 0 are singular) -> joint move to the hand
            # high near the chassis front first (pre-grasp orientation)
            Tvb = Tbi @ Tv
            Thi = Tvb.copy()
            Thi[:3, 3] = [CARRY_LOCAL[0], CARRY_LOCAL[1], max(float(Tvb[2, 3]), CARRY_LOCAL[2])]
            q_hi, pe_hi, _r = self.rob.ik(self.gt, Thi, self.arm_q())
            if pe_hi < 0.02:
                out += self.joint_move(q_hi)
            else:
                self.log(f"hand-high pose before the via not reachable ({pe_hi:.3f})")
        if back and wv < 0.01:
            out += self.joint_move(back[-1])
            out.append(self.emit_path(list(reversed(back))[1:] + [q_pre], float(np.linalg.norm(Tv[:3, 3] - Tp[:3, 3]))))
        else:
            self.log(f"via point not reachable (worst {wv:.3f}), joint move to the pre-grasp")
            out += self.joint_move(q_pre)
        return out

    def arm_path_from_actual(self, obs, T_to_world, dist):
        """closed loop: straight tool move from where the tool IS (actual joints, torso as measured) to T_to_world;
        arm joints only (the torso commands stay). 12-07 o8: torso_joint1 held 0.12 rad off by a contact put the hand
        8-10 cm off the planned grasp"""
        qa = {k: v for k, v in self.qnow(obs).items() if k in self.rob.arm + self.rob.torso}
        Tbi = np.linalg.inv(self.Tbase(obs))
        T_from = self.rob.fk(self.gt, dict(self.rob.q_rest, **qa))
        T_to = Tbi @ T_to_world
        qs, w = self.straight(obs, self.gt, T_from, T_to, qa)
        qs = [{k: q[k] for k in self.rob.arm} for q in qs]
        tor = {k: v for k, v in qa.items() if k in self.rob.torso}
        dt = {k: round(self.qcmd.get(k, 0.0) - v, 3) for k, v in tor.items() if abs(self.qcmd.get(k, 0.0) - v) > 0.02}
        if dt:
            self.log(f"closed loop: torso off its command by {dt} (rad); arm compensates")
        out = self.emit_path(qs, dist) if qs else None
        return out, w, qs

    def do_grasp_in(self, obs):
        b = self.gplan
        Tg, Tp, Tl = b["Tw"]
        out = []
        # 12-08 PLC-3 L3/L6: the arm going to the pre-grasp pushed the cart 11 cm, the hand closed beside the can
        # (never_grasped): follow the object where it is now (horizontal shift of grasp / pre / lift)
        d = self.obj_T(obs)[:3, 3] - getattr(self, "g_obj0", self.obj_T(obs)[:3, 3])
        d[2] = 0.0
        moved = float(np.linalg.norm(d)) > 0.015
        if moved:
            self.log(f"grasp in: object moved {np.round(d[:2], 3).tolist()} m since the grasp plan, target follows it")
            Tg, Tp, Tl = [T.copy() for T in (Tg, Tp, Tl)]
            for T in (Tg, Tp, Tl):
                T[:3, 3] += d
            b = dict(b, Tw=(Tg, Tp, Tl))
            self.gplan = b
        a1, w1, qs = self.arm_path_from_actual(obs, Tg, float(np.linalg.norm(Tg[:3, 3] - Tp[:3, 3])))
        if self.last_jump > 0.3 and b.get("path_b") and not moved:
            # closed loop landed on another IK branch: the planned (open-loop) straight-in is smoother than a flail
            self.log(f"grasp in: closed-loop path jumps {self.last_jump:.2f} rad, using the planned path")
            qs = [{k: q[k] for k in self.rob.arm} for q in reversed(b["path_b"])]
            a1 = self.emit_path(qs, float(np.linalg.norm(Tg[:3, 3] - Tp[:3, 3])))
        if a1:
            out.append(a1)
        out.append(self.hand(self.gt, "closed", CLOSE_S))
        # lift: straight up from the grasp, arm only, from the joints just commanded
        qa = dict(self.qnow(obs))
        qa.update(qs[-1] if qs else {})
        Tbi = np.linalg.inv(self.Tbase(obs))
        q2, w2 = self.straight(obs, self.gt, Tbi @ Tg, Tbi @ Tl, {k: qa[k] for k in self.rob.arm + self.rob.torso})
        out.append(self.emit_path([{k: q[k] for k in self.rob.arm} for q in q2], LIFT))
        self.log(f"grasp in (closed loop): worst {w1:.4f} m, lift worst {w2:.4f} m")
        return out

    def do_carry(self, obs):
        """hand straight up / towards the body for driving, orientation and torso kept (continuation IK; the first
        step that cannot follow ends the move). 12-07 o5: a joint-space move to a new carry posture swung the apple off."""
        Tt = self.tool_world(obs, self.gt)
        self.T_ho = np.linalg.inv(Tt) @ self.obj_T(obs)
        Tbi = np.linalg.inv(self.Tbase(obs))
        Tc0 = Tbi @ Tt
        Tc = Tc0.copy()
        # carry height: over the destination surface (12-08 PLC-3: the can at 0.83-0.94 m hit the 0.95 m counter edge)
        place = next((st for st in self.p.get("sites", []) if st.get("key") == "place"), None)
        sz = self.p.get("size_m") or [0.06, 0.06, 0.1]
        z_need = (float(place["xyz"][2]) + float(sz[2]) + 0.12) if place and place.get("xyz") else 0.0
        Tc[2, 3] = max(Tc[2, 3], z_need)
        Tc[0, 3] = min(Tc0[0, 3], max(CARRY_LOCAL[0], Tc0[0, 3] - 0.30))
        Tc[1, 3] = Tc0[1, 3] + float(np.clip(CARRY_LOCAL[1] - Tc0[1, 3], -0.2, 0.2))
        Tc[2, 3] = max(Tc[2, 3], Tc0[2, 3], min(CARRY_LOCAL[2], Tc0[2, 3] + 0.25))
        # first straight up (torso may help: 12-08 PLC-3 L1 the arm alone left the can 16 cm too low, it hit the cart
        # rim when the base turned), then towards the body
        Tup = Tc0.copy()
        Tup[2, 3] = Tc[2, 3]
        path1, w1 = self.straight(obs, self.gt, Tc0, Tup, self.arm_q(), with_torso=True)
        qmid = path1[-1] if path1 else self.arm_q()
        path2, w2 = self.straight(obs, self.gt, Tup, Tc, qmid, with_torso=True)
        path, w = path1 + path2, max(w1, w2)
        good = []
        for q in path:                                 # keep the reachable prefix
            T = self.rob.fk(self.gt, q)
            good.append(q)
            if w > 0.01 and np.linalg.norm(T[:3, 3] - Tc[:3, 3]) > np.linalg.norm(Tc0[:3, 3] - Tc[:3, 3]) + 0.01:
                break
        self.log(f"carry: tool {np.round(Tc0[:3, 3], 3).tolist()} -> {np.round(Tc[:3, 3], 3).tolist()} (base frame), "
                 f"worst {w:.4f}, held object offset {np.round(self.T_ho[:3, 3], 3).tolist()}")
        return [self.emit_path(good, float(np.linalg.norm(Tc[:3, 3] - Tc0[:3, 3])) * 1.5)] if good else []

    def fk_check(self, obs):
        """URDF FK (base_link -> right_arm_link7) against the sim link7 pose: frames must agree"""
        ch = self.rob.U.chain("base_link", "right_arm_link7", q_default=self.rob.q_rest)
        T = self.Tbase(obs) @ ch.fk(self.qnow(obs))
        Ts = pose_T(obs["ee_pose"]["right"])
        dp = float(np.linalg.norm(T[:3, 3] - Ts[:3, 3]))
        dr = math.degrees(math.acos(max(-1, min(1, (np.trace(T[:3, :3].T @ Ts[:3, :3]) - 1) / 2))))
        self.log(f"FK check link7: urdf {np.round(T[:3, 3], 3).tolist()} sim {np.round(Ts[:3, 3], 3).tolist()} "
                 f"pos err {dp:.4f} m rot err {dr:.1f} deg; base_link {np.round(obs['base_link_pose'], 3).tolist()} "
                 f"base {np.round(obs['base_pose'], 3).tolist()}", fk_err_m=dp, fk_err_deg=dr)

    def torso_hint(self, key):
        h = self.p.get("torso_hint") or {}
        if not h.get(key):
            return {}
        return {j: float(v) for j, v in zip(h.get("joints") or self.rob.torso, h[key])}

    def joint_move(self, q_to):
        """joint-space move; through READY (xrobot q_rest: hand up at the right front, away from the body) when the
        direct interpolation would run the arm into the robot's own body"""
        q_from = self.arm_q()
        hit = self.rob.path_self_hit(q_from, q_to)
        if hit < 0.01:
            return [self.emit_joints(q_to)]
        ready = dict(q_to)
        ready.update({k: v for k, v in self.rob.q_rest.items() if k in self.rob.arm})
        h1, h2 = self.rob.path_self_hit(q_from, ready), self.rob.path_self_hit(ready, q_to)
        self.log(f"joint move: direct self hit {hit:.3f} m -> via READY ({h1:.3f} / {h2:.3f})")
        return [self.emit_joints(ready), self.emit_joints(q_to)]

    def arm_q(self):
        return {k: v for k, v in self.qcmd.items() if k in self.rob.arm + self.rob.torso}

    def do_place(self, obs, site):
        To = self.obj_T(obs)
        tgt = np.asarray(site["xyz"], float)
        lift_z = float(self.p.get("bottom_offset_m") or 0.0)
        for level in (True, False):
            out = self._place_plan(obs, site, To, tgt, lift_z, level)
            if out is not None or not level:
                return out or []
        return []

    def _place_plan(self, obs, site, To, tgt, lift_z, level):
        To_des = To.copy()
        z0 = getattr(self, "z_start", np.array([0, 0, 1.0]))   # object z axis (world) before the grasp
        z = To[:3, 2]
        ang = math.acos(max(-1.0, min(1.0, float(z @ z0))))
        if level and ang > math.radians(3):                       # tilted in the hand: back to its start tilt (GRS-1 o3 tipped_over)
            ax = unit(np.cross(z, z0))
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            Rc = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
            To_des[:3, :3] = Rc @ To[:3, :3]
            self.log(f"place: object tilted {math.degrees(ang):.1f} deg in the hand, levelled")
        # site xyz is the s5 object pose at rest (origin, bottom offset already in): + lift_z released it 5-8 cm up
        # (12-08 PLC-3 L1 can tipped from 8 cm, GRS-1 L1 apple)
        To_des[:3, 3] = tgt + np.array([0, 0, PLACE_ABOVE])
        if site.get("mode") == "drop":
            To_des[2, 3] += 0.06
        Tt = self.tool_world(obs, self.gt)
        T_ho = np.linalg.inv(Tt) @ To                   # re-measured: the object may have slipped while driving
        Tt_des = To_des @ np.linalg.inv(T_ho)
        Tt_pre = Tt_des.copy()
        Tt_pre[2, 3] += PLACE_PRE
        Tbi = np.linalg.inv(self.Tbase(obs))
        keys = self.rob.arm + self.rob.torso
        best = None
        ceil = site.get("ceiling_z")
        for k_ in range(2):
            if k_ == 0:
                q_des, pe, _pe = self.rob.ik_safe(self.gt, Tbi @ Tt_des, support_z=float(tgt[2]), ceiling_z=ceil,
                                                  q_free=dict(self.arm_q(), **self.torso_hint("place")))
            else:
                q_des, pe, _ = self.rob.ik(self.gt, Tbi @ Tt_des, dict(self.arm_q(), **self.torso_hint("place")))
            back, w = self.straight(obs, self.gt, Tbi @ Tt_des, Tbi @ Tt_pre, q_des)
            if best is None or pe + w < best[0]:
                best = (pe + w, q_des, back, pe, w)
            if pe + w < 0.01:
                break
        _, q_des, back, pe, w = best
        if level and pe + w > 0.02:
            self.log(f"place: levelled hand pose not reachable ({pe + w:.3f}), placing as held")
            return None
        q_des = {k: q_des[k] for k in keys}
        # holding the object: a straight tool move (orientation kept, torso allowed) from where the hand is to the
        # pre-place; the READY via swung the can out of the hand (12-08 PLC-2 dev a)
        T_now = Tbi @ Tt
        path, wp = self.straight(obs, self.gt, T_now, Tbi @ Tt_pre, self.arm_q(), with_torso=True)
        if path and wp < 0.01:
            out = [self.emit_path(path, float(np.linalg.norm(T_now[:3, 3] - (Tbi @ Tt_pre)[:3, 3])) * 1.5)]
        else:
            self.log(f"place: straight to the pre-place not reachable (worst {wp:.3f}), direct joint move")
            out = [self.emit_joints(back[-1])]
        self.place_T = (Tt_des, Tt_pre)
        self.plan_steps.insert(self.k, ("place_in", None))
        self.log(f"place: pre IK err {pe:.4f} m, down worst {w:.4f}, target {np.round(tgt, 3).tolist()}")
        return out

    def do_place_in(self, obs):
        Tt_des, Tt_pre = self.place_T
        out = []
        a1, w1, qs = self.arm_path_from_actual(obs, Tt_des, PLACE_PRE)
        if a1:
            out.append(a1)
        # release to the pre-shape only (a full open swings the wrapped fingers sideways into slot neighbours: 12-08 PLC-2
        # L0 CanC pushed 4.7 cm at the withdrawal), then back out along the approach before going up
        side_rel = abs(float(Tt_des[:3, 1][2])) < 0.7
        # top release: full open (the curled pre-shape hooked the apple and flipped it on the way up: 12-08 GRS-1 L1)
        out.append(self.hand(self.gt, "pre" if side_rel else "open", RELEASE_S))
        qa = dict(self.qnow(obs))
        qa.update(qs[-1] if qs else {})
        Tbi = np.linalg.inv(self.Tbase(obs))
        keys_ = self.rob.arm + self.rob.torso
        T_from = Tt_des
        appr = Tt_des[:3, 1]
        q_from = {k: qa[k] for k in keys_}
        w0 = 0.0
        if side_rel:                                  # side-ish approach: retreat horizontally first
            Tt_back = Tt_des.copy()
            Tt_back[:3, 3] -= RETREAT * unit(np.array([appr[0], appr[1], 0.0]))
            q1, w0 = self.straight(obs, self.gt, Tbi @ Tt_des, Tbi @ Tt_back, q_from)
            if q1 and w0 < 0.01:
                out.append(self.emit_path([{k: q[k] for k in self.rob.arm} for q in q1], RETREAT))
                T_from, q_from = Tt_back, {k: q1[-1][k] for k in keys_}
            else:
                self.log(f"place: horizontal retreat not reachable (worst {w0:.3f}), straight up")
        Tt_up = T_from.copy()
        Tt_up[2, 3] += UP
        q2, w2 = self.straight(obs, self.gt, Tbi @ T_from, Tbi @ Tt_up, q_from)
        if not side_rel:                              # top release: let the fingers / thumb clear, then rise slowly
            out.append(self.hand(self.gt, "open", 0.5))  # (12-08 GRS-1 L1: the thumb dragged the apple over on a fast rise)
        out.append(self.emit_path([{k: q[k] for k in self.rob.arm} for q in q2], UP * (1.0 if side_rel else 3.0)))
        home = {k: v for k, v in self.home.items() if k in self.rob.arm + self.rob.torso}
        out.append(self.emit_joints(home))
        self.log(f"place in (closed loop): worst {w1:.4f} m, up worst {w2:.4f} m")
        return out

    def trace(self, obs):
        try:
            gt = getattr(self, "gt", None) or "power"
            Tt = self.tool_world(obs, gt)
            o = obs.get("truth", {}).get("objects", {}).get(self.p.get("obj")) if self.p.get("obj") else None
            d = None if o is None else round(float(np.linalg.norm(Tt[:3, 3] - np.asarray(o[:3]))), 4)
            self.log("trace", t=obs.get("t"), tool=np.round(Tt[:3, 3], 4).tolist(),
                     obj=None if o is None else np.round(o[:3], 4).tolist(), dist=d,
                     base=np.round(obs["base_pose"], 3).tolist())
        except Exception as e:   # noqa: BLE001
            self.log(f"trace failed {e}")

    def tuck(self):
        """OmniGibson r1pro.yaml 'tucked': right arm zeros (before driving without an object)"""
        q = {f"{s_}_arm_joint{k}": 0.0 for s_ in ("left", "right") for k in range(1, 8)}
        q.update({j: 0.0 for j in self.rob.torso})
        return self.emit_joints(q)

    def step(self, obs):
        if self.rob is not None:
            self.trace(obs)
        if self.rob is None:
            self.rob = Robot()
            self.qcmd = {k: v for k, v in self.qnow(obs).items() if k.startswith(("torso_", "right_arm_", "left_arm_", "r_"))}
            self.home = dict(self.qcmd)
            self.plan_steps = self.build(obs)
            self.fk_check(obs)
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
                carrying = bool(getattr(self, "gt", None))
                if not carrying and not getattr(self, "_tucked", False):
                    self.queue.append(self.tuck())
                    self._tucked = True
                rows = self.base_rows(obs, st, route, NAV_V_CARRY if carrying else NAV_V, NAV_W_CARRY if carrying else 60.0)
                rows += [rows[-1]] * int(0.5 * CTRL_HZ)
                self.queue.append({"base": rows})
                continue
            self.k += 1
            if kind == "grasp":
                self.queue += self.do_grasp(obs)
                self.plan_steps.insert(self.k, ("carry", None))
                self.plan_steps.insert(self.k, ("grasp_in", None))
            elif kind == "grasp_in":
                self.queue += self.do_grasp_in(obs)
            elif kind == "place_in":
                self.queue += self.do_place_in(obs)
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
    plan["_path"] = os.path.abspath(a.plan)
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
