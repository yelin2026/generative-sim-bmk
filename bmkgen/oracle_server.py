"""Generic reference-solution policy server for genie_sim (G2 mobile) - runs inside the geniesim4 container.

Answers genie's --infer-host websocket (msgpack {"result": actions}). Reads ground truth from BMK_TARGET_FILE (written by
the bmk judge hook: objects / gripper centres in base_link, base pose in the world). Not a policy: it only proves that a
layout + assets + judge chain is solvable.

Policies:
  oracle        execute bmkgen.primitives.expand(plan): drive (wheels POSE_DELTA, closed loop on ground truth), jt
                (precomputed JOINT_ABS trajectories), grip; base pulled back to the planned stance with small steps while the
                arms move; descend re-solved from the object's actual position
  stand_still   arms hold the start posture, wheels zero (s7 hold run, s9 null policy)
  flail         big sinusoidal sweeps of the arm joints around the start posture, gripper toggling, wheels zero
  declare_done  claims task_done on the answers channel at once (answers.jsonl next to the targets file), then holds

  python3 bmkgen/oracle_server.py --plan <plan.json> --port 19410 --targets-file <BMK_TARGET_FILE> [--policy oracle]
  python3 bmkgen/oracle_server.py --plan <plan.json> --check          # IK only: expand the plan, print, exit 0/1
"""
import argparse
import copy
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ap = argparse.ArgumentParser()
ap.add_argument("--plan", required=True)
ap.add_argument("--policy", default="oracle", choices=["oracle", "stand_still", "flail", "declare_done"])
ap.add_argument("--port", type=int, default=19400)
ap.add_argument("--targets-file", default="")
ap.add_argument("--steps-out", default="", help="write the expanded executor steps here (json)")
ap.add_argument("--check", action="store_true")
ap.add_argument("--closed", type=float, default=-0.909, help="right_effector fully closed (0 open .. -0.909 closed)")
ap.add_argument("--open", type=float, default=0.0)
ap.add_argument("--chunk", type=int, default=6, help="control steps per inference during arm motion (30 Hz)")
ap.add_argument("--pts-per-call", type=int, default=4)
ap.add_argument("--slow-pts", type=int, default=2)
ap.add_argument("--hold-chunk", type=int, default=15)
ap.add_argument("--drive-chunk", type=int, default=90, help="large steps per inference: the card counts control steps")
ap.add_argument("--drive-step", type=float, default=1.0)
ap.add_argument("--drive-yaw", type=float, default=90.0)
ap.add_argument("--idle-chunk", type=int, default=30, help="control steps per inference for stand_still / after the plan")
ap.add_argument("--log", default="")
ap.add_argument("--reuse-lib", default="", help="trajectory library (bmkgen/traj_reuse.py): stored grasp branches of "
                "successful episodes of this task are tried first per block, the normal planner otherwise")
ap.add_argument("--scene", default="", help="scene USD: carry pose chosen by clearance to its static colliders")
ap.add_argument("--idle-file", default="", help="created once the policy only holds still (plan done / aborted, "
                "stand_still and declare_done from the start): the sim side may then stop early (bmkgen/sim_launch.py)")
ap.add_argument("--abort-on-drop", action="store_true", help="oracle: the grasped object left the hand before the "
                "release (not touching, > DROP_DIST_M from the gripper centre for DROP_CALLS inferences) -> skip the "
                "rest of the plan and hold (the plan cannot re-grasp, so the episode can no longer succeed)")
ap.add_argument("--flail-s", type=float, default=0.0, help="flail: sweep for this many seconds of control steps, then "
                "hold the posture reached and signal idle (sim_launch early stop fast-forwards the judge to t_max); 0 = "
                "sweep until the episode ends")
ap.add_argument("--abort-on-miss", action="store_true", help="oracle: the grip closed on the grasp object but the hand "
                "is empty (no contact, fingers fully closed or the object far from the hand, bmkgen/grasp_miss.py) and no "
                "later grasp follows -> skip the rest of the plan and hold (lift / drive / place cannot change the outcome)")
ap.add_argument("--rehearse", action="store_true", help="grasp rehearsal (bmkgen/rehearse.py): execute the plan "
                "only as far as the lift that follows the first grasp, then hold the grip and idle. The grasp "
                "failures that decide most dead tasks are settled by then, so this reaches the same verdict in "
                "seconds instead of a full episode to t_max. A plan with no grasp is run whole.")
ap.add_argument("--steps-in", default="", help="debug / sub-tests: execute these executor steps instead of planning; json "
                "{\"episodes\": [[step, ...], ...]}: one list per oracle episode of the process (the last one repeats)")
ap.add_argument("--episode-policies", default="", help="comma list: policy of the process's 1st, 2nd, ... episode "
                "(genie --benchmark.num_episode; the last entry holds for the rest), e.g. stand_still,oracle = the s7 hold "
                "episode, then the s8 oracle episodes in the same Isaac process (bmkgen/episode_plan.py); --policy oracle")
a = ap.parse_args()
DROP_DIST_M = 0.08
DROP_CALLS = 3

import numpy as np  # noqa: E402

PLAN = json.load(open(a.plan))
from bmkgen import rules as RULES  # noqa: E402
PROP_YAW = bool(getattr(RULES, "DRIVE_YAW_PROPORTIONAL", False))
ARM = PLAN.get("arm", "right")
PLAN_ARM = ARM       # ARM = the hand the current step moves: PLAN_ARM unless a step carries its own "arm" (use_arm)
LOG = open(a.log, "a") if a.log else None


def log(**kw):
    line = json.dumps(kw, ensure_ascii=False, default=lambda o: np.round(np.asarray(o, float), 4).tolist())
    print(line, flush=True)
    if LOG:
        LOG.write(line + "\n")
        LOG.flush()


STEPS = []
STEPS0 = []          # the plan as built; every episode starts from a copy of it
STEPS_BY_EP = None
ARM_IK = None
ARM_IKS = {}
HOME_ARM = None
if (a.policy == "oracle" or a.check) and PLAN.get("error"):
    log(event="plan_error", error="build_plan: " + PLAN["error"])
    sys.exit(2)
if a.policy == "oracle" or a.check:
    from bmkgen import primitives as PR
    t0 = time.time()
    if a.scene and (a.policy == "oracle" or a.check):        # --check with --scene = exactly what the episode plans
        try:
            # content-keyed cache (12-08: built per launch it took 85-137 s of every s8 unit; a cache hit ~1 s); one
            # directory per interpreter since the pickled KD tree / field depend on the python and scipy build
            cdir = PR.scene_cache_dir() / f"py{sys.version_info[0]}{sys.version_info[1]}"
            PR.SCENE = PR.SceneCloud.cached(a.scene, str(cdir), log=lambda m: log(event="planner", msg=m))
            log(event="scene", usd=a.scene, triangles=PR.SCENE.n_tri, points=len(PR.SCENE.pts), sec=round(time.time() - t0, 1))
        except Exception as e:  # noqa: BLE001 - plan without the clearance check rather than not at all
            log(event="scene_fail", error=f"{type(e).__name__}: {e}"[:200])
    try:
        if a.steps_in:                                       # scripted sub-test steps (no planning)
            STEPS_BY_EP = json.load(open(a.steps_in))["episodes"]
            STEPS = STEPS_BY_EP[0]
        elif a.reuse_lib:                                      # traj_reuse falls back to the planner per block
            from bmkgen import traj_reuse as TR
            STEPS = TR.expand(PLAN, a.reuse_lib, log=lambda m: log(event="planner", msg=m), event=log)
        else:
            STEPS = PR.expand(PLAN, log=lambda m: log(event="planner", msg=m))
        if (PLAN.get("repair") or {}).get("slow"):          # repair: every arm segment at the slow pace
            for _s in STEPS:
                if _s.get("kind") == "jt":
                    _s["slow"] = True
        if a.rehearse and not a.steps_in:
            from bmkgen import rehearse as RH
            short = RH.cut(STEPS)
            if short is None:
                log(event="rehearse", msg="no grasp block in this plan: running it whole")
            else:
                log(event="rehearse", msg=f"cut {len(STEPS)} steps to {len(short)}: "
                                          f"through the lift of {RH.grasp_object(STEPS)}")
                STEPS = short
    except PR.PlanError as e:
        log(event="plan_error", error=str(e))
        sys.exit(2)
    ARM_IK = PR.Arm(ARM, PLAN["init_state"]["body_state"], PLAN["ik_cfg"], PLAN.get("posture"))
    ARM_IKS = {ARM: ARM_IK}
    HOME_ARM = np.array(PLAN["init_state"]["init_arm"], float)
    log(event="plan", sec=round(time.time() - t0, 1), n=len(STEPS),
        kinds=[s["kind"] + (":" + s["name"] if s["kind"] == "jt" else "") for s in STEPS])
    if a.steps_out:
        json.dump(STEPS, open(a.steps_out, "w"))
    # push_pose splices re-planned strokes into STEPS in place: every episode starts from the pristine plan, or
    # episode 2/3 of a runs: 3 acceptance replay episode 1's strokes (12-14 review)
    STEPS0 = copy.deepcopy(STEPS)
    if a.check:
        sys.exit(0)


from bmkgen.grasp_miss import MissCheck, planned_offset  # noqa: E402
from bmkgen.primitives import DriveStall  # noqa: E402
from bmkgen.episode_plan import episode_policy  # noqa: E402


def cur_policy() -> str:
    """the policy of the current episode (--episode-policies, else --policy)"""
    return episode_policy(a.episode_policies, EP_N[0], a.policy)


def new_state():
    return {"i": 0, "n": 0, "jhold": None, "q0": None, "grip": a.open, "grip_other": a.open, "base_goal": None, "calls": 0,
            "claimed": False, "grasp_obj": None, "held_obj": None, "away": 0, "idle": False, "grasp_off": 0.0,
            "obj0": None, "miss": MissCheck(a.abort_on_miss and a.policy == "oracle", a.closed, STEPS),
            "drive_stall": DriveStall()}


st = new_state()


def signal_idle(why: str):
    """tell the sim side (sim_launch early stop) that nothing will move any more because of the policy"""
    if st["idle"] or not a.idle_file:
        return
    st["idle"] = True
    tmp = f"{a.idle_file}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump({"why": why, "policy": a.policy, "wall": time.time(), "calls": st["calls"]}, f)
    os.replace(tmp, a.idle_file)
    log(event="idle", why=why)


def read_targets():
    try:
        with open(a.targets_file) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def base_pose(tg):
    bp, Rb = np.array(tg["base"]["pos"], float), np.array(tg["base"]["rot"], float)
    return bp, Rb, math.atan2(Rb[1][0], Rb[0][0])


def wheels_to(tg, goal, lim, lim_yaw_deg, prop_yaw=False):
    """POSE_DELTA towards goal: translation clamped to lim (m), yaw to lim_yaw_deg. prop_yaw: the turn is spread over the
    translation (yaw command x step / remaining distance), as s5's blend yaw profile assumes (rules.DRIVE_YAW_PROPORTIONAL)"""
    bp, Rb, yaw = base_pose(tg)
    ew = np.array([goal[0] - bp[0], goal[1] - bp[1]])
    c, s = math.cos(yaw), math.sin(yaw)
    eb = np.array([c * ew[0] + s * ew[1], -s * ew[0] + c * ew[1]])
    dyaw = wrap(math.radians(goal[2]) - yaw)
    dist, ycmd = float(np.linalg.norm(eb)), dyaw
    if dist > lim:
        eb *= lim / dist
        if prop_yaw:
            ycmd = dyaw * lim / dist
    dy = float(np.clip(ycmd, -math.radians(lim_yaw_deg), math.radians(lim_yaw_deg)))
    return [float(eb[0]), float(eb[1]), dy], float(np.linalg.norm(ew)), float(abs(dyaw))


def arms(res, qs, n, grip=None):
    qs = [np.asarray(q, float) for q in qs]
    rep = max(1, n // len(qs))
    seq = [q for q in qs for _ in range(rep)]
    seq += [qs[-1]] * (n - len(seq))
    res["left_arm"] = {"values": [list(q[:7]) for q in seq], "kind": "JOINT_ABS"}
    res["right_arm"] = {"values": [list(q[7:]) for q in seq], "kind": "JOINT_ABS"}
    g = st["grip"] if grip is None else grip
    go = st["grip_other"]                          # the second gripper (closed only while both hands hold the cart)
    res["left_effector"] = [[go if ARM == "right" else g]] * n
    res["right_effector"] = [[g if ARM == "right" else go]] * n
    if st.get("waist") is not None:                # POSTURE: keep commanding the planning waist once it was set
        res["waist"] = {"values": [list(st["waist"])] * n, "kind": "JOINT_ABS"}


def zero_wheels(res, n):
    res["wheels"] = {"values": [[0.0, 0.0, 0.0]] * n, "kind": "POSE_DELTA"}


def base_hold(res, tg, n):
    """non-driving phases: pull the base back to the planned stance (<= 2 cm / 1 deg per inference), else zero wheels"""
    cmd = [0.0, 0.0, 0.0]
    if st["base_goal"] is not None and tg and "base" in tg:
        c, dist, dyaw = wheels_to(tg, st["base_goal"], 0.02, 1.0)
        if dist >= 0.004 or dyaw >= math.radians(0.3):
            cmd = c
    res["wheels"] = {"values": [cmd] * n, "kind": "POSE_DELTA"}


def obj_world(tg, name, bp, Rb):
    if name and name in (tg.get("objects") or {}):
        return bp + Rb @ np.array(tg["objects"][name], float)
    return None


def _pred(stroke, pose):
    """(pose the stroke started from, pose the model expects it to leave) — the turn gain is read from the pair"""
    after = stroke.get("pose_after")
    return [list(stroke.get("pose_before") or pose), list(after)] if after else None


def obj_pose_in(tg, name, stance, bp, Rb, byaw):
    """measured pose (x, y, yaw rad) of an object in the frame of the PLANNED stance (push_pose specs are written
    there, while the hook reports in the current base_link frame: the base drifts by a few cm / degrees)"""
    if not name or name not in (tg.get("objects") or {}):
        return None
    o = np.array(tg["objects"][name], float)
    Ro = (tg.get("objects_rot") or {}).get(name)
    yaw_b = math.atan2(float(Ro[1][0]), float(Ro[0][0])) if Ro else 0.0
    if not stance:
        return [float(o[0]), float(o[1]), float(yaw_b)]
    w = bp + Rb @ o                                            # world
    yaw_w = byaw + yaw_b
    sx, sy, syaw = float(stance[0]), float(stance[1]), math.radians(float(stance[2]))
    c, s_ = math.cos(syaw), math.sin(syaw)
    dx, dy = float(w[0]) - sx, float(w[1]) - sy
    return [c * dx + s_ * dy, -s_ * dx + c * dy, wrap(yaw_w - syaw)]


# ---------------------------------------------------------------- null policies
FLAIL = [(0, 1.0, 3.0, 0.0), (1, 0.6, 4.1, 1.0), (3, 0.8, 2.3, 0.5), (7, 1.0, 3.4, 2.0), (8, 0.6, 3.7, 0.3), (10, 0.8, 2.9, 1.5)]


def flail_over() -> bool:
    """is the flail sweep over? The sim side writes <idle-file>.stop after --flail-s SIM seconds (sim_launch
    BMKGEN_FLAIL_S): it is the only side with a clock. The call count below is a backstop for an older sim side,
    and a loose one - it assumes one control row is one 1/30 s step, while genie may spend several steps on a row
    (12-12: 1800 rows ran 120 sim-seconds, so a 60 s cap swept 120 s and the flail episode cost twice what it should)."""
    if a.flail_s <= 0:
        return False
    if a.idle_file and os.path.exists(a.idle_file + ".stop"):
        return True
    return st["calls"] * a.idle_chunk / 30.0 >= a.flail_s


def null_step(q):
    res = {}
    n = a.idle_chunk
    if st["q0"] is None and len(q) == 14:
        st["q0"] = q.copy()
    q0 = st["q0"] if st["q0"] is not None else np.zeros(14)
    if cur_policy() == "flail" and flail_over():
        if st.get("flail_hold") is None:            # the posture of the last sweep step: no jump when the sweep ends
            r = st.get("flail_last")
            if r is None:                           # no sweep step yet (cap of 0 s): the posture flail_s would reach
                r = q0.copy()
                t = a.flail_s
                for j, amp, per, ph in FLAIL:
                    r[j] += min(1.0, t / 2.0) * amp * math.sin(2 * math.pi * t / per + ph)
            st["flail_hold"] = r
        arms(res, [st["flail_hold"]], n)
        signal_idle("flail_done")
    elif cur_policy() == "flail":
        rows = []
        for k in range(n):
            t = (st["calls"] * n + k) / 30.0
            r = q0.copy()
            for j, amp, per, ph in FLAIL:
                r[j] += min(1.0, t / 2.0) * amp * math.sin(2 * math.pi * t / per + ph)
            rows.append(r)
        st["grip"] = a.closed if (st["calls"] // 4) % 2 else a.open
        st["flail_last"] = rows[-1]                 # held as-is when the sweep is cut: no jump
        arms(res, rows, n)
    else:
        if cur_policy() == "declare_done" and not st["claimed"] and a.targets_file:
            with open(os.path.join(os.path.dirname(a.targets_file), "answers.jsonl"), "a") as f:
                f.write(json.dumps({"key": "task_done", "value": True}) + "\n")
            st["claimed"] = True
            log(event="claim", key="task_done")
        arms(res, [q0], n)
        signal_idle(cur_policy())          # stand_still / declare_done never move anything
    zero_wheels(res, n)
    st["calls"] += 1
    return res


TOUCHDOWN_DZ_M = 0.003     # place 'down' with touchdown: the held item rose this much relative to the hand -> stop
JOINT_TRACK_GAP_DEG = 5.0      # the fingertips may press this far INTO the leaf, and no further.
                               # It is also the push: the executor tracks positions, so the lead IS the force. At
                               # 3 deg (1.8 cm at the handle radius) the fingertips rested on the leaf and moved it
                               # 0.4 deg in a whole sweep; the hinge needs 1.5 N.m to break away (12-12)
JOINT_TRACK_MOVE_DEG = 0.5     # door movement that counts as progress
JOINT_TRACK_STALL = 60         # calls without door movement before the sweep gives up


def obj_hand_dist(tg, obj):
    o, g = (tg.get("objects") or {}).get(obj), (tg.get("gripper_center") or {}).get(ARM)
    if o is None or g is None:
        return None
    return float(np.linalg.norm(np.asarray(o, float) - np.asarray(g, float)))


def check_drop(tg) -> bool:
    """abort-on-drop: True once the grasped object has left the hand (between grip closed and grip open). Armed only
    for a small object grasped near its centre (handles / carts are far from their AABB centre: never armed)"""
    if not a.abort_on_drop or st["held_obj"] is None or not tg:
        return False
    obj = st["held_obj"]
    touching = obj in ((tg.get("gripper_contacts") or {}).get(ARM) or [])
    d = obj_hand_dist(tg, obj)
    far = d is not None and d > DROP_DIST_M
    st["away"] = st["away"] + 1 if (far and not touching) else 0
    return st["away"] >= DROP_CALLS


def check_miss(tg, S) -> bool:
    """abort-on-miss (bmkgen/grasp_miss.py): True once the hand closed on the grasp object has stayed empty"""
    m = st["miss"]
    if m.obj is None or not tg:
        return False
    gq = S.get("gripper_states") or []
    k = 1 if ARM == "right" else 0
    q = gq[k] if len(gq) > k else None
    if isinstance(q, (list, tuple)):
        q = q[0] if q else None
    return m.update(st["i"], (tg.get("gripper_contacts") or {}).get(ARM) or [], q, obj_hand_dist(tg, m.obj))


# ---------------------------------------------------------------- oracle
EPISODE = [None]
EP_N = [0]                                                    # ordinal of the current episode in this process
LIFT_NAMES = ("lift_carry", "retreat", "release_retreat")     # trajectories that start by moving the hand straight up


def lift_start(traj, tg) -> int:
    """leading points of a lift / retreat trajectory whose hand is below the measured gripper centre (a hand that
    stalled above the planned grasp / place pose would first be pushed down into the object or the table: palm-jammed
    bottles, rules in-hand drops 2026-11-28 cause 4); returns how many to skip (never the whole trajectory)"""
    hb = (tg.get("gripper_center") or {}).get(ARM) if tg else None
    if hb is None or ARM_IK is None or len(traj) < 2:
        return 0
    z_now = float(hb[2]) - float(getattr(RULES, "LIFT_START_TOL_M", 0.003))
    k = 0
    try:
        p0 = ARM_IK.fk(traj[0])[0]
        while k < len(traj) - 1:
            p = ARM_IK.fk(traj[k])[0]
            if p[2] >= z_now or abs(p[0] - p0[0]) + abs(p[1] - p0[1]) > 0.01:     # vertical start segment only
                break
            k += 1
    except Exception as e:  # noqa: BLE001 - execute the planned trajectory unchanged
        log(event="lift_start_fail", error=str(e)[:160])
        return 0
    return k


PLACE_FIX_MAX_M = 0.06       # larger measured offsets are not a settling / in-hand error: keep the plan


def place_fix(w, tg, traj, bp, Rb, byaw):
    """place keyframes (primitives place_in with a reference, nest_in 12-10): shift the Cartesian above / down points
    by how far the reference object (the parent bowl) stands from where the plan put it (xy, base frame); the shift
    of the 'above' segment is reused for 'down' so the two stay joined"""
    pf = w["place_fix"]
    if pf.get("keep_first") or st.get("place_d") is None:
        o = (tg.get("objects") or {}).get(pf["obj"])
        if o is None:
            return traj
        ow = bp + Rb @ np.array(o, float)
        dw = ow[:2] - np.asarray(pf["xy"], float)              # the parent's settling error
        h = (tg.get("objects") or {}).get(pf.get("held") or "")
        if h is not None and pf.get("held_xy") is not None:  # + the held item's in-hand shift: its origin is planned at
            hw = bp + Rb @ np.array(h, float)                 # held_xy (over the parent) when the segment starts
            dw = dw + (np.asarray(pf["held_xy"], float) - hw[:2])
        c, s_ = math.cos(byaw), math.sin(byaw)
        st["place_d"] = np.array([c * dw[0] + s_ * dw[1], -s_ * dw[0] + c * dw[1], 0.0])
    d = st["place_d"]
    n = float(np.linalg.norm(d))
    if n < 0.002 or n > PLACE_FIX_MAX_M:
        log(event="place_fix_skip", d_cm=(d * 100).round(2).tolist())
        return traj
    from scipy.spatial.transform import Rotation as _Rot
    pts = [np.asarray(p, float) + (0 if (i == 0 and pf.get("keep_first")) else d) for i, p in enumerate(pf["pts"])]
    seed = st.get("place_q") if not pf.get("keep_first") and st.get("place_q") is not None else traj[0]
    try:
        out = ARM_IK.chain(seed, pts, _Rot.from_quat(pf["R"]))
    except Exception as e:  # noqa: BLE001
        log(event="place_fix_fail", error=str(e)[:160])
        return traj
    st["place_q"] = out[-1]
    if not pf.get("keep_first"):
        st["place_d"], st["place_q"] = None, None
    log(event="place_fix", seg=w.get("name"), d_cm=(d * 100).round(2).tolist())
    return out


def pour_fix(w, tg, traj):
    """pour trajectories (primitives._pour, step key pour_fix): before the first one, measure how far the held jug sits
    from where the plan put it relative to the hand (hook object point - gripper centre vs plan, horizontal, gripper
    frame); every pour trajectory is then shifted by it (primitives.pour_shift). 11-30: the grasp pushed the jug 2 cm,
    the spout missed the 4 cm cylinder mouth by 6.5 cm"""
    pf = w["pour_fix"]
    if "pour_dh" not in st:
        st["pour_dh"] = None
        o, h = (tg.get("objects") or {}).get(pf["obj"]), (tg.get("gripper_center") or {}).get(ARM)
        if o is not None and h is not None:
            from scipy.spatial.transform import Rotation as R
            d = (np.asarray(o, float) - np.asarray(h, float)) - (np.asarray(pf["o_nom"]) - np.asarray(pf["g"]))
            d[2] = 0.0
            d = np.clip(d, -0.05, 0.05)
            log(event="pour_fix", d_cm=(d * 100).round(2).tolist())
            if np.linalg.norm(d) > 0.003:
                st["pour_dh"] = R.from_quat(pf["R"]).inv().apply(d)
    if st["pour_dh"] is None:
        return traj
    for f in (1.0, 0.75, 0.5):          # a partial correction when the full one runs into the joint limits
        try:
            out = [list(map(float, q)) for q in PR.pour_shift(ARM_IK, traj, st["pour_dh"] * f)]
            if f < 1.0:
                log(event="pour_fix_partial", frac=f)
            return out
        except Exception as e:  # noqa: BLE001 - keep the planned trajectory
            log(event="pour_fix_fail", frac=f, error=str(e)[:160])
    return traj


def use_arm(side: str):
    """make `side` the hand the following steps move and grip (primitives.expand tags the jt / grip steps of another
    hand's grasp block with "arm", 12-16 hotel room tidy). st["grip"] is always the active hand's gripper and
    st["grip_other"] the other's, so they swap with it; the descend fix / lift / place helpers read ARM / ARM_IK"""
    global ARM, ARM_IK
    side = "left" if str(side).lower().startswith("l") else "right"
    if side == ARM:
        return
    st["grip"], st["grip_other"] = st["grip_other"], st["grip"]
    ARM = side
    if side not in ARM_IKS and ARM_IK is not None:
        from bmkgen import primitives as _PR
        ARM_IKS[side] = _PR.Arm(side, PLAN["init_state"]["body_state"], PLAN["ik_cfg"], PLAN.get("posture"))
    ARM_IK = ARM_IKS.get(side)
    log(event="arm", side=side, i=st["i"])


def step(req):
    global st, STEPS
    ep = req.get("params", {}).get("episode_idx")
    if ep is not None and ep != EPISODE[0]:     # genie --benchmark.num_episode > 1: same connection, next episode
        if EPISODE[0] is not None:
            EP_N[0] += 1
            if STEPS_BY_EP:                  # --steps-in: the k-th oracle episode runs the k-th scripted list
                k = sum(episode_policy(a.episode_policies, i, a.policy) == "oracle" for i in range(EP_N[0]))
                STEPS = copy.deepcopy(STEPS_BY_EP[min(k, len(STEPS_BY_EP) - 1)])
            else:
                STEPS = copy.deepcopy(STEPS0)
            use_arm(PLAN_ARM)
            st = new_state()
            log(event="episode", idx=ep, policy=cur_policy())
        EPISODE[0] = ep
    S = req.get("params", {}).get("states", {})
    q = np.array(S.get("arm_joint_states") or [], float)
    if cur_policy() != "oracle":
        return null_step(q)
    if st["jhold"] is None and len(q) == 14:
        st["jhold"] = q.copy()
    tg = read_targets()
    res = {}
    if st["i"] < len(STEPS) and check_drop(tg):
        log(event="abort_dropped", i=st["i"], obj=st["held_obj"])
        st["i"], st["n"] = len(STEPS), 0
    if st["i"] < len(STEPS) and check_miss(tg, S):
        log(event="abort_missed", i=st["i"], obj=st["miss"].obj, grip_q=S.get("gripper_states"),
            touching=(tg.get("gripper_contacts") or {}).get(ARM), dist=obj_hand_dist(tg, st["miss"].obj))
        st["i"], st["n"] = len(STEPS), 0
    if st["i"] >= len(STEPS) or not tg or "base" not in tg:
        if st["i"] >= len(STEPS) and st["n"] == 0:
            log(event="plan_done")
            st["n"] = 1
            signal_idle("plan_done")
        n = a.idle_chunk if st["i"] >= len(STEPS) else a.chunk
        if st["jhold"] is not None:
            arms(res, [st["jhold"]], n)
        base_hold(res, tg, n)
        return res
    w = STEPS[st["i"]]
    if w["kind"] in ("jt", "grip"):
        use_arm(w.get("arm") or PLAN_ARM)
    bp, Rb, byaw = base_pose(tg)
    if st["obj0"] is None and tg.get("objects"):       # object points at the episode start (descend fix reference)
        st["obj0"] = {k: bp + Rb @ np.array(v, float) for k, v in tg["objects"].items()}
    st["n"] += 1
    info = {}
    # articulated joints on every waypoint, drives included: which step moved the door. 12-12: logging them only on
    # arm waypoints put the blame on the fold back to home, when the drive before it had already swept the door
    arts = {k: v for k, v in (tg.get("joints") or {}).items() if not k.startswith("robot.") and ".joint" not in k}
    if arts:
        info["art"] = arts
    if w["kind"] == "drive":
        goal = list(w["goal"])
        fo = w.get("follow")
        R_obj = ((tg.get("objects_rot") or {}).get(fo)) if fo else None
        if R_obj is not None:            # cart push: turn with the cart (primitives.follow_yaw_offset)
            rel = math.atan2(R_obj[1][0], R_obj[0][0])
            if st.get("follow0") is None:
                st["follow0"] = rel
            st["follow_off"] = PR.follow_yaw_offset(rel, st["follow0"], gain=float(w.get("follow_gain", PR.CART_FOLLOW_GAIN)))
            goal[2] = goal[2] + st["follow_off"]
            info.update(follow_off_deg=round(st["follow_off"], 2), cart_rel_deg=round(math.degrees(rel), 2))
        # cart push (primitives._plan_cart): smaller steps / chunks per inference while the hands hold the cart
        cmd, dist, dyaw = wheels_to(tg, goal, w.get("step", a.drive_step), w.get("yaw", a.drive_yaw),
                                    prop_yaw=PROP_YAW)
        n = int(w.get("chunk", a.drive_chunk))
        arms(res, [st["jhold"]], n)
        res["wheels"] = {"values": [cmd] * n, "kind": "POSE_DELTA"}
        adv = (dist < w["tol"] and dyaw < math.radians(w.get("yaw_tol_deg", 2.0))) or st["n"] >= w.get("max_n", 80)
        if st["n"] == 1:
            st["drive_stall"].reset()
        if not adv and st["drive_stall"].update(dist, math.degrees(dyaw)):
            adv = True                   # no progress for DRIVE_STALL_CALLS inferences: as max_n, only sooner
            log(event="drive_stall", i=st["i"], n=st["n"], dist_cm=round(dist * 100, 2), dyaw_deg=round(math.degrees(dyaw), 2))
        info.update(base=[round(float(bp[0]), 3), round(float(bp[1]), 3), round(math.degrees(byaw), 1)], goal=goal,
                    dist_cm=dist * 100, dyaw_deg=math.degrees(dyaw))
        if w.get("name") == "push":
            info.update(touching=tg.get("gripper_contacts"), grip_q=S.get("gripper_states"))
        if adv:
            st["base_goal"] = goal
    elif w["kind"] == "push_pose":        # NPH push to a pose (12-11): plan ONE stroke from the measured pose,
        # splice it into the plan ahead of a copy of this item, and come back when it has run
        sp = w["spec"]
        n = a.hold_chunk
        if st["jhold"] is not None:
            arms(res, [st["jhold"]], n)
        base_hold(res, tg, n)
        adv = True
        pose = obj_pose_in(tg, sp.get("obj"), sp.get("stance"), bp, Rb, byaw)
        left = int(w.get("left") or 0)
        if pose is None:
            log(event="push_pose_no_object", obj=sp.get("obj"))
        else:
            pred = w.get("pred")        # what the last stroke was predicted to leave behind
            if pred is not None:
                k = PR.turn_gain(pred, pose, float(w.get("gain") or 1.0))
                if k is not None:
                    w = dict(w, gain=k)
                    sp = dict(sp, c2=float(sp["c2"]) / k)   # reality turns k times as much: a tighter friction radius
                    log(event="push_pose_gain", gain=round(k, 2))
            dp, dth = PR.push_pose_err(sp, pose)
            info.update(dp_cm=round(dp * 100, 1), dyaw_deg=round(math.degrees(dth), 1), left=left,
                        pose=[round(v, 3) for v in pose])
            if PR.push_pose_done(sp, pose):
                seat = sp.get("seat") and int(w.get("seats") or 0) < int(sp.get("seat_tries") or 3)
                got = None
                if seat:
                    try:
                        got = PR.plan_seat_stroke(ARM_IK, sp, np.asarray(q, float), pose,
                                                  log=lambda m: log(event="planner", msg=m), home=HOME_ARM)
                    except PR.PlanError as e:
                        log(event="push_pose_seat_fail", error=str(e)[:200])
                if got is not None:
                    subs, _, stroke = got
                    STEPS[st["i"] + 1:st["i"] + 1] = list(subs) + [dict(w, left=left, seats=int(w.get("seats") or 0) + 1,
                                                                        pred=_pred(stroke, pose))]
                    log(event="push_pose_seat", len_m=round(float(stroke["len"]), 3), dp_cm=round(dp * 100, 1))
                else:
                    log(event="push_pose_done", obj=sp.get("obj"), dp_cm=round(dp * 100, 1),
                        dyaw_deg=round(math.degrees(dth), 1), strokes=int(w.get("planned") or 0) - left)
            elif left <= 0:
                log(event="push_pose_budget", obj=sp.get("obj"), dp_cm=round(dp * 100, 1),
                    dyaw_deg=round(math.degrees(dth), 1))
            else:
                try:
                    got = PR.plan_one_stroke(ARM_IK, sp, np.asarray(q, float), pose,
                                             log=lambda m: log(event="planner", msg=m))
                except PR.PlanError as e:
                    got = None
                    log(event="push_pose_fail", error=str(e)[:200])
                if got is not None:
                    subs, _, stroke = got
                    STEPS[st["i"] + 1:st["i"] + 1] = list(subs) + [dict(w, left=left - 1,
                                                                        pred=_pred(stroke, pose))]
                    log(event="push_pose_stroke", left=left - 1, len_m=round(float(stroke["len"]), 3),
                        dp_cm=round(dp * 100, 1), dyaw_deg=round(math.degrees(dth), 1))
    elif w["kind"] == "answer":               # capability templates: submit the layout's expected answer, then go on
        if a.targets_file:
            with open(os.path.join(os.path.dirname(a.targets_file), "answers.jsonl"), "a") as f:
                f.write(json.dumps({"key": w["key"], "value": w["value"]}, ensure_ascii=False) + "\n")
        log(event="answer", key=w["key"], value=w["value"])
        n = a.hold_chunk
        if st["jhold"] is not None:
            arms(res, [st["jhold"]], n)
        base_hold(res, tg, n)
        adv = True
    elif w["kind"] == "waist":                    # POSTURE: move the waist to the planning posture, arms held
        st["waist"] = [float(v) for v in w["values"]]
        n = a.hold_chunk
        arms(res, [st["jhold"]], n)
        base_hold(res, tg, n)
        adv = st["n"] >= w["n"]
        info.update(waist=st["waist"])
    elif w["kind"] == "grip":
        # a number = that gripper joint value (primitives.jaw_q: pre-shaped jaws for a handle next to a body)
        st["grip"] = float(w["grip"]) if isinstance(w["grip"], (int, float)) else (a.closed if w["grip"] == "closed" else a.open)
        if w.get("both"):
            st["grip_other"] = st["grip"]
        n = a.hold_chunk
        arms(res, [st["jhold"]], n)
        base_hold(res, tg, n)
        adv = st["n"] >= w["n"]
        info.update(grip=st["grip"], grip_q=S.get("gripper_states"),
                    touching=(tg.get("gripper_contacts") or {}).get(ARM),
                    contacts={k: v for k, v in (tg.get("gripper_contacts") or {}).items()},
                    # where the objects are (base frame) when a gripper closes: a two-arm handover lives or dies on
                    # the item being where the plan put it (12-12 BIM-4: the receiving gripper kept closing on air)
                    objs={k: [round(float(x), 3) for x in v] for k, v in (tg.get("objects") or {}).items()})
        if w["grip"] != "closed":
            st["held_obj"], st["away"] = None, 0            # releasing on purpose
            st["miss"].disarm()
        elif not w.get("both") and st["grasp_obj"] and not w.get("no_grasp"):
            st["miss"].arm(st["grasp_obj"], st["grasp_off"])  # from here on an empty hand cuts the plan (abort-on-miss)
        elif adv and st["held_obj"] is None and st["grasp_obj"] in (info["touching"] or []):
            d = obj_hand_dist(tg, st["grasp_obj"])
            if d is not None and d < DROP_DIST_M:           # grasp confirmed: from here on a drop aborts the plan
                st["held_obj"], st["away"] = st["grasp_obj"], 0
    else:
        if st["n"] == 1:
            st["k"], st["traj"] = 0, w["traj"]
            fx = w.get("fix")
            if fx and fx.get("obj"):
                st["grasp_obj"] = fx["obj"]                 # descend onto this object: the next grip closes on it
                st["grasp_off"] = planned_offset(fx)
            if fx:
                ow = obj_world(tg, fx.get("obj"), bp, Rb)
                if ow is not None:
                    from scipy.spatial.transform import Rotation as R
                    c, s = math.cos(byaw), math.sin(byaw)
                    to_b = lambda v: np.array([c * (v[0] - bp[0]) + s * (v[1] - bp[1]),  # noqa: E731
                                               -s * (v[0] - bp[0]) + c * (v[1] - bp[1]), v[2]])
                    ow0 = (st["obj0"] or {}).get(fx.get("obj"))
                    delta, ref = PR.descend_fix_delta(to_b(ow), None if ow0 is None else to_b(ow0), fx["o_nom"])
                    if ref == "start":
                        info["fix_ref"] = "start"
                    if np.linalg.norm(delta) > 0.002:
                        try:
                            st["traj"] = ARM_IK.chain(w["traj"][0], [np.asarray(fx["pre"]) + delta, np.asarray(fx["g"]) + delta],
                                                      R.from_quat(fx["R"]))
                            info["fix_cm"] = delta * 100
                        except Exception as e:
                            log(event="fix_fail", error=str(e)[:160])
            if w.get("pour_fix") and ARM_IK is not None:
                st["traj"] = pour_fix(w, tg, st["traj"])
            if w.get("place_fix") and ARM_IK is not None:
                st["traj"] = place_fix(w, tg, st["traj"], bp, Rb, byaw)
            if w.get("lift_from_here") and st.get("push_stopped") and ARM_IK is not None and len(q) == 14:
                # the push stopped early (push_stop): the planned lift starts at the overshoot end -> lift from here
                try:
                    p_, R_ = ARM_IK.fk(np.asarray(q, float))
                    st["traj"] = ARM_IK.chain(np.asarray(q, float), [p_, np.asarray(p_) + [0, 0, float(w["lift_from_here"])]], R_)
                    info["lift_from_here"] = True
                except Exception as e:  # noqa: BLE001 - keep the planned lift
                    log(event="lift_from_here_fail", error=str(e)[:160])
            if w["name"] in LIFT_NAMES:
                skip = lift_start(st["traj"], tg)
                if skip:
                    st["traj"] = st["traj"][skip:]
                    info["lift_skip"] = skip
        traj = st["traj"]
        per = a.slow_pts if w["slow"] else a.pts_per_call
        # joint_track (primitives door_push close): the sweep is paced against the door's own angle - the hand may run
        # JOINT_TRACK_GAP_DEG ahead of the leaf and no further, so a coarse, fast arc cannot drive the
        # fingertips into the door (12-12: a 15 deg open-loop sweep shoved the 1200 kg pinned microwave 9 cm)
        jtk, kcap = w.get("joint_track"), len(traj)
        if jtk:
            jvals = tg.get("joints") or {}
            cur = jvals.get(jtk["joint"])
            if cur is None and jtk.get("alt") in jvals:     # contract declared no "door" part: DOF 0, in radians
                cur = math.degrees(float(jvals[jtk["alt"]]))
            if cur is not None:
                cur = float(cur)
                if st.get("jt_i") != st["i"]:                 # a new sweep
                    st["jt_i"], st["jt_from"] = st["i"], None
                if st.get("jt_from") is None:
                    st["jt_from"], st["jt_ref"], st["jt_n0"] = cur, cur, st["n"]
                # pace by ANGLE: the hand may stand JOINT_TRACK_GAP_DEG ahead of the door along the planned arc and
                # no further. A fraction of the arc will not do: the arc starts where the door was PLANNED to be,
                # and 12-12 the door sat 15 deg inside that, further than the lead - the hand stopped short of the
                # leaf, the door never moved, and the sweep gave up without ever touching it
                a0, a1 = float(jtk["a0"]), float(jtk["a1"])
                d = -1.0 if a1 < a0 else 1.0
                # phi: the fingertips ride clear of the leaf plane, which is itself an angle about the hinge, so the
                # arc angle that puts them ON the leaf is cur - phi. The lead is measured from there (12-12: without
                # phi an 8 deg lead landed the fingers 0.3 deg off the leaf and the sweep pushed nothing)
                a_hit = cur - float(jtk.get("phi", 0.0))
                a_allow = a_hit + d * float(jtk.get("gap", JOINT_TRACK_GAP_DEG))
                f = (a_allow - a0) / (a1 - a0) if abs(a1 - a0) > 1e-6 else 1.0
                kcap = int(round(min(1.0, max(0.0, f)) * len(traj)))
                st["jt_cur"] = cur
        nxt = traj[st["k"]:min(st["k"] + per, max(st["k"], kcap))]
        st["k"] += len(nxt)
        if nxt:
            st["jhold"] = np.array(nxt[-1], float)
        arms(res, nxt or [st["jhold"]], a.chunk)
        base_hold(res, tg, a.chunk)
        jerr = float(np.abs(st["jhold"] - q).max()) if len(q) == 14 else 0.0
        # tol: settle tolerance of the waypoint (12-05 FRC regrip: a 1.2 cm rise / lower is ~0.02 rad, so with 0.03 the
        # executor moved on before the hand got there and the gripper closed 1.2 cm above the grasp)
        adv = (st["k"] >= len(traj) and jerr < float(w.get("tol") or 0.03)) or st["n"] >= len(traj) // max(1, per) + 25
        stall = float(getattr(RULES, "APPROACH_STALL_JERR", 1e9))
        if adv and w["name"] == "approach" and jerr > stall and w.get("alt") and not st.get("alt_used"):
            # the arm stalled on the way (11-28: 8 runs, joint error 0.45-0.74 rad, no scene contact reported): back
            # along the executed part of the approach, then the hover route primitives prepared
            done = [list(x) for x in traj[:st["k"]]][::-1]
            st["traj"], st["k"], st["n"], st["alt_used"] = done + w["alt"], 0, 1, True
            log(event="approach_stall", i=st["i"], jerr=jerr, back=len(done), alt=len(w["alt"]))
            adv = False
        if jtk:
            cur, tol = st.get("jt_cur"), float(jtk.get("tol", 3.0))
            to_, frm = float(jtk["to"]), (st.get("jt_from") if st.get("jt_from") is not None else 1e9)
            reached = cur is not None and ((cur <= to_ + tol) if to_ < frm else (cur >= to_ - tol))
            if cur is not None and abs(cur - float(st.get("jt_ref", cur))) > JOINT_TRACK_MOVE_DEG:
                st["jt_ref"], st["jt_n0"] = cur, st["n"]
            stalled = st["n"] - int(st.get("jt_n0", 0)) > JOINT_TRACK_STALL
            adv = bool(reached) or stalled or (st["k"] >= len(traj) and jerr < float(w.get("tol") or 0.03))
            if adv:
                st["jhold"] = np.array(q, float) if len(q) == 14 else st["jhold"]
                st["k"], st["push_stopped"] = len(traj), True   # the retreat lifts from here, not the planned arc end
                log(event="joint_track", i=st["i"], n=st["n"], deg=cur, reached=bool(reached), stalled=bool(stalled))
        ps = w.get("push_stop")
        if ps and not adv:
            o = (tg.get("objects") or {}).get(ps.get("obj"))
            if o is not None:
                ow = bp + Rb @ np.array(o, float)
                prog = float((ow[:2] - np.asarray(ps["goal"], float)) @ np.asarray(ps["dir"], float))
                if prog >= -float(ps["tol"]):          # the object is at its goal: stop pushing
                    st["jhold"] = np.array(q, float) if len(q) == 14 else st["jhold"]
                    st["k"], adv, st["push_stopped"] = len(traj), True, True
                    log(event="push_stop", i=st["i"], n=st["n"], prog_cm=round(prog * 100, 1))
        carried = st["held_obj"] or (st["grasp_obj"] if st["grip"] == a.closed else None)
        # held_obj is never set while a grasp object is armed (the grip branch above arms the miss check first), so the
        # touchdown also uses the object of the last descend with the jaw closed (12-09: no touchdown event in any
        # 12-08 Wuji / Sharpa run, wuji_grs1 L1 smoke 2 of 3 tipped at the place)
        if w.get("touchdown") and carried:
            # dexterous-hand place (primitives: plan hand != gripper): the 2-point pinch lets the item pivot, so stop
            # lowering once its bottom is down - the item rises in the hand by TOUCHDOWN_DZ_M (12-08 wuji_grs1 L0/L3/L5:
            # the closing tilted the lotion 4-8 deg, it touched the counter early, the hand kept pressing and it fell)
            o, g = (tg.get("objects") or {}).get(carried), (tg.get("gripper_center") or {}).get(ARM)
            if o is not None and g is not None:
                rel = float(o[2]) - float(g[2])
                if st.get("td0") is None or st["n"] == 1:
                    st["td0"] = rel
                elif rel - st["td0"] > TOUCHDOWN_DZ_M and not adv:
                    st["jhold"] = np.array(q, float) if len(q) == 14 else st["jhold"]
                    st["k"], adv = len(traj), True
                    log(event="touchdown", i=st["i"], n=st["n"], rise_mm=round((rel - st["td0"]) * 1000, 1))
        info.update(name=w["name"], k=st["k"], jerr=jerr, hand_b=(tg.get("gripper_center") or {}).get(ARM))
        if len(q) == 14:                      # recorded arm joints: s8 posture check (bmkgen/posture.recorded_segments)
            info["q"] = [round(float(v), 4) for v in q]
    log(event="step", i=st["i"], kind=w["kind"], n=st["n"], **info)
    if adv:
        log(event="waypoint_done", i=st["i"], kind=w["kind"], n=st["n"], **info)
        st["i"] += 1
        st["n"] = 0
    return res


def handle(ws):
    global st
    st = new_state()
    log(event="connect", policy=a.policy, plan=a.plan, steps=len(STEPS))
    try:
        for msg in ws:
            ws.send(msgpack.packb({"result": step(msgpack.unpackb(msg, raw=False))}))
    except Exception as e:
        log(event="closed", error=f"{type(e).__name__}: {e}")


import msgpack  # noqa: E402
from websockets.sync.server import serve  # noqa: E402

with serve(handle, "0.0.0.0", a.port, max_size=None) as server:
    print(f"[bmkgen-oracle] {a.policy} {PLAN.get('task_id')} {PLAN.get('layout')} listening on {a.port}", flush=True)
    server.serve_forever()
