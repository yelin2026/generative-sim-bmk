"""双臂分工协作 (BIM-1..4): one hand holds or receives while the other works.

Unlike bim_box_lift (primitives._plan_bimanual: both hands pinch the two walls of one box and move together), these
tasks give the two arms different jobs, so each planner drives the two Arm models through their own keyframes and
merges them with primitives._merge_arms.

Handover (BIM-4, primitives op "handover"): the right hand picks the item off the table with a level grasp from its
own side (pads on the item's front and back faces) and lifts it to a handover pose on the midline HO_UP_M above the
table; the left hand comes down on it from above (pads on the same two faces, higher up the item), the right opens
and backs off sideways, and the left carries the item into a container on the left and lets go. The two grasps are
built here, not taken from the asset: they must leave each other room on the same item.

Hold and work (BIM-1 / BIM-3, primitives op "hold_steady"): the left hand grips a receiver (a bracket with a bore,
a pen holder, a cup) and holds it -- lifted off the table for the insertion tasks, still on it for the capping ones --
while the right hand picks the second item up and lowers it into the bore / onto the rim; then the right lets go and
backs off and the left puts the receiver down.

Gripper commands: the oracle (bmkgen/oracle_server.py) drives the plan's own arm with a plain "grip" step and both
grippers with {"both": True} -- so the plan's arm must be the right one: right closes (plain), left closes (both,
the right is already closed), right opens (plain), both open at the end.
"""
import math
from typing import List

from .primitives import (Arm, PlanError, RELEASE_DZ_M, _grasp_candidates, _merge_arms, _jt, _grip,
                         _yaw_to_base, _base_to_world)


def R_z(deg):
    from scipy.spatial.transform import Rotation as R
    return R.from_euler("z", float(deg), degrees=True)

HO_FWD_M = 0.55          # item centre ahead of the base at the handover: close to the body only a
                         # hand from above fits beside the holding one, and that one lands on its
                         # fingers (12-11 L0)
HO_LAT_M = 0.0           # ... and on the midline (both hands reach it)
HO_UP_M = 0.22           # ... this high above the table top (the card wants >= 10 cm)
HO_LIFT_M = 0.10         # straight up after a grip closes, and before carrying across
HO_HOVER_M = 0.06        # extra height of the joint-space approach above the pre-grasp
HO_RETREAT_M = 0.10      # how far a hand backs off sideways after letting go
HO_PICK_FRAC = 0.55      # a level picking grasp: this far up the item's height (at or above its centre of mass,
                         # so a tall item does not pivot in the jaws)
HO_RECV_FRAC = 0.25      # the receiving hand under a top-down pick: this far up the item
HO_PAD_GAP_M = 0.045     # two level grasps: how far apart their pads stay
HO_LONG_RATIO = 1.8      # an item this much longer than it is wide is handed over end to end: the two hands take
HO_LONG_FRAC = 0.25      # ... points this far either side of its centre along that axis, instead of its middle
HO_CARRY_YAWS_DEG = (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0)   # the receiving hand may turn about the vertical
                         # while it carries the item away (the grip is on the item's own axis, so it stays put): the
                         # orientation that takes the item in the air between both arms is rarely the one that
                         # reaches the container (12-12: every carry out of the midline hit a joint limit)
HO_RIM_CLEAR_M = 0.05    # the receiving hand clears the container rim by this much at the release. 2 cm was
                         # not enough: a level gripper is a couple of centimetres deep, so its fingers wedged
                         # into the bowl and lifted it away with the can (12-12 BIM-4 L0)
HO_SEEDS = 240           # IK seeds per candidate (primitives.Arm.branches)
HO_BRANCHES = 6          # branches tried per candidate and side


# the picking hand grips the item level: from the robot's own side first (pads fore-aft, palm outside the item),
# then reaching forward (pads left and right). Either way the item's top and its other side stay free for the
# receiving hand.
HO_PICK_GRASPS = (([0.0, 1.0, 0.0], [1.0, 0.0, 0.0]), ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
HO_TIP_CLEAR_M = 0.03    # a receiving hand from above: its fingertips stay this far over the picking pads


def _long_axis(g0, stance, size):
    """(index of the item's long horizontal axis, the offset either hand keeps from its centre, the sign that puts
    the picking hand's end on the robot's right, the axis as a base-frame xy unit vector), or (None, 0, 0, None)
    for a compact item: a screwdriver or a box far longer than it is wide is taken by its two ends, not twice in
    the middle, and the picking (right) hand takes the end on its own side so the arms do not cross"""
    i = 0 if size[0] >= size[1] else 1
    if float(size[i]) < HO_LONG_RATIO * float(size[1 - i]):
        return None, 0.0, 0.0, None
    psi = math.radians(float(g0.get("yaw", 0.0)) - float(stance[2]))
    u = (math.cos(psi), math.sin(psi)) if i == 0 else (-math.sin(psi), math.cos(psi))
    return i, HO_LONG_FRAC * float(size[i]), (-1.0 if u[1] > 0 else 1.0), u


def _pick_steps(g0, stance, size, frac=HO_PICK_FRAC):
    """the item on the table as grasp steps: its own (top-down) grasp first -- a tall item hangs stably under a
    top-down grip, while a level grip below its centre of mass lets it pivot in the jaws (12-11 L0: the can tilted
    away and the receiving gripper closed on air) -- then one per HO_PICK_GRASPS level approach (base frame)"""
    bo = float(g0["bottom_offset"])
    # a top-down grasp of its own, not the asset's first one: s1's own list starts at a body grasp low on the item,
    # and a level grip below the centre of mass lets a tall item pivot in the jaws (12-11 L0: the can hung over and
    # the receiving gripper closed on air at the item's axis). The grasp clamps put the hand just under its top.
    i, d, sgn, _u = _long_axis(g0, stance, size)
    off = [0.0, 0.0, 0.0]
    if i is not None:
        off[i] = sgn * d                 # the picking hand takes the end on the robot's own side (item frame)
    # the jaws close across the item's SHORT horizontal axis (item frame): closing along x on an item that is long
    # in x asked the jaws to span its whole length (12-14 review)
    short = 1 if size[0] >= size[1] else 0
    clo_top = [1.0, 0.0, 0.0] if short == 0 else [0.0, 1.0, 0.0]
    out = [dict(g0, op="grasp", grasps=[{"pos": [off[0], off[1], 0.0], "approach": [0.0, 0.0, -1.0],
                                         "closing": clo_top, "kind": "top", "score": 1.0,
                                         "width_m": float(size[short])}])]
    # the level grasps below are read in the BASE frame (yaw = stance yaw): the item-frame end offset and the
    # item-frame widths have to be turned into it first (12-14 review: with the item yawed 90 deg to the base the
    # offset pointed across the item and the hand closed on air)
    psi = math.radians(float(g0.get("yaw", 0.0)) - float(stance[2]))
    ex = (math.cos(psi), math.sin(psi))                       # item x in the base frame
    off_b = [off[0] * ex[0] - off[1] * ex[1], off[0] * ex[1] + off[1] * ex[0]]
    for app, clo in HO_PICK_GRASPS:
        w = float(size[0] if abs(clo[0] * ex[0] + clo[1] * ex[1]) > 0.5 else size[1])
        out.append(dict(g0, yaw=float(stance[2]), round=False, lie=None, shelf=None, side_fwd=None, grasp_pref=None,
                        grasps=[{"pos": [off_b[0], off_b[1], -bo + frac * float(size[2])], "approach": list(app),
                                 "closing": list(clo), "kind": "side", "score": 1.0, "width_m": w}]))
    return out


def _recv_steps(g0, ho_w, stance, size, pstep, pick_h, frac=HO_RECV_FRAC):
    """the item held in the air at ho_w, as grasp steps for the receiving (left) hand, best first. pick_h = how far
    the picking pads are above the item's bottom (from the chosen candidate, after the grasp clamps).

    Under a top-down pick the receiving hand takes the item level, below the picking fingertips: its own fingers
    stay horizontal, so they never come down onto the other gripper. Under a level pick it takes it level from the
    opposite side, HO_PAD_GAP_M higher, or else from above -- and a hand from above has to clear the picking pads by
    tip_depth_measured as well, since its fingertips reach that far below its own centre (12-11 L0: at a 4.5 cm gap
    the left gripper closed around the right one's fingers and the can fell as soon as the right opened).

    yaw = the base yaw, so the grasp vectors are read in the base frame; bottom_offset None keeps _grasp_candidates
    from clamping the hand to a support that is not there"""
    from .primitives import tip_depth_measured
    gr = pstep["grasps"][0] if pstep.get("grasps") else {"approach": [0.0, 0.0, -1.0], "closing": [1.0, 0.0, 0.0]}
    app, clo = list(gr["approach"]), list(gr["closing"])
    bo, h = float(g0["bottom_offset"]), float(size[2])
    # clo is read in the picking step's frame (the item's for the top grasp, the base's for the level ones); size
    # is item frame, so measure clo against the item's x axis as seen from that frame
    psi = math.radians(float(g0.get("yaw", 0.0)) - float(pstep.get("yaw", g0.get("yaw", 0.0))))
    w = float(size[0] if abs(float(clo[0]) * math.cos(psi) + float(clo[1]) * math.sin(psi)) > 0.5 else size[1])

    def step(a, up, kind, off=(0.0, 0.0)):
        return dict(g0, xyz=[float(v) for v in ho_w], yaw=float(stance[2]), bottom_offset=None, round=False,
                    op="handover", lie=None, shelf=None, side_fwd=None, container=None, grasp_pref=None,
                    grasps=[{"pos": [float(off[0]), float(off[1]), -bo + up], "approach": list(a),
                             "closing": [float(v) for v in clo], "kind": kind, "score": 1.0, "width_m": w}])

    out = []
    li, d, sgn, u = _long_axis(g0, stance, size)
    if li is not None:
        # end to end: the same grasp as the picking hand, at the item's other end (the receiving step reads its
        # vectors in the base frame, so the long axis comes back as a base-frame direction)
        kind = "top" if float(app[2]) < -0.9 else "side"
        out.append(step(app, max(pick_h, 0.015), kind, off=(-sgn * d * u[0], -sgn * d * u[1])))
    if float(app[2]) < -0.9:              # picked from above: take it level, as high under the picking fingertips
        up = min(pick_h - tip_depth_measured(w) - 0.02, h - 0.015)   # as the item allows (a higher grip carries
        if up >= 0.015:                                              # better and clears a container rim sooner)
            out += [step([0.0, -1.0, 0.0], up, "side"), step([0.0, 1.0, 0.0], up, "side")]
        return out
    # picked level: take it level too, at the same height but across the other pair of faces. The two grippers
    # interleave around the item like a cross -- each one's fingers run along the axis the other's pads face, and
    # the palms sit on different sides -- so neither needs vertical room the item may not have (12-11 L0: a 12 cm
    # can has no band left over a 5 cm finger, and every stacked variant closed on the other gripper)
    perp = [1.0, 0.0, 0.0] if abs(float(app[1])) > 0.5 else [0.0, 1.0, 0.0]
    pclo = [0.0, 1.0, 0.0] if abs(float(app[1])) > 0.5 else [1.0, 0.0, 0.0]
    for sgn in (1.0, -1.0):
        st = step([sgn * v for v in perp], max(pick_h, 0.015), "side")
        st["grasps"][0]["closing"] = pclo
        st["grasps"][0]["width_m"] = float(size[1] if abs(pclo[1]) > 0.5 else size[0])
        out.append(st)
    if abs(float(app[1])) > 0.5:          # ... or from the side opposite the picking hand, over its pads
        up = min(max(0.78 * h, pick_h + HO_PAD_GAP_M), h - 0.015)
        if up >= pick_h + HO_PAD_GAP_M - 1e-9:
            out.append(step([0.0, -float(app[1]), 0.0], up, "side"))
    up = max(0.78 * h, pick_h + tip_depth_measured(w) + HO_TIP_CLEAR_M)
    if up <= h - 0.01:                    # ... and from above only when its fingertips clear those pads: capping
        out.append(step([0.0, 0.0, -1.0], up, "top"))   # this height to fit the item puts them onto the fingers
    return out


def _both(g, n):
    return {"kind": "grip", "grip": g, "n": n, "both": True}


def plan_handover(plan: dict, block: List[dict], stance0, q0, home, log):
    """handover .. release_hand -> executor steps; returns (steps, stance, q)"""
    import numpy as np
    g0 = block[0]
    place = next((s for s in block if s["op"] == "place_in2"), None)
    if place is None:
        raise PlanError("handover without place_in2")
    waist = plan["init_state"]["body_state"]
    AR = Arm("right", waist, plan["ik_cfg"], plan.get("posture"))
    AL = Arm("left", waist, plan["ik_cfg"], plan.get("posture"))
    size = g0.get("size") or [0.05, 0.05, 0.1]
    bo = float(g0["bottom_offset"])
    o_b = np.array(_yaw_to_base(stance0, g0["xyz"]), float)
    sup = o_b[2] - bo                                     # table top, base frame
    ho_b = np.array([HO_FWD_M, HO_LAT_M, sup + HO_UP_M + bo])
    d_ho = ho_b - o_b                                     # item origin: table -> handover
    ho_w = _base_to_world(stance0, ho_b[None])[0]
    tgt = np.array(_yaw_to_base(stance0, place["target"]), float)
    rdz = float(place.get("release_dz", RELEASE_DZ_M))
    rim_b = None if place.get("rim") is None else float(place["rim"]) - (float(place["target"][2]) - tgt[2])
    errs: List[str] = []
    pc = [(c, st) for st in _pick_steps(g0, stance0, size) for c in _grasp_candidates(st, stance0)]
    if not pc:
        raise PlanError("handover: no level grasp of the item on the table")
    for (g, Rc, pre), pstep in pc:
        pick_h = float(g[2]) - (o_b[2] - bo)                   # picking pads over the item's bottom
        lc, rkind = [], {}
        for rst in _recv_steps(g0, ho_w, stance0, size, pstep, pick_h):
            for c in _grasp_candidates(rst, stance0):
                lc.append(c)
                rkind[tuple(np.round(c[0], 4))] = rst["grasps"][0]["kind"]
        if not lc:          # this picking grasp leaves the receiving hand nowhere to go: try the next one
            errs.append(f"pick at {pick_h:.3f} m: no room for the receiving hand")
            continue
        for rpath in AR.branches(g, Rc, [pre], q0, n=HO_SEEDS)[:HO_BRANCHES]:
            gh = g + d_ho                                                 # right hand at the handover
            try:
                rwhat = "approach"
                r_hov = AR.chain(rpath[0], [pre, pre + [0, 0, HO_HOVER_M]], Rc)
                r_app = AR.interp(q0, r_hov[-1])
                r_down = r_hov[::-1][1:] + list(rpath)
                rwhat = "lift"
                r_up = AR.chain(rpath[-1], [g, g + [0, 0, HO_LIFT_M], gh], Rc)
                rwhat = "retreat"
                zd = np.asarray(Rc.as_matrix()[:, 2], float)      # the hand's own approach axis
                r_back = r_home = None
                # back off along the hand's own approach axis, then up and away -- a hand that came from above is
                # already clear once it has risen, one that came in level still has to leave the item's level
                up = [0.0, 0.0, 0.0] if abs(float(zd[2])) > 0.5 else [0.0, 0.0, HO_RETREAT_M]
                for pts in ([gh, gh - zd * HO_RETREAT_M, gh - zd * HO_RETREAT_M + up],
                            [gh, gh - zd * HO_RETREAT_M],
                            [gh, gh - [0.0, HO_RETREAT_M, 0.0], gh - [0.0, HO_RETREAT_M, 0.0] + [0.0, 0.0, HO_RETREAT_M]]):
                    try:
                        r_back = AR.chain(r_up[-1], pts, Rc)
                        r_home = AR.interp(r_back[-1], home)
                        break
                    except PlanError as e:
                        last = e
                        r_back = None
                if r_back is None:
                    raise last
            except PlanError as e:
                errs.append(f"right {rwhat}: {e}"[:110])
                continue
            for gl, Rl, prel in lc:
                # the item's bottom at the release: on the support, and high enough that the receiving hand's
                # fingers stay over the container's rim (a hand holding it low cannot reach into a deep container)
                grip_h = float(gl[2]) - (ho_b[2] - bo)
                rest = float(tgt[2]) + rdz
                if rim_b is not None:
                    rest = max(rest, rim_b + HO_RIM_CLEAR_M - grip_h)
                to_b = np.array([tgt[0], tgt[1], rest + bo])
                for lpath in AL.branches(gl, Rl, [prel], q0, n=HO_SEEDS)[:HO_BRANCHES]:
                    gt = gl + (to_b - ho_b)                               # left hand at the release
                    try:
                        what = "approach"
                        l_app = AL.interp(q0, lpath[0])
                    except PlanError as e:
                        errs.append(f"left approach: {e}"[:110])
                        continue
                    l_carry = None
                    for yaw in HO_CARRY_YAWS_DEG:
                        Rt = R_z(yaw) * Rl          # turn about the vertical while lifting away from the handover
                        try:
                            what = "carry"
                            l_carry = AL.chain(lpath[-1], [gl, gl + [0, 0, HO_LIFT_M],
                                                           gt + [0, 0, HO_LIFT_M], gt], Rt, R0=Rl)
                            what = "retreat"
                            l_back = AL.chain(l_carry[-1], [gt, gt + [0.0, 0.0, HO_RETREAT_M]], Rt)
                            what = "home"
                            l_home = AL.interp(l_back[-1], home)
                            break
                        except PlanError as e:
                            errs.append(f"left {what} (turn {yaw:+.0f}): {e}"[:110])
                            l_carry = None
                    if l_carry is None:
                        continue
                    out, q = [], np.asarray(q0, float)

                    def seg(name, arm, traj, slow=True):
                        nonlocal q
                        tr = _merge_arms(q, [(arm, list(traj))])
                        q = tr[-1]
                        return _jt(tr, name, slow=slow)

                    out += [seg("ho_approach", AR, r_app, slow=False), seg("ho_descend", AR, r_down),
                            _grip("closed", 4), _grip("closed", 2),
                            seg("ho_lift", AR, r_up), seg("ho_recv_approach", AL, l_app, slow=False),
                            seg("ho_recv_take", AL, lpath), _both("closed", 4), _both("closed", 2),
                            _grip("open", 3), seg("ho_give_back", AR, r_back), seg("ho_give_home", AR, r_home),
                            seg("ho_place", AL, l_carry), _both("open", 3),
                            seg("ho_recv_back", AL, l_back), seg("ho_recv_home", AL, l_home, slow=False)]
                    log(f"[bim2] handover {g0.get('obj')}: pick {pstep['grasps'][0]['kind']} "
                        f"{np.round(g, 3).tolist()} -> midline {np.round(gh, 3).tolist()}, receive "
                        f"{rkind[tuple(np.round(gl, 4))]} {np.round(gl, 3).tolist()}, release "
                        f"{np.round(gt, 3).tolist()}")
                    return out, list(stance0), np.asarray(q, float)
    from collections import Counter
    kinds = Counter(x.split(":")[0] for x in errs)
    raise PlanError(f"handover {g0.get('obj')}: no pair of branches passes it over: " + "; ".join(errs[-2:])
                    + " | by kind: " + ", ".join(f"{k} x{v}" for k, v in kinds.most_common(8)))


# ------------------------------------------------------------------ hold steady + insert / cap (BIM-1, BIM-3)
AS_LIFT_M = 0.04         # default lift of the receiver (bind.hold_lift_m); the card wants it clear of the table
AS_HOVER_M = 0.07        # the working hand hovers this high over the target before it lowers
AS_LIFT_B_M = 0.10       # ... and lifts the item this far off the table before crossing over
AS_RETREAT_M = 0.10
AS_DROP_M = 0.004        # item released this far above where it would rest (bind.release_dz)
AS_HOLD_FRAC = 0.45      # the holding hand grips this far up the receiver's height
AS_RIM_CLEAR_M = 0.015   # insert: the item is let go with its bottom at least this far above the receiver's rim --
                         # the pads holding it are wider than the item, so they cannot go down inside (12-12 BIM-1)
# A receiver that is lifted is also brought in front of the body: the working hand cannot reach across the midline
# to where the receiver stood (12-12 BIM-1: every branch of the carry hit a joint limit), and a hand that holds
# something in the air can just as well hold it where both arms are comfortable.
AS_HOLD_FWD_M = 0.70     # receiver no further out than this while it is held (the working hand has to
AS_HOLD_LAT_M = 0.26     # reach it too), and no further left than this (the holding hand is the left one).
                         # These only clamp a receiver that starts out of reach: a held receiver is lifted where
                         # it stands. Moving it 5 cm sideways cost 3-9 cm of slip in the grip (12-12 BIM-1) and
                         # the oracle aims the working hand at the planned pose, not the real one.
AS_HOLD_UP_M = 0.045     # ... this high above the table
# the holding hand grips the receiver level: from the robot's own left first (pads fore-aft), then reaching forward
AS_HOLD_GRASPS = (([0.0, -1.0, 0.0], [1.0, 0.0, 0.0]), ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))


def _hold_steps(h0, stance, frac=AS_HOLD_FRAC):
    """the receiver on the table as grasp steps, one per AS_HOLD_GRASPS approach (base frame: yaw = the base yaw).
    Level grasps only: the bore / rim on top has to stay clear for the other hand"""
    size = h0.get("size") or [0.06, 0.06, 0.1]
    bo = float(h0["bottom_offset"])
    out = []
    for app, clo in AS_HOLD_GRASPS:
        w = float(size[1] if abs(float(clo[1])) > 0.5 else size[0])
        out.append(dict(h0, op="grasp", yaw=float(stance[2]), round=False, lie=None, shelf=None, side_fwd=None,
                        grasp_pref=None,
                        grasps=[{"pos": [0.0, 0.0, -bo + frac * float(size[2])], "approach": list(app),
                                 "closing": list(clo), "kind": "side", "score": 1.0, "width_m": w}]))
    return out


def assist_target(h0, lift: float, mode: str, item):
    """where the item has to end up (world xyz of its origin) once the receiver is held `lift` above its start:
    insert = the centre of the receiver's inner cavity, the item's bottom AS_DROP_M above the cavity floor;
    cap = the receiver's own top face, the item's bottom AS_DROP_M above it"""
    import numpy as np
    c = np.asarray(h0["xyz"], float)
    bot = float(c[2]) - float(h0["bottom_offset"])
    inner = h0.get("inner") or {}
    size = h0.get("size") or [0.06, 0.06, 0.1]
    if mode == "insert" and inner.get("lo") is not None:
        lo, hi = np.asarray(inner["lo"], float), np.asarray(inner["hi"], float)
        yw = math.radians(float(h0.get("yaw", 0.0)))
        mid = (lo[:2] + hi[:2]) / 2.0
        xy = c[:2] + [math.cos(yw) * mid[0] - math.sin(yw) * mid[1], math.sin(yw) * mid[0] + math.cos(yw) * mid[1]]
        z = float(c[2]) + float(lo[2])
        drop = float(item.get("release_dz") or AS_DROP_M)
        # ... but no lower than just over the rim: the pads are wider than the item and would wedge on it
        z = max(z + drop, float(c[2]) + float(hi[2]) + AS_RIM_CLEAR_M) - drop
    else:
        xy, z = c[:2], bot + float(size[2])
    rest = float(z) + lift + float(item.get("release_dz") or AS_DROP_M)      # the item's bottom there
    return np.array([float(xy[0]), float(xy[1]), rest + float(item["bottom_offset"])])


def plan_assist(plan: dict, block: List[dict], stance0, q0, home, log):
    """hold_steady .. release_assist -> executor steps; returns (steps, stance, q)"""
    import numpy as np
    h0 = block[0]
    put = next((s for s in block if s["op"] == "put_on"), None)
    if put is None:
        raise PlanError("hold_steady without put_on")
    mode = h0.get("mode") or "insert"
    lift = float(h0.get("lift", AS_LIFT_M if mode == "insert" else 0.0))
    waist = plan["init_state"]["body_state"]
    AL = Arm("left", waist, plan["ik_cfg"], plan.get("posture"))
    AR = Arm("right", waist, plan["ik_cfg"], plan.get("posture"))
    c_b = np.array(_yaw_to_base(stance0, h0["xyz"]), float)   # receiver origin now
    sup = c_b[2] - float(h0["bottom_offset"])                 # the table under it, base frame
    if lift > 1e-6:
        # held in the air: lifted where it stands, and pulled in towards the midline only as far as it has to be
        # for the working hand to reach it. Carrying it right across (12-12 BIM-1) left the receiver 13 cm short of
        # the plan -- a light cup slides in a level grip over that distance -- and the item was dropped into air.
        hold_b = np.array([min(float(c_b[0]), AS_HOLD_FWD_M), min(float(c_b[1]), AS_HOLD_LAT_M),
                           sup + AS_HOLD_UP_M + float(h0["bottom_offset"])])
    else:
        hold_b = c_b.copy()
    d_hold = hold_b - c_b
    hw = _base_to_world(stance0, hold_b[None])[0]
    tw = assist_target(dict(h0, xyz=[float(v) for v in hw]), 0.0, mode, put)   # item target, receiver where it is held
    o_b = np.array(_yaw_to_base(stance0, put["xyz"]), float)
    t_b = np.array(_yaw_to_base(stance0, tw), float)
    d_put = t_b - o_b                                        # item origin: its start -> the target
    errs: List[str] = []
    hc = [(c, st) for st in _hold_steps(h0, stance0) for c in _grasp_candidates(st, stance0)]
    if not hc:
        raise PlanError("hold_steady: no level grasp of the receiver")
    pc = _grasp_candidates(put, stance0)
    if not pc:
        raise PlanError(f"put_on: no grasp of {put.get('obj')}")
    for (gh, Rh, preh), _hst in hc:
        for hpath in AL.branches(gh, Rh, [preh], q0, n=HO_SEEDS)[:HO_BRANCHES]:
            try:
                hwhat = "approach"
                h_app = AL.interp(q0, hpath[0])
                hwhat = "lift"
                up = gh + d_hold                              # the hand keeps its grip, the receiver travels
                h_up = AL.chain(hpath[-1], [gh, gh + [0.0, 0.0, AS_LIFT_M], up], Rh) if lift > 1e-6 else [hpath[-1]]
                hwhat = "lower"
                h_dn = AL.chain(h_up[-1], [up, gh + [0.0, 0.0, AS_LIFT_M], gh], Rh) if lift > 1e-6 else [h_up[-1]]
                hwhat = "retreat"
                zh = np.asarray(Rh.as_matrix()[:, 2], float)
                h_back = AL.chain(h_dn[-1], [gh, gh - zh * AS_RETREAT_M], Rh)
                hwhat = "home"
                h_home = AL.interp(h_back[-1], home)
            except PlanError as e:
                errs.append(f"hold {hwhat}: {e}"[:110])
                continue
            for g, Rc, pre in pc:
                for rpath in AR.branches(g, Rc, [pre], q0, n=HO_SEEDS)[:HO_BRANCHES]:
                    gt = g + d_put
                    try:
                        rwhat = "approach"
                        r_hov = AR.chain(rpath[0], [pre, pre + [0, 0, HO_HOVER_M]], Rc)
                        r_app = AR.interp(q0, r_hov[-1])
                        r_down = r_hov[::-1][1:] + list(rpath)
                        rwhat = "carry"
                        r_put = AR.chain(rpath[-1], [g, g + [0, 0, AS_LIFT_B_M], gt + [0, 0, AS_HOVER_M], gt], Rc)
                        rwhat = "retreat"
                        r_back = AR.chain(r_put[-1], [gt, gt + [0.0, 0.0, AS_RETREAT_M]], Rc)
                        rwhat = "home"
                        r_home = AR.interp(r_back[-1], home)
                    except PlanError as e:
                        errs.append(f"put {rwhat}: {e}"[:110])
                        continue
                    out, q = [], np.asarray(q0, float)

                    def seg(name, arm, traj, slow=True):
                        nonlocal q
                        tr = _merge_arms(q, [(arm, list(traj))])
                        q = tr[-1]
                        return _jt(tr, name, slow=slow)

                    # the oracle drives the plan's own arm (right) or both at once, so the holding (left) hand can
                    # only be closed by closing both -- and the working hand has to be opened again before it goes
                    # for the item (12-12 BIM-1: it reached the bottle with its jaws already shut)
                    out += [seg("as_hold_approach", AL, h_app, slow=False), seg("as_hold_take", AL, hpath),
                            _both("closed", 4), _both("closed", 2), _grip("open", 2)]
                    if lift > 1e-6:
                        out.append(seg("as_hold_lift", AL, h_up))
                    out += [seg("as_put_approach", AR, r_app, slow=False), seg("as_put_descend", AR, r_down),
                            _grip("closed", 4), _grip("closed", 2), seg("as_put_carry", AR, r_put),
                            _grip("open", 3), seg("as_put_back", AR, r_back), seg("as_put_home", AR, r_home)]
                    if lift > 1e-6:
                        out.append(seg("as_hold_lower", AL, h_dn))
                    out += [_both("open", 3), seg("as_hold_back", AL, h_back), seg("as_hold_home", AL, h_home, slow=False)]
                    log(f"[bim2] assist {mode} {put.get('obj')} -> {h0.get('obj')}: hold {np.round(gh, 3).tolist()} "
                        f"lift {lift:.3f}, target {np.round(t_b, 3).tolist()}")
                    return out, list(stance0), np.asarray(q, float)
    from collections import Counter
    kinds = Counter(x.split(":")[0] for x in errs)
    raise PlanError(f"hold_steady {h0.get('obj')} + put_on {put.get('obj')}: no pair of branches: "
                    + "; ".join(errs[-2:]) + " | by kind: " + ", ".join(f"{k} x{v}" for k, v in kinds.most_common(8)))


# ============================================================================= BIM-2: hold the pan, sweep into it
# The dustpan is held by its handle just outside the table edge and BELOW the top, so the sweeping tool can run
# over the edge without hitting it: the pan's walls are 4.8 cm, the broom head runs 2 mm over the table, so the
# pan's lowest point goes PAN_DROP_M under the top and its rim still clears (12-13 measurement of the RoboDojo
# dustpan: body 0.184 x 0.18 x 0.048, handle 0.10 long x 0.030 wide x 0.012 thick, 3.5 cm above the pan floor).
PAN_PRE_M = 0.10         # the hand comes down on the handle from this high
PAN_LIFT_M = 0.07        # ... lifts the pan this far off the table before it travels
PAN_OUT_M = 0.18        # the pan swings out this far behind the hold pose before it slides in
PAN_SEEDS = 240
PAN_BRANCHES = 8


class _Flat(Exception):
    """a flat hold has no carry leg: jump straight to emitting the steps"""


def plan_hold_pan(plan: dict, s: dict, stance0, q0, home, log=print):
    """BIM-2: the LEFT hand takes the dustpan by its handle and holds it -- either at a pose of its own out past
    the table edge, or (step flat, 12-13) exactly where it stands, which is what keeps a light pan from being
    shoved along when the other hand sweeps into it.
    It stays there for the rest of the plan -- every later step is a right-arm step, and _merge_arms keeps the
    left joints -- so this returns (executor steps, q) and the main expand loop simply goes on.

    The oracle drives the plan's own arm (right) with a plain grip and both grippers with {"both": True}, so the
    left hand can only be closed by closing both, after which the right has to be opened again before it picks
    the tool up (same dance as plan_assist)."""
    import numpy as np
    from scipy.spatial.transform import Rotation as Rot
    waist = plan["init_state"]["body_state"]
    AL = Arm("left", waist, plan["ik_cfg"], plan.get("posture"))
    h = [float(v) for v in s["handle"]]                       # handle centre in the pan's own frame
    c_b = np.array(_yaw_to_base(stance0, s["xyz"]), float)    # pan origin, base frame, where it stands
    hold_b = np.array(_yaw_to_base(stance0, s["hold"]), float)   # ... and where it is held
    yaw0 = math.radians(float(s.get("yaw", 0.0)) - float(stance0[2]))
    yaw1 = math.radians(float(s.get("hold_yaw", 0.0)))        # the pan's yaw while held, relative to the stance
    def _off(yaw):
        c, sn = math.cos(yaw), math.sin(yaw)
        return np.array([c * h[0] - sn * h[1], sn * h[0] + c * h[1], h[2]])
    g0, tgt = c_b + _off(yaw0), hold_b + _off(yaw1)
    flat = bool(s.get("flat"))
    if not flat and abs((yaw1 - yaw0 + math.pi) % (2 * math.pi) - math.pi) > math.radians(3.0):
        raise PlanError(f"hold_pan: the pan turns {math.degrees(yaw1 - yaw0):.0f} deg between its start pose and "
                        f"the hold pose -- a held grip keeps its orientation, so give it the hold yaw to start with")
    # top-down on the handle, pads across its 3 cm width (the pan's own x axis): form closed, so a 28 cm pan
    # hanging off it cannot slide out of the jaws the way a cup body does (12-12 BIM-1)
    z = np.array([0.0, 0.0, -1.0])
    # the jaws close across the handle either way round: both wrist rolls are the same grip, and the one the
    # arm can still carry under the table lip is not always the first (12-13: +-x differ by ~2 cm of reach)
    # G2's jaws open along the grasp frame's y axis, so x runs ALONG the handle (the pan's own y): 12-16 room_tidy
    # sim, with x across the handle the pads came down 12 cm apart along it -- one on the handle root, one past its
    # end -- the hand stopped on top, and the pan was lifted 7 mm and slipped out (first_fail pan_held)
    Rgs = [Rot.from_matrix(np.column_stack([x, np.cross(z, x), z]))
           for x in (np.array([-math.sin(yaw0), math.cos(yaw0), 0.0]),
                     np.array([math.sin(yaw0), -math.cos(yaw0), 0.0]))]
    pre = g0 + np.array([0.0, 0.0, PAN_PRE_M])
    errs: List[str] = []
    for Rg, path in [(R, pp) for R in Rgs for pp in AL.branches(g0, R, [pre], q0, n=PAN_SEEDS)[:PAN_BRANCHES]]:
        what = "approach"
        try:
            app = AL.interp(q0, path[0])
            what = "carry"
            if flat:
                up = [np.asarray(path[-1], float)]        # nothing to carry: the hand closes and stays
                raise _Flat
            if s.get("on_table"):     # 12-16 room_tidy: up, across, and down again onto the table, still held
                lift = np.array([0.0, 0.0, PAN_LIFT_M])
                up = AL.chain(path[-1], [g0, g0 + lift, tgt + lift, tgt], Rg)
                raise _Flat
            out_xy = tgt - np.array([PAN_OUT_M, 0.0, 0.0])          # same pose, pulled back clear of the table
            w2 = np.array([out_xy[0], out_xy[1], float(g0[2]) + PAN_LIFT_M])
            w3 = np.array([out_xy[0], out_xy[1], float(tgt[2])])
            # the hold pose sits UNDER the table top (the pan's rim has to catch what comes over the edge), so
            # the pan may not descend where the table is: out over the edge at carry height, down outside it,
            # then straight in under the lip
            up = AL.chain(path[-1], [g0, g0 + [0.0, 0.0, PAN_LIFT_M], w2, w3, tgt], Rg)
        except _Flat:
            pass
        except PlanError as e:
            errs.append(f"{what}: {e}"[:110])
            continue
        out, q = [], np.asarray(q0, float)

        def seg(name, traj, slow=True):
            nonlocal q
            tr = _merge_arms(q, [(AL, list(traj))])
            q = tr[-1]
            return _jt(tr, name, slow=slow)

        out += [seg("bim2_pan_approach", app, slow=False), seg("bim2_pan_take", path),
                _both("closed", 4), _both("closed", 2), _grip("open", 2),
                seg("bim2_pan_hold", up)]
        log(f"[bim2] pan {'held where it stands' if flat else 'held'} at "
            f"{[round(float(v), 3) for v in tgt]} (base frame)")
        return out, q
    raise PlanError("hold_pan: " + "; ".join(errs[:3] or ["no grasp branch"]))
