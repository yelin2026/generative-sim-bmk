"""Oracle motion primitives (stage s8): navigate, grasp, lift, retreat, transit, place, place_in, release,
follow_joint, hold, push_to.

Two layers:
  build_plan(task, layout, scene, assets, robot_cfg) -> plan dict        (host or container, pure python)
      binds TaskSpec.skills to concrete poses of one Layout: base paths per site, object poses, grasp, place targets.
  expand(plan) -> executor steps                                          (container only: genie HardIK + WaistChain)
      turns the plan into what bmkgen/oracle_server.py executes:
        drive {goal [x, y, yaw], tol}               closed-loop wheels POSE_DELTA on ground truth
        jt    {traj [[14 joints], ...], fix}         precomputed JOINT_ABS trajectory (EEF_ABS tracking failed on G2m)
        grip  {grip open|closed, n}                  gripper command, base held, arms held
      Arm planning = generalized tools/kosmo/g2m/orange_ik.py: multi-seed IK branches with the elbow kept out of the
      torso (IK ignores self-collision), joint margins, and a whole grasp..release block solved with one branch
      (a branch that grasps but cannot place is useless).

Rules applied (from the hand-made G2m tasks): JOINT_ABS trajectories, elbow |y| >= 0.17 m, joints 0.05 rad off the limits,
top-down grasp for small round objects, carry pose 0.25 m up / 0.20 m back (clears counter facades), place with the
object 5 mm above the surface, open fingers before anything else at release, vertical retreat 0.10 m, base held still
(zero wheels) during arm motion.
Generic-task fixes (2026-11-26, real cola / grape juice tasks): world -> base_link subtracts the base_link height (targets
were 4 cm high); fingertips kept above the support at the grasp; place path stays above the target surface until it is
over the release point (the cola was driven into the table edge); carry pose chosen by its clearance to the static scene
along the drive (the grape juice hit a booth backrest); gentler base steps while holding.
Drive envelope (2026-11-26, cola L1 hit a bar counter while driving empty-handed): body_envelope / arm_capsules /
object_points / drive_envelope + drive_poses + sweep_clearance are shared with s5 (reach_check.HostPlanner), which
sweeps base box + both arms (+ held object) along every drive leg; drive_poses also samples the start / end yaw of
segments that move and turn at once (wheels_to does both concurrently at unplanned rates).
"""
from __future__ import annotations

import copy
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import rules

# ---------------------------------------------------------------- G2 tuned constants (8-GPU host / workstation measured)
PRE_GRASP_M = 0.12            # pre-grasp: back along the approach direction
# open fingers vs neighbouring objects (12-10 sr33 GRS-2: three shakes 7.5 cm apart in a basket, the open finger landed
# on the next shake, the descend stalled and knocked the target out of the basket). Every grasp candidate's open
# fingers are swept from the pre-grasp to the grasp against the cylinders of the other objects within this radius.
NEIGHBOR_SCAN_M = 0.25
FINGER_OPEN_HALF_M = 0.0448 + 0.006   # pad face at full opening + half the finger thickness (finger centre line)
FINGER_SWEEP_R_M = 0.012              # finger cross-section as a disc (half its ~2 cm width)
FINGER_NB_CLEAR_M = 0.005             # extra clearance to a neighbour
FINGER_UP_M = 0.035                   # finger checked from the tip to this far back towards the palm
TOP_GRASP_FWD_M = 0.01        # top grasp of a round object: 1 cm forward in the base frame so the pads close below the equator
DROP_SLOT_WALL_M = 0.005          # place_in of several items into one container: drop slot clear of the cavity wall
LIFT_M = rules.LIFT_M         # 0.10
DRIVE_STALL_CALLS = 10        # oracle drive waypoint: no progress over this many inferences -> move on (as max_n would)
DRIVE_STALL_M = 0.005         # ... progress = the distance to the goal shrank by this much
DRIVE_STALL_DEG = 0.5         # ... or the yaw error by this much


def _screw_cmd(b: dict) -> float:
    """frc_screw bind.turns: oracle press_twist command (positive degrees; the step turns clockwise = negative)"""
    from .cap_tasks import FRC_SCREW_CMD_PER_TURN
    return FRC_SCREW_CMD_PER_TURN * float(b["turns"])


class DriveStall:
    """oracle drive waypoint that no longer gets closer to its goal (base pushing against a table / cart, wheels
    slipping): 12-05 nav L0 / L5 and grs3 L0 / L4 kept commanding until max_n x chunk control steps ran the episode into
    t_max (375 / 756 s wall each). After DRIVE_STALL_CALLS inferences without DRIVE_STALL_M / _DEG of progress the
    waypoint counts as done; the plan then ends (or fails) and the early stop of the idle policy applies."""

    def __init__(self, calls: int = DRIVE_STALL_CALLS, m: float = DRIVE_STALL_M, deg: float = DRIVE_STALL_DEG):
        self.calls, self.m, self.deg = calls, m, deg
        self.reset()

    def reset(self):
        self.best_d, self.best_y, self.since = None, None, 0

    def update(self, dist_m: float, dyaw_deg: float) -> bool:
        """record one inference of the waypoint; True = stalled"""
        if self.best_d is None or dist_m < self.best_d - self.m or dyaw_deg < self.best_y - self.deg:
            self.best_d = dist_m if self.best_d is None else min(self.best_d, dist_m)
            self.best_y = dyaw_deg if self.best_y is None else min(self.best_y, dyaw_deg)
            self.since = 0
            return False
        self.since += 1
        return self.since >= self.calls
TWIST_PER_DEG = (70.0, 60.0, 50.0, 40.0)   # FRC twist: largest wrist turn per regrasp cycle that solves (12-05: 96 deg cycles
                                           # lost the lid at the end of the arc and tipped the jar, frc3 L2)
TWIST_OPEN_N = 6              # executor calls holding open before the turn back (2: fingers still closed, dragged the lid back 31 deg)
TWIST_STEP_DEG = 10.0         # arc sub-steps (hand turned about the cap axis, not its own centre)
TWIST_MAX_DQ = 0.6            # a jump larger than this (rad, any arm joint) between sub-steps = IK branch flip -> reject
TWIST_REGRIP_DZ_M = 0.025     # open, rise this much, turn back, lower, close (12-05: 1.2 cm left the open pads on the lid)
TWIST_SETTLE_RAD = 0.006      # rise / turn back / lower settle until the arm joint error is below this (executor tol)
PRESS_DEPTH_M = 0.010         # screwdriver: hand commanded this far below tip-on-head contact (arm position error presses; 6 mm stalled short, 20 mm pressed the head onto the plate, sub-tests T6-T9 12-05)
PRESS_HOVER_M = 0.025         # ... approach from this far above the head
PRESS_LIFT_M = 0.025          # ... tip lifted off the head this much for the turn back (12-05: 1.2 cm still dragged the screw back, frc2 L1 -86 -> -71 deg)
WAIST_MOVE_CALLS = 10          # 'waist' executor step: policy calls spent commanding the planning posture (~1.2 rad/s)
UPRIGHT_RELEASE_DZ_M = 0.004  # upright: item bottom above the surface at release
UPRIGHT_RETREAT_M = 0.10       # upright: back off along the (now level) gripper axis after release
UPRIGHT_IN_RELEASE_DZ_M = 0.01  # place_in_upright: item bottom above the container floor at release
UPRIGHT_IN_ABOVE_M = 0.06       # ... the standing item comes down from this far above that point, at least
UPRIGHT_IN_RIM_CLEAR_M = 0.03   # ... this far above the container rim with its bottom
UPRIGHT_IN_TURN_CLEAR_M = 0.05  # ... and is turned upright this far clear of the surface it turns over
UPRIGHT_IN_IK_SEEDS = 120       # ... IK seeds for the level-hand posture
SHELF_LIFT_M = 0.03            # shelf front grasp: lift just off the layer before pulling out
SHELF_PULL_OUT_M = 0.15        # ... then pull back this far beyond the front edge (base -x) ...
SHELF_CARRY_UP_M = 0.10        # ... rising this much above the grasp point (0.06: posture L0 lifted 5.4 cm vs the card 5 cm, 12-02)
SHELF_RELEASE_OUT_M = 0.08    # shelf place: after release, back out until the fingertips are this far outside the edge
SHELF_PRE_OUT_M = 0.03         # pre-grasp: open fingertips this far outside the front edge
SHELF_GRASP_MIN_UP_M = 0.045   # gripper centre at least this far above the layer
SHELF_GRASP_HEIGHT_FRAC = 0.45 # ... else at this fraction of the object height
CONTAINER_LIFT_CLEAR_M = 0.05  # grasp out of a container: lift until the item bottom is this far above the rim
CONTAINER_KEEP_UP_M = 0.06     # container keep-out reaches this far above the rim (12-02 tote L1: palm clipped the rim
                               # with the gripper centre 2-4 cm above it)
CARRY_UP_M = 0.25             # carry pose above the grasp point
CARRY_BACK_M = 0.20           # carry pose pulled back along base -x (counter facades, orange L0 hit the island wall at 0.10)
CARRY_FALLBACKS = ((-0.10, 0.0, 0.20), (-0.20, 0.0, 0.15), (0.0, 0.0, 0.15), (-0.10, 0.0, 0.10))   # tried when the first fails
PLACE_DROP_M = 0.15           # lower from the carry height before moving over the target
PLACE_ABOVE_M = 0.06          # last approach from above the release point
RELEASE_DZ_M = 0.005          # object bottom above the surface at release
RETREAT_M = rules.PRE_GRASP_BACK_M   # 0.10 vertical retreat after release
HANDLE_RELEASE_RETREAT_M = 0.06   # door handle release: the arm is near its limit after the 70 deg arc (12-04 sub-test T1a
                                  # on mk_a2_frg: 0.10 m 0/10 blocks, 0.05 m 4/10, 0.02 m 6/10); 6 cm clears a vertical bar
ELBOW_ABS_Y_MIN = 0.17        # elbow (arm_*_link4) |y| in base_link: the torso is hit at 0.15
JOINT_MARGIN = 0.05
ELBOW_FIX_MAX_M = 0.04       # Arm.solve: an elbow up to this far inside the keep-out is pushed out (null space)
ELBOW_FIX_TARGET_M = 0.003    # ... to this far outside
ELBOW_FIX_JOINT_ROOM = 0.01   # ... and joints this far inside JOINT_MARGIN
TOP_YAWS = (0.0, 90.0, 45.0, -45.0)
DOOR_MIN_DEG = 64.0           # follow_joint may stop early once past this (cards open at 60 deg)
BASE_Z_M = rules.BASE_LINK_Z_M            # IK frame (base_link) above the floor
FINGER_TIP_M = rules.FINGER_TIP_BELOW_CENTER_M
GRASP_CLEAR_M = rules.GRASP_SUPPORT_CLEAR_M
# carry targets in base_link (absolute), tried after the relative ones: the arm near the body, object beside the torso
CARRY_ZONE_B = ((0.45, -0.30, 0.95), (0.50, -0.25, 1.00), (0.50, -0.20, 1.05), (0.40, -0.35, 0.90), (0.50, -0.30, 0.90))
SCENE = None                  # SceneCloud of the static colliders (oracle_server --scene); None = no clearance checks
# bimanual box lift (BIM capability, grasp2 .. release2): each hand pinches the rim of one of two opposite walls of an
# open box from above (like the cart rim), both lift, the base strafes, both lower and open (_plan_bimanual)
BIM_LIFT_M = 0.10             # both hands straight up after closing
# closed box (no container_inner, 12-10 sr33 FRC-3 tissue box 23 x 19 x 9 cm: no rim to pinch, wider than the jaw every
# way; the wall-rim planner closed both grippers on air): squeeze mode, the closed grippers press the two end faces
# from outside, fingers level and pointing inwards, at the box's mid height; BIM_SQUEEZE_M past the face (position
# control: the depth is the squeeze force; repair knob bim_squeeze_m), released by backing out level, then up
BIM_SQUEEZE_M = 0.015
BIM_SQUEEZE_BACK_M = 0.06     # release: level back-off before going up
BIM_SQUEEZE_Z_FRAC = (0.5, 0.65)   # contact height as a fraction of the box height above its bottom
BIM_SQUEEZE_ALONG_M = (0.0, -0.03, 0.03)
BIM_SQUEEZE_TILTS_DEG = (30.0, 45.0, 60.0)   # fingers turned forward from the face normal (12-10 FRC-3 offline: 0 deg
                                             # 0/12 layouts plan (left arm IK), 30 deg 6/12, 60 deg 12/12)
BIM_PAD_M = (0.035, 0.045)    # wall rim this far along the fingers below the gripper centre (pads span 0.6..7.5 cm)
BIM_PRE_M = 0.10              # pre-grasp above the grasp point (open fingertips above the rim)
BIM_RETREAT_M = 0.12          # straight up after opening: fingertips (<= 7.5 cm below the centre) clear the rim
BIM_ALONG_M = (-0.06, -0.10, -0.03, 0.0)   # hand offsets along the wall from its middle, < 0 = towards the robot: a
                              # box on a counter sits 0.72-0.87 m ahead (stance >= 0.49 m from the edge + half depth),
                              # the G2 arms pinch a 0.60 m counter rim only up to ~0.70 m (12-01)
BIM_TILTS_DEG = (0.0, 20.0, 40.0)   # fingers tilted forward (in the wall plane) from straight down: hands pinch further
                              # out (straight down: rim pinched only up to ~0.66 m ahead on a 0.60 m counter)
BIM_BRANCH_SEEDS = 120
# two-arm plans (cart hold, bimanual box): in joint-space moves the wrist / flange / gripper centre of each arm stay this
# far on its own side of the base x-z plane (12-01 cart L0/L1 s8: both approaches swung the grippers across the midline,
# left to y -0.12, right to y +0.19, the arms locked into each other at 1.14 rad joint error and never reached the rim;
# the elbow keep-out does not see it)
SIDE_MARGIN_M = 0.03
BIM_HOVER_M = 0.10            # bimanual approach: joint space to this far above the pre-grasp, then straight down
BIM_BOX_CLEAR_M = 0.02        # ... and the joint-space part keeps wrist / fingers this far out of the box volume (12-01
                              # L1: the interpolation dipped the right fingers into the box, the hand stalled on the rim)
BIM_SETTLE = {"step": 0.02, "yaw": 1.0, "chunk": 15, "max_n": 80, "tol": 0.008, "yaw_tol_deg": 0.5}
                              # bimanual: after the (slow) joint-space approach, drive the base back onto the stance
                              # before descending (12-01 box L1: the two arms swinging together knocked the free base
                              # 10 cm / 14 deg off, base_hold had pulled it back only to 5 deg when the grippers closed:
                              # 7 cm beside both walls, nothing grasped)
# pour (bmkgen/fluid.py; jug held by a side pinch on its handle): the spout lip is the pivot. Lip target T =
# POUR_LIP_CLEAR_M over the receiver's mouth centre. Pre-pour: untilted, lip POUR_PRE_BACK_M back from T (towards the
# jug side, along -spout) and POUR_PRE_UP_M above it; tilt about the horizontal axis normal to the spout direction while
# the lip slides to T (first POUR_DESCEND_DEG), on to POUR_TILT_DEG at a fixed lip (stops early past POUR_MIN_TILT_DEG
# when IK runs out), hold POUR_HOLD_PTS trajectory points (0.1 s each at the executor's slow rate), then the same way
# back. The untilted jug hangs 9 cm below its lip: straight above the mouth it would need the hand ~11 cm higher (no
# IK on G2, 11-30); 7 cm back its front wall clears the receiver's tube (outer r ~3 cm), and with the lip as pivot the
# rest of the jug swings up / back while it tilts (>= 4 cm from the tube in the first 45 deg).
POUR_LIP_CLEAR_M = 0.02
POUR_PRE_BACK_M = 0.07
POUR_PRE_UP_M = 0.0
POUR_DESCEND_DEG = 45.0
POUR_TILT_DEG = 105.0         # the jug is empty at ~92 deg (11-30); less time at the largest torque on the pinch
POUR_MIN_TILT_DEG = 85.0
POUR_STEP_DEG = 3.0
POUR_FLOW_DEG = (50.0, 105.0)  # tilt range where the water leaves the jug: POUR_FLOW_STEP_DEG per trajectory point
POUR_FLOW_STEP_DEG = 4.0       # (0.1 s each). 1.5 deg: 44 % spilled although the lip was 0.8 cm off the mouth centre;
                               # 3 deg: 31 % (11-30: a slow stream runs down the outside of the jug)
POUR_HOLD_PTS = 50
POUR_BODY_GRASPS = 4         # body grasp: side grasps tried
POUR_PAD_DEPTH_M = 0.0        # the handle bar this far along the fingers from the gripper centre (11-30 hook link boxes:
                              # the fingertips reach ~4.5 cm ahead of it on a horizontal pinch; 0 and 3.5 cm both
                              # closed on nothing)
POUR_PRESHAPE_W_M = 0.024     # jaw opening while approaching / releasing the jug handle: the 1.5 cm grip bar is 3.1 cm
                              # from the body, the fully open jaw (9 cm) put the inner finger into the body (11-30)


# ============================================================================ plan (pure python)
def _parse_skill(s: str):
    m = re.match(r"\s*(\w+)\s*\((.*)\)\s*$", s)
    if not m:
        raise ValueError(f"bad skill {s!r}")
    return m.group(1), [a.strip() for a in m.group(2).split(",") if a.strip()]


def expand_skills(skills: List[str], b: dict) -> List[tuple]:
    """['navigate(src)', 'for o in objs: grasp(o), lift(o)', ...] -> [(prim, [arg values / binding keys]), ...]"""
    out = []
    for s in skills:
        m = re.match(r"\s*for\s+(\w+)\s+in\s+(\w+)\s*:\s*(.*)$", s)
        if m:
            var, coll, body = m.groups()
            parts = re.findall(r"\w+\([^)]*\)", body)
            seen = {}
            for item in b.get(coll) or []:
                k = seen.get(item, 0)          # k-th placement of that asset (the same asset may appear twice)
                seen[item] = k + 1
                for p in parts:
                    prim, args = _parse_skill(p)
                    out.append((prim, [("@obj", item, k) if a == var else a for a in args]))
            continue
        out.append(_parse_skill(s))
    return out


def _yaw_to_base(stance, p):
    """world point -> base_link of a base standing at stance [x, y, yaw_deg] (base_link is BASE_Z_M above the floor)"""
    x, y, yaw = stance
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    d = (p[0] - x, p[1] - y)
    return [c * d[0] + s * d[1], -s * d[0] + c * d[1], p[2] - BASE_Z_M]


def _base_to_world(pose, P):
    """base_link points (N, 3) of a base at pose [x, y, yaw_deg] -> world (N, 3)"""
    import numpy as np
    x, y, yaw = pose
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    P = np.asarray(P, float)
    return np.column_stack([x + c * P[:, 0] - s * P[:, 1], y + s * P[:, 0] + c * P[:, 1], P[:, 2] + BASE_Z_M])


def carry_options(s):
    """lift step -> carry targets in order: [("rel", offset from the lifted-from hand), ..., ("abs", base_link point)]"""
    return ([("rel", tuple(s["carry"]))] + [("rel", tuple(c)) for c in CARRY_FALLBACKS]
            + [("abs", tuple(c)) for c in CARRY_ZONE_B])


def carry_point(opt, hand, s=None):
    """carry target for hand (3,) or rows (N, 3); a lift step with keep_up (out of a container) never carries lower
    than the lifted height (12-02 tote: a fallback carry option put the cola back under the rim)"""
    import numpy as np
    if s is not None and s.get("keep_up"):
        c = np.array(carry_point(opt, hand), float)
        c[..., 2] = np.maximum(c[..., 2], np.asarray(hand, float)[..., 2] + s["dz"])
        return c
    kind, v = opt
    hand = np.asarray(hand, float)
    return hand + np.asarray(v) if kind == "rel" else np.broadcast_to(np.asarray(v, float), hand.shape).copy()


def turn_frame(Rc, gstep, stance, roll):
    """lift step 'turn' (lying item, top grasp across its width): the held item turned back by -roll about its own x
    axis (the closing axis, horizontal) = upright, then the hand yawed about the vertical so its approach is the base
    +x (a level hand along the base heading, as the side_fwd shelf place). Returns the rotation to apply (Rf = rot * Rc;
    the grasp offset turns with it: off' = rot.apply(off))."""
    import numpy as np
    from scipy.spatial.transform import Rotation as _R
    psi = math.radians(float(gstep.get("yaw", 0.0)) - float(stance[2]))
    u = np.array([math.cos(psi), math.sin(psi), 0.0])
    rot = _R.from_rotvec(u * math.radians(-float(roll)))
    a = rot.apply(Rc.as_matrix()[:, 2])
    dz = -math.atan2(a[1], a[0])
    return _R.from_rotvec([0.0, 0.0, dz]) * rot


def place_waypoints(hand, gd, s, stance=None):
    """carry -> release keyframes for hand / gd (3,) or rows (N, 3): change height at the carry xy to z_t, cross over at
    z_t, lower to `above`, then to gd. z_t = max(hand - drop, above): never lower than the above-release height before the
    hand is over the release point (the old drop-then-move drove the cola into the edge of a higher target table).
    Top hand onto a shelf layer (s["front_in"], world inward normal of the shelf front, s["front_back"] m): first to a
    point that far outside the front in line with the goal, then straight in (12-05 PLC-1: crossing the front
    diagonally, the carried cola stopped against a product beside its free strip)."""
    import numpy as np
    hand, gd = np.asarray(hand, float), np.asarray(gd, float)
    above = gd + [0, 0, s["above"]]
    zt = np.maximum(hand[..., 2] - s["drop"], above[..., 2])
    p1 = hand.copy(); p1[..., 2] = zt
    p2 = above.copy(); p2[..., 2] = zt
    if s.get("front_in") is not None and stance is not None:
        th = math.radians(float(stance[2]))
        fx, fy = float(s["front_in"][0]), float(s["front_in"][1])
        ib = np.array([math.cos(th) * fx + math.sin(th) * fy, -math.sin(th) * fx + math.cos(th) * fy, 0.0])
        pf = p2 - ib * float(s["front_back"])
        return [hand, p1, pf, p2, above], above
    return [hand, p1, p2, above], above


def _hinge_local(usd: str, joint: str):
    """revolute joint anchor in the asset's root frame (pxr); None when unreadable"""
    try:
        from pxr import Usd, UsdGeom, UsdPhysics
        st = Usd.Stage.Open(usd)
        root = UsdGeom.Xformable(st.GetDefaultPrim()).ComputeLocalToWorldTransform(0).GetInverse()
        for p in st.Traverse():
            if p.GetName() == joint and p.IsA(UsdPhysics.RevoluteJoint):
                j = UsdPhysics.RevoluteJoint(p)
                b0 = j.GetBody0Rel().GetTargets()[0]
                x = UsdGeom.Xformable(st.GetPrimAtPath(b0)).ComputeLocalToWorldTransform(0) * root
                v = x.Transform(j.GetLocalPos0Attr().Get())
                return [float(v[0]), float(v[1]), float(v[2])]
    except Exception:
        return None
    return None


def build_plan(task, layout, scene, assets, rc: dict) -> dict:
    """bind the task's skill list to the poses of one layout (see genie_task docstring for the Layout.params keys)"""
    from . import dexhand
    dexhand.activate(rc.get("hand"))
    from .genie_task import obj_name, placement_for, site_target, surface, task_bindings
    b = task_bindings(task, layout)
    from .genie_task import layout_nav
    P = layout.params or {}
    nav = P.get("_nav") or layout_nav(task, layout)
    stances, paths = dict(nav["stances"]), nav["paths"]
    P = dict(P, handle=P.get("handle") or nav.get("handle") or {}, targets={**nav.get("targets", {}), **(P.get("targets") or {})})
    start = [layout.robot_xy[0], layout.robot_xy[1], layout.robot_yaw_deg]
    first_site = next((s for s in ("src", "shelf", "art", "cart", "container") if s in b), None)
    if first_site and first_site not in stances:
        stances[first_site] = list(layout.stance_xy) + [layout.stance_yaw_deg] if layout.stance_xy else start
    steps: List[dict] = []
    idx: Dict[str, int] = {}
    moved: Dict[tuple, dict] = {}         # (asset, k) -> pose after a place (a later grasp of it starts there)
    cur_yaw = [start[2]]                  # base yaw now (an object carried along turns with the base)
    held: List[Any] = [None, 0.0]         # (asset, k) in hand, base yaw at its grasp

    def obj_ref(a):
        if isinstance(a, tuple):                    # loop variable over a list binding
            _, aid, k = a
            return aid, k
        aid = b.get(a, a)
        if isinstance(aid, str):
            return aid, 0
        raise ValueError(f"cannot resolve object {a!r}")

    def obj_step(aid, k):
        pl = placement_for(layout, aid, k)
        am = assets.get(aid)
        size = list(am.size_m) if am else [0.05, 0.05, 0.1]
        bot = am.bottom_offset_m if am else size[2] / 2
        grasps = [g.to_dict() for g in (am.grasps if am else [])]
        xyz, yaw = list(pl.xyz), pl.yaw_deg
        fixed = bool(((layout.params.get("floor_objects") or {}).get(pl.prim) or {}).get("fixed"))
        if pl.support == "floor" and not fixed:         # spawned rules.FLOOR_SPAWN_CLEAR_M up, settles on the floor
            xyz[2] -= rules.FLOOR_SPAWN_CLEAR_M - 0.002   # (12-01: the cart rim was planned 3 cm high, grips missed)
        # the robot stands on the scanned floor (s6 base_floor_dz, single-stance layouts with a fixed floor object): the
        # plan's base frame assumes floor z 0, so targets move down by the floor height under the wheels (12-04 drawer
        # L2: knob 2.8 cm above the closing fingers on a floor 0 cm under the robot / L0 hit it on a +3.4 cm floor)
        xyz[2] -= float(layout.params.get("base_floor_dz") or 0.0)
        if (aid, k) in moved:                           # placed earlier in this plan: grasp it where it was put
            xyz, yaw = moved[(aid, k)]["xyz"], moved[(aid, k)]["yaw"]
        rp = ((P.get("repair") or {}).get("objects") or {}).get(aid) or {}
        if rp.get("grasp_kind"):            # repair: this grasp kind first (the planner takes grasps[0])
            grasps = [g for g in grasps if g.get("kind") == rp["grasp_kind"]] + \
                     [g for g in grasps if g.get("kind") != rp["grasp_kind"]]
        if rp.get("grasp_flip") and grasps:  # repair: same jaw grasp, hand turned 180 deg about the approach axis
            from .traj_check import flip_grasp   # frees a wrist that sits at its limit (the jaws are symmetric)
            grasps = [flip_grasp(g) for g in grasps]
        if rp.get("grasp_offset_m") and grasps:   # repair: shift the grasp point (object frame)
            grasps = [dict(grasps[0], pos=[float(a) + float(b) for a, b in zip(grasps[0]["pos"], rp["grasp_offset_m"])])] + grasps[1:]
        out = {"obj": obj_name(pl.prim), "asset_id": aid, "xyz": xyz, "yaw": yaw, "size": size,
               "bottom_offset": bot, "center_z": xyz[2] - bot + size[2] / 2, "grasps": grasps,
               "round": abs(size[0] - size[1]) < 0.01}
        if rp.get("neighbor_clear_m") is not None:
            out["neighbor_clear_m"] = float(rp["neighbor_clear_m"])
        lie = (layout.params.get("lie") or {}).get(pl.prim)
        if lie is not None and (aid, k) not in moved:   # lying on its side (upright template)
            out["lie"] = float(lie)
            gu = (layout.params.get("grip_up") or {}).get(pl.prim)
            if rp.get("grip_up_m") is not None:          # repair: grasp position along the lying item's long axis
                gu = float(rp["grip_up_m"])
            if gu:                                      # place_in_upright: grasp toward the item's top end
                out["grip_up"] = float(gu)
            if b.get("grasp_dz") is not None:           # project bind: hand height offset of the lying grasp
                out["grasp_dz"] = float(b["grasp_dz"])
        if pl.prim in (layout.params.get("side_fwd") or []) and (aid, k) not in moved:
            out["side_fwd"] = True         # placed onto a shelf layer later: level grasp along the base +x
        sh = (layout.params.get("shelf_grasp") or {}).get(pl.prim)
        if sh is not None and (aid, k) not in moved:   # on a shelf layer under another: shelf front grasp
            out["shelf"] = dict(sh)
        cpl = next((c for c in layout.placements if c.prim == pl.support), None)
        cam = assets.get(cpl.asset_id) if cpl is not None and (aid, k) not in moved else None
        if cam is not None and "shelf" not in out:      # resting in a container: the approach must clear it too
            # (not for a shelf front grasp inside an appliance: the fridge is no tote, its "rim" is 1.7 m up, 12-04)
            cxyz = list(cpl.xyz)
            fo = (layout.params.get("floor_objects") or {}).get(cpl.prim) or {}
            if cpl.support == "floor" and not fo.get("fixed"):   # free floor container (cart): it and its contents settle
                cxyz[2] -= rules.FLOOR_SPAWN_CLEAR_M - 0.002
                out["xyz"][2] -= rules.FLOOR_SPAWN_CLEAR_M - 0.002
                out["center_z"] -= rules.FLOOR_SPAWN_CLEAR_M - 0.002
            out["container"] = {"xyz": cxyz, "size": list(cam.size_m), "bottom_offset": cam.bottom_offset_m}
            ci = getattr(cam, "container_inner", None)
            if ci and ci.get("hi") is not None:        # basket rim (cart: the handle top is 9 cm higher)
                out["container"]["rim"] = cxyz[2] + float(ci["hi"][2])
                if cpl.support == "floor":             # floor container (cart): keep-out = the basket, not the whole
                    lo_, hi_ = ci["lo"], ci["hi"]      # cart (its 0.47 m bounding circle covered the robot's own side)
                    yw = math.radians(cpl.yaw_deg)
                    cx, cy = (lo_[0] + hi_[0]) / 2, (lo_[1] + hi_[1]) / 2
                    out["container"]["inner_xy"] = [cxyz[0] + math.cos(yw) * cx - math.sin(yw) * cy,
                                                    cxyz[1] + math.sin(yw) * cx + math.cos(yw) * cy]
                    out["container"]["inner_r"] = math.hypot(hi_[0] - lo_[0], hi_[1] - lo_[1]) / 2
        if (aid, k) not in moved:          # resting objects around the target (open-finger sweep, _plan_block)
            fdz = float(layout.params.get("base_floor_dz") or 0.0)
            nb = []
            for q in layout.placements:
                qa = assets.get(q.asset_id)
                if q.prim in (pl.prim, pl.support) or q.support == pl.prim or qa is None or getattr(qa, "articulated", False):
                    continue
                if math.hypot(q.xyz[0] - xyz[0], q.xyz[1] - xyz[1]) > NEIGHBOR_SCAN_M:
                    continue
                zb = float(q.xyz[2]) - float(qa.bottom_offset_m) - fdz
                nb.append({"obj": obj_name(q.prim), "xy": [float(q.xyz[0]), float(q.xyz[1])],
                           "r": 0.5 * max(float(qa.size_m[0]), float(qa.size_m[1])), "zb": zb, "zt": zb + float(qa.size_m[2])})
            if nb:
                out["neighbors"] = nb
        return out

    prog = list(expand_skills(task.skills, b))
    # several items into one container (place_in objs [a, b]): each its own drop point in the cavity. 12-15 hotel
    # bottles_into_bin: both bottles went to the cavity centre, the second landed on the first (a 23 cm bottle
    # standing 8 cm over a 15 cm bin), the hand stalled on it, shoved the bin and let go on top: 1/5 oracle runs
    n_into = {}
    for p_, a_ in prog:
        if p_ == "place_in" and len(a_) > 1:
            n_into[a_[1]] = n_into.get(a_[1], 0) + 1
    k_into = {}
    for prim, args in prog:
        if prim == "navigate":
            site = args[0]
            st = stances.get(site)
            path = [list(map(float, w)) for w in paths.get(site, [])]
            if st is None and path:
                st = path[-1]
            if st is None:
                raise ValueError(f"layout {layout.name}: no stance for site {site}")
            if not path or path[-1][:2] != list(st[:2]):
                path.append(list(map(float, st)))
            steps.append({"op": "navigate", "site": site, "path": path})
            cur_yaw[0] = float(path[-1][2]) if len(path[-1]) > 2 else cur_yaw[0]
        elif prim == "answer":              # capability templates: the expected answer of this layout (oracle only)
            key = args[0]
            ans = (P.get("answers") or {})
            if key not in ans:
                raise ValueError(f"layout {layout.name}: no answer for {key!r} (params.answers)")
            steps.append({"op": "answer", "key": key, "value": ans[key]})
        elif prim == "push":                # capability templates: slide an object to layout.params.targets[site]
            aid, k = obj_ref(args[0])
            s = obj_step(aid, k)
            tg = (layout.params.get("targets") or {}).get(args[1])
            if tg is None:
                raise ValueError(f"layout {layout.name}: no push target {args[1]!r} (params.targets)")
            s.update(op="push", goal=[float(v) for v in tg], support_z=float(s["xyz"][2]) - float(s["bottom_offset"]))
            if P.get("tool_clear_m") is not None:          # sweeping: the tool runs just above the table
                s["tool_clear_m"] = float(P["tool_clear_m"])
            steps.append(s)
            moved[(aid, k)] = {"xyz": [tg[0], tg[1], s["xyz"][2]], "yaw": s["yaw"]}
        elif prim == "push_pose":           # NPH push to a POSE (PSH-2 / PSH-3): goal = xy + yaw, closed loop
            aid, k = obj_ref(args[0])
            s = obj_step(aid, k)
            pp = dict(((P.get("push_pose") or {}).get(args[1]) or {}))
            if not pp:
                raise ValueError(f"layout {layout.name}: no push_pose goal {args[1]!r} (params.push_pose)")
            s.update(op="push_pose", support_z=float(s["xyz"][2]) - float(s["bottom_offset"]), **pp)
            steps.append(s)
            moved[(aid, k)] = {"xyz": [pp["goal"][0], pp["goal"][1], s["xyz"][2]], "yaw": float(pp["goal_yaw"])}
        elif prim == "grasp":
            if args[0] == "handle":
                art = b.get("art")
                s = obj_step(art, 0)
                am = assets.get(art)
                jt = next((j for j in (am.joints if am else []) if j.name == b.get("joint")), None)
                h = dict(P.get("handle") or {})
                yw = math.radians(s["yaw"])
                rot = lambda v: [math.cos(yw) * v[0] - math.sin(yw) * v[1], math.sin(yw) * v[0] + math.cos(yw) * v[1], v[2]]
                if "pos" not in h and h.get("local") is not None:          # s5 site target: object-frame handle point
                    lp = rot(h["local"])
                    h["pos"] = [s["xyz"][0] + lp[0], s["xyz"][1] + lp[1], s["xyz"][2] + lp[2]]
                    gr = next((g for g in (am.grasps if am else []) if g.kind == "handle"), None)
                    h["approach"] = rot(h.get("approach") if isinstance(h.get("approach"), list) else (gr.approach if gr else [1, 0, 0]))
                    # closing: s1's handle grasp, else the s5 target's (object frame; floor fridges: horizontal), else vertical
                    h["closing"] = rot(gr.closing if gr else (h["closing"] if isinstance(h.get("closing"), list) else [0, 0, 1]))
                if "hinge_xy" not in h and am is not None and jt is not None:
                    hl = _hinge_local(am.usd, jt.name)
                    if hl is not None:
                        lp = rot(hl)
                        h["hinge_xy"] = [s["xyz"][0] + lp[0], s["xyz"][1] + lp[1]]
                if P.get("bar_top_grasp") and (h.get("grip_d") or s.get("grip_d")) \
                        and abs(float(h.get("closing", [0, 0, 1])[2])) > 0.7:
                    # opt-in (layout.params.bar_top_grasp): on the G2 this reaches no feasible stance at all on a
                    # 1.25 m fridge bar (12-12 scan: 0 stances at every angle), so the side grasp stays the default
                    # horizontal pull bar: come down on it and close front-to-back along the pull, so the finger
                    # behind the bar carries the pull (above / below it, only pad friction does - 12-12 fridge)
                    ap0 = list(h["approach"])
                    h["approach"] = [0.0, 0.0, -1.0]
                    h["closing"] = [float(ap0[0]), float(ap0[1]), 0.0]
                    h["bar_top"] = True
                    h["grip_d"] = 0.0
                    s["grip_d"] = 0.0
                if "sign" not in h:
                    h["sign"] = float((P.get("door") or {}).get("hinge_side", 1.0))
                fl_ = (P.get("door") or {}).get("front_local")
                if fl_ is not None and h.get("hinge_xy") is not None and h.get("pos") is not None:
                    # opening turns the handle outwards: take the direction from the hinge itself, not from which
                    # side of the asset centre the handle sits on. A handle in the middle of the door (recessed
                    # grip: 12-11 mini fridge, handle x = -0.008 of a 0.43 m door) made that test pick the wrong way
                    nw = rot([float(fl_[0]), float(fl_[1]), 0.0])
                    vx, vy = h["pos"][0] - h["hinge_xy"][0], h["pos"][1] - h["hinge_xy"][1]
                    h["sign"] = 1.0 if (-vy * nw[0] + vx * nw[1]) > 0 else -1.0
                if jt is not None and jt.kind == "prismatic" and "slide_dir" not in h:   # drawer: pull along the joint axis
                    d = rot([float(jt.axis[0]), float(jt.axis[1]), 0.0])
                    n_ = math.hypot(d[0], d[1]) or 1.0
                    h["slide_dir"] = [d[0] / n_, d[1] / n_, 0.0]
                s.update(op="grasp_handle", handle=h, joint=(jt.to_dict() if jt else None))
                steps.append(s)
            elif args[0] == "handle_open":
                # art_put_close: re-grasp the handle where the opening arc left it (the door rotated by sign x open_deg
                # about the hinge); the closing arc then turns it back (handle sign flipped)
                g0 = next((x for x in steps if x["op"] == "grasp_handle"), None)
                if g0 is None:
                    raise ValueError("grasp(handle_open) before grasp(handle)")
                s = copy.deepcopy(g0)
                h = s["handle"]
                fj = next((x for x in steps if x["op"] == "follow_joint"), {})
                a = math.radians(float(h.get("sign", 1.0)) * float(fj.get("open_deg", P.get("open_deg", 70.0))))
                c_, s_ = math.cos(a), math.sin(a)
                hx, hy = h["hinge_xy"]
                rz = lambda v: [c_ * v[0] - s_ * v[1], s_ * v[0] + c_ * v[1], v[2]]
                p = h["pos"]
                h["pos"] = [hx + c_ * (p[0] - hx) - s_ * (p[1] - hy), hy + s_ * (p[0] - hx) + c_ * (p[1] - hy), p[2]]
                h["approach"] = rz(h["approach"])
                h["closing"] = rz(h["closing"])
                h["sign"] = -float(h.get("sign", 1.0))
                h["reopen"] = True
                s["yaw"] = float(s.get("yaw", 0.0)) + math.degrees(a)
                steps.append(s)
            else:
                aid, k = obj_ref(args[0])
                s = obj_step(aid, k)
                s["op"] = "grasp"
                steps.append(s)
                held[0], held[1] = (aid, k), cur_yaw[0]
        elif prim == "lift":
            dz = float((P.get("repair") or {}).get("lift_m") or LIFT_M)
            g = steps[-1] if steps and steps[-1].get("op") == "grasp" else {}
            if g.get("container"):          # out of a tote: the item bottom clears the rim (pick_out judges outside)
                c = g["container"]
                rim = c["xyz"][2] - c["bottom_offset"] + c["size"][2]
                if c.get("rim") is not None and c.get("inner_xy") is None:
                    rim = c["rim"]          # table container: its rim; floor container (cart): its full height - the
                                            # carry leg is not swept against floor objects and a cola carried just over
                                            # the basket rim hit the cart handle while turning away (12-04 plc1 L0)
                dz = max(LIFT_M, rim - (g["xyz"][2] - g["bottom_offset"]) + CONTAINER_LIFT_CLEAR_M)
            # the carry pose (relative to the grasp hand) must not lower the item back under the rim (12-02 tote L0)
            st = {"op": "lift", "dz": round(float(dz), 4), "carry": [-CARRY_BACK_M, 0.0, max(CARRY_UP_M, round(float(dz), 4))]}
            if g.get("container"):
                st["keep_up"] = True
            lc = (P.get("lift_carry") or {}).get(g.get("asset_id"))
            if lc:                           # nest_in (12-10): tabletop, no drive - lift just over the stack it goes onto
                st = {"op": "lift", "dz": float(lc["dz"]), "carry": [float(v) for v in lc["carry"]]}   # and carry there
            if g.get("lie") is not None and P.get("turn_upright"):
                # lying item to be put down upright with a level hand (cart_to_surface bind.lie): turn it about the
                # closing axis while carrying, the hand ends level along the base +x (turn_frame)
                st["turn"] = {"roll": float(g["lie"])}
            if g.get("shelf"):              # shelf front grasp: clear the layer, then pull straight out to the aisle
                st = {"op": "lift", "dz": SHELF_LIFT_M,
                      "carry": [-(float(g["shelf"]["front_d"]) + SHELF_PULL_OUT_M), 0.0, SHELF_CARRY_UP_M]}
            steps.append(st)
        elif prim == "retreat":
            steps.append({"op": "retreat", "dz": RETREAT_M})
        elif prim == "transit":
            site = args[0]
            hid = b.get(site)
            pl = placement_for(layout, hid) if isinstance(hid, str) and any(p.asset_id == hid for p in layout.placements) else None
            tgt = list(pl.xyz) if pl else site_target(layout, scene, b, site)
            steps.append({"op": "transit", "target": tgt})
            if P.get("transit_obj_center"):    # nest_in (12-10): the held item's origin, not the hand, goes over the
                steps[-1]["obj_center"] = True   # site (a rim pinch holds a bowl 6-14 cm off its centre)
        elif prim in ("place", "place_in"):
            aid, k = obj_ref(args[0])
            am = assets.get(aid)
            site = args[1]
            if prim == "place":
                tgt = site_target(layout, scene, b, site)
                if (P.get("targets") or {}).get(site) is None:
                    tgt[2] = surface(scene, b[site]).top_z
            elif (layout.params.get("targets") or {}).get(site) is not None:     # s5 put a target under this site key
                tgt = layout.params["targets"][site]
                tgt = list(tgt[aid] if isinstance(tgt, dict) else tgt)       # per item (nest_in: each its own rest height)
            elif (P.get("targets") or {}).get("container") is not None or (P.get("targets") or {}).get("load") is not None:
                tgt = list((P["targets"].get("container") or P["targets"]["load"]))       # s5 drop point (parked cart)
            else:
                hid = b.get(site)
                pl = placement_for(layout, hid)
                inner = (assets[hid].container_inner or {}) if hid in assets else {}
                lo, hi = inner.get("lo", [0, 0, 0]), inner.get("hi", [0, 0, 0])
                c = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]
                n_in = n_into.get(site, 1)
                if n_in > 1 and am is not None:          # slot k of n on an ellipse inside the cavity, first one at +45 deg
                    k_ = k_into.get(site, 0)
                    k_into[site] = k_ + 1
                    r_ = 0.5 * max(float(am.size_m[0]), float(am.size_m[1]))
                    ax = max(0.0, (hi[0] - lo[0]) / 2 - r_ - DROP_SLOT_WALL_M)
                    ay = max(0.0, (hi[1] - lo[1]) / 2 - r_ - DROP_SLOT_WALL_M)
                    th = math.radians(45.0 + 360.0 * k_ / n_in)
                    c = [c[0] + ax * math.cos(th), c[1] + ay * math.sin(th)]
                yw = math.radians(pl.yaw_deg)
                tgt = [pl.xyz[0] + math.cos(yw) * c[0] - math.sin(yw) * c[1],
                       pl.xyz[1] + math.sin(yw) * c[0] + math.cos(yw) * c[1], pl.xyz[2] + lo[2]]
            steps.append({"op": prim, "obj": aid, "target": tgt, "bottom_offset": am.bottom_offset_m if am else 0.0,
                          "release_dz": RELEASE_DZ_M if prim == "place" else float(b.get("release_dz", 0.03)),
                          "drop": PLACE_DROP_M, "above": PLACE_ABOVE_M})
            if prim == "place_in" and (P.get("nest_ref") or {}).get(aid):     # nest_in: oracle place fix reference
                steps[-1]["ref"] = dict(P["nest_ref"][aid])
                if steps[-1]["ref"].get("release_dz") is not None:   # let go over the rim: the fingers holding the
                    steps[-1]["release_dz"] = float(steps[-1]["ref"].pop("release_dz"))   # child's rim cannot follow
                    steps[-1]["drop"] = 0.0                          # it down into the parent (2.5 mm radial gap)
            if prim == "place" and P.get("place_shelf"):     # onto a shelf layer: lower in front, cross in level
                steps[-1]["shelf"] = dict(P["place_shelf"])
            elif prim == "place" and P.get("place_front"):   # top hand onto a shelf layer: line up, then straight in
                pf = P["place_front"]
                r = math.hypot(*(am.size_m[:2])) / 2 if am else 0.04
                steps[-1].update(front_in=[float(v) for v in pf["in"]], front_back=float(pf["front_d"]) + r + 0.06)
            if held[0] is not None:
                pl0 = placement_for(layout, *held[0])
                yaw0 = moved.get(held[0], {}).get("yaw", pl0.yaw_deg)
                bot = am.bottom_offset_m if am else 0.0
                moved[held[0]] = {"xyz": [tgt[0], tgt[1], tgt[2] + bot + steps[-1]["release_dz"]],
                                  "yaw": yaw0 + (cur_yaw[0] - held[1])}
        elif prim == "upright":
            g = next((x for x in reversed(steps) if x["op"] == "grasp"), {})
            steps.append({"op": "upright", "obj": g.get("asset_id"), "roll": float(g.get("lie") or 0.0),
                          "release_dz": UPRIGHT_RELEASE_DZ_M, "above": PLACE_ABOVE_M})
            if len(args) > 1:       # place_in_upright: turn above the container, lower it standing onto its floor
                site = args[1]
                tgt = (layout.params.get("targets") or {}).get(site) or (P.get("targets") or {}).get("container")
                if tgt is None:
                    raise ValueError(f"layout {layout.name}: upright into {site}: no s5 target")
                rdz = float(b.get("release_dz", UPRIGHT_IN_RELEASE_DZ_M))
                above = UPRIGHT_IN_ABOVE_M
                hid = b.get(site)
                cpl = placement_for(layout, hid) if isinstance(hid, str) and hid in assets else None
                if cpl is not None:          # the item bottom clears the container rim on the way in
                    cam = assets[hid]
                    rim = cpl.xyz[2] - cam.bottom_offset_m + float(cam.size_m[2])
                    above = max(above, rim - float(tgt[2]) - rdz + UPRIGHT_IN_RIM_CLEAR_M)
                steps[-1].update(target=list(tgt), release_dz=rdz, above=round(above, 4))
        elif prim == "pour":
            aid, k = obj_ref(args[0])
            hid = b.get(args[1])
            src_pl, dst_pl = placement_for(layout, aid, k), placement_for(layout, hid)
            mode = (b.get("fluid") or {}).get("grasp", "side")
            steps.append(pour_step(aid, hid, src_pl, dst_pl, assets, mode))
            hp = (b.get("fluid") or {}).get("hold_pts")   # tasks.pour.hold_pts: slow pourers (carafe: ~5 %/s at full tilt)
            if hp:
                steps[-1]["hold_pts"] = int(hp)
            if (b.get("fluid") or {}).get("late_drop_m") is not None:
                steps[-1]["late_drop"] = float(b["fluid"]["late_drop_m"])
            if (b.get("fluid") or {}).get("lip_back_m") is not None:
                steps[-1]["lip_back"] = float(b["fluid"]["lip_back_m"])
            if (b.get("fluid") or {}).get("late_drop_deg") is not None:
                steps[-1]["late_drop_deg"] = float(b["fluid"]["late_drop_deg"])
            for k in ("tilt_deg", "min_tilt_deg"):         # tasks.pour.tilt_deg / min_tilt_deg: narrow-neck pourers
                if (b.get("fluid") or {}).get(k) is not None:  # (carafe: nothing leaves at 90 deg, slow at 105)
                    steps[-1][k] = float(b["fluid"][k])
            rp = P.get("repair") or {}                    # the doctor's pour knobs win over the project's
            if rp.get("pour_tilt_deg") is not None:
                steps[-1]["tilt_deg"] = float(rp["pour_tilt_deg"])
            if rp.get("pour_hold_pts") is not None:
                steps[-1]["hold_pts"] = int(rp["pour_hold_pts"])
            if rp.get("pour_lip_back_m") is not None:
                steps[-1]["lip_back"] = float(rp["pour_lip_back_m"])
            if rp.get("pour_late_drop_m") is not None:
                steps[-1]["late_drop"] = float(rp["pour_late_drop_m"])
            for x in steps:                               # the grasp of the jug: side pinch on the handle
                if x.get("op") == "grasp" and x.get("asset_id") == aid and mode == "body":
                    x["grasp_pref"] = "pour"              # round container held around its body (no pre-shape)
                    x["pour_grasp"] = "body"
                elif x.get("op") == "grasp" and x.get("asset_id") == aid:
                    x["grasp_pref"] = "pour"
                    x["keepout_local"] = {"off": True}
                    x["aabb_c"] = steps[-1]["aabb_c"]
                    x["preshape_w"] = POUR_PRESHAPE_W_M
                    x["pour_grasp"] = (b.get("fluid") or {}).get("grasp", "side")
                    if x["pour_grasp"] != "top":       # side pinch on the handle bar (a top grasp needs neither)
                        x["pad_depth"] = POUR_PAD_DEPTH_M
        elif prim == "twist":               # FRC: turn the held cap / lid about its own vertical axis (regrasp cycles)
            g = next((x for x in reversed(steps) if x["op"] == "grasp"), {})
            g["round"] = False              # twist grasp: hand centred on the axis (no round-object forward shift, 12-05 L2:
            #                                 1 cm off-axis turned the bottle around and the next regrasp missed the cap)
            steps.append({"op": "twist", "obj": g.get("asset_id"), "deg": float(args[1]), "axis_xy": list(g.get("xyz", [0, 0])[:2]),
                          "regrip_dz": TWIST_REGRIP_DZ_M})
        elif prim == "pull":                # FRC: straight up with the gripper closed (lid off its jar, tool out of its holder)
            steps.append({"op": "retreat", "dz": float(args[1]) if len(args) > 1 else LIFT_M})
        elif prim == "press_twist":         # FRC: held screwdriver tip onto the screw head, press + turn, lift + turn back
            tg = (P.get("targets") or {}).get("screw")
            if tg is None:
                raise ValueError(f"layout {layout.name}: no screw target (params.targets.screw)")
            g = next((x for x in reversed(steps) if x["op"] == "grasp"), {})
            g["round"] = False              # hand centred on the tool axis (see twist)
            cmd = float(args[1]) if b.get("turns") is None else -_screw_cmd(b)     # bind.turns (cap_tasks.screw_deg)
            steps.append({"op": "press_twist", "screw": [float(v) for v in tg], "deg": cmd,
                          "press": PRESS_DEPTH_M, "hover": PRESS_HOVER_M, "lift": PRESS_LIFT_M})
        elif prim == "release":
            plc_sh = next((x.get("shelf") for x in reversed(steps) if x["op"] in ("place", "place_in")), None)
            g_lvl = next((x for x in reversed(steps) if x["op"] == "grasp"), {})
            if plc_sh is None and (g_lvl.get("shelf") or g_lvl.get("side_fwd")):
                # grasped with a level hand (shelf / appliance front grasp) and set down on an open surface: back off
                # along the hand axis (a vertical retreat with a level hand ran the wrist into its limit, 12-04 cooler)
                plc_sh = {"front_d": 0.0}
            last_g = next((x["op"] for x in reversed(steps) if x["op"] in ("grasp", "grasp_handle", "hold")), None)
            if last_g == "grasp_handle":     # door handle after the arc: short back-off along the gripper axis
                steps.append({"op": "release", "retreat": HANDLE_RELEASE_RETREAT_M})
            elif any(x["op"] == "upright" for x in steps):   # set down upright with a level hand: back off along its axis
                steps.append({"op": "release", "retreat": UPRIGHT_RETREAT_M, "axis": True})
            elif plc_sh:                     # released on a shelf layer: back out along the gripper axis
                steps.append({"op": "release", "retreat": float(plc_sh["front_d"]) + FINGER_TIP_M + SHELF_RELEASE_OUT_M,
                              "axis": True})
            else:
                steps.append({"op": "release", "retreat": RETREAT_M})
            if args and args[0] == "cart" and "load" in stances:      # push_then_load: walk from the push end to the loading stance
                steps.append({"op": "navigate", "site": "load", "path": [list(map(float, w)) for w in paths.get("load", [stances["load"]])]})
        elif prim == "follow_joint":
            steps.append({"op": "follow_joint", "joint": b.get("joint"), "to": args[1] if len(args) > 1 else "open",
                          "open_deg": float(P.get("open_deg", 70.0)),
                          **({"open_m": float(P["open_m"])} if P.get("open_m") is not None else {})})
            if (P.get("door") or {}).get("full"):   # art_put_close: the whole arc (the close re-grasp is planned there)
                steps[-1]["min_deg"] = float(P.get("open_deg", 70.0))
        elif prim == "push_joint" and (P.get("door") or {}).get("no_push") \
                and not (P.get("close_push") and (args[1] if len(args) > 1 else "open") != "open"):
            # bind.push_open false: the door has a real handle and enough room for the hand, so it is swung by the
            # handle (as the open-door BMKs always did) instead of swept with the fingertips. Opening is then one
            # arc in the follow_joint above and this step only closes it: re-grasp the handle where the arc left it.
            to = args[1] if len(args) > 1 else "open"
            if to != "open":
                g0 = next((x for x in steps if x["op"] == "grasp_handle"), None)
                if g0 is None:
                    raise ValueError("push_joint(close) before grasp(handle)")
                s_ = copy.deepcopy(g0)
                h = s_["handle"]
                fj = next((x for x in steps if x["op"] == "follow_joint"), {})
                ang = math.radians(float(h.get("sign", 1.0)) * float(fj.get("open_deg", P.get("open_deg", 70.0))))
                c_, sn_ = math.cos(ang), math.sin(ang)
                hx, hy = h["hinge_xy"]
                rz = lambda v: [c_ * v[0] - sn_ * v[1], sn_ * v[0] + c_ * v[1], v[2]]   # noqa: E731
                px, py = h["pos"][0], h["pos"][1]
                h["pos"] = [hx + c_ * (px - hx) - sn_ * (py - hy), hy + sn_ * (px - hx) + c_ * (py - hy), h["pos"][2]]
                h["approach"] = rz(h["approach"])
                h["closing"] = rz(h["closing"])
                h["sign"] = -float(h.get("sign", 1.0))
                h["reopen"] = True
                steps.append(s_)
                steps.append({"op": "follow_joint", "joint": b.get("joint"), "to": "close",
                              "open_deg": float(P.get("open_deg", 70.0)), "min_deg": float(P.get("open_deg", 70.0))})
                steps.append({"op": "release", "retreat": HANDLE_RELEASE_RETREAT_M})
        elif prim == "push_joint":
            # art_put_close: swing a hinged door with the closed fingertips (no grasp): open = from the pulled angle
            # (follow_joint open_deg) on to push_deg against the inner face; close = from push_deg back past 0 against
            # the outer face. The handle step of the plan gives hinge / handle / sign.
            g0 = next((x for x in steps if x["op"] == "grasp_handle"), None)
            if g0 is None:
                raise ValueError("push_joint before grasp(handle)")
            to = args[1] if len(args) > 1 else "open"
            pull = float(P.get("open_deg", 35.0))
            push = float(P.get("push_deg", 85.0))
            top = float(g0["xyz"][2]) - float(g0["bottom_offset"]) + float(g0["size"][2])
            steps.append({"op": "door_push", "to": to, "obj": g0.get("obj"), "handle": copy.deepcopy(g0["handle"]),
                          "top_z": top, "bottom_z": float(g0["xyz"][2]) - float(g0["bottom_offset"]), "from_deg": pull if to == "open" else push,
                          "to_deg": push if to == "open" else 0.0,
                          "on_handle": bool(P.get("close_on_handle", True)),
                          "close_margins": ([float(P["close_margin_deg"])] if P.get("close_margin_deg") is not None
                                            else list(DOOR_CLOSE_START_MARGIN_DEG)),
                          # lead angle of the close sweep = atan(face / hinge->handle): the fingertips ride this
                          # far outside the leaf plane so they push it instead of grazing it. A wider door turns
                          # the same offset into a smaller angle (12-13: 8.3 deg closed mw_hall, 7.0 deg did not
                          # close the 0.457 m mw_black), so it is per BMK.
                          "face_m": float(P.get("door_push_face_m", DOOR_PUSH_FACE_M))})
        elif prim == "hold":
            aid = b.get(args[0], args[0])
            s = obj_step(aid, 0)
            am = assets.get(aid)
            s.update(op="hold", handle=(P.get("handle") or {}), inner=(am.container_inner if am else None) or {})
            steps.append(s)
        elif prim == "push_to":
            site = args[0]
            path = [list(map(float, w)) for w in (P.get("push_paths") or {}).get(site, paths.get(site, []))]
            steps.append({"op": "push_to", "site": site, "path": path})
        elif prim == "grasp2":              # BIM: both hands pinch opposite walls of an open box (_plan_bimanual)
            aid, k = obj_ref(args[0])
            s = obj_step(aid, k)
            am = assets.get(aid)
            s.update(op="grasp2", inner=dict((am.container_inner if am else None) or {}))
            if not s["inner"]:              # closed box: squeeze mode (BIM_SQUEEZE_M, repair knob bim_squeeze_m)
                s["squeeze_m"] = float((P.get("repair") or {}).get("bim_squeeze_m") or BIM_SQUEEZE_M)
            steps.append(s)
            held[0], held[1] = (aid, k), cur_yaw[0]
        elif prim == "lift2":
            steps.append({"op": "lift2", "dz": BIM_LIFT_M})
        elif prim == "place2":
            aid, k = obj_ref(args[0])
            tg = (P.get("targets") or {}).get(args[1])
            if tg is None:
                raise ValueError(f"layout {layout.name}: no place2 target {args[1]!r} (params.targets)")
            steps.append({"op": "place2", "obj": aid, "target": [float(v) for v in tg], "release_dz": RELEASE_DZ_M})
            g0 = next((x for x in reversed(steps) if x["op"] == "grasp2"), None)
            if g0 is not None:
                moved[(aid, k)] = {"xyz": [tg[0], tg[1], float(tg[2]) + g0["bottom_offset"] + RELEASE_DZ_M],
                                   "yaw": g0["yaw"] + (cur_yaw[0] - held[1])}
        elif prim == "release2":
            steps.append({"op": "release2", "retreat": BIM_RETREAT_M})
        elif prim == "handover":            # BIM-4: the right hand picks it up, the left takes it in the air (bim2)
            aid, k = obj_ref(args[0])
            s = obj_step(aid, k)
            s.update(op="handover")
            steps.append(s)
            held[0], held[1] = (aid, k), cur_yaw[0]
        elif prim == "place_in2":           # ... and sets it into a container on its own side
            aid, k = obj_ref(args[0])
            site = args[1] if len(args) > 1 else "container"
            tg = (P.get("targets") or {}).get(site)
            if tg is None:
                raise ValueError(f"layout {layout.name}: no place_in2 target {site!r} (params.targets)")
            rim = (P.get("targets") or {}).get(site + "_rim")
            steps.append({"op": "place_in2", "obj": aid, "target": [float(v) for v in tg],
                          "release_dz": float(b.get("release_dz", RELEASE_DZ_M)),
                          **({"rim": float(rim[2])} if rim else {})})
        elif prim == "release_hand":
            steps.append({"op": "release_hand"})
        elif prim == "hold_pan":            # BIM-2: the left hand holds the dustpan outside the table edge (bim2)
            aid, k = obj_ref(args[0])
            s = obj_step(aid, k)
            am = assets.get(aid)
            hold = (P.get("pan_hold") or {})
            s.update(op="hold_pan", inner=dict((am.container_inner if am else None) or {}),
                     handle=[float(v) for v in (hold.get("handle") or P.get("pan_handle") or [0.0, 0.09, 0.018])])
            if hold:                 # carried to a hold pose of its own (held out past the table edge)
                s.update(hold=[float(v) for v in hold["xyz"]], hold_yaw=float(hold["yaw"]),
                         **({"on_table": True} if hold.get("on_table") else {}))
                steps.append(s)
                moved[(aid, k)] = {"xyz": [float(v) for v in hold["xyz"]], "yaw": float(s["yaw"])}
            else:                    # held flat where it stands: the grip itself is the job (12-13), nothing moves
                s.update(flat=True, hold=[float(v) for v in s["xyz"]], hold_yaw=float(s["yaw"]))
                steps.append(s)
        elif prim == "hold_steady":         # BIM-1 / BIM-3: the left hand holds the receiver (bim2.plan_assist)
            aid, k = obj_ref(args[0])
            s = obj_step(aid, k)
            am = assets.get(aid)
            s.update(op="hold_steady", inner=dict((am.container_inner if am else None) or {}),
                     mode=str(b.get("assist_mode") or "insert"))
            if b.get("hold_lift_m") is not None:
                s["lift"] = float(b["hold_lift_m"])
            steps.append(s)
        elif prim == "put_on":              # ... while the right hand lowers this item into / onto it
            aid, k = obj_ref(args[0])
            s = obj_step(aid, k)
            s.update(op="put_on")
            if b.get("release_dz") is not None:
                s["release_dz"] = float(b["release_dz"])
            steps.append(s)
        elif prim == "release_assist":
            steps.append({"op": "release_assist"})
        elif prim in ("cloth_carry", "cloth_fold"):   # FEM towel (bmkgen/cloth.py): pinned by the closed gripper
            aid, k = obj_ref(args[0])
            cpl = placement_for(layout, aid, k)
            am = assets.get(aid)
            kpl = kam = None
            if len(args) > 1:
                hid = b.get(args[1])
                kpl, kam = placement_for(layout, hid), assets.get(hid)
            steps.append(cloth_step(prim, cpl, am, kpl, kam, (P.get("targets") or {}).get("container"),
                                    mode=(layout.params.get("cloth") or {}).get("mode"),
                                    over=(layout.params.get("cloth") or {}).get("fold_over_m"),
                                    hold=(layout.params.get("cloth") or {}).get("fold_hold_n")))
        else:
            raise ValueError(f"unknown primitive {prim}")
        idx[prim] = idx.get(prim, 0) + 1
    if (b.get("fluid") or {}).get("template") and task.template != "pour":
        # liq_carry (12-04): a filled open container is held around its body from the side (a top grasp puts the
        # fingers into the water / pinches the rim), as the pour body grasp
        for x in steps:
            if x.get("op") == "grasp" and x.get("asset_id") == b.get("obj"):
                x["grasp_pref"], x["pour_grasp"] = "pour", "body"
    arm_of = b.get("arm_of") or {}        # bind.arm_of {asset id: left | right}: that object's grasp .. release block
    for x in steps:                       # is planned and executed with that hand (12-16 hotel room tidy)
        if x.get("op") == "grasp" and arm_of.get(x.get("asset_id")):
            x["arm"] = "left" if str(arm_of[x["asset_id"]]).lower().startswith("l") else "right"
    return {"task_id": task.task_id, "layout": layout.name, "template": task.template, "arm": rc["arm"],
            "ik_cfg": rc["ik_cfg"], "init_state": rc["init_state"], "start": start, "steps": steps,
            **({"spawn_body_state": rc["spawn_body_state"]} if rc.get("spawn_body_state") else {}),
            **({"posture": rc["posture"]} if rc.get("posture") is not None else {}),
            **({"hand": rc["hand"]} if rc.get("hand") else {}),
            **({"repair": P["repair"]} if P.get("repair") else {})}


# ---------------------------------------------------------------- FEM cloth (bmkgen/cloth.py)
CLOTH_GRASP_H = 0.03          # gripper centre above the table at the pinch: genie's jaw pocket spans 1.5 cm above to
                              # 6.5 cm below the centre (gripper_*_base_link + 0.2025 m +- 0.04), the towel lies 2-4 mm up
CLOTH_HOVER_M = 0.07          # approach / retreat height above the pinch
CLOTH_INSET_M = 0.02          # fold: pinch this far inside the corner (the pinned patch then holds the corner itself)
CLOTH_HANG_M = 0.20           # towel hanging from its centre: lowest node below the hand (half diagonal of 0.32 x 0.24)
CLOTH_IN_ABOVE_RIM_M = 0.14   # in: hand above the rim at release (the towel tip then hangs ~10 cm into the basket)
CLOTH_COVER_ABOVE_RIM_M = 0.04  # cover: hand above the bowl rim at release (the pinned patch lies on the opening)
CLOTH_FOLD_LIFT_M = 0.08
CLOTH_FOLD_ARC_M = 0.14       # fold: far edge carried over at this height above the table (mid way)
CLOTH_FOLD_REL_M = 0.025      # fold: hand above the table at release
CLOTH_FOLD_OVER_M = 0.01      # fold: carry the corner this far past the near corner (12-05 L0: released on it at 2.9 cm,
                              # the top layer then sprang back towards the fold to 6.3 cm)
# fold: steps held at the release pose with the jaws still shut, before they open. The pin servo trails
# the hand with a steady-state error of its own: measured 12-13 in tools/cloth_fold_check.py, the lag sat
# at 2.5 cm through every trial, and the corner-pair distance at the moment of release scattered over
# 0.024-0.064 m while the settle afterwards moved it only a little. The fold is decided by where the
# corner is when it is let go, so the cure is to stand still until the pin catches up, not to carry further.
CLOTH_FOLD_HOLD_N = 3
CLOTH_RETREAT_UP_M = 0.30     # fold: hands this high above the table before going home
# ... but no higher than this (base_link frame z): a top-down hand far forward cannot reach 0.30 m over a tall table
# (12-10 sr33 DFM-2: dining table 18 cm taller than nine_dfm2's, hover_high 1.19 m, 0 of 1500 layouts plannable;
# the 6 accepted nine_dfm2 fold layouts used 1.012 m), and at least CLOTH_HIGH_MIN_ABOVE_M over the pinch hover
CLOTH_HIGH_MAX_Z = 1.02
CLOTH_HIGH_MIN_ABOVE_M = 0.05
CLOTH_YAWS = (0.0, 90.0, 45.0, -45.0, 135.0)   # top-down hand: finger axis in the base frame
# s5 verify only (reach_check.expand_batch sets SEARCH_CAP): a plan genie rejects tries every branch, which is most of
# verify's time. 12-14, 177 plans of 6 projects (cloth_in, liq1/2/3, grs, frc1): a block that completes did so by
# branch 75 at the latest (most at 0) while rejected ones ran 17-285; a cloth arm found its first branch within 14
# distinct IK branches, rejected ones ran 18-79. s8 (oracle_server) keeps the full search, and a plan verify passes
# finds the same branch there (the cap only cuts searches that found nothing yet).
SEARCH_CAP = None
VERIFY_BLOCK_BRANCHES = 120      # _plan_block: grasp branches tried per pass
VERIFY_CLOTH_BRANCHES = 40       # _plan_cloth: distinct IK branches tried per arm before the first one through the phases
CLOTH_ARM_CANDS = 6     # two-arm cloth fold: branches kept per arm, paired cheapest first under rules.ARM_ARM_CLEAR_M


def _cloth_world(cpl, am, lx, ly, dz=0.0):
    c, s = math.cos(math.radians(cpl.yaw_deg)), math.sin(math.radians(cpl.yaw_deg))
    top = float(cpl.xyz[2]) - (am.bottom_offset_m if am else 0.002)
    return [float(cpl.xyz[0]) + c * lx - s * ly, float(cpl.xyz[1]) + s * lx + c * ly, top + dz]


def cloth_step(prim, cpl, am, kpl=None, kam=None, ktarget=None, mode=None, over=None, hold=None) -> dict:
    """the phases (world hand points per arm, grip changes) of a cloth carry / fold; planned by _plan_cloth"""
    top = _cloth_world(cpl, am, 0, 0)[2]
    ph = []
    if prim == "cloth_carry":
        g = _cloth_world(cpl, am, 0.0, 0.0, CLOTH_GRASP_H)
        rim = float(kpl.xyz[2]) - kam.bottom_offset_m + float(kam.size_m[2])
        mode = mode or "in"
        k = list(ktarget) if ktarget else [float(kpl.xyz[0]), float(kpl.xyz[1]), rim]
        rel = rim + (CLOTH_COVER_ABOVE_RIM_M if mode == "cover" else CLOTH_IN_ABOVE_RIM_M)
        zc = max(top + CLOTH_HANG_M + 0.12, rel + 0.10, rim + CLOTH_HANG_M + 0.05)
        R = lambda p: {"right": [round(float(v), 4) for v in p]}  # noqa: E731
        ph = [{"name": "hover", "pts": R(g[:2] + [g[2] + CLOTH_HOVER_M])},
              {"name": "descend", "pts": R(g), "grip": "closed", "n": 3, "slow": True},
              {"name": "lift", "pts": R(g[:2] + [zc]), "slow": True},
              {"name": "carry", "pts": R(k[:2] + [zc]), "slow": True},
              {"name": "lower", "pts": R(k[:2] + [rel]), "grip": "closed", "n": 3, "slow": True},
              {"name": "settle", "pts": R(k[:2] + [rel]), "grip": "open", "n": 4},
              {"name": "retreat", "pts": R(k[:2] + [rel + 0.12])}]
        return {"op": "cloth", "mode": mode, "obj": cpl.asset_id, "hands": ["right"], "phases": ph, "table_z": top}
    # fold (both arms): pinch the two corners of the far edge, carry them over onto the near corners
    hx, hy = float(am.size_m[0]) / 2, float(am.size_m[1]) / 2
    return {"op": "cloth", "mode": "fold", "obj": cpl.asset_id, "hands": ["left", "right"], "table_z": top,
            "corners": {"hx": hx, "hy": hy, "inset": CLOTH_INSET_M,
                        "over": CLOTH_FOLD_OVER_M if over is None else float(over),
                        "hold": CLOTH_FOLD_HOLD_N if hold is None else int(hold)}, "cpl": {"xyz": list(cpl.xyz), "yaw": cpl.yaw_deg,
                                                                              "bottom_offset": am.bottom_offset_m}}


def cloth_fold_phases(s, stance) -> List[dict]:
    """fold phases for a base at stance: the far edge (cloth-local +-y, whichever is farther from the base) comes onto
    the near one; the hand on the base's left (+y) takes the left corner"""
    cp = s["cpl"]
    hx, hy, ins = s["corners"]["hx"], s["corners"]["hy"], s["corners"]["inset"]
    over = float(s["corners"].get("over", CLOTH_FOLD_OVER_M))
    hold = max(1, int(s["corners"].get("hold", CLOTH_FOLD_HOLD_N)))

    class _P:
        xyz, yaw_deg = cp["xyz"], cp["yaw"]

    class _A:
        bottom_offset_m = cp["bottom_offset"]
    far = None
    for sy in (1, -1):
        w = _cloth_world(_P, _A, 0.0, sy * hy)
        b = _yaw_to_base(stance, w)
        if far is None or b[0] > far[1]:
            far = (sy, b[0])
    sy = far[0]
    pts = {}
    for sx in (1, -1):
        g = _cloth_world(_P, _A, sx * (hx - ins), sy * (hy - ins), CLOTH_GRASP_H)
        t = _cloth_world(_P, _A, sx * (hx - ins), -sy * (hy - ins + over), CLOTH_GRASP_H)   # pinch mirrored across the fold line (+ overshoot): hy + ins put the corner 2*ins + over = 5 cm past the near one, dragged the towel over the table edge (12-05 L1/L3: towel on the floor, corner springback to 4.5-7 cm)
        side = "left" if _yaw_to_base(stance, g)[1] > _yaw_to_base(stance, _cloth_world(_P, _A, 0, 0))[1] else "right"
        pts[side] = (g, t)
    if set(pts) != {"left", "right"}:
        raise PlanError("cloth fold: both pinches on one side of the base")
    top = s["table_z"]

    def at(f):
        return {sd: [round(float(v), 4) for v in f(*pts[sd])] for sd in pts}
    mid = lambda g, t: [(g[0] + t[0]) / 2, (g[1] + t[1]) / 2, top + CLOTH_FOLD_ARC_M]  # noqa: E731
    high = max(min(top + CLOTH_RETREAT_UP_M, BASE_Z_M + CLOTH_HIGH_MAX_Z),
               top + CLOTH_GRASP_H + CLOTH_HOVER_M + CLOTH_HIGH_MIN_ABOVE_M)
    # approach high, then straight down: the joint-space approach to a low hover brushed the towel before the pinch
    # (12-05 accept L3/L4: corner moved 4 cm and the cloth lifted 1.6 cm before the grippers closed)
    return [{"name": "hover_high", "pts": at(lambda g, t: [g[0], g[1], high])},
            {"name": "hover", "pts": at(lambda g, t: [g[0], g[1], g[2] + CLOTH_HOVER_M]), "slow": True},
            {"name": "descend", "pts": at(lambda g, t: g), "grip": "closed", "n": 3, "slow": True},
            {"name": "lift", "pts": at(lambda g, t: [g[0], g[1], top + CLOTH_FOLD_LIFT_M]), "slow": True},
            {"name": "over", "pts": at(mid), "slow": True},
            {"name": "above", "pts": at(lambda g, t: [t[0], t[1], top + 0.07]), "slow": True},
            {"name": "lower", "pts": at(lambda g, t: [t[0], t[1], top + CLOTH_FOLD_REL_M]), "grip": "closed", "n": hold, "slow": True},
            # hold still with the jaws shut first: the pin servo trails the moving hand by 1-2.4 cm (12-05 L1: released
            # 2.4 cm short, corner 6.7 cm off); standing still it catches up
            {"name": "settle", "pts": at(lambda g, t: [t[0], t[1], top + CLOTH_FOLD_REL_M]), "grip": "open", "n": 4},
            # straight up well clear before the joint-space way home: the forearms swept the released towel off the table
            # (12-05 L2: the whole towel ended on the floor during cloth_home)
            {"name": "retreat", "pts": at(lambda g, t: [t[0], t[1], high])}]


def _plan_cloth(plan: dict, s: dict, stance, q0, home, log):
    """cloth phases -> executor steps: per arm one IK branch (top-down hand, finger yaw tried in CLOTH_YAWS) carries
    straight lines through all phase points; approach and return home in joint space; both arms merged per phase"""
    import numpy as np
    phases = s["phases"] if s.get("phases") else cloth_fold_phases(s, stance)
    waist = plan["init_state"]["body_state"]
    sides = list(s["hands"])
    rng = np.random.default_rng(0)
    cands, errs, arms = {}, [], {}
    arms_all = {sd: Arm(sd, waist, plan["ik_cfg"], plan.get("posture")) for sd in ("left", "right")}
    two = len(sides) > 1
    for sd in sides:
        arm = Arm(sd, waist, plan["ik_cfg"], plan.get("posture"))     # project robot.posture (false: filter off) like every other planner
        arms[sd] = arm
        P = [np.array(_yaw_to_base(stance, ph["pts"][sd])) for ph in phases]
        found, tried, capped = [], 0, False
        for yd in CLOTH_YAWS:
            if len(found) >= CLOTH_ARM_CANDS or capped:
                break
            Rc = frame([0, 0, -1], [math.cos(math.radians(yd)), math.sin(math.radians(yd)), 0])
            seen = set()
            for it in range(160):
                if len(found) >= CLOTH_ARM_CANDS:
                    break
                seed = np.array(q0, float)
                if it:                       # the start posture first: the branch nearest home moves least on the way
                    seed[arm.sl] = rng.uniform(arm.lo, arm.hi)
                try:
                    q = arm.solve(P[0], Rc, seed)
                except arm.IKErr:
                    continue
                key = tuple(np.round(q[arm.sl], 1))
                if key in seen or not arm.ok(q):
                    continue
                seen.add(key)
                tried += 1
                if SEARCH_CAP and not found and tried > VERIFY_CLOTH_BRANCHES:
                    capped = True
                    errs.append(f"{sd}: search capped after {VERIFY_CLOTH_BRANCHES} branches (s5 verify)")
                    break
                try:
                    app = _detour(arm, arms_all, q0, q)
                    segs, qq, Rk = [], q, Rc
                    for a_, b_ in zip(P[:-1], P[1:]):
                        # the hand may turn about the vertical between phases (the cloth pin keeps world offsets, the
                        # towel does not turn with the hand): first the current finger yaw, then the others
                        seg, last = None, None
                        for y2 in [None] + [v for v in CLOTH_YAWS]:
                            R1 = Rk if y2 is None else frame([0, 0, -1], [math.cos(math.radians(y2)), math.sin(math.radians(y2)), 0])
                            try:
                                seg = arm.march(a_, b_, R1, qq, R0=Rk, step=0.01)
                                Rk = R1
                                break
                            except PlanError as e2:
                                last = e2
                        if seg is None:
                            raise last
                        segs.append(seg)
                        qq = seg[-1]
                    hm = _detour(arm, arms_all, qq, home)
                except PlanError as e:
                    errs.append(f"{sd} yaw {yd:g}: {e}"[:100])
                    continue
                cost = float(np.abs(np.asarray(q)[arm.sl] - np.asarray(q0, float)[arm.sl]).max()) + arm.posture_cost([q, qq])
                found.append((cost, yd, (arm, app, segs, hm)))
        if not found:
            raise PlanError(f"cloth {s.get('mode')}: no {sd}-arm branch through the phases: " + "; ".join(errs[-3:]))
        cands[sd] = sorted(found, key=lambda v: v[0])

    def merged(pick):
        """the executed trajectory of this choice of branches (approach, phases, home), as the steps below build it"""
        tr = _merge_arms(q0, [(v[0], v[1]) for v in pick.values()])
        q = tr[-1]
        for i in range(len(phases) - 1):
            t = _merge_arms(q, [(v[0], v[2][i]) for v in pick.values()])
            tr += t
            q = t[-1]
        return tr + _merge_arms(q, [(v[0], v[3]) for v in pick.values()])

    # the arms are solved one at a time (a lone arm may sweep through the resting one too): keep the cheapest choice
    # whose capsules stay rules.ARM_ARM_CLEAR_M apart along the whole executed motion
    import itertools
    combos = sorted((sum(cands[sd][k][0] for sd, k in zip(sides, ks)), ks)
                    for ks in itertools.product(*[range(len(cands[sd])) for sd in sides]))
    sel, worst = None, None
    for _, ks in combos:
        pick = {sd: cands[sd][k][2] for sd, k in zip(sides, ks)}
        gap, at = arms_gap(arms_all, merged(pick), stride=2)
        if gap >= rules.ARM_ARM_CLEAR_M:
            sel = pick
            log(f"[primitives] cloth {s.get('mode')} {'+'.join(sides)}: branch {ks} of {[len(cands[sd]) for sd in sides]}, "
                f"finger yaw {[cands[sd][k][1] for sd, k in zip(sides, ks)]}, arms {gap:.3f} m apart")
            break
        worst = gap if worst is None else max(worst, gap)
    if sel is None:
        raise PlanError(f"cloth {s.get('mode')}: the two arms come within {worst:.3f} m of each other "
                        f"(< {rules.ARM_ARM_CLEAR_M} m) on every branch choice ({len(combos)})")
    both = len(sides) > 1
    grip = lambda g, n: ({"kind": "grip", "grip": g, "n": n, "both": True} if both else _grip(g, n))  # noqa: E731
    out = [_jt(_merge_arms(q0, [(v[0], v[1]) for v in sel.values()]), "cloth_approach")]
    q = out[-1]["traj"][-1]
    for i, ph in enumerate(phases[1:]):
        tr = _merge_arms(q, [(v[0], v[2][i]) for v in sel.values()])
        out.append(_jt(tr, f"cloth_{ph['name']}", slow=bool(ph.get("slow"))))
        q = tr[-1]
        if ph.get("grip"):
            out.append(grip(ph["grip"], int(ph.get("n", 3))))
    tr = _merge_arms(q, [(v[0], v[3]) for v in sel.values()])
    out.append(_jt(tr, "cloth_home"))
    return out, list(stance), np.asarray(tr[-1], float)


# body grasp (round glass / carafe held around its body): a low fill only reaches the rim well past 90 deg; at the
# 85 deg floor the reference solution poured nothing (12-06 clean-clone LIQ-1: wrist stopped at 86.7 deg on 3 of 3
# layouts, in_src stayed 1.0). s5 keeps only stances that turn the container this far. Project tasks.pour.min_tilt_deg /
# hold_pts still override.
POUR_BODY_MIN_TILT_DEG = 100.0
POUR_BODY_HOLD_PTS = 100
POUR_BODY_DESCEND_DEG = 60.0  # body grasp: the lip reaches the mouth centre at this tilt (its bottom swings back / up)
POUR_TABLE_CLEAR_M = 0.02     # body grasp: the source's lowest point stays this far above the table it stands on
POUR_RIM_CLEAR_M = 0.015      # body grasp: pre-pour lip this far outside the receiver's outer radius
POUR_RIM_V_CLEAR_M = 0.01     # and this far above its rim while it moves in over it


NECK_RATIO = 0.6              # source mouth radius below this share of its body radius: a necked container (bottle)


def _r_out(ra, hid, assets) -> float:
    """the receiver's outer *shell* radius: how far the pre-pour source must stay from the mouth centre not to touch
    it. The footprint's half-width is exact for a round body and right for a handled one too (the handle is one axis).
    fluid.cavity's r_out measures the cavity, not the shell, and is the distance to the *corner* of its bounding box:
    it both overstates a handled cup by sqrt(2) (12-12 LIQ-2: a 9.1 x 7.2 cm coffee cup read 6.76 cm instead of
    3.7 cm) and understates a thick-walled bowl (LIQ-2 L0: a 21.6 cm bowl read 9.6 cm instead of 10.8 cm, so the
    pre-pour cup stood ON its rim -- contacts ['Cup','Target'] from t=27.8 s with up to 98 N, 6 cm of shove, all
    before a drop was poured). Neither container's cavity says anything about its outside, so do not read it here."""
    return max(ra.size_m[0], ra.size_m[1]) / 2 if ra else 0.06


def pour_clearance(H: float, mouth_h: float, r_out: float, r_src: float = 0.0, r_lip: float = 0.0,
                   r_in: float = 0.0):
    """(clear, pre_up, pre_back, descend) for a source H tall (rim = lip) pouring into a receiver of outer radius
    r_out whose mouth is mouth_h above the table.

    Tilting about the lip by th puts the source's lowest point H cos(th) below it, and the descend walks the lip in
    from pre_back to the mouth centre, so two floors have to be kept, both measured from the lip at mouth + clear
    + pre_up * f:
      * the table, always (12-04: a 19 cm carafe over a 7 cm cup would have pushed its bottom through it);
      * the receiver's own RIM, wherever the source's footprint still overhangs its shell. A source wider than the
        standoff it ends at cannot be tilted over the mouth at lip height: its body sweeps into the rim. 12-12
        LIQ-2 L0 is the case -- a 14 cm mug over an 18 cm bowl, lip 4.5 cm out, so at the end of the descend its
        body reached 11.5 cm from the mouth centre against the bowl's 9.1 cm shell. It rode the rim from t=21.5 s
        (states.jsonl: contacts ['Cup','Target'] unbroken through the pour) and shoved the bowl 4.4 cm. Pouring
        from 6 cm over the rim instead of 2 cm is what a hand does with a wide cup, and it is the only way up.
    """
    desc = POUR_BODY_DESCEND_DEG
    pre_back = max(POUR_PRE_BACK_M, r_out + POUR_RIM_CLEAR_M + max(0.0, r_src - r_lip))

    # Only the END of the descend is judged against the rim, where the model is sound: the lip is over the mouth
    # centre, so the source's body is centred r_lip out and reaches r_lip + r_src. If that is past the mouth's inner
    # radius the body cannot go down beside the lip without landing on the wall. In between, the source is tilting
    # and leaning away, and the crude "widest point, lowest point" pair is far too pessimistic to use: at 30 deg
    # it would forbid the pours of LIQ-1 and LIQ-3, which touch nothing (LIQ-3 L0's glass first touches its bowl at
    # t=151 s, long after the pour, at 47 N).
    on_ring = bool(r_in and r_lip + r_src > r_in + POUR_RIM_V_CLEAR_M and r_lip - r_src < r_out)
    drop = H * math.cos(math.radians(desc))
    clear = max(POUR_LIP_CLEAR_M, drop + POUR_TABLE_CLEAR_M - mouth_h,
                drop + POUR_RIM_V_CLEAR_M if on_ring else 0.0)
    pre_up = 0.0
    for k in range(0, int(desc) + 1, 5):
        f = 1.0 - k / desc
        if f > 1e-6:                                # the table, all the way down
            pre_up = max(pre_up, (H * math.cos(math.radians(k)) + POUR_TABLE_CLEAR_M - mouth_h - clear) / f)
    return round(clear, 4), round(max(0.0, pre_up), 4), round(pre_back, 4), desc


def pour_step(aid, hid, src_pl, dst_pl, assets, mode: str = "side") -> dict:
    """plan step of pour(obj, container): receiver mouth centre (world), spout lip in the source's frame (the rim point
    farthest from its grasp, at its top), source yaw. Cavities from the assets' Wall_* colliders (bmkgen/fluid.py),
    the bounding box when there are none."""
    sa, ra = assets.get(aid), assets.get(hid)
    rc_ = None
    try:
        from .genie_task import fluid_cavity
        rc_ = fluid_cavity(ra.usd)
        mouth, cxy = rc_["mouth"], rc_["c"]
    except Exception:  # noqa: BLE001 - no colliders readable: bbox top / centre
        mouth, cxy = (ra.size_m[2] if ra else 0.15), [0.0, 0.0]
    sc = None
    try:
        from .genie_task import fluid_cavity
        sc = fluid_cavity(sa.usd)
        lo, hi = sc["lo"], sc["hi"]
    except Exception:  # noqa: BLE001
        sz = list(sa.size_m) if sa else [0.1, 0.1, 0.1]
        lo, hi = [-sz[0] / 2, -sz[1] / 2, 0.0], [sz[0] / 2, sz[1] / 2, sz[2]]
    if mode == "body":
        # body grasp (round container, no spout: 12-04 nine_liq): pour over the rim point facing the receiver
        ys = math.radians(src_pl.yaw_deg)
        dw = [dst_pl.xyz[0] - src_pl.xyz[0], dst_pl.xyz[1] - src_pl.xyz[1]]
        d = [math.cos(ys) * dw[0] + math.sin(ys) * dw[1], -math.sin(ys) * dw[0] + math.cos(ys) * dw[1]]
    else:
        g = (sa.grasps[0].pos if sa and sa.grasps else [lo[0], 0.0, 0.0])
        d = [-g[0], -g[1]]                              # spout: away from the handle / grasp
    n = math.hypot(*d) or 1.0
    d = [d[0] / n, d[1] / n]
    if mode == "body":
        cc = sc["c"] if sc else [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]
        r_rim = min(hi[0] - lo[0], hi[1] - lo[1]) / 2
        if sc and float(sc.get("r_in") or 0.0) > 0 and sc["r_in"] < NECK_RATIO * r_rim:
            r_rim = float(sc["r_in"])       # a bottle pours over its mouth, not its body (12-16 cola bottle: body 3.5 cm,
            #                                 mouth 1.2 cm: the planned lip was 2.3 cm off the one pour_sim_test aimed)
        lip = [cc[0] + d[0] * r_rim, cc[1] + d[1] * r_rim, hi[2]]
    else:
        ext = max((x * d[0] + y * d[1]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]))
        lip = [d[0] * ext, d[1] * ext, hi[2]]
    try:
        body = {"c": sc["c"], "r": sc["r_ring"] + 0.005}           # the jug's wall ring (spout / handle stick out)
    except Exception:  # noqa: BLE001
        body = {"c": [0.0, 0.0], "r": min(hi[0] - lo[0], hi[1] - lo[1]) / 2}
    yw = math.radians(dst_pl.yaw_deg)
    c = [dst_pl.xyz[0] + math.cos(yw) * cxy[0] - math.sin(yw) * cxy[1], dst_pl.xyz[1] + math.sin(yw) * cxy[0] + math.cos(yw) * cxy[1]]
    clear, pre_up, pre_back, desc = POUR_LIP_CLEAR_M, POUR_PRE_UP_M, POUR_PRE_BACK_M, POUR_DESCEND_DEG
    if mode == "body":
        # the lip is the source's rim point, but a handle / spout reaches further: both the standoff and the two
        # floors are measured from the source's widest point, or the part sticking out past the lip rests on the
        # receiver (12-12 LIQ-2 L0: the mug's footprint is 14.0 x 10.4 cm, lip 4.4 cm out). Both radii come from the
        # asset origin, which s0 puts at the footprint's bbox centre (schema AssetMeta.usd): the cavity centre is a
        # different origin, and mixing the two costs a centimetre of standoff.
        r_src = max(sa.size_m[0], sa.size_m[1]) / 2 if sa else 0.05
        clear, pre_up, pre_back, desc = pour_clearance(hi[2] - lo[2], dst_pl.xyz[2] + mouth - (src_pl.xyz[2] + lo[2]),
                                                       _r_out(ra, hid, assets), r_src, math.hypot(lip[0], lip[1]),
                                                       float((rc_ or {}).get("r_in") or 0.0))
    return {"op": "pour", "obj": aid, "container": hid, "mouth": [c[0], c[1], dst_pl.xyz[2] + mouth],
            "lip_local": [round(v, 4) for v in lip], "spout_local": [round(d[0], 4), round(d[1], 4)],
            "obj_yaw": src_pl.yaw_deg, "obj_xyz": list(src_pl.xyz), "tilt_deg": POUR_TILT_DEG,
            "min_tilt_deg": POUR_BODY_MIN_TILT_DEG if mode == "body" else POUR_MIN_TILT_DEG, "descend_deg": desc, "clear": clear,
            "pre_up": pre_up, "pre_back": pre_back, "hold_pts": POUR_BODY_HOLD_PTS if mode == "body" else POUR_HOLD_PTS,
            "body": body, "mode": mode, "src_h": round(hi[2] - lo[2], 4),
            "src_r": round(max(sa.size_m[0], sa.size_m[1]) / 2 if sa else 0.05, 4), "dst_r": round(_r_out(ra, hid, assets), 4),
            "aabb_c": [round((lo[0] + hi[0]) / 2, 4), round((lo[1] + hi[1]) / 2, 4)]}


# ============================================================================ arm planning (container)
class PlanError(Exception):
    pass


_G = {}


def _genie(ik_cfg: str):
    """genie HardIKFKSolver + WaistChain (only inside the geniesim4 container)"""
    if ik_cfg in _G:
        return _G[ik_cfg]
    import contextlib
    import io
    import sys
    import os
    sys.path.insert(0, (os.environ.get("BMKGEN_GENIE_ROOT") or "/workspace") + "/source/geniesim_benchmark/src")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from geniesim_benchmark.utils.hard_ik import HardIKFKSolver, IKConvergenceError
        from geniesim_benchmark.utils.waist_kinematics import WaistChain, _parse_chain
        sv = HardIKFKSolver(robot_cfg=ik_cfg)
    _memo_fk(sv)
    _G[ik_cfg] = (sv, IKConvergenceError, _fast_chain_class(WaistChain), _parse_chain)
    return _G[ik_cfg]


FK_MEMO = 8192      # joint vectors remembered per solver (FIFO)


def _memo_fk(sv):
    """remember genie's FK by exact joint values on this solver instance: HardIKFKSolver._fk (the SDK FK, used by
    its IK residual) and compute_eef (both arms + scipy from_matrix / as_quat). The planner asks for the same joints
    again and again - compute_eef(seed) in Arm._solve_raw, then the residual of the seed inside the solve, fk() of
    the result, elbow_fix's Jacobian around it. 12-14 profile of 2 failing dt_cloth_in expands (142 s):
    from_matrix 931 k calls 62 s, _fk 658 k calls. A pure function of q, so the results are the same bits.
    BMKGEN_FK_MEMO=0: off."""
    import os
    if os.environ.get("BMKGEN_FK_MEMO", "1") == "0" or getattr(sv, "_bmkgen_memo", False):
        return
    import copy
    import numpy as np
    fk0, eef0 = getattr(sv, "_fk", None), getattr(sv, "compute_eef", None)
    if fk0 is None or eef0 is None:
        return
    fk_c, eef_c = {}, {}

    def _put(c, k, v):
        if len(c) >= FK_MEMO:
            c.pop(next(iter(c)))
        c[k] = v

    def _fk(side, q):
        k = (side, np.asarray(q, float).tobytes())
        m = fk_c.get(k)
        if m is None:
            m = fk0(side, q)
            _put(fk_c, k, m)
        return m.copy()

    def compute_eef(arm_joint_states):
        k = np.asarray(arm_joint_states, float).tobytes()
        e = eef_c.get(k)
        if e is None:
            e = eef0(arm_joint_states)
            _put(eef_c, k, e)
        if isinstance(e, dict) and all(isinstance(v, list) for v in e.values()):
            return {k: list(v) for k, v in e.items()}        # {side: [x y z qw qx qy qz]} of floats
        return copy.deepcopy(e)

    sv._fk, sv.compute_eef, sv._bmkgen_memo = _fk, compute_eef, True


_FAST_CHAIN = {}


def _rotvec_matrix(rv):
    """Rotation.from_rotvec(rv).as_matrix() of scipy's compiled backend, step for step in scalar math: bit-identical
    there (12-14: 300 000 random axes / angles in the geniesim4 container, scipy 1.17, 0 mismatches). Bit-identical
    matters: the planner branches on thresholds and rounds joint keys, so a 1e-15 difference picked another branch
    for 5 of 12 plannable dt_cloth_in plans (0.28 rad apart) - reference solutions s8 had accepted would change."""
    import math
    import numpy as np
    x, y, z = float(rv[0]), float(rv[1]), float(rv[2])
    angle = math.sqrt(x * x + y * y + z * z)
    if angle <= 1e-3:
        a2 = angle * angle
        scale = 0.5 - a2 / 48 + a2 * a2 / 3840
    else:
        scale = math.sin(angle / 2) / angle
    qx, qy, qz, qw = x * scale, y * scale, z * scale, math.cos(angle / 2)
    x2, y2, z2, w2 = qx * qx, qy * qy, qz * qz, qw * qw
    xy, zw, xz, yw, yz, xw = qx * qy, qz * qw, qx * qz, qy * qw, qy * qz, qx * qw
    return np.array([[x2 - y2 - z2 + w2, 2 * (xy - zw), 2 * (xz + yw)],
                     [2 * (xy + zw), -x2 + y2 - z2 + w2, 2 * (yz - xw)],
                     [2 * (xz - yw), 2 * (yz + xw), -x2 - y2 + z2 + w2]])


def _rotvec_exact() -> bool:
    """is _rotvec_matrix bit-identical to this process's scipy? (another scipy version may round differently)"""
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    rng = np.random.default_rng(12)
    for i in range(300):
        a = rng.normal(size=3)
        rv = a / np.linalg.norm(a) * float(rng.uniform(-3.2, 3.2) if i % 5 else rng.uniform(-2e-3, 2e-3))
        if not np.array_equal(R.from_rotvec(rv).as_matrix(), _rotvec_matrix(rv)):
            return False
    return True


def _fast_chain_class(WaistChain):
    """genie's WaistChain with the same transform(), bit for bit, without scipy's per-call overhead: the joint
    rotation by _rotvec_matrix, and the product of the leading joints kept while their values repeat (an Arm's waist
    never moves). 12-14 profile of 43 dt_cloth_in expands (1060 s): WaistChain.transform 376 s cumulative over
    1.76 M calls (elbow_out 233 s, link_points / arms_gap 152 s), nearly all of it scipy's array-api overhead.
    Falls back to genie's class when this scipy is not bit-identical (_rotvec_exact) or BMKGEN_FAST_CHAIN=0."""
    import os
    if os.environ.get("BMKGEN_FAST_CHAIN", "1") == "0":
        return WaistChain
    if WaistChain in _FAST_CHAIN:
        return _FAST_CHAIN[WaistChain]
    if not _rotvec_exact():
        _FAST_CHAIN[WaistChain] = WaistChain
        return WaistChain
    import numpy as np

    class FastChain(WaistChain):
        def _prep(self):
            self._fj = [(j["origin"], j["type"], j["axis"], j["name"]) for j in self._joints]
            self._lv, self._cum = None, [None] * len(self._fj)

        def transform(self, joint_positions):
            if not hasattr(self, "_fj"):
                self._prep()
            J, get = self._fj, joint_positions.get
            vals = [0.0 if kind == "fixed" else float(get(name, 0.0)) for _, kind, _, name in J]
            start, last = 0, self._lv
            if last is not None:
                while start < len(J) and vals[start] == last[start]:
                    start += 1
            mat = np.eye(4) if start == 0 else self._cum[start - 1]
            for i in range(start, len(J)):          # the same products as WaistChain.transform, in the same order
                origin, kind, axis, _ = J[i]
                mat = mat @ origin
                if kind != "fixed":
                    step = np.eye(4)
                    if kind == "prismatic":
                        step[:3, 3] = axis * vals[i]
                    else:
                        step[:3, :3] = _rotvec_matrix(axis * vals[i])
                    mat = mat @ step
                self._cum[i] = mat
            self._lv = vals
            return mat.copy()

    _FAST_CHAIN[WaistChain] = FastChain
    return FastChain


def _urdf_limits(urdf: str, names: List[str]):
    import xml.etree.ElementTree as ET
    root = ET.parse(urdf).getroot()
    lim = {}
    for j in root.findall("joint"):
        if j.get("name") in names and j.find("limit") is not None:
            lim[j.get("name")] = (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
    import numpy as np
    return np.array([lim[n][0] for n in names]), np.array([lim[n][1] for n in names])


def frame(z, x):
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    z = np.asarray(z, float); z = z / np.linalg.norm(z)
    x = np.asarray(x, float); x = x - (x @ z) * z; x = x / np.linalg.norm(x)
    return R.from_matrix(np.column_stack([x, np.cross(z, x), z]))


class Arm:
    """one G2 arm (right / left) with the waist fixed at the init body state; poses = gripper centre in base_link"""

    def __init__(self, side: str, waist, ik_cfg: str, posture=None):
        import contextlib
        import io
        import numpy as np
        self.np = np
        self.side = side
        sv, self.IKErr, WC, parse = _genie(ik_cfg)
        self.sv = sv
        self.ik_cfg = ik_cfg
        urdf = str(sv.urdf_path)
        s = "r" if side == "right" else "l"
        self.wc = WC(parse(urdf))
        self.e2c = WC(parse(urdf, f"arm_{s}_end_link", f"gripper_{s}_center_link")).transform({})
        from . import dexhand
        if dexhand.ACTIVE != "gripper":       # dexterous hand: its pinch centre (tools/dexhand/build_g2_sharpa.py)
            self.e2c = np.array(dexhand.model(dexhand.ACTIVE)["sides"][side]["e2c"], float)
        self.elb = WC(parse(urdf, "base_link", f"arm_{s}_link4"))
        self.jn = [f"idx{6 if s == 'r' else 2}{k}_arm_{s}_joint{k}" for k in range(1, 8)]
        self.lo, self.hi = _urdf_limits(urdf, self.jn)
        self.sl = slice(7, 14) if side == "right" else slice(0, 7)
        self.waist = list(waist)
        self.Tab = self.wc.transform(dict(zip(self.wc.actuated_joint_names, self.waist)))
        self._quiet = lambda: contextlib.redirect_stdout(io.StringIO())
        from . import posture as _PO
        # human-like posture filter (bmkgen/posture.py): a violation kills the branch like a joint limit
        pr = _PO.plan_rules(posture, ik_cfg)          # posture = plan["posture"] (project robot.posture)
        self.posture = _PO.Posture(urdf, side, self.waist, pr) if pr is not None else None

    def _eef6(self, e):
        from scipy.spatial.transform import Rotation as R
        qq = e[3:]
        return self.np.r_[e[:3], R.from_quat([qq[1], qq[2], qq[3], qq[0]]).as_euler("xyz")]

    def solve(self, c, Rc, seed):
        q = self._solve_raw(c, Rc, seed)
        if not self.ok(q) and self.elbow_out(q) > -ELBOW_FIX_MAX_M:
            q = self.elbow_fix(q, c, Rc)
        return q

    def _solve_raw(self, c, Rc, seed):
        from scipy.spatial.transform import Rotation as R
        np = self.np
        Tc = np.eye(4); Tc[:3, :3] = Rc.as_matrix(); Tc[:3, 3] = c
        Te = np.linalg.inv(self.Tab) @ (Tc @ np.linalg.inv(self.e2c))
        tgt = np.r_[Te[:3, 3], R.from_matrix(Te[:3, :3]).as_euler("xyz")]
        with self._quiet():
            e = self.sv.compute_eef(list(seed))
        row = np.r_[self._eef6(e["left"]), tgt, 0, 0] if self.side == "right" else np.r_[tgt, self._eef6(e["right"]), 0, 0]
        with self._quiet():
            return np.array(self.sv.eef_actions_to_joint([row], list(seed), [])[0][:14], float)

    def _pose6(self, q):
        p, Rr = self.fk(q)
        return p, Rr

    def _fix_pen(self, q, target):
        """penalty >= 0 of the keep-out / joint-margin constraints (0 = ok() with `target` extra room) and its gradient
        over the 7 arm joints (elbow by finite differences, joints analytic)"""
        np = self.np
        r = np.asarray(q, float)[self.sl]
        m = JOINT_MARGIN + ELBOW_FIX_JOINT_ROOM
        lo_v, hi_v = np.maximum(0.0, self.lo + m - r), np.maximum(0.0, r - (self.hi - m))
        e = self.elbow_out(q)
        ev = max(0.0, target - e)
        pen = ev * ev + float((lo_v ** 2).sum() + (hi_v ** 2).sum())
        g = -2.0 * lo_v + 2.0 * hi_v
        if ev > 0:
            h = 1e-4
            for j in range(7):
                qd = np.asarray(q, float).copy()
                qd[self.sl.start + j] += h
                g[j] += -2.0 * ev * (self.elbow_out(qd) - e) / h
        return pen, g

    def elbow_fix(self, q, c, Rc, target=None, iters=16, h=1e-4):
        """move a solution back inside the plan's limits (elbow keep-out ELBOW_ABS_Y_MIN, JOINT_MARGIN) through the
        arm's null space (7 joints, 6-dof pose). The genie IK leaves the redundant swivel wherever the seed drifted,
        while s5 (reach_check, kin.PoseTracker) keeps a branch inside the limits (12-10 sr33 LIQ-1/2, FRC-2: plan_error
        elbow_out -0.000 .. -0.014, then wrist joint 6 at its margin during the pour tilt, on layouts s5 passed). The
        pose is held: every null-space step is followed by an exact re-solve. Returns the input q unless ok()"""
        np = self.np
        target = ELBOW_FIX_TARGET_M if target is None else target
        q0 = np.asarray(q, float)
        qb = q0.copy()
        for _ in range(iters):
            pen, g = self._fix_pen(qb, target)
            if pen <= 0:
                break
            p0, R0 = self.fk(qb)
            J = np.zeros((6, 7))
            for j in range(7):
                qd = qb.copy()
                qd[self.sl.start + j] += h
                p1, R1 = self.fk(qd)
                J[:3, j] = (p1 - p0) / h
                J[3:, j] = (R1 * R0.inv()).as_rotvec() / h
            Nm = np.eye(7) - np.linalg.pinv(J, rcond=1e-3) @ J
            dq = -(Nm @ g)
            gn = float(-(g @ dq))
            if gn < 1e-9:
                break
            dq = dq * min(pen / gn, 0.15 / max(1e-9, float(np.abs(dq).max())))   # Newton step on the penalty, capped
            qn = qb.copy()
            qn[self.sl] = qn[self.sl] + dq
            try:
                qn = self._solve_raw(c, Rc, qn)
            except self.IKErr:
                break
            if np.abs(qn - qb).max() > 0.5 or self._fix_pen(qn, target)[0] >= pen:
                break
            qb = qn
        return qb if self.ok(qb) else q0

    def fk(self, q):
        from scipy.spatial.transform import Rotation as R
        np = self.np
        with self._quiet():
            e = self.sv.compute_eef(list(q))[self.side]
        T = np.eye(4); T[:3, :3] = R.from_quat([e[4], e[5], e[6], e[3]]).as_matrix(); T[:3, 3] = e[:3]
        C = self.Tab @ T @ self.e2c
        return C[:3, 3], R.from_matrix(C[:3, :3])

    def link_points(self, q):
        """base_link positions of shoulder (link2), elbow (link4), wrist (link6), flange (end_link), gripper centre"""
        np = self.np
        if not hasattr(self, "_lc"):
            WC, parse = _genie(self.ik_cfg)[2:4]
            urdf = str(self.sv.urdf_path)
            s = "r" if self.side == "right" else "l"
            self._lc = [WC(parse(urdf, "base_link", f"arm_{s}_{k}")) for k in ("link2", "link4", "link6", "end_link")]
        js = dict(zip(self.wc.actuated_joint_names, self.waist)); js.update(dict(zip(self.jn, np.asarray(q)[self.sl])))
        Ts = [c.transform(js) for c in self._lc]
        return np.array([T[:3, 3] for T in Ts] + [(Ts[-1] @ self.e2c)[:3, 3]])     # gripper centre = flange @ e2c

    def elbow_out(self, q):
        """signed distance of the elbow beyond ELBOW_ABS_Y_MIN on its own side (>= 0 is fine)"""
        js = dict(zip(self.wc.actuated_joint_names, self.waist)); js.update(dict(zip(self.jn, q[self.sl])))
        y = float(self.elb.transform(js)[1, 3])
        return (-y if self.side == "right" else y) - ELBOW_ABS_Y_MIN

    def ok(self, q):
        r = self.np.asarray(q[self.sl])
        return self.elbow_out(q) >= 0 and self.np.all(r > self.lo + JOINT_MARGIN) and self.np.all(r < self.hi - JOINT_MARGIN)

    def posture_error(self, qs, ends_up=None, prev=None) -> Optional[str]:
        """None or 'posture: <criterion> ...' for arm postures qs (n, 14) (posture.Posture; ends_up = height of the
        motion's end points above the shoulder, None = each frame's own); prev = the point before qs[0] (jump)"""
        if self.posture is None:
            return None
        from . import posture as _PO
        np = self.np
        Q7 = np.atleast_2d(np.asarray(qs, float))[:, self.sl]
        if prev is not None:
            seq = np.concatenate([np.asarray(prev, float)[None, self.sl], Q7])
            ok = _PO.jump_ok(seq[:-1], seq[1:], self.posture.R)
            if not ok.all():
                k = int(np.argmin(ok))
                return f"posture: jump {np.abs(seq[k + 1] - seq[k]).max():.2f} rad @{k}"
        return self.posture.violation(Q7, ends_up)

    def posture_cost(self, path) -> float:
        """branch ranking term: rules.POSTURE_BRANCH_W x soft penalty of the pre-grasp and grasp postures"""
        if self.posture is None:
            return 0.0
        Q7 = self.np.array([path[0][self.sl], path[-1][self.sl]], float)
        return float(rules.POSTURE_BRANCH_W * self.posture.soft_penalty(Q7).sum())

    def march(self, p0, p1, R1, seed, R0=None, step=0.02):
        from scipy.spatial.transform import Rotation as R, Slerp
        np = self.np
        R0 = R1 if R0 is None else R0
        n = max(1, int(np.ceil(np.linalg.norm(np.subtract(p1, p0)) / step)), int(np.ceil(np.degrees((R1 * R0.inv()).magnitude()) / 6.0)))
        sl = Slerp([0, 1], R.concatenate([R0, R1]))
        q, out = np.asarray(seed, float), []
        up = float(self.posture.up_of_base([p0, p1]).max()) if self.posture is not None else None
        for k in range(1, n + 1):
            qp = q
            try:
                q = self.solve(np.asarray(p0) + np.subtract(p1, p0) * k / n, sl(k / n), q)
            except self.IKErr as e:
                raise PlanError(f"IK no convergence @{k}/{n}: {e}"[:160])
            if not self.ok(q):
                r = self.np.asarray(q[self.sl])
                lim = [j + 1 for j in range(7) if not (self.lo[j] + JOINT_MARGIN < r[j] < self.hi[j] - JOINT_MARGIN)]
                raise PlanError(f"elbow / joint limit @{k}/{n}: elbow_out {self.elbow_out(q):.3f} joints at limit {lim}")
            pe = self.posture_error(q[None], up, prev=qp)
            if pe:
                raise PlanError(f"{pe} @{k}/{n}")
            if self.hits_keepout([q]):
                raise PlanError(f"crosses the open door @{k}/{n}")
            out.append(q.copy())
        return out

    def chain(self, seed, pts, Rc, R0=None):
        out, q = [], self.np.asarray(seed, float)
        for k, (p0, p1) in enumerate(zip(pts[:-1], pts[1:])):
            seg = self.march(p0, p1, Rc, q, R0=R0 if k == 0 else None)
            out += seg
            q = seg[-1]
        return out

    def branches(self, g, Rc, back_pts, home, n=240, rng_seed=0):
        np = self.np
        rng = np.random.default_rng(rng_seed)
        out, seen = [], set()
        for _ in range(n):
            seed = np.array(home, float); seed[self.sl] = rng.uniform(self.lo, self.hi)
            try:
                q = self.solve(g, Rc, seed)
            except self.IKErr:
                continue
            key = tuple(np.round(q[self.sl], 1))
            if key in seen or not self.ok(q) or self.posture_error(q[None]):
                continue
            seen.add(key)
            try:
                seg = self.chain(q, [g] + list(back_pts), Rc)
            except PlanError:
                continue
            path = ([q] + seg)[::-1]
            out.append((float(np.abs(path[0][self.sl] - np.asarray(home)[self.sl]).max()) + self.posture_cost(path), path))
        out.sort(key=lambda v: v[0])
        return [p for _, p in out]

    def hits_keepout(self, qs) -> bool:
        """does any arm link cross the keep-out slab (an open door leaf) on this route? The hand alone is not
        enough: 12-12 a route that carried the hand 6 cm over the door's top edge still swept the leaf from 42 deg
        to its 105 deg stop with the forearm."""
        k = getattr(self, "keepout", None)
        if not k:
            return False
        np = self.np
        h, u0, sg, W, z0, z1, m, amax = k["h"], k["u0"], k["sign"], k["W"], k["z0"], k["z1"], k["m"], k["a_max"]
        v0 = np.array([-u0[1], u0[0]])
        qs = list(qs)
        for q in qs[::1 if len(qs) <= 120 else 2]:
            L = self.link_points(q)
            for a, b in zip(L[:-1], L[1:]):
                for t in np.linspace(0.0, 1.0, 7):
                    pt = a + (b - a) * t
                    if not (z0 - m <= pt[2] <= z1 + m):
                        continue
                    d = pt[:2] - h
                    r = float(np.linalg.norm(d))
                    if r > W + m:
                        continue
                    # the door is somewhere in [0, a_max]: keep out of the whole wedge it may be in
                    ang = sg * math.degrees(math.atan2(float(d @ v0), float(d @ u0)))
                    dd = math.degrees(m / max(r, 0.05))
                    if -dd <= ang <= amax + dd:
                        return True
        return False

    def interp(self, q0, q1, max_dq=0.06):
        np = self.np
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = max(1, int(np.ceil(np.abs(q1 - q0).max() / max_dq)))
        out = [q0 + (q1 - q0) * k / n for k in range(1, n + 1)]
        if self.hits_keepout([q0] + out):
            raise PlanError("joint interpolation crosses the open door")
        for q in out:
            if self.elbow_out(q) < -0.05:            # 5 cm slack on the way (still outside the torso)
                raise PlanError(f"joint interpolation: elbow {self.elbow_out(q):.3f}")
        if self.posture is not None and out:
            up = float(self.posture.hand_up(np.array([q0[self.sl], q1[self.sl]])).max())
            pe = self.posture_error(np.array(out), up)
            if pe:
                raise PlanError(f"{pe} (joint interpolation)")
        return out


def _moves(prim) -> bool:
    """a dynamic rigid body or an articulation root. genie_sim scenes (laboratory_2, home_*) author RigidBodyAPI on
    every piece of furniture with physics:rigidBodyEnabled = false (static); those stay in the scene cloud
    (2026-11-29: pruning them left 0 points, so drive / arm clearance was silently off in every genie scene)"""
    from pxr import UsdPhysics
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        en = prim.GetAttribute("physics:rigidBodyEnabled")
        return not (en and en.HasAuthoredValue() and en.Get() is False)
    return prim.HasAPI(UsdPhysics.ArticulationRootAPI)


class SceneCloud:
    """static colliders of the scene USD (meshes with a collision API, not under a rigid body) sampled into a point
    cloud (<= SAMPLE_M spacing, world frame) for clearance queries of the carried object / arm along the drive"""
    SAMPLE_M = 0.02
    DEDUP_M = 0.005               # one point per 5 mm voxel (an actual point, distances stay exact to within the voxel)

    def __init__(self, usd: str, z_range=(0.05, 2.3)):
        import numpy as np
        from pxr import Usd, UsdGeom, UsdPhysics
        from scipy.spatial import cKDTree
        st = Usd.Stage.Open(usd)
        tris = []
        it = iter(Usd.PrimRange(st.GetPseudoRoot()))
        for prim in it:
            if _moves(prim):
                it.PruneChildren()                       # dynamic objects / articulations move: not static scene
                continue
            if not prim.IsA(UsdGeom.Mesh):
                continue
            q, coll = prim, False
            while q and q.GetPath() != q.GetPath().absoluteRootPath:
                if q.HasAPI(UsdPhysics.CollisionAPI):
                    coll = True
                    break
                q = q.GetParent()
            if not coll:
                continue
            m = UsdGeom.Mesh(prim)
            P = np.array(m.GetPointsAttr().Get() or [], float)
            if not len(P):
                continue
            X = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0))
            P = (np.c_[P, np.ones(len(P))] @ X)[:, :3]
            cnt = np.array(m.GetFaceVertexCountsAttr().Get()); idx = np.array(m.GetFaceVertexIndicesAttr().Get())
            starts = np.r_[0, np.cumsum(cnt)[:-1]]
            for c in np.unique(cnt):
                if c < 3:
                    continue
                s0 = starts[cnt == c]
                for j in range(1, c - 1):
                    tris.append(P[np.stack([idx[s0], idx[s0 + j], idx[s0 + j + 1]], 1)])
        T = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        T = T[(T[:, :, 2].max(1) > z_range[0]) & (T[:, :, 2].min(1) < z_range[1])]
        L = np.max(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2), axis=1)
        n = np.maximum(1, np.ceil(L / self.SAMPLE_M)).astype(int)
        pts = [T.mean(1)]
        for k in np.unique(n):
            Tk = T[n == k]
            ab = np.array([(a, b) for a in range(k + 1) for b in range(k + 1 - a)], float) / k
            w = np.c_[ab, 1 - ab.sum(1)]                 # barycentric grid
            pts.append(np.einsum("pk,tkd->tpd", w, Tk).reshape(-1, 3))
        self.pts = np.concatenate(pts)
        self.pts = self.pts[(self.pts[:, 2] > z_range[0]) & (self.pts[:, 2] < z_range[1])]
        self.n_sampled = len(self.pts)
        self.pts = voxel_dedupe(self.pts, self.DEDUP_M)
        self.tree = cKDTree(self.pts)
        self.n_tri = len(T)

    @classmethod
    def cached(cls, usd: str, cache_dir: Optional[str] = None, z_range=(0.05, 2.3), log=None) -> "SceneCloud":
        """SceneCloud with its distance field, from <cache dir>/scene_<scene_key>.pkl when present (the KD tree and the
        field pickled: ~1 s instead of building them, 38 s on the loaded workstation), else built and saved there.
        The key is the content of the scene's layers, so every run / worker / machine with the same scene reuses it."""
        import json as _json
        import pickle
        import time
        t0 = time.time()
        d = scene_cache_dir(cache_dir)
        memo_f = d / "file_sha.json"
        try:
            memo = _json.loads(memo_f.read_text())
        except (OSError, ValueError):
            memo = {}
        key = scene_key(usd, z_range, memo)
        f = d / f"scene_{key}.pkl"
        if f.exists():
            try:
                with open(f, "rb") as fh:
                    blob = pickle.load(fh)
                sc = cls.__new__(cls)
                sc.tree, sc.n_tri = blob["tree"], blob["n_tri"]
                sc.pts = sc.tree.data
                sc._f0, sc._field = blob["f0"], blob["field"]
                sc.key = key
                if log:
                    log(f"[scene] cloud {len(sc.pts)} points from cache {f.name} ({time.time() - t0:.1f} s)")
                return sc
            except Exception as e:  # noqa: BLE001 - a broken cache file is rebuilt
                if log:
                    log(f"[scene] cache {f} unreadable ({type(e).__name__}: {e}); rebuilding")
        import numpy as np
        sc = cls(usd, z_range)
        sc.dist_lb(np.zeros((1, 3)))
        sc.key = key
        try:
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / f".scene_{key}.{os.getpid()}.tmp"
            with open(tmp, "wb") as fh:
                pickle.dump({"tree": sc.tree, "n_tri": sc.n_tri, "f0": sc._f0, "field": sc._field, "usd": str(usd)}, fh,
                            protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, f)       # atomic: parallel builders never leave a half file
            tmpm = d / f".file_sha.{os.getpid()}.tmp"
            tmpm.write_text(_json.dumps(memo))
            os.replace(tmpm, memo_f)
        except OSError as e:
            if log:
                log(f"[scene] cache not written to {d} ({e})")
        if log:
            log(f"[scene] cloud {len(sc.pts)} points built ({time.time() - t0:.0f} s), cached as {f}")
        return sc

    FIELD_M = 0.04                # voxel size of the lower-bound distance field (dist with a cap)
    FIELD_PAD_M = 0.5

    def dist(self, P, cap=None):
        """distance of points P (N, 3) to the nearest scene point. cap=None: exact. With a cap: exact for every point
        closer than cap, some value >= cap for the others (a voxel distance field rules the far points out first;
        the 7.6 M point Kosmo cloud takes ~60 us per exact query, s5 sweeps millions of points per layout)"""
        import numpy as np
        P = np.asarray(P, float)
        if cap is None:
            d, _ = self.tree.query(P, k=1)
            return d
        lb = self.dist_lb(P)
        out = np.maximum(lb, cap)
        near = np.nonzero(lb < cap)[0]
        if near.size:
            d, _ = self.tree.query(P[near], k=1, distance_upper_bound=cap)
            out[near] = np.minimum(d, cap)          # inf (nothing within cap) -> cap
        return out

    BB_CHUNK = 256

    def clearance_values(self, P, rad, cap):
        """dist(P, cap) - rad for every point that can attain the minimum, a lower bound strictly above the minimum
        for the others (branch and bound in lower-bound order): min and argmin are those of the full computation"""
        import numpy as np
        P = np.asarray(P, float)
        lb = self.dist_lb(P)
        out = np.maximum(lb, cap) - rad                     # exact where lb >= cap (dist() returns max(lb, cap) there)
        near = np.nonzero(lb < cap)[0]
        if not near.size:
            return out
        far = lb >= cap
        best = float(out[far].min()) if far.any() else float("inf")
        lbv = lb[near] - rad[near]                          # dist >= lb below the cap
        out[near] = lbv
        order = np.argsort(lbv, kind="stable")
        for a in range(0, order.size, self.BB_CHUNK):
            idx = order[a:a + self.BB_CHUNK]
            if lbv[idx[0]] > best:
                break
            g = near[idx]
            d, _ = self.tree.query(P[g], k=1, distance_upper_bound=cap)
            v = np.minimum(d, cap) - rad[g]
            out[g] = v
            best = min(best, float(v.min()))
        return out

    def dist_lb(self, P):
        """lower bound of dist(P) from a FIELD_M voxel distance transform (nearest voxel minus two half diagonals);
        FIELD_PAD_M outside the cloud's box"""
        import numpy as np
        if not hasattr(self, "_field"):
            from scipy.ndimage import distance_transform_edt
            h = self.FIELD_M
            self._f0 = self.pts.min(0) - self.FIELD_PAD_M
            dims = np.ceil((self.pts.max(0) + self.FIELD_PAD_M - self._f0) / h).astype(int) + 1
            occ = np.ones(dims, bool)
            ijk = np.floor((self.pts - self._f0) / h).astype(int)
            occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = False
            self._field = (distance_transform_edt(occ, sampling=h) - h * math.sqrt(3.0)).astype(np.float32)
        P = np.asarray(P, float)
        ijk = np.floor((P - self._f0) / self.FIELD_M).astype(int)
        inside = np.all((ijk >= 0) & (ijk < np.array(self._field.shape)), axis=1)
        out = np.full(len(P), self.FIELD_PAD_M, float)
        g = ijk[inside]
        out[inside] = self._field[g[:, 0], g[:, 1], g[:, 2]]
        return out


def approach_axis_points(L):
    """points along the wrist (link6) -> flange -> gripper centre axis of link points L (K>=5, 3), <= 3 cm apart"""
    import numpy as np
    return arm_capsules(np.asarray(L, float)[2:5])[0]


def approach_clearance(link_seq, stance, scene=None, cap=None) -> float:
    """min distance of the wrist..gripper axis to the static scene over the arm postures of a joint-space approach
    (link_seq: link points per posture, Arm.link_points / HostPlanner.link_points) at base pose stance; inf without
    a scene (rules.APPROACH_AXIS_SCENE_CLEAR_M, cola booth_middle L2 never_grasped 2026-11-28)"""
    import numpy as np
    scene = SCENE if scene is None else scene
    if scene is None or not len(link_seq):
        return float("inf")
    pts = np.concatenate([approach_axis_points(L) for L in link_seq])
    cl, _ = sweep_clearance(pts, np.zeros(len(pts)), [list(stance)], scene=scene, cap=cap)
    return cl


SCENE_CACHE_VERSION = 2          # 2: clouds deduplicated per SceneCloud.DEDUP_M voxel


def voxel_dedupe(pts, h: float):
    """one point per h voxel (the first of each, in input order): overlapping collision meshes (store shelves and their
    products) sampled every 2 cm gave ~55 points per 5 mm voxel (12-06 return_juice store: 236 M points; the KD
    queries of the s5 plan check scanned all of them, 130-150 ms for 1100 points vs 2 ms deduplicated). The nearest
    kept point is an actual scene point within one voxel of the nearest one: clearances change by < h * sqrt(3)
    (measured on the store: < 1.5 mm at 1 cm voxels)."""
    import numpy as np
    if not len(pts) or not h:
        return pts
    k = np.floor((pts - pts.min(0)) / h).astype(np.int64)
    dims = k.max(0) + 1
    key = (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]
    del k
    _, first = np.unique(key, return_index=True)
    return pts[np.sort(first)]


def _file_sha(path: str, memo: Optional[dict] = None) -> str:
    """sha256 of a file's content; memo {path: [size, mtime_ns, sha]} skips files that did not change"""
    import hashlib
    st = os.stat(path)
    m = (memo or {}).get(path)
    if m and m[0] == st.st_size and m[1] == st.st_mtime_ns:
        return m[2]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    if memo is not None:
        memo[path] = [st.st_size, st.st_mtime_ns, h.hexdigest()]
    return h.hexdigest()


def scene_cache_dir(cache_dir: Optional[str] = None) -> Path:
    """SceneCloud cache: cache_dir, else $BMKGEN_SCENE_CACHE, else ~/.cache/bmkgen/scene_cloud"""
    return Path(cache_dir or os.environ.get("BMKGEN_SCENE_CACHE") or Path.home() / ".cache" / "bmkgen" / "scene_cloud")


def scene_key(usd: str, z_range=(0.05, 2.3), memo: Optional[dict] = None, cache_dir: Optional[str] = None) -> str:
    """content key of a scene USD's collision cloud: sha256 of every layer of its composition (the scene file, its
    sublayers / references / payloads, UsdUtils.ComputeAllDependencies) + the sampling constants; textures do not count.
    memo None: the file-hash memo of the scene cache dir is used and updated (unchanged files are not re-read)"""
    import hashlib
    import json as _json
    from pxr import UsdUtils
    if memo is None:
        mf = scene_cache_dir(cache_dir) / "file_sha.json"
        try:
            memo = _json.loads(mf.read_text())
        except (OSError, ValueError):
            memo = {}
        key = scene_key(usd, z_range, memo)
        try:
            mf.parent.mkdir(parents=True, exist_ok=True)
            tmp = mf.parent / f".file_sha.{os.getpid()}.tmp"
            tmp.write_text(_json.dumps(memo))
            os.replace(tmp, mf)
        except OSError:
            pass
        return key
    layers, _assets, _unres = UsdUtils.ComputeAllDependencies(str(usd))
    # a layer inside a USDZ package has realPath "pkg.usdz[inner.usda]" (SimReady 3DGS backgrounds): hash the package file
    files = sorted({re.sub(r"\[.*\]$", "", l.realPath) for l in layers if l.realPath})
    h = hashlib.sha256(_json.dumps({"v": SCENE_CACHE_VERSION, "sample": SceneCloud.SAMPLE_M, "field": SceneCloud.FIELD_M,
                                    "dedup": SceneCloud.DEDUP_M,
                                    "pad": SceneCloud.FIELD_PAD_M, "z": list(z_range)}).encode())
    for f in files:                  # content only: the same scene under another root (devbox mirror) has the same key
        h.update(_file_sha(f, memo).encode())
    return h.hexdigest()[:20]


ARM_LINK_RADIUS_M = 0.055     # arm / gripper links as capsules of this radius in the clearance envelope
BASE_BOX_M = rules.G2_BASE_BOX_M          # wheeled base (base_link frame) in the drive envelope


def arm_capsules(L):
    """(points, radius) of the capsules along link points L (K, 3): shoulder .. gripper centre (Arm.link_points)"""
    import numpy as np
    pts = []
    L = np.asarray(L, float)
    for a, b in zip(L[:-1], L[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.03)))
        pts += [a + (b - a) * k / n for k in range(n + 1)]
    return np.array(pts), np.full(len(pts), ARM_LINK_RADIUS_M)


CART_ROUTE_TAIL_HAND_M = 0.02   # _cart_route: the joint move from the line's end onto the target posture (same hand
                                # pose, another IK solution) may take the hand this far off the target. 12-16 cup_into_tray
                                # L0: 0.38 rad apart, the hand moved 4.8 mm


def _cart_route(arm, qa, qb):
    """qa -> qb with the hand on a straight line (IK along it, seeded from qa, the hand turning on the way), then a joint
    move onto qb where the line ended in another IK solution of the same pose; densified to Arm.interp's joint step.
    12-16 cup_into_tray L0: the straight joint path from the tucked arm crossed the midline (posture cross), and the
    shoulder-first detour turned the shoulder 150 deg with the elbow still folded: the hand went back to the chest
    (x 0.38 -> 0.01 m) and up to 1.35 m before reaching out, and the arm stalled there in all 5 oracle runs. This line:
    0.41 m of hand path, never behind x 0.39 m (docs/ARM_APPROACH.md)"""
    import numpy as np
    pa, Ra = arm.fk(qa)
    pb, Rb = arm.fk(qb)
    line = arm.march(pa, pb, Rb, qa, R0=Ra)
    tail = arm.interp(line[-1], qb)
    off = max((float(np.linalg.norm(np.asarray(arm.fk(x)[0]) - pb)) for x in tail), default=0.0)
    if off > CART_ROUTE_TAIL_HAND_M:
        raise PlanError(f"cartesian route: hand {off:.3f} m off the target joining the IK branch")
    out, prev = [], qa
    for x in line + tail:
        out += arm.interp(prev, x)
        prev = x
    return out


def _detour(arm, arms_all: dict, qa, qb, cart: bool = False):
    """joint path qa -> qb of one arm that keeps rules.ARM_ARM_CLEAR_M from the other arm (held as in qa): the straight
    joint interpolation first, then (cart) the hand on a straight line (_cart_route), then two-leg detours that move
    the shoulder (first 2 / 3 / 4 joints) or the wrist first.
    12-09 DFM-1 / DFM-3: the right hand crossed to y +0.22 halfway through home -> pre-grasp, through the resting left
    arm, although both end postures were clear. Returns the straight path when none clears (the caller's check rejects)"""
    import numpy as np
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    idx = list(range(arm.sl.start, arm.sl.stop))
    tries, first_err = [None] + (["cart"] if cart else []), None
    for k in (2, 3, 4):
        tries += [idx[:k], idx[k:]]
    straight = None
    for sub in tries:
        try:
            if sub is None:
                path = arm.interp(qa, qb)
                straight = path
            elif sub == "cart":
                path = _cart_route(arm, qa, qb)
            else:
                qm = qa.copy()
                qm[sub] = qb[sub]
                path = arm.interp(qa, qm) + arm.interp(qm, qb)
        except PlanError as e:
            first_err = first_err or e
            continue
        if arms_gap(arms_all, path, stride=2)[0] >= rules.ARM_ARM_CLEAR_M:
            return path
    if straight is None:
        raise first_err
    return straight


_PAIRS: dict = {}


def arm_pair(arm) -> dict:
    """{"left", "right"} Arm objects for arms_gap: arm itself plus the other side (same waist / ik_cfg / hand, cached)"""
    from . import dexhand
    other = "left" if arm.side == "right" else "right"
    key = (arm.ik_cfg, tuple(round(float(v), 6) for v in arm.waist), other, dexhand.ACTIVE)
    o = _PAIRS.get(key)
    if o is None:
        o = _PAIRS[key] = Arm(other, arm.waist, arm.ik_cfg, None)
    return {arm.side: arm, other: o}


def arms_clear(arm, path) -> bool:
    """the two arms keep rules.ARM_ARM_CLEAR_M along path (14-joint postures; the other arm as held in path)"""
    return arms_gap(arm_pair(arm), path, stride=2)[0] >= rules.ARM_ARM_CLEAR_M


def arms_gap(arms: dict, traj, stride: int = 1):
    """(smallest surface gap [m], its index in traj) between the left and right arm capsules (arm_capsules of
    Arm.link_points: shoulder .. gripper centre, ARM_LINK_RADIUS_M) over the 14-joint postures traj. The two arms are
    planned one at a time and genie's G2 has no self-collision, so arms that cross in joint space are not stopped in
    the sim (rules.ARM_ARM_CLEAR_M)"""
    import numpy as np
    best, at = float("inf"), -1
    for k in range(0, len(traj), max(1, int(stride))):
        a, ra = arm_capsules(arms["left"].link_points(traj[k]))
        b, rb = arm_capsules(arms["right"].link_points(traj[k]))
        d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2) - ra[:, None] - rb[None, :]
        g = float(d.min())
        if g < best:
            best, at = g, k
    return best, at


def object_points(hand, obj):
    """surface samples (base_link) of the held object: obj = {"off": grasp point - object origin, "size",
    "bottom_offset", "round"}"""
    import numpy as np
    pts = []
    o = np.asarray(hand, float) - np.asarray(obj["off"], float)          # object origin
    sz = obj["size"]
    r = max(sz[0], sz[1]) / 2 if obj.get("round") else math.hypot(sz[0], sz[1]) / 2
    zb = o[2] - obj["bottom_offset"]
    for z in np.linspace(zb, zb + sz[2], 4):
        pts.append([o[0], o[1], z])
        for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
            pts.append([o[0] + r * math.cos(a), o[1] + r * math.sin(a), z])
    return np.array(pts)


def carry_envelope(arm, q, hand, obj, L=None):
    """(points (N, 3) base_link, radius (N,)) of the held object (surface samples) and the arm capsules at q
    (L: the arm's link points when already known)"""
    import numpy as np
    po = object_points(hand, obj)
    pa, ra = arm_capsules(arm.link_points(q) if L is None else L)
    return np.concatenate([po, pa]), np.concatenate([np.zeros(len(po)), ra])


def body_envelope(box=BASE_BOX_M, step=0.05, zs=None):
    """(points, radius 0) on the side faces of the base box (base_link frame), at three heights"""
    import numpy as np
    (x0, y0, z0), (x1, y1, z1) = box
    zs = zs or (max(z0, 0.02), (z0 + z1) / 2, z1)
    ring = []
    for (ax, ay), (bx, by) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        n = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) / step)))
        ring += [(ax + (bx - ax) * k / n, ay + (by - ay) * k / n) for k in range(n)]
    pts = np.array([[x, y, z] for z in zs for x, y in ring])
    return pts, np.zeros(len(pts))


def drive_envelope(arm_links, hand=None, obj=None, body=True):
    """(points, radius) of everything that moves with the base on a drive leg: the base box, the capsules of every
    arm (arm_links: list of link point arrays, e.g. [Arm.link_points(q) for both arms]) and the held object"""
    import numpy as np
    parts = [body_envelope()] if body else []
    parts += [arm_capsules(L) for L in arm_links]
    if obj is not None:
        po = object_points(hand, obj)
        parts.append((po, np.zeros(len(po))))
    return np.concatenate([p for p, _ in parts]), np.concatenate([r for _, r in parts])


def drive_poses(stance, block_rest, start=False):
    """base poses [x, y, yaw] sampled (<= 5 cm / 3 deg) along the navigate legs of a block after the lift, until the
    next place / release (start=True: the pose `stance` itself first). A waypoint that both moves and turns is
    executed by wheels_to as concurrent translation + rotation whose relative rates are not planned, so every
    position sample of such a segment is also taken at the segment's start and end yaw (pure turns / pure
    translations stay exact)."""
    out, cur = ([list(stance)] if start else []), list(stance)
    for s in block_rest:
        if s["op"] in ("place", "place_in", "release"):
            break
        if s["op"] != "navigate":
            continue
        for w in s["path"]:
            dy = (w[2] - cur[2] + 180.0) % 360.0 - 180.0
            dl = math.hypot(w[0] - cur[0], w[1] - cur[1])
            n = max(1, int(math.ceil(dl / 0.05)), int(math.ceil(abs(dy) / 3.0)))
            both = dl > 0.02 and abs(dy) > 3.0
            for k in range(1, n + 1):
                x, y = cur[0] + (w[0] - cur[0]) * k / n, cur[1] + (w[1] - cur[1]) * k / n
                out.append([x, y, cur[2] + dy * k / n])
                if both:
                    out += [[x, y, cur[2]], [x, y, cur[2] + dy]]
            cur = [w[0], w[1], w[2]]
    return out


def _base_to_world_many(poses, P):
    """(K, N, 3): _base_to_world for every pose at once (same arithmetic, cos / sin per pose from math as there)"""
    import numpy as np
    P = np.asarray(P, float)
    pz = np.asarray(poses, float)
    c = np.array([math.cos(math.radians(p[2])) for p in poses])[:, None]
    s = np.array([math.sin(math.radians(p[2])) for p in poses])[:, None]
    out = np.empty((len(poses), len(P), 3))
    out[..., 0] = pz[:, :1] + c * P[None, :, 0] - s * P[None, :, 1]
    out[..., 1] = pz[:, 1:2] + s * P[None, :, 0] + c * P[None, :, 1]
    out[..., 2] = P[None, :, 2] + BASE_Z_M
    return out


SWEEP_BB = __import__("os").environ.get("BMKGEN_SWEEP_BB", "1") != "0"   # sweep_clearance: branch and bound on the distance-field lower bound (exact, 2026-11-27)


def sweep_clearance(pts_b, rad, poses, scene=None, cap=None):
    """min over poses of (distance of the envelope to the static scene - capsule radius); (clearance, pose index).
    scene: a SceneCloud (default: the module's SCENE); cap: exact only below cap (s5: decisions against a threshold).
    With a cap the exact KD distances are computed only for the points whose distance-field lower bound can still
    reach the minimum (SceneCloud.clearance_values): the returned value and pose index equal the full computation
    (66 % of an s5 plan check was spent in those KD queries, 11-27 profile)."""
    import numpy as np
    scene = SCENE if scene is None else scene
    if scene is None or not poses:
        return float("inf"), -1
    rad = np.asarray(rad, float)
    W = _base_to_world_many(poses, pts_b).reshape(-1, 3)
    if cap is not None and SWEEP_BB and hasattr(scene, "clearance_values"):
        d = scene.clearance_values(W, np.tile(rad, len(poses)), cap + float(np.max(rad))).reshape(len(poses), len(pts_b))
    else:
        d = scene.dist(W, None if cap is None else cap + float(np.max(rad))).reshape(len(poses), len(pts_b)) - rad[None]
    k = int(np.argmin(d.min(1)))
    return float(d[k].min()), k


def finger_tip_depth(width: float) -> float:
    """G2 90d: fingertip depth below gripper_*_center_link along the approach axis when the jaws are `width` apart.
    FINGER_TIP_BELOW_CENTER_M at FINGER_TIP_REF_WIDTH_M, shifted by the linkage (parallelogram finger on a 55 mm link:
    a wider object stops the fingers earlier in their arc, the tips stay higher: 7.2 cm orange ~5 mm higher than a
    5.5 cm bottle, fully open ~13 mm)"""
    lx, lz = rules.G2_FINGER_LINK_M
    L, a0 = math.hypot(lx, lz), math.atan2(lz, lx)

    def z(w):                        # finger pivot depth for jaw width w (pad face at half the width)
        c = (w / 2.0 - rules.G2_FINGER_PIVOT_X_M + rules.G2_FINGER_PAD_INSET_M) / L
        a = math.acos(max(-1.0, min(math.cos(a0), c)))           # a0 = fully open, larger = closing
        return rules.G2_FINGER_PIVOT_Z_M + L * math.sin(a)
    return FINGER_TIP_M - (z(rules.FINGER_TIP_REF_WIDTH_M) - z(max(0.0, float(width))))


def tip_depth_measured(width: float) -> float:
    """G2 90d fingertip (lowest point of gripper_*_support_link*) below gripper_*_center_link for a hand pointing down,
    when the jaws stop at `width`: interpolated in rules.G2_TIP_DEPTH_BY_GAP (genie hook, 2026-11-29)"""
    import numpy as np
    t = np.asarray(rules.G2_TIP_DEPTH_BY_GAP, float)
    return float(np.interp(max(0.0, float(width)), t[:, 0], t[:, 1]))


def top_grasp_centred(gr: dict, size) -> bool:
    """the grasp point is on the object's vertical axis (not on a wall / rim): xy offset <= TOP_GRASP_CENTRED_FRAC x the
    smaller footprint side"""
    p = gr.get("pos") or [0.0, 0.0, 0.0]
    return math.hypot(p[0], p[1]) <= rules.TOP_GRASP_CENTRED_FRAC * min(size[0], size[1])


def descend_fix_delta(o_b, o0_b, o_nom, clip: float = 0.03):
    """oracle descend correction (base frame xy, z 0): measured object point o_b minus the planned centre o_nom. When
    the point already differed from o_nom by more than rules.FIX_START_OFFSET_MAX_M at the episode start (o0_b), that
    offset is a frame offset of the hook's object point (BEHAVIOR prim origin), not a placement error: only the motion
    since the start is corrected. Returns (delta, "start" | "nominal"). z stays 0: the hook's object point is loose in
    z, resting objects keep their height."""
    import numpy as np
    o_b, o_nom = np.asarray(o_b, float), np.asarray(o_nom, float)
    delta, ref = o_b - o_nom, "nominal"
    if o0_b is not None:
        off0 = np.asarray(o0_b, float) - o_nom
        if float(np.hypot(off0[0], off0[1])) > rules.FIX_START_OFFSET_MAX_M:
            delta, ref = delta - off0, "start"
    delta = np.clip(delta, -clip, clip)
    delta[2] = 0.0
    return delta, ref


def sphere_like(step) -> bool:
    """round in plan view and not taller than ROUND_SPHERE_MAX_ASPECT x its width (fruit, not a can or bottle)"""
    sz = step.get("size") or [0.05, 0.05, 0.1]
    return bool(step.get("round")) and sz[2] <= rules.ROUND_SPHERE_MAX_ASPECT * max(sz[0], sz[1])


def _grasp_candidates(step, stance):
    """(g, Rc, pre) in the base frame for an object grasp step; top-down for round objects / 'top' grasps"""
    import numpy as np
    o = np.array(_yaw_to_base(stance, step["xyz"]))
    gr = step["grasps"][0] if step.get("grasps") else {"pos": [0, 0, 0], "approach": [0, 0, -1], "closing": [0, 1, 0], "kind": "top"}
    yw = math.radians(step.get("yaw", 0.0) - stance[2])
    rot = lambda v: np.array([math.cos(yw) * v[0] - math.sin(yw) * v[1], math.sin(yw) * v[0] + math.cos(yw) * v[1], v[2]])
    if gr.get("source") == "code:body_com" and step.get("lie") is None and len(step.get("grasps") or []) > 1:
        # s1 body grasps at the COM height come in 4 level approaches: the one most along the base +x (the robot
        # reaches forward; 12-10 GRS-1: the first, fixed one was sideways for most object yaws, 496 posture rejects)
        # every body approach is a candidate (forward ones first); the block planner and the IRM try them all
        body = sorted([x for x in step["grasps"] if x.get("source") == "code:body_com"],
                      key=lambda x: -float(rot(x["approach"])[0]))
        return [c for x in body for c in _grasp_candidates(dict(step, grasps=[x]), stance)]
    if gr.get("source") == "code:nest.rim_grasps" and len(step.get("grasps") or []) > 1:
        # rim pinches around a bowl / cup (nest_in, 12-10): every one is a candidate, the rim side nearest the robot
        # first (carried over a container further out, a far-side pinch put the hand 6 cm beyond reach)
        rims = sorted(step["grasps"], key=lambda x: float(rot(x["pos"])[0]))
        return [c for x in rims for c in _grasp_candidates(dict(step, grasps=[x]), stance)]
    if step.get("grasp_pref") == "pour" and step.get("grasps"):
        # pour (G2 90d gripper: the approach is normal to the wrist roll j7, so the tilt needs a grasp whose j7 axis is
        # near the tilt axis; the block planner tries every candidate): the handle pinched from the front (horizontal
        # approach most along base +x) and the handle grasped from above (best scored top grasp)
        side = [x for x in step["grasps"] if abs(x["approach"][2]) < 0.3]
        top = [x for x in step["grasps"] if x["approach"][2] < -0.9]
        # project tasks.pour.grasp: side (default) | top | any. top = the handle's top bar from above: with the G2 90d
        # gripper the wrist roll j7 is then vertical and the tilt stops at ~30 deg with the elbow in the torso (11-30)
        mode = step.get("pour_grasp") or "side"
        if mode == "body":
            # around the body: the horizontal grasps most along base +x (j7 = approach ~ the tilt axis when the
            # receiver stands to the side), highest first (more room under the hand while the source swings up)
            fw = sorted(side, key=lambda x: -rot(x["approach"])[0])[:POUR_BODY_GRASPS * 3]
            fw = [x for x in fw if rot(x["approach"])[0] > 0.7] or fw[:1]
            picks = sorted(fw, key=lambda x: -x["pos"][2])[:POUR_BODY_GRASPS]
            if picks:
                return [c for x in picks for c in _grasp_candidates(dict(step, grasps=[x], grasp_pref=None), stance)]
        picks = ([max(side, key=lambda x: (rot(x["approach"])[0], x.get("score", 0.0)))] if side and mode != "top" else []) + \
                ([max(top, key=lambda x: x.get("score", 0.0))] if top and mode != "side" else [])
        if picks:
            return [c for x in picks for c in _grasp_candidates(dict(step, grasps=[x], grasp_pref=None), stance)]
    pos, app, clo = rot(gr["pos"]), rot(gr["approach"]), rot(gr["closing"])
    # support surface below the object (base_link z); None for handles (no resting object)
    sup = o[2] - step["bottom_offset"] if step.get("bottom_offset") is not None and step.get("op") != "grasp_handle" else None
    out = []
    if step.get("lie") is not None and step.get("op") == "grasp":
        # lying on its side (roll about its x axis): the same top grasp as an upright box whose height is the item's
        # y extent and whose horizontal extents are its x (closing axis, the object x stays horizontal) and z
        sx, sy, sz = (list(step.get("size") or [0.05, 0.05, 0.1]) + [0.1])[:3]
        # grip_up (place_in_upright): shift the grasp along the item's +z (its long axis, lying: -y for roll +90,
        # +y for roll -90 in this upright-box frame) toward its top end
        gu = float(step.get("grip_up") or 0.0) * (-1.0 if float(step["lie"]) > 0 else 1.0)
        st2 = dict(step, size=[sx, sz, sy], bottom_offset=sy / 2.0, round=False, lie=None,
                   grasps=[{"pos": [0.0, gu, 0.0], "approach": [0.0, 0.0, -1.0], "closing": [1.0, 0.0, 0.0],
                            "kind": "top", "width_m": float(sx)}])
        dz = np.array([0.0, 0.0, float(step.get("grasp_dz") or 0.0)])
        return [(g_ + dz, R_, p_ + dz) for g_, R_, p_ in _grasp_candidates(st2, stance)]
    if step.get("side_fwd") and not step.get("shelf") and step.get("op") == "grasp":
        # to be placed onto a shelf layer: level hand along the base +x (the place keeps the base-frame hand)
        size = step.get("size") or [0.05, 0.05, 0.1]
        g = o.copy()
        if sup is not None:
            g[2] = sup + max(SHELF_GRASP_MIN_UP_M, SHELF_GRASP_HEIGHT_FRAC * size[2])
        a = np.array([1.0, 0.0, 0.0])
        # the open fingertips at the pre-grasp stay outside object_keepout (radius + open half width + margin):
        # 0.12 m left them inside it for a 6.5 cm can and every branch was rejected (12-02 shelf place)
        r = max(size[0], size[1]) / 2 if step.get("round") else math.hypot(size[0], size[1]) / 2
        pre_d = max(PRE_GRASP_M, r + rules.GRIPPER_OPEN_HALF_M + rules.APPROACH_OBJECT_CLEAR_M + FINGER_TIP_M + 0.01)
        for up in (1.0, -1.0):
            out.append((g, frame(a, [0.0, 0.0, up]), g - a * pre_d))
        return _hand_side(out, size, sup)
    if step.get("shelf") and step.get("op") == "grasp":
        # shelf front grasp: level hand along the shelf's inward direction (world -> base), fingers closing
        # horizontally across the object axis; pre-grasp with the fingertips outside the front edge
        sh = step["shelf"]
        cy, sy = math.cos(math.radians(-stance[2])), math.sin(math.radians(-stance[2]))
        a = np.array([cy * sh["in"][0] - sy * sh["in"][1], sy * sh["in"][0] + cy * sh["in"][1], 0.0])
        a /= max(1e-9, np.linalg.norm(a))
        size = step.get("size") or [0.05, 0.05, 0.1]
        g = o.copy()
        if sup is not None:
            g[2] = sup + max(SHELF_GRASP_MIN_UP_M, SHELF_GRASP_HEIGHT_FRAC * size[2])
        r = max(size[0], size[1]) / 2 if step.get("round") else math.hypot(size[0], size[1]) / 2
        pre_d = max(PRE_GRASP_M, float(sh["front_d"]) + FINGER_TIP_M + SHELF_PRE_OUT_M,
                    r + rules.GRIPPER_OPEN_HALF_M + rules.APPROACH_OBJECT_CLEAR_M + FINGER_TIP_M + 0.01)   # outside object_keepout
        for up in (1.0, -1.0):
            out.append((g, frame(a, [0.0, 0.0, up]), g - a * pre_d))
        return _hand_side(out, size, sup)
    if gr.get("kind") == "top" or app[2] < -0.9:
        size = step.get("size") or [0.05, 0.05, 0.1]
        from . import dexhand
        hmin = dexhand.top_min_height()
        why = "the fingertips would hit the support before the pads reach this object"
        if hmin is None:   # parallel jaw: the pads cannot cover rules.PAD_MIN_ENGAGE_M of an object this low
            hmin = rules.TOP_GRASP_MIN_HEIGHT_M
            why = "the pads would hold its top edge only and it slides out of the jaw while the arm lifts"
        if hmin is not None and sup is not None and float(size[2]) < hmin:
            # the hand cannot take this object from above -> its best level (side) grasp instead
            # (callers take candidates of grasps[0] only)
            side = [x for x in (step.get("grasps") or []) if abs(float(x["approach"][2])) < 0.3]
            if not side:
                raise PlanError(f"object {size[2]:.3f} m high < {hmin:.3f} m: {why}, and it has no side grasp")
            best = max(side, key=lambda x: x.get("score", 0.0))
            return _grasp_candidates(dict(step, grasps=[best], round=False), stance)
        # round-object handling (forward shift, extra yaws, sphere height) only for a grasp at the object's axis: an
        # off-centre grasp is on a wall / rim (pen cup, rules.TOP_GRASP_CENTRED_FRAC) and rotating its closing axis put
        # an open finger onto the rim (feas3 pen cup 2026-11-29: 115 N on the rim, descend stalled, cup tipped)
        rnd = bool(step.get("round")) and top_grasp_centred(gr, size)
        g = o + pos + ([TOP_GRASP_FWD_M, 0, 0] if rnd else [0, 0, 0])
        if sup is not None and rnd and sphere_like(step):
            # sphere-like: pads close below the equator (rules.ROUND_GRASP_ABOVE_CENTER_M, K02 orange), fingertips at
            # their real depth for this jaw width just above the support
            cz = sup + size[2] / 2.0
            w = float(gr.get("width_m") or min(size[0], size[1]))
            g[2] = max(cz + rules.ROUND_GRASP_ABOVE_CENTER_M, sup + finger_tip_depth(w) + rules.ROUND_TIP_CLEAR_M)
        elif sup is not None:        # fingertips (FINGER_TIP_M below the centre) stay GRASP_CLEAR_M above the support
            g[2] = max(g[2], sup + FINGER_TIP_M + GRASP_CLEAR_M)
        if sup is not None:          # the object top stays below the palm (tall bottles jammed the palm on the cap)
            g[2] = max(g[2], sup + size[2] - (rules.G2_PALM_ABOVE_CENTER_M - rules.TOP_GRASP_PALM_CLEAR_M))
        g_hi = float(g[2])           # grasp height before the low-object rule: the pre-grasp stays relative to it
        if sup is not None and not (rnd and sphere_like(step)):
            # low objects: the clamps above left the real closed fingertips (rules.G2_TIP_DEPTH_BY_GAP) above a 2 cm pen
            # / 2.6 cm screwdriver and at the top edge of a 3 cm sponge -> lower the hand until the tips pass the s1
            # contact point, never closer to the support than TIP_SUPPORT_CLEAR_M. Objects the pads already cover by
            # PAD_MIN_ENGAGE_M keep the old height (bottles: the palm rule above decides).
            d = tip_depth_measured(float(gr.get("width_m") or min(size[0], size[1])))
            top_z = sup + size[2]
            if top_z - (g[2] - d) < rules.PAD_MIN_ENGAGE_M:
                want = min(o[2] + pos[2], top_z) - rules.TIP_PAST_CONTACT_M + d
                g[2] = min(g[2], max(want, sup + d + rules.TIP_SUPPORT_CLEAR_M))
        # pre-grasp: the open fingertips clear the object top (tall bottles were knocked over at 0.12 m)
        top = (sup + size[2]) if sup is not None else g[2]
        pre_dz = max(PRE_GRASP_M, top - g[2] + FINGER_TIP_M + rules.PRE_GRASP_TOP_CLEAR_M)
        # lowered grasp: same pre-grasp point as before, only the vertical descend is longer (rules.PRE_GRASP_KEEP_HEIGHT:
        # a 1.5 cm lower pre-grasp made the joint-space approach of 2 screwdriver layouts stall at the table)
        if rules.PRE_GRASP_KEEP_HEIGHT:
            pre_dz = max(pre_dz, g_hi - g[2] + max(PRE_GRASP_M, top - g_hi + FINGER_TIP_M
                                                           + rules.PRE_GRASP_TOP_CLEAR_M))
        base_yaw = math.degrees(math.atan2(clo[1], clo[0])) - 90.0      # centre-frame x is normal to the closing axis
        yaws = TOP_YAWS if rnd else (0.0, 180.0)
        fwd = TOP_GRASP_FWD_M if rnd else 0.0
        for dy in yaws:
            c, s = math.cos(math.radians(base_yaw + dy)), math.sin(math.radians(base_yaw + dy))
            # the forward shift only along the pads (normal to the closing axis (s, -c)): along the closing axis it
            # put one open finger onto a 7.4 cm orange (7.8 mm clearance per side) and tipped it ~35 deg before closing
            gy = g - np.array([s, -c, 0.0]) * (fwd * s)
            out.append((gy, frame([0, 0, -1.0], [c, s, 0.0]), gy + [0, 0, pre_dz]))
    else:
        g = o + pos
        if step.get("pad_depth"):      # a thin bar (jug handle) sits on the pads, this far along the fingers (CART_PAD_M)
            g = g - app * float(step["pad_depth"])
        if sup is not None:
            g[2] = max(g[2], sup + rules.SIDE_GRASP_MIN_ABOVE_SUPPORT_M)
        x = np.cross(app, clo)                     # centre-frame x is normal to the closing axis (as for top grasps)
        pre_d = PRE_GRASP_M
        if step.get("pour_grasp") == "body":
            # around the body: the open fingertips at the pre-grasp stay outside object_keepout (12-04 nine_liq1: at
            # PRE_GRASP_M every route ended inside it, s5 plan:approach 2121/3000)
            size = step.get("size") or [0.05, 0.05, 0.1]
            r = max(size[0], size[1]) / 2 if step.get("round") else math.hypot(size[0], size[1]) / 2
            pre_d = max(PRE_GRASP_M, r + rules.GRIPPER_OPEN_HALF_M + rules.APPROACH_OBJECT_CLEAR_M + FINGER_TIP_M + 0.01)
        for flip in (1.0, -1.0):
            out.append((g, frame(app, flip * x), g - app * pre_d))
        out = _hand_side(out, step.get("size"), sup)
    return out


PUSH_CLEAR_M = 0.04          # fingertip / tool edge starts this far behind the object's face
PUSH_STOP_M = 0.012          # ... and stops this far short of the goal (the object keeps sliding a little)
PUSH_ABOVE_M = 0.10          # pre-push / post-push height above the contact line
PUSH_STOP_MIN_M = 0.006      # a stroke needs at least this much predicted travel to get a push_stop
BOUNDS_SLACK_M = 0.012       # how far past spec.bounds a single stroke may still take the object
TOOL_CLEAR_M = 0.008         # held tool: its bottom runs this high over the support (layout.params.tool_clear_m)


def _ext_along(size, yaw_rad, d):
    """half extent of a box (size x, y, yaw) along the unit 2-vector d"""
    c, s_ = math.cos(yaw_rad), math.sin(yaw_rad)
    ax, ay = (c, s_), (-s_, c)
    return abs(d[0] * ax[0] + d[1] * ax[1]) * size[0] / 2 + abs(d[0] * ay[0] + d[1] * ay[1]) * size[1] / 2


def _flat_ext(size, yaw_rad, d):
    """half extent along d of a box pushed by a flat edge: it squares up against the edge, so the half size along
    its axis closest to d (not the projection of a corner)"""
    c, s_ = math.cos(yaw_rad), math.sin(yaw_rad)
    px, py = abs(d[0] * c + d[1] * s_), abs(-d[0] * s_ + d[1] * c)
    return size[0] / 2 if px >= py else size[1] / 2


def tool_align(yaw_b_deg, d) -> float:
    """hand yaw (rad, |.| <= 45 deg, about the base z axis) that turns a held box-shaped tool (yaw yaw_b_deg in the
    base frame) so one of its faces is square to the push direction d. 12-01 tool_push L1: the scraper blade ran
    17 deg off square, the cube slid 5 cm along it, and the bbox corner put the planned leading edge 3.9 cm ahead of
    the blade, so the push stopped 12 cm from the goal"""
    phi = math.atan2(float(d[1]), float(d[0]))
    best = None
    for k in range(4):
        dl = (phi - math.radians(yaw_b_deg + 90.0 * k) + math.pi) % (2 * math.pi) - math.pi
        if best is None or abs(dl) < abs(best):
            best = dl
    return float(best)


def push_points(s, stance, tool=None, hand=None):
    """base-frame hand points (pre, contact start, contact end, post) of a push step. Without a tool the closed
    fingertips push at the object's mid-height (<= 3 cm); with a held tool its leading edge (tool box from the grasp
    offset) runs 8 mm above the support"""
    import numpy as np
    o = np.array(_yaw_to_base(stance, s["xyz"]))
    g = np.array(_yaw_to_base(stance, s["goal"]))
    d = g[:2] - o[:2]
    dist = float(np.linalg.norm(d))
    if dist < 0.02:
        raise PlanError("push: goal is at the object")
    d = d / dist
    yaw_o = math.radians(float(s.get("yaw", 0.0)) - float(stance[2]))
    h = (_ext_along if tool is None else _flat_ext)(s["size"], yaw_o, d)
    sup = float(s["support_z"]) - BASE_Z_M
    c0 = o[:2] - d * (h + PUSH_CLEAR_M)
    c1 = g[:2] - d * (h + PUSH_STOP_M)
    if tool is None:
        z = sup + min(0.5 * float(s["size"][2]), 0.03) + FINGER_TIP_M
        lead = np.zeros(2)
    else:
        org = np.asarray(hand, float) - np.asarray(tool["off"], float)          # tool origin (base frame)
        lead_pt = org[:2] + d * _ext_along(tool["size"], math.radians(tool["yaw_b"]), d)
        lead = lead_pt - np.asarray(hand, float)[:2]
        # how high the tool's bottom runs over the support: 8 mm is right for pushing a box along, but a broom
        # sweeping 3 mm chips has to touch the table (12-12 TSW-1: the broom passed over every chip)
        z = sup + float(s.get("tool_clear_m", TOOL_CLEAR_M)) + float(tool["off"][2]) + float(tool["bottom_offset"])
    a0 = np.array([c0[0] - lead[0], c0[1] - lead[1], z])
    a1 = np.array([c1[0] - lead[0], c1[1] - lead[1], z])
    return a0 + [0, 0, PUSH_ABOVE_M], a0, a1, a1 + [0, 0, PUSH_ABOVE_M]


PUSH_TWIST_DEG = (0.0, 30.0, -30.0, 60.0, -60.0)   # hand yaw change along a fingertip push line (tried in order)
# closed-loop push: the line runs PUSH_OVERSHOOT_M past its planned end (tried first, then the plain line) and the
# executor stops once the object centre is within PUSH_GOAL_TOL_M of the goal along the push (oracle_server push_stop),
# then lifts straight up from there. 12-10 sr33 FRC-2: the fingertips slid off the box's face, it moved 0.105 of
# 0.168 m and stopped 7 cm short of the anchor (judge: touching within 3 cm)
PUSH_OVERSHOOT_M = (0.04, 0.0)
PUSH_GOAL_TOL_M = 0.01


def push_stop_spec(s, stance) -> dict:
    """oracle_server push_stop: the object, its goal (world xy) and the push direction (world xy unit vector)"""
    import numpy as np
    d = np.subtract(s["goal"][:2], s["xyz"][:2])
    d = d / max(1e-9, float(np.linalg.norm(d)))
    return {"obj": s.get("obj"), "goal": [float(v) for v in s["goal"][:2]], "dir": [float(v) for v in d],
            "tol": PUSH_GOAL_TOL_M}


def turn_sweep_r(off, size) -> float:
    """how far the held item reaches from the grasp point: the radius its far end sweeps when it is turned upright in
    the air. Rotation free (|off| + half the box diagonal), so it holds whichever way the item lies in the hand.
    An upright turn lower than this drags the item over the surface (12-11 FINE-1 marker, FINE-2 battery: a fixed
    5 cm turn clearance knocked the neighbours over or the item out of the gripper)"""
    import numpy as np
    return float(np.linalg.norm(np.asarray(off, float)) + 0.5 * np.linalg.norm(np.asarray(size, float)))


def turn_heights(sup: float, r_sweep: float, above_z: float, n: int = 4) -> list:
    """hand heights to try for an in-air upright turn, highest first: the height whose sweep clears the surface by
    UPRIGHT_IN_TURN_CLEAR_M, then down to the plain approach height. High keeps the item off the surface; low keeps
    the arm away from its joint limits (12-11 FINE-1: L1 needs the clearing height, L0 only plans near the low one)"""
    hi = max(above_z, float(sup) + float(r_sweep) + UPRIGHT_IN_TURN_CLEAR_M)
    lo = max(above_z, float(sup) + UPRIGHT_IN_TURN_CLEAR_M)
    if hi - lo < 0.01:
        return [hi]
    return [hi - (hi - lo) * k / (n - 1) for k in range(n)]


def _plan_push(arm, s, stance, q, log=print):
    """fingertip push: close the gripper, joint-space to above the contact start, down, slide, up, open"""
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    pre, a0, a1p, postp = push_points(s, stance)
    d = (a1p - a0)[:2] / max(1e-9, float(np.linalg.norm((a1p - a0)[:2])))
    errs = []
    for ov in PUSH_OVERSHOOT_M:
      a1, post = a1p + np.r_[d * ov, 0.0], postp + np.r_[d * ov, 0.0]
      for xdir in (d, -d, np.array([-d[1], d[0]]), np.array([d[1], -d[0]])):
          Rc = frame([0, 0, -1.0], [float(xdir[0]), float(xdir[1]), 0.0])
          for path in arm.branches(a0, Rc, [pre], q)[:24]:     # 6 left 2 of 6 s8 push plans without a branch (11-30)
              try:
                  approach = arm.interp(q, path[0])
              except PlanError as e:
                  errs.append(str(e)[:80])
                  continue
              mv = None
              # the closed fingertips are yaw-symmetric enough: the hand may turn about the vertical along the line
              # (12-10 sr33 FRC-2: the wrist roll j7 reached its limit on a fixed-yaw push line in every branch)
              for tw in PUSH_TWIST_DEG:
                  R1 = R.from_euler("z", tw, degrees=True) * Rc
                  try:
                      mv = arm.chain(path[-1], [a0, a1], R1, R0=Rc)
                      up = arm.chain(mv[-1], [a1, post], R1)
                      break
                  except PlanError as e:
                      errs.append(f"twist {tw:+.0f}: {e}"[:90])
                      mv = None
              if mv is None:
                  continue
              log(f"[primitives] push {s.get('obj')}: {np.linalg.norm(a1 - a0):.2f} m")
              pj, uj = _jt(mv, "push", slow=True), _jt(up, "push_up", slow=True)
              if ov > 0:                     # closed loop: stop at the goal, lift from where the hand stopped
                  pj["push_stop"] = push_stop_spec(s, stance)
                  uj["lift_from_here"] = float(post[2] - a1[2])
              log(f"[primitives] push {s.get('obj')}: overshoot {ov:.2f} m (closed-loop stop: {ov > 0})")
              return ([_grip("closed", 4, no_grasp=True), _jt(approach, "approach"), _jt(path, "push_down", slow=True),
                       pj, uj, _grip("open", 2)], up[-1])
    raise PlanError(f"push {s.get('obj')}: no IK branch for the push line " + "; ".join(errs[:3]))


# ---------------------------------------------------------------------- push to a POSE (PSH-2 / PSH-3, 12-11)
# Non-prehensile push with an orientation goal. The plan carries ONE "push_pose" work item (footprint, goal pose,
# stroke budget); oracle_server plans one stroke from the MEASURED object pose (bmkgen/pushing.py), lets the
# executor run it and comes back to the item - a hand-made open-loop stroke list misses by 10-20 cm, the pusher-
# slider model is only right in the small. The strokes are also planned here (and in reach_check.push_pose, the
# host replica) so a layout whose strokes have no IK branch is dropped at s5, not at the reference solution.
PUSH_POSE_BUDGET = 10
PUSH_POSE_TRIES = 14       # stroke options the model ranks per re-plan; the first with an IK branch runs


def pose_goal_b(s, stance):
    """goal pose (x, y, yaw rad) of a push_pose step in the stance's base frame"""
    g = _yaw_to_base(stance, [s["goal"][0], s["goal"][1], s["xyz"][2]])
    return [float(g[0]), float(g[1]), math.radians(float(s["goal_yaw"]) - float(stance[2]))]


def pose_now_b(s, stance):
    """the object's planned pose in that frame; the hull is relative to the object's AABB centre (what the judge
    hook measures), so the centre offset of the asset frame is rotated in here"""
    o = _yaw_to_base(stance, s["xyz"])
    c = s.get("center_xy") or [0.0, 0.0]
    yaw = math.radians(float(s["yaw"]) - float(stance[2]))
    return [float(o[0] + math.cos(yaw) * c[0] - math.sin(yaw) * c[1]),
            float(o[1] + math.sin(yaw) * c[0] + math.cos(yaw) * c[1]), yaw]


def push_pose_spec(s, stance) -> dict:
    """the work item the executor re-plans from (base frame of `stance`, which it carries for the base drift)"""
    z = float(s["support_z"]) - BASE_Z_M + min(0.5 * float(s["size"][2]), 0.03) + FINGER_TIP_M
    return {"obj": s.get("obj"), "goal": pose_goal_b(s, stance), "hull": s["hull"], "poly": s.get("poly") or s["hull"],
            "centroid": s.get("centroid") or [0.0, 0.0], "c2": float(s["c2"]),
            "sym_deg": float(s.get("sym_deg") or 360.0), "tol_m": float(s.get("tol_m") or 0.02),
            "tol_deg": float(s.get("tol_deg") or 8.0), "z": z, "clear": PUSH_CLEAR_M, "above": PUSH_ABOVE_M,
            "bounds": s.get("bounds"), "reach_box": s.get("reach_box"), "seat": s.get("seat"),
            "max_stroke_m": s.get("max_stroke_m"), "min_stroke_m": s.get("min_stroke_m"),
            "nominal": pose_now_b(s, stance),
            "stance": [float(stance[0]), float(stance[1]), float(stance[2])]}


def stroke_stop(spec, stroke):
    """oracle_server push_stop for one stroke: the object's PREDICTED centre and the push direction, in world.

    Without it the stroke runs its full planned length and the object slides on (12-12 PSH-2: the model's 6 cm
    stroke moved the block 12 cm, it ended 10 cm past the goal and no contact was reachable any more)."""
    import numpy as np
    st = spec.get("stance")
    if not st or not stroke.get("pose_after"):
        return None
    yaw = math.radians(float(st[2]))
    c, s_ = math.cos(yaw), math.sin(yaw)
    g = np.asarray(stroke["pose_after"], float)[:2]
    d = np.asarray(stroke["dir"], float)[:2]
    d = d / max(1e-9, float(np.linalg.norm(d)))
    now = np.asarray(stroke.get("pose_before") or [0.0, 0.0, 0.0], float)[:2]
    if float(np.dot(np.asarray(g, float) - now, d)) < PUSH_STOP_MIN_M:
        return None          # the stroke mostly turns the object: let it run its planned length
    return {"obj": spec.get("obj"),
            "goal": [float(st[0] + c * g[0] - s_ * g[1]), float(st[1] + s_ * g[0] + c * g[1])],
            "dir": [float(c * d[0] - s_ * d[1]), float(s_ * d[0] + c * d[1])],
            "tol": PUSH_GOAL_TOL_M}


def stroke_points(spec, stroke):
    """hand points (pre, contact start, contact end, post) of one stroke, base frame"""
    import numpy as np
    c = np.asarray(stroke["contact"], float)
    d = np.asarray(stroke["dir"], float)
    d = d / max(1e-9, float(np.linalg.norm(d)))
    z = float(spec["z"])
    a0 = np.array([c[0] - d[0] * float(spec["clear"]), c[1] - d[1] * float(spec["clear"]), z])
    a1 = np.array([c[0] + d[0] * float(stroke["len"]), c[1] + d[1] * float(stroke["len"]), z])
    up = np.array([0.0, 0.0, float(spec["above"])])
    return a0 + up, a0, a1, a1 + up


def plan_strokes(spec, pose_b, n=1):
    """the next n strokes from pose_b (base frame) with the limit-surface model (bmkgen/pushing.py)"""
    from . import pushing
    return pushing.plan(pose_b, spec["goal"], spec.get("poly") or spec["hull"], spec["c2"], spec["centroid"], sym_deg=spec["sym_deg"],
                        tol_m=spec["tol_m"], tol_deg=spec["tol_deg"], max_strokes=int(n), ok=_pose_ok(spec))


def _pose_ok(spec, pose=None):
    """where the object may end up (spec.bounds, stance frame). Measured as a violation rather than a yes/no, so
    that an object that has already overshot the box (the real push slides further than the model says) can still
    be pushed back instead of leaving the planner with no candidate at all."""
    bb = spec.get("bounds")
    if not bb:
        return None

    def viol(p):
        return (max(0.0, bb[0][0] - p[0], p[0] - bb[1][0]) + max(0.0, bb[0][1] - p[1], p[1] - bb[1][1]))
    v0 = viol(pose) if pose is not None else 0.0
    slack = float(spec.get("bounds_slack_m") or BOUNDS_SLACK_M)
    return lambda p: viol(p) <= v0 + slack


def stroke_options(spec, pose_b, n=PUSH_POSE_TRIES):
    """the n most promising strokes from pose_b, best first (the caller takes the first one its arm can run).

    Strokes whose contact line leaves spec.reach_box (where s5 found the closed fingertips can be put down on this
    surface) are dropped first: without that the model kept proposing contacts behind the object, out of reach."""
    from . import pushing
    lim = pushing.max_useful_len(pose_b, spec["goal"], spec["c2"], spec["sym_deg"])
    if spec.get("max_stroke_m"):
        lim = min(lim, float(spec["max_stroke_m"]))
    opts = pushing.best_strokes(pose_b, spec["goal"], spec.get("poly") or spec["hull"], spec["c2"], spec["centroid"],
                                sym_deg=spec["sym_deg"], n=int(n) * 3, ok=_pose_ok(spec, pose_b), max_len=lim)
    rb = spec.get("reach_box")
    if rb:
        def inside(xy):
            return rb[0][0] <= xy[0] <= rb[1][0] and rb[0][1] <= xy[1] <= rb[1][1]
        keep = []
        for o in opts:
            pre, a0, a1, post = stroke_points(spec, o)
            if inside(a0[:2]) and inside(a1[:2]):
                keep.append(o)
        # the box is where s5 measured the fingertips can push; if the object has drifted to where none of its
        # contacts are inside it, hand the unfiltered list to the IK rather than giving up (12-12 PSH-2)
        opts = keep or opts
    if spec.get("min_stroke_m"):      # the seating stroke: press it in, do not nudge it
        long = [o for o in opts if float(o["len"]) >= float(spec["min_stroke_m"]) - 1e-9]
        opts = long or opts
    return opts[:int(n)]


def turn_gain(pred, pose, gain: float = 1.0, lo: float = 0.3, hi: float = 4.0):
    """update the planner's turn gain from one stroke: how many times the model's predicted turn the object
    actually made. Only a stroke that was meant to turn it says anything, so small predictions are skipped."""
    try:
        pb = [float(v) for v in (pred[0] or [])]          # pose before the stroke
        pa = [float(v) for v in (pred[1] or [])]          # pose the model predicted after it
    except (TypeError, IndexError, ValueError):
        return None
    if len(pb) < 3 or len(pa) < 3 or len(pose) < 3:
        return None
    w = lambda d: (d + math.pi) % (2 * math.pi) - math.pi
    want, got = w(pa[2] - pb[2]), w(float(pose[2]) - pb[2])
    if abs(want) < math.radians(2.0):
        return None
    k = max(lo, min(hi, abs(got) / abs(want)))
    k = max(lo, min(hi, 0.5 * float(gain) + 0.5 * k))      # half a step at a time: the measurement is noisy
    return k if abs(k - float(gain)) > 0.02 else None


def push_pose_err(spec, pose_b):
    from . import pushing
    return pushing.err(pose_b, spec["goal"], spec["sym_deg"])


def push_pose_done(spec, pose_b) -> bool:
    dp, dth = push_pose_err(spec, pose_b)
    return dp <= float(spec["tol_m"]) and dth <= math.radians(float(spec["tol_deg"]))


SEAT_PUSH_M = 0.08           # the stroke that presses the object into the corner (bind.seat)


def plan_seat_stroke(arm, spec, q, pose_b, log=print, home=None):
    """PSH-3: once the strokes have brought the object near the corner, press it in along bind.seat (a unit
    direction in the stance frame). The walls do the last centimetres and the alignment; the planner's own
    tolerance is deliberately looser than the judge's."""
    import numpy as np
    d = spec.get("seat")
    if not d:
        return None
    d = np.asarray(d, float)[:2]
    d = d / max(1e-9, float(np.linalg.norm(d)))
    goal = [float(pose_b[0]) + d[0] * SEAT_PUSH_M, float(pose_b[1]) + d[1] * SEAT_PUSH_M, float(pose_b[2])]
    sub = dict(spec, goal=goal, tol_m=0.005, tol_deg=2.0, bounds=None, no_stop=True,
               min_stroke_m=float(spec.get("seat_len_m") or 0.05))
    log(f"[primitives] push_pose {spec.get('obj')}: seating stroke along {d.round(2).tolist()}")
    return plan_one_stroke(arm, sub, q, pose_b, log=log, home=home)


def plan_one_stroke(arm, spec, q, pose_b, log=print, home=None):
    """(executor items, arm joints at the end, the stroke) of the next stroke from pose_b; None at the goal.

    The model ranks the strokes; this takes the best one the arm can actually run — behind the object may be out
    of reach while beside it is not, and giving up on the first stroke would strand the push."""
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    if push_pose_done(spec, pose_b):
        return None
    dp, dth = push_pose_err(spec, pose_b)
    opts = stroke_options(spec, pose_b)
    if not opts:
        raise PlanError(f"push_pose {spec.get('obj')}: no stroke gets closer "
                        f"(off by {dp * 100:.1f} cm, {math.degrees(dth):.0f} deg)")
    errs = []
    starts = [(np.asarray(q, float), [])]
    if home is not None and float(np.abs(np.asarray(home, float) - np.asarray(q, float)).max()) > 1e-6:
        starts.append((np.asarray(home, float), ["home"]))     # the detour is planned only if a stroke needs it
    for q0, pre_steps in starts:
        for oi, stroke in enumerate(opts):
            pre, a0, a1, post = stroke_points(spec, stroke)
            d = (a1 - a0)[:2] / max(1e-9, float(np.linalg.norm((a1 - a0)[:2])))
            for xdir in (d, -d, np.array([-d[1], d[0]]), np.array([d[1], -d[0]])):
                Rc = frame([0, 0, -1.0], [float(xdir[0]), float(xdir[1]), 0.0])
                for path in arm.branches(a0, Rc, [pre], q0)[:12]:
                    try:
                        approach = arm.interp(q0, path[0])
                    except PlanError as e:
                        errs.append(str(e)[:70])
                        continue
                    for tw in PUSH_TWIST_DEG:
                        R1 = R.from_euler("z", tw, degrees=True) * Rc
                        try:
                            mv = arm.chain(path[-1], [a0, a1], R1, R0=Rc)
                            up = arm.chain(mv[-1], [a1, post], R1)
                        except PlanError as e:
                            errs.append(f"twist {tw:+.0f}: {e}"[:80])
                            continue
                        head = []
                        if pre_steps:          # back to the home posture first (and only then)
                            try:
                                head = [_jt(_detour(arm, arm_pair(arm), np.asarray(q, float), q0), "arm_home")]
                            except PlanError as e:
                                errs.append(f"home: {e}"[:70])
                                continue
                        log(f"[primitives] push_pose {spec.get('obj')}: stroke {float(stroke['len']):.3f} m "
                            f"(option {oi + 1}/{len(opts)}{' via home' if pre_steps else ''}; off by "
                            f"{dp * 100:.1f} cm, {math.degrees(dth):.0f} deg)")
                        pj, uj = _jt(mv, "push", slow=True), _jt(up, "push_up", slow=True)
                        stop = None if spec.get("no_stop") else stroke_stop(spec, stroke)
                        if stop:         # closed loop inside the stroke: stop when the object is where the model
                            pj["push_stop"] = stop               # says it should be, and lift from there
                            uj["lift_from_here"] = float(post[2] - a1[2])
                        return (head + [_jt(approach, "approach"), _jt(path, "push_down", slow=True),
                                        pj, uj], up[-1], stroke)
    raise PlanError(f"push_pose {spec.get('obj')}: none of the {len(opts)} stroke options has an IK branch "
                    + "; ".join(errs[:3]))


def _plan_push_pose(arm, s, stance, q, log=print, home=None):
    """op push_pose -> [grip closed, push_pose item, grip open]. The strokes planned here only prove the layout
    is feasible (every stroke has an IK branch); the executor plans its own from the measured pose."""
    spec = push_pose_spec(s, stance)
    budget = int(s.get("max_strokes") or PUSH_POSE_BUDGET)
    pose, qq, n = list(spec["nominal"]), q, 0
    for _ in range(budget):
        got = plan_one_stroke(arm, spec, qq, pose, log=log, home=home)
        if got is None:
            break
        _, qq, stroke = got
        pose, n = list(stroke["pose_after"]), n + 1
    if spec.get("seat"):            # the IK of the seating stroke is part of the layout's feasibility
        got = plan_seat_stroke(arm, spec, qq, pose, log=log, home=home)
        if got is not None:
            _, qq, _ = got
            n += 1
    if n == 0 and not push_pose_done(spec, spec["nominal"]):
        raise PlanError(f"push_pose {s.get('obj')}: no stroke planned")
    dp, dth = push_pose_err(spec, pose)
    log(f"[primitives] push_pose {s.get('obj')}: {n} strokes, model leaves {dp * 100:.1f} cm / "
        f"{math.degrees(dth):.0f} deg (closed loop re-plans each stroke)")
    return ([_grip("closed", 4), {"kind": "push_pose", "spec": spec, "left": budget, "planned": n},
             _grip("open", 2)], qq)
DOOR_PUSH_GAP_DEG = 8.0       # the fingertips start this far (about the hinge) off the door face
DOOR_PUSH_R = (0.85, 0.65)    # contact radius along the leaf, fraction of hinge->handle: start -> end of the sweep
DOOR_PUSH_TOP_M = 0.05        # fingertips this far below the door top (the hand stays above the door / cabinet)
DOOR_PUSH_FACE_M = 0.012      # fingertip half thickness: contact line this far off the face
DOOR_PUSH_OVER_DEG = 3.0      # close: least sweep past closed (the door seats against its stop); see door_push_points
JOINT_TRACK_LEAD_SLACK_DEG = 5.0   # mirrors oracle_server.JOINT_TRACK_GAP_DEG: how far the hand may lead the leaf
# Close: start the arc this far OUTSIDE where the door was planned to be. The executor paces the sweep against the
# door's measured angle (oracle_server joint_track) and stops on contact, so a lead-in costs nothing when the door
# is where it was planned - but without it the arc starts exactly at the planned angle, and a door that opened any
# further sits behind the whole arc and is never touched. 12-13: planned 45 deg + 8 deg gap = arc from 53, and the
# door had swung to 53.0 - the close spent 2500 s of episode time and never moved it.
# tried largest first: the lead-in is free when the arm can reach it, and 0 is the old behaviour, so a door the
# arm can only just reach still plans (12-13: a flat 15 deg made every one of 118 draws fail plan:ik)
# off by default again. It was added on 12-13 to reach a door that had been knocked to its 106 deg stop, which
# was the robot's own arm and base hitting the leaf - that is fixed at the source now (s5 nav leaf, arm_home
# raises), and with the door where the plan put it the lead-in only made the close sweep stall: L3 closed to
# -0.0 deg before it and stalled at 49 deg after. bind.close_margin_deg still sets one for a door that really
# does swing past its planned angle.
DOOR_CLOSE_START_MARGIN_DEG = (0.0,)
DOOR_PUSH_STEP_DEG = 15.0     # the sweep is a push against a pinned body: coarse steps are enough, and at
                              # 5 deg with slow pacing a 45 deg sweep cost ~300 s of episode (12-12)
DOOR_PUSH_UP_M = 0.12
DOOR_PUSH_BACK_M = 0.03


DOOR_CLOSE_TOL_DEG = 3.0      # close: the sweep stops once the door is this near shut (judge: joint_le 5 deg)
DOOR_PUSH_DZ = (0.0, -0.10, -0.20)    # push heights tried below the handle: a tall door (fridge handle 1.25 m) is
                                      # easier to sweep lower down, and the arm may not reach the handle height at all


def door_push_points(s, stance, dz: float = 0.0):
    """base-frame hand points of a door push: (pre, start, [arc...], post). The door leaf is modelled as the plane
    through the hinge axis along hinge->handle; the inner face lies on the axis line, the outer face (handle
    protrusion - 2 cm) in front of it. open: the fingertips sweep the inner side from from_deg - gap to to_deg; close:
    the outer side from from_deg + gap to -over."""
    import numpy as np
    h = s["handle"]
    hinge = np.asarray(h["hinge_xy"][:2], float)
    p = np.asarray(h["pos"][:2], float)
    sign = float(h.get("sign", 1.0))
    n = -np.asarray(h["approach"][:2], float)
    n = n / max(1e-9, float(np.linalg.norm(n)))                    # outward normal of the closed door (world)
    v = p - hinge
    bn = float(v @ n)
    u = v - bn * n
    W = float(np.linalg.norm(u))
    if W < 0.1:
        raise PlanError(f"door push: hinge->handle {W:.2f} m")
    u = u / W
    # sign convention of _arc: the hand turns by sign x deg about +z; opening must move the leaf along +n
    t = np.array([-u[1], u[0]]) * sign
    if float(t @ n) < 0:
        raise PlanError("door push: hinge sign does not open the door outwards")
    t_out = max(0.015, bn - 0.02)
    face = float(s.get("face_m") or DOOR_PUSH_FACE_M)   # close only: opening already works at the default
    on_handle = False
    if s["to"] == "open":
        off = -DOOR_PUSH_FACE_M
        a0, a1 = float(s["from_deg"]) - DOOR_PUSH_GAP_DEG, float(s["to_deg"])
    else:
        off = t_out + face
        margin = float(s.get("close_margin_deg", 0.0))
        on_handle = bool(s.get("on_handle"))
        # how far past shut the sweep has to end. The executor paces the hand so it never runs more than
        # JOINT_TRACK_GAP_DEG past the door's MEASURED angle, and the hand leads the leaf by phi, so a hand that
        # stops at a1 leaves the door at about a1 + phi + gap: with a fixed 3 deg overshoot that floor was 10.5
        # deg and the arc could not shut the door however long it ran (12-13 L1: door_push 38.6 -> 10.5, not
        # stalled, and the judge needs 5). Derive it from phi instead of writing one number for every door.
        r_end_ = W if on_handle else W * DOOR_PUSH_R[1]
        phi_ = math.degrees(math.atan2(abs(off), max(0.05, r_end_)))
        over = float(s.get("close_over_deg") or DOOR_PUSH_OVER_DEG)
        a0, a1 = float(s["from_deg"]) + DOOR_PUSH_GAP_DEG + margin, float(s["to_deg"]) - over
    # push at the handle height (where a person pushes), never nearer the top of the door than DOOR_PUSH_TOP_M:
    # a fixed offset below the top is fine on a 0.24 m microwave door but out of reach on a 0.5 m fridge door
    zc = min(float(h["pos"][2]) + dz, float(s["top_z"]) - DOOR_PUSH_TOP_M) + FINGER_TIP_M
    if zc < float(s.get("bottom_z", -1e9)) + DOOR_PUSH_TOP_M:
        raise PlanError(f"door push: {dz:+.2f} m is below the door")
    k = max(2, int(math.ceil(abs(a1 - a0) / DOOR_PUSH_STEP_DEG)))
    pts = []
    for i in range(k + 1):
        f = i / k
        ang = math.radians(sign * (a0 + (a1 - a0) * f))
        c_, s_ = math.cos(ang), math.sin(ang)
        # closing on the handle: stay out at the handle radius, which is the part of the outer side that sticks
        # out and can be reached without going around the door (12-12)
        r = W if on_handle else W * (DOOR_PUSH_R[0] + (DOOR_PUSH_R[1] - DOOR_PUSH_R[0]) * f)
        q = r * u + off * n
        w = hinge + np.array([c_ * q[0] - s_ * q[1], s_ * q[0] + c_ * q[1]])
        pts.append(np.array(_yaw_to_base(stance, [float(w[0]), float(w[1]), zc])))
    d = pts[-1][:2] - pts[-2][:2]
    d = d / max(1e-9, float(np.linalg.norm(d)))
    back = pts[-1] - np.r_[d * DOOR_PUSH_BACK_M, 0.0]
    post = back + [0, 0, DOOR_PUSH_UP_M]
    pre = pts[0] + [0, 0, DOOR_PUSH_UP_M]
    # the fingertips ride `off` clear of the leaf plane, which is itself an angle about the hinge: at the handle
    # radius this microwave's 4.95 cm offset is 8.3 deg. Without it the executor paces the hand onto the arc angle
    # the leaf is at and the fingers only graze it (12-12: a whole sweep moved the door 0.4 deg)
    r_end = W if on_handle else W * DOOR_PUSH_R[1]
    phi = math.degrees(math.atan2(abs(off), max(0.05, r_end))) * (1.0 if s["to"] != "open" else -1.0)
    return pre, pts, back, post, (a0, a1, phi)


def door_push_dirs(pts):
    """finger-axis candidates of a door push: along the first sweep segment, against it, across it"""
    import numpy as np
    d = pts[1][:2] - pts[0][:2]
    d = d / max(1e-9, float(np.linalg.norm(d)))
    return [d, -d, np.array([-d[1], d[0]]), np.array([d[1], -d[0]])]


DOOR_CLEAR_M = (0.08, 0.16, 0.24)   # heights above the open leaf's top edge tried for the fold back to home


def door_slab(s, stance, deg, margin=0.055):
    """the leaf's swept wedge as a keep-out volume in the base frame. The door is somewhere in [0, deg] - the arc
    the handle pull actually achieved varies run to run (12-12: 31, 42, 43 deg on the same plan) - so the arm must
    stay out of the whole wedge, not just the plane at the planned angle."""
    import numpy as np
    h = s["handle"]
    hinge = np.asarray(h["hinge_xy"][:2], float)
    pos = np.asarray(h["pos"][:2], float)
    n = -np.asarray(h["approach"][:2], float)
    n = n / max(1e-9, float(np.linalg.norm(n)))
    v = pos - hinge
    u0 = v - float(v @ n) * n
    W = float(np.linalg.norm(u0))
    u0 = u0 / max(1e-9, W)
    hb = _yaw_to_base(stance, [float(hinge[0]), float(hinge[1]), 0.0])[:2]
    yaw = math.radians(float(stance[2]))
    cy, sy = math.cos(yaw), math.sin(yaw)
    ub = np.array([cy * u0[0] + sy * u0[1], -sy * u0[0] + cy * u0[1]])      # closed direction, base frame
    z1 = _yaw_to_base(stance, [0.0, 0.0, float(s["top_z"])])[2]
    z0 = _yaw_to_base(stance, [0.0, 0.0, float(s.get("bottom_z", s["top_z"] - 0.30))])[2]
    return {"h": np.asarray(hb, float), "u0": ub, "sign": float(h.get("sign", 1.0)),
            "W": W, "z0": z0, "z1": z1, "m": float(margin), "a_max": float(deg)}


def _wedge_front_x(slab, n=13):
    """the keep-out wedge's nearest edge to the robot (smallest base x it occupies)"""
    import numpy as np
    h, u0, sg, W = slab["h"], slab["u0"], slab["sign"], slab["W"]
    xs = [float(h[0])]
    for k in range(n + 1):
        a = math.radians(sg * slab["a_max"] * k / n)
        c, sn = math.cos(a), math.sin(a)
        u = np.array([c * u0[0] - sn * u0[1], sn * u0[0] + c * u0[1]])
        xs.append(float(h[0] + W * u[0]))
    return min(xs)


def _wedge_y_span(slab, n=13):
    """the keep-out wedge's base-y extent (min, max): the lateral analogue of _wedge_front_x"""
    import numpy as np
    h, u0, sg, W = slab["h"], slab["u0"], slab["sign"], slab["W"]
    ys = [float(h[1])]
    for k in range(n + 1):
        a = math.radians(sg * slab["a_max"] * k / n)
        c, sn = math.cos(a), math.sin(a)
        u = np.array([c * u0[0] - sn * u0[1], sn * u0[0] + c * u0[1]])
        ys.append(float(h[1] + W * u[1]))
    return min(ys), max(ys)


DOOR_SIDE_CLEAR_M = 0.10            # lateral standoff beyond the wedge's y extent
DOOR_FRONT_CLEAR_M = (0.12, 0.20)   # standoff in front of the leaf's nearest edge, tried in order
DOOR_FRONT_X_MIN = 0.22             # never pull the hand nearer the torso than this


def _home_over_door(arm, s, stance, q, home, log=print):
    """fold the arm back to home WITHOUT crossing the open leaf. Two shapes of route, in order: around the FRONT of
    the door (back off to a standoff plane nearer the robot than the leaf's free edge, traverse there, then in to
    home) and OVER its top edge. Every candidate is checked link by link against the swept wedge (Arm.hits_keepout),
    because a route that cleared the hand still swept the leaf with the forearm (12-12)."""
    import numpy as np
    p0, R0 = arm.fk(q)
    p1, _ = arm.fk(np.asarray(home, float))
    slab = door_slab(s, stance, float(s["from_deg"]))
    arm.keepout = slab
    errs = []
    try:
        if arm.hits_keepout([np.asarray(q, float)]):
            log("[primitives] arm_home: the arm starts inside the door's wedge (it must back out first)")
        if arm.hits_keepout([np.asarray(home, float)]):
            log("[primitives] arm_home: HOME itself is inside the door's wedge - no fold can clear it")
        xf = _wedge_front_x(slab)
        for d in DOOR_FRONT_CLEAR_M:                  # around the front of the leaf
            xs = max(DOOR_FRONT_X_MIN, xf - d)
            pts = [np.asarray(p0, float), np.array([xs, p0[1], p0[2]]),
                   np.array([xs, p1[1], p1[2]]), np.asarray(p1, float)]
            try:
                route = arm.chain(q, pts, R0)
                out = _jt(route + arm.interp(route[-1], home), "arm_home")
                log(f"[primitives] arm_home: around the front of the door at x {xs:.2f} m")
                return out
            except PlanError as e:
                errs.append(f"front {xs:.2f}: {e}"[:90])
        z_top = _yaw_to_base(stance, [0.0, 0.0, float(s["top_z"])])[2]
        for dz in DOOR_CLEAR_M:                       # over the top edge
            zt = z_top + dz
            pts = [np.asarray(p0, float)]
            if float(p0[2]) < zt:
                pts.append(np.array([p0[0], p0[1], zt]))
            pts.append(np.array([p1[0], p1[1], max(zt, float(p1[2]))]))
            try:
                route = arm.chain(q, pts, R0)
                out = _jt(route + arm.interp(route[-1], home), "arm_home")
                log(f"[primitives] arm_home: over the door, +{dz:.2f} m above its top edge")
                return out
            except PlanError as e:
                errs.append(f"over +{dz:.2f}: {e}"[:90])
        # 3) retract, THEN fold. The two routes above walk the hand to home's POSITION keeping the current wrist
        # orientation and turn it there, and that turn is a joint-space move at full stretch: 12-13 L2 failed every
        # over-the-top height with "joint interpolation crosses the open door", not on the arc itself. Folding from
        # the retracted pose instead never puts the hand next to the leaf while the elbow swings.
        for xs in sorted({max(DOOR_FRONT_X_MIN, xf - d) for d in DOOR_FRONT_CLEAR_M}):
            pts = [np.asarray(p0, float), np.array([xs, p0[1], p0[2]])]
            try:
                route = arm.chain(q, pts, R0)
                out = _jt(route + arm.interp(route[-1], home), "arm_home")
                log(f"[primitives] arm_home: retract to x {xs:.2f} m, then fold")
                return out
            except PlanError as e:
                errs.append(f"retract {xs:.2f}: {e}"[:90])
        # 4) around the hinge side: the lateral analogue of route 1, for a leaf that blocks the way back but
        # leaves the other side of the appliance free
        y0_, y1_ = _wedge_y_span(slab)
        for ys_ in sorted({y0_ - DOOR_SIDE_CLEAR_M, y1_ + DOOR_SIDE_CLEAR_M},
                          key=lambda v: abs(v - float(p1[1]))):
            pts = [np.asarray(p0, float), np.array([p0[0], ys_, p0[2]]),
                   np.array([p1[0], ys_, p1[2]]), np.asarray(p1, float)]
            try:
                route = arm.chain(q, pts, R0)
                out = _jt(route + arm.interp(route[-1], home), "arm_home")
                log(f"[primitives] arm_home: around the hinge side at y {ys_:.2f} m")
                return out
            except PlanError as e:
                errs.append(f"side {ys_:.2f}: {e}"[:90])
        try:
            out = _jt(arm.interp(q, home), "arm_home")
            log("[primitives] arm_home: the plain fold clears the open door")
            return out
        except PlanError as e:
            errs.append(f"plain: {e}"[:90])
    finally:
        arm.keepout = None
    # folding through the leaf anyway was the old behaviour and it produced reference solutions that knocked the
    # door open and then could not close it: 12-13 L2 arm_home 44 -> 76 deg and the drive to the shut stance
    # 76 -> 106 (its 110 deg stop), after which the close swept 62 calls at the planned 45 deg and never touched
    # the door. A layout whose fold cannot clear the open door is not a layout - let s5 reject it and draw another.
    raise PlanError("arm home: no route clears the open door (" + "; ".join(errs[:9]) + ")")


def _plan_door_push(arm, s, stance, q, log=print):
    """closed fingertips down beside the door, swept along the door arc, backed off and lifted"""
    from scipy.spatial.transform import Rotation as R
    errs = []
    # the close lead-in, widest first: starting the arc outside where the door was planned to be is free when
    # the arm can reach it, and the executor's angle pacing then closes in on wherever the door actually is
    # (lead-in, overshoot): the derived overshoot first, the old fixed one as a fallback so a door whose longer
    # sweep has no IK still plans (it just cannot be shut as far)
    _tries = ([(float(m), None) for m in (s.get("close_margins") or [0.0])]
              if s["to"] != "open" else [(0.0, None)])
    for _m, _ov in _tries:
     s_ = dict(s, close_margin_deg=float(_m), **({} if _ov is None else {"close_over_deg": float(_ov)}))
     for dz in DOOR_PUSH_DZ:
       try:
         pre, pts, back, post, (_a0, _a1, _phi) = door_push_points(s_, stance, dz)
       except PlanError as e:
         errs.append(str(e)[:80])
         continue
       for xdir in door_push_dirs(pts):
         Rc = frame([0, 0, -1.0], [float(xdir[0]), float(xdir[1]), 0.0])
         for path in arm.branches(pts[0], Rc, [pre], q)[:24]:
                   try:
                       approach = arm.interp(q, path[0])
                   except PlanError as e:
                       errs.append(str(e)[:80])
                       continue
                   for tw in PUSH_TWIST_DEG:
                       R1 = R.from_euler("z", tw, degrees=True) * Rc
                       try:
                           mv = arm.chain(path[-1], pts, R1, R0=Rc)
                           up = arm.chain(mv[-1], [pts[-1], back, post], R1)
                       except PlanError as e:
                           errs.append(f"twist {tw:+.0f}: {e}"[:90])
                           continue
                       log(f"[primitives] door push {s['to']} {dz:+.2f} m: {s['from_deg']:.0f} -> {s['to_deg']:.0f} deg, twist {tw:+.0f}")
                       dpj = _jt(mv, "door_push")
                       if s["to"] != "open" and s.get("obj"):
                           # closed loop (oracle_server joint_track): the sweep is paced against the door's own angle
                           # and stops when it is shut. Open loop, the arc either overshot into the leaf or stopped
                           # short of the judged 5 deg, because the door does not follow the planned angle (12-12)
                           dpj["joint_track"] = {"joint": f"{s['obj']}.door", "alt": f"{s['obj']}.joint0",
                                                 "a0": _a0, "a1": _a1, "phi": _phi,
                                                 "to": float(s["to_deg"]), "tol": DOOR_CLOSE_TOL_DEG}
                       uj = _jt(up, "push_up")
                       if dpj.get("joint_track"):     # the sweep may stop anywhere along the arc: retreat from there
                           uj["lift_from_here"] = DOOR_PUSH_UP_M
                       return ([_grip("closed", 4, no_grasp=True), _jt(approach, "approach"), _jt(path, "push_down", slow=True),
                                dpj, uj, _grip("open", 2)], up[-1])
    raise PlanError(f"door push {s['to']}: no IK branch for the door sweep: " + "; ".join(errs[:3]))


def expand(plan: dict, log=print) -> List[dict]:
    """plan -> executor steps (drive / jt / grip). Raises PlanError when no grasp branch carries a block through."""
    import numpy as np
    from . import dexhand
    dexhand.activate_for_plan(plan)
    st = plan["init_state"]
    home = np.array(st["init_arm"], float)
    arm = Arm(plan["arm"], st["body_state"], plan["ik_cfg"], plan.get("posture"))
    others: dict = {}                     # the other hand's model, for grasp steps with their own "arm" (bind.arm_of)
    steps = plan["steps"]
    stance = list(plan["start"])
    q = home.copy()
    out: List[dict] = []
    if plan.get("spawn_body_state") and any(abs(float(a) - float(b)) > 1e-3
                                            for a, b in zip(plan["spawn_body_state"], st["body_state"])):
        # POSTURE: the robot spawns with spawn_body_state; every arm plan below assumes init body_state -> move first
        out.append({"kind": "waist", "values": [float(v) for v in st["body_state"]], "n": WAIST_MOVE_CALLS})
    i = 0
    while i < len(steps):
        s = steps[i]
        if s["op"] == "navigate":
            # art_put_close: fold the arm in BEFORE driving back to the door. 12-12: the arm was carried to the
            # shut stance still stretched out over the table from the load, and it swept the open door from 41 deg
            # to its 105 deg stop on the way - the closing step then had nothing left to push
            nxt = next((x for x in steps[i + 1:] if x["op"] not in ("grip", "release")), None)
            # door_push OR grasp_handle: both are how the chain shuts the door, so both mean the leaf is open on
            # this drive. 12-13: with close_push false the next op is grasp_handle, the fold was skipped, and the
            # arm was carried stretched out to the shut stance - drive 34 -> 105 deg, the door's stop, again
            if nxt is not None and nxt["op"] in ("door_push", "grasp_handle") and np.abs(q - home).max() > 1e-3:
                if nxt["op"] == "grasp_handle":
                    # a re-grasp step carries no door slab (top_z / from_deg) and its handle is already turned to
                    # the open angle; door_slab wants the CLOSED handle, so build the slab from the first grasp
                    # (12-14 review: this branch raised KeyError 'from_deg' on every close_push false plan)
                    g0 = next((x for x in steps if x["op"] == "grasp_handle" and not x["handle"].get("reopen")), nxt)
                    fj = next((x for x in steps if x["op"] == "follow_joint"), {})
                    bz = float(g0["xyz"][2]) - float(g0["bottom_offset"])
                    nxt = dict(g0, top_z=bz + float(g0["size"][2]), bottom_z=bz,
                               from_deg=float(fj.get("open_deg", 70.0)))
                out.append(_home_over_door(arm, nxt, stance, q, home, log))
                q = home.copy()
            for sd, oa in others.items():     # the other hand worked last (bind.arm_of): fold it in before driving
                if np.abs(q[oa.sl] - home[oa.sl]).max() > 1e-3:
                    qh = q.copy()
                    qh[oa.sl] = home[oa.sl]
                    out.append(dict(_jt(oa.interp(q, qh), "arm_home"), arm=sd))
                    q = qh
            out += [_drive(w, 0.03) for w in s["path"]]
            out[-1]["tol"] = 0.015
            stance = list(s["path"][-1])
            i += 1
            continue
        if s["op"] == "door_push":            # art_put_close: fingertip door swing (no grasp)
            # arm home before and after: the joint move from the door / cavity posture straight to the next target
            # swept the arm through the open door and knocked the microwave off (12-10 BMK-1 L2 sim, L1 stalled)
            if np.abs(q - home).max() > 1e-3:
                out.append(_home_over_door(arm, s, stance, q, home, log))
                q = home.copy()
            block, q = _plan_door_push(arm, s, stance, q, log)
            out += block
            out.append(_jt(arm.interp(q, home), "arm_home"))     # the door is shut now: nothing to clear
            q = home.copy()
            i += 1
            continue
        if s["op"] == "push":                 # capability templates: closed-gripper fingertip push (no grasp)
            block, q = _plan_push(arm, s, stance, q, log)
            out += block
            i += 1
            continue
        if s["op"] == "push_pose":            # NPH push to a pose: closed loop, one stroke per re-plan (12-11)
            block, q = _plan_push_pose(arm, s, stance, q, log, home=home)
            out += block
            i += 1
            continue
        if s["op"] == "answer":               # capability templates: write the answer (oracle_server "answer" step)
            out.append({"kind": "answer", "key": s["key"], "value": s["value"]})
            i += 1
            continue
        if s["op"] == "cloth":                # FEM towel: carry / fold phases (_plan_cloth)
            block, stance, q = _plan_cloth(plan, s, stance, q, home, log)
            out += block
            i += 1
            continue
        if s["op"] == "hold_pan":             # BIM-2: the left hand lifts the pan out past the table edge and
            from .bim2 import plan_hold_pan   # holds it there; every step after this one is a right-arm step
            block, q = plan_hold_pan(plan, s, stance, q, home, log)
            out += block
            i += 1
            continue
        if s["op"] == "hold_steady":          # BIM-1 / BIM-3: one hand holds, the other inserts / caps (bim2)
            j = next((k for k in range(i + 1, len(steps)) if steps[k]["op"] == "release_assist"), len(steps) - 1)
            from .bim2 import plan_assist
            block, stance, q = plan_assist(plan, steps[i:j + 1], stance, q, home, log)
            out += block
            i = j + 1
            continue
        if s["op"] == "handover":             # BIM-4: right hand -> left hand -> container (bim2.plan_handover)
            j = next((k for k in range(i + 1, len(steps)) if steps[k]["op"] == "release_hand"), len(steps) - 1)
            from .bim2 import plan_handover
            block, stance, q = plan_handover(plan, steps[i:j + 1], stance, q, home, log)
            out += block
            i = j + 1
            continue
        if s["op"] == "grasp2":               # BIM box: both hands pinch, lift, strafe, lower, release (_plan_bimanual)
            j = next((k for k in range(i + 1, len(steps)) if steps[k]["op"] == "release2"), len(steps) - 1)
            block, stance, q = _plan_bimanual(plan, steps[i:j + 1], stance, q, home, log)
            out += block
            i = j + 1
            continue
        if s["op"] == "hold":                 # cart: both arms hold, push, release (_plan_cart)
            j = next((k for k in range(i + 1, len(steps)) if steps[k]["op"] == "release"), len(steps) - 1)
            block, stance, q = _plan_cart(plan, steps[i:j + 1], stance, q, home, log)
            out += block
            i = j + 1
            continue
        if s["op"] in ("grasp", "grasp_handle", "hold"):
            j = next((k for k in range(i + 1, len(steps)) if steps[k]["op"] == "release"), len(steps) - 1)
            side = "left" if str(s.get("arm") or arm.side).lower().startswith("l") else "right"
            if side != arm.side:
                # a grasp step of the other hand (build_plan: bind.arm_of, 12-16 hotel room: the left hand bins the
                # trash on its own side, the right sweeps): the same block planner on that arm's model; the steps
                # carry "arm" so the oracle moves and grips that hand (oracle_server ARM switch)
                oa = others.get(side) or others.setdefault(side, Arm(side, st["body_state"], plan["ik_cfg"],
                                                                      plan.get("posture")))
                block, stance, q = _plan_block(oa, steps[i:j + 1], stance, q, home, log)
                block = [dict(x, arm=side) if x.get("kind") in ("jt", "grip") else x for x in block]
                out += block
                i = j + 1
                continue
            block, stance, q = _plan_block(arm, steps[i:j + 1], stance, q, home, log)
            out += block
            if s["op"] == "grasp_handle" and j + 1 < len(steps):
                # door opened and more to do: arm home first (the joint approach from the door posture swept the
                # open gripper through the item inside the fridge, 12-04 cooler_pick); reach_check.run mirrors it
                out.append(_jt(_detour(arm, arm_pair(arm), q, home), "arm_home"))
                q = home.copy()
            i = j + 1
            continue
        if s["op"] == "retreat":
            p, Rc = arm.fk(q)
            traj = arm.chain(q, [p, p + [0, 0, s["dz"]]], Rc)
            out.append(_jt(traj, "retreat"))
            q = traj[-1]
            i += 1
            continue
        raise PlanError(f"primitive {s['op']} outside a grasp..release block is not supported")
    return out


def _drive(w, tol):
    return {"kind": "drive", "goal": [float(w[0]), float(w[1]), float(w[2])], "tol": tol}


def _jt(traj, name, slow=False, fix=None, tol=None):
    d = {"kind": "jt", "traj": [list(map(float, x)) for x in traj], "slow": slow, "name": name, "fix": fix}
    if tol is not None:
        d["tol"] = float(tol)
    return d


def _grip(g, n, no_grasp: bool = False):
    """no_grasp: the hand closes on purpose while holding nothing (a fingertip push). The oracle arms its
    abort-on-miss watcher on any closed gripper while a grasp object is set, so without this flag a push
    that follows a grasp cuts the plan - which is what ended every close of BMK-1 on 12-12, three
    checkpoints in."""
    return {"kind": "grip", "grip": g, "n": n, **({"no_grasp": True} if no_grasp else {})}


def _hand_side(cands, size, sup):
    """dexterous hand (bmkgen/dexhand.py side_top_max_m): a level side grasp keeps the hand body (palm, finger roots,
    all on the centre +x side) above the object -> only centre x up, and the object top at most side_top_max_m above
    the centre (12-07 sharpa: an upright 6.5 cm bottle gripped at mid height had the palm and the index / middle roots
    up to 2.8 cm inside it; s1b pushed it 30 cm away)"""
    import numpy as np
    from . import dexhand
    rl = dexhand.side_rules()
    if rl is None:
        return cands
    out = []
    for g, R_, p in cands:
        if R_.as_matrix()[2, 0] < 0.7:                 # centre x not pointing up: the hand body would sit in the object
            continue
        dz = 0.0
        if sup is not None and size and rl.get("top_max") is not None:
            dz = max(dz, (sup + float(size[2]) - rl["top_max"]) - float(g[2]))
        if sup is not None and rl.get("min_above") is not None:     # the hand below the centre clears the support
            dz = max(dz, (sup + rl["min_above"]) - float(g[2]))
        out.append((g + np.array([0.0, 0.0, dz]), R_, p + np.array([0.0, 0.0, dz])))
    return out


def jaw_q(width: float) -> float:
    """G2 90d gripper joint value (0 open .. -0.902 closed, oracle_server --closed -0.909) for a jaw opening `width`
    (finger_tip_depth's linkage: pad faces at +-width / 2)"""
    lx, lz = rules.G2_FINGER_LINK_M
    L, a0 = math.hypot(lx, lz), math.atan2(lz, lx)
    c = (max(0.0, float(width)) / 2.0 - rules.G2_FINGER_PIVOT_X_M + rules.G2_FINGER_PAD_INSET_M) / L
    return round(-(math.acos(max(-1.0, min(math.cos(a0), c))) - a0), 4)


def neighbor_keepouts(gstep, stance):
    """[(xy, r, z bottom, z top)] of the objects around a grasp target, base frame of the stance"""
    out = []
    for n in gstep.get("neighbors") or []:
        o = _yaw_to_base(stance, [n["xy"][0], n["xy"][1], n["zb"]])
        out.append(((o[0], o[1]), float(n["r"]), o[2], o[2] + (float(n["zt"]) - float(n["zb"])), n.get("obj")))
    return out


def finger_sweep_hit(g, Rc, pre, nbk, n=8, clear=None):
    """name of the first neighbour the open fingers enter on the straight pre-grasp -> grasp move, else None"""
    import numpy as np
    if not nbk:
        return None
    clear = FINGER_NB_CLEAR_M if clear is None else float(clear)
    M = Rc.as_matrix()
    xc, za = M[:, 0], M[:, 2]                 # closing axis, approach
    g, pre = np.asarray(g, float), np.asarray(pre, float)
    for t in np.linspace(0.0, 1.0, n):
        c = pre + (g - pre) * t
        for sgn in (1.0, -1.0):
            for up in (0.0, FINGER_UP_M / 2, FINGER_UP_M):
                p = c + za * (FINGER_TIP_M - up) + sgn * xc * FINGER_OPEN_HALF_M
                for (ox, oy), r, zb, zt, name in nbk:
                    if zb - clear <= p[2] <= zt + clear and \
                            math.hypot(p[0] - ox, p[1] - oy) < r + FINGER_SWEEP_R_M + clear:
                        return name or "neighbour"
    return None


def _plan_block(arm, block, stance0, q0, home, log):
    """grasp .. release solved with one IK branch; tries grasp yaws x branches nearest to the current posture first"""
    import numpy as np
    g0 = block[0]
    if g0["op"] == "grasp_handle" or g0["op"] == "hold":
        h = g0.get("handle") or {}
        if not h.get("pos"):
            raise PlanError(f"{g0['op']}: layout.params.handle {{pos, approach, closing}} (world) missing")
        gstep = dict(g0, xyz=h["pos"], yaw=0.0, round=False,
                     grasps=[{"pos": [0, 0, 0], "approach": h.get("approach", [1, 0, 0]), "closing": h.get("closing", [0, 0, 1]),
                              "kind": "handle"}])
    else:
        gstep = g0
    cands = []
    for g, Rc, pre in _grasp_candidates(gstep, stance0):
        for path in arm.branches(g, Rc, [pre], q0):
            cands.append((float(np.abs(path[0][arm.sl] - q0[arm.sl]).max()) + arm.posture_cost(path), g, Rc, pre, path))
    cands.sort(key=lambda v: v[0])
    if not cands:
        raise PlanError(f"no IK branch reaches the grasp of {gstep.get('obj')}")
    nbk = neighbor_keepouts(gstep, stance0) if g0["op"] == "grasp" else []
    if nbk:
        hits = [finger_sweep_hit(c[1], c[2], c[3], nbk, clear=gstep.get("neighbor_clear_m")) for c in cands]
        clear = [c for c, h in zip(cands, hits) if h is None]
        if not clear:
            raise PlanError(f"open fingers hit a neighbour on every grasp of {gstep.get('obj')} ({sorted(set(hits))})")
        if len(clear) < len(cands):
            log(f"[primitives] {gstep.get('obj')}: {len(cands) - len(clear)} of {len(cands)} branches dropped, open "
                f"fingers hit {sorted(set(h for h in hits if h))}")
        cands = clear
    errs = []
    carrying = any(s["op"] == "navigate" for s in block) and g0["op"] == "grasp"
    for strict in ((True, False) if SCENE is not None and carrying else (False,)):
        n_clear = 0                       # strict pass: give up after this many branches failed on scene clearance
        for ci, (cost, g, Rc, pre, path) in enumerate(cands):
            if SEARCH_CAP and ci >= VERIFY_BLOCK_BRANCHES:
                errs.append(f"search capped after {ci} of {len(cands)} branches (s5 verify)")
                break
            try:
                out, stance, q = _try_block(arm, block, stance0, q0, g, Rc, pre, path, gstep, strict=strict, log=log)
                log(f"[primitives] block {g0.get('obj')}: branch cost {cost:.2f} of {len(cands)} ok"
                    + (" (relaxed: best scene clearance)" if SCENE is not None and carrying and not strict else ""))
                return out, stance, q
            except PlanError as e:
                errs.append(str(e)[:90])
                if strict and "scene clearance" in str(e):
                    n_clear += 1
                    if n_clear >= rules.CARRY_STRICT_BRANCHES:
                        break
    from collections import Counter
    kinds = Counter(e.split(" @")[0].split(":")[0][:40] for e in errs)
    raise PlanError(f"{len(cands)} grasp branches, none completes the block: " + "; ".join(errs[:3])
                    + " | by kind: " + ", ".join(f"{k} x{v}" for k, v in kinds.most_common(6)))


def object_keepout(gstep, stance):
    """target object's keep-out cylinder in the grasp-stance base frame: (xy centre, radius, bottom z, top z), or None
    when the step has no resting object (handles)"""
    if gstep.get("bottom_offset") is None or gstep.get("op") != "grasp":
        return None
    sz = gstep.get("size") or [0.05, 0.05, 0.1]
    if gstep.get("lie") is not None:     # lying on its side: height = its y extent, footprint x by z (origin = centre)
        o = _yaw_to_base(stance, gstep["xyz"])
        zb = o[2] - sz[1] / 2.0
        return (o[0], o[1]), math.hypot(sz[0], sz[2]) / 2, zb, zb + sz[1]
    ko = gstep.get("keepout_local")
    if ko is not None and ko.get("off"):
        # handle grasps (pour): the pre-grasp's open fingertips are already beside the body (the handle sticks out
        # only ~4 cm), the body keep-out rejects every branch; the straight descend along the approach stays
        return None
    if ko:          # only the body {c (object frame xy), r} is kept out
        yw = math.radians(gstep.get("yaw", 0.0))
        cw = [gstep["xyz"][0] + math.cos(yw) * ko["c"][0] - math.sin(yw) * ko["c"][1],
              gstep["xyz"][1] + math.sin(yw) * ko["c"][0] + math.cos(yw) * ko["c"][1]]
        o = _yaw_to_base(stance, [cw[0], cw[1], gstep.get("center_z", gstep["xyz"][2])])
        zb = _yaw_to_base(stance, gstep["xyz"])[2] - gstep["bottom_offset"]
        return (o[0], o[1]), float(ko["r"]), zb, zb + sz[2]
    o = _yaw_to_base(stance, [gstep["xyz"][0], gstep["xyz"][1], gstep.get("center_z", gstep["xyz"][2])])
    zb = _yaw_to_base(stance, gstep["xyz"])[2] - gstep["bottom_offset"]
    r = max(sz[0], sz[1]) / 2 if gstep.get("round") else math.hypot(sz[0], sz[1]) / 2
    return (o[0], o[1]), r, zb, zb + sz[2]


def container_keepout(gstep, stance):
    """keep-out cylinder of the container the grasp target rests in (same form as object_keepout), or None"""
    c = gstep.get("container")
    if not c or gstep.get("op") != "grasp":
        return None
    sz = c["size"]
    o = _yaw_to_base(stance, c["xyz"])
    zb = o[2] - c["bottom_offset"]
    if c.get("inner_xy") is not None:      # floor container (cart): the basket cylinder up to its rim
        oi = _yaw_to_base(stance, [c["inner_xy"][0], c["inner_xy"][1], c["rim"]])
        return (oi[0], oi[1]), float(c["inner_r"]), zb, oi[2] + CONTAINER_KEEP_UP_M
    return (o[0], o[1]), math.hypot(sz[0], sz[1]) / 2, zb, zb + sz[2] + CONTAINER_KEEP_UP_M


def approach_object_intrusion(link_seq, keep) -> float:
    """how deep (m) the open gripper (gripper centre .. fingertips along the flange -> centre axis, inflated by
    GRIPPER_OPEN_HALF_M) enters the target object's cylinder + APPROACH_OBJECT_CLEAR_M over the postures of an
    approach (link points per posture, Arm.link_points); <= 0 = clear (rules: in-hand drops 2026-11-28, cause 2)"""
    import numpy as np
    if keep is None or not len(link_seq):
        return -1.0
    (ox, oy), r, zb, zt = keep
    m = rules.APPROACH_OBJECT_CLEAR_M
    worst = -1.0
    for L in link_seq:
        L = np.asarray(L, float)
        c, f = L[4], L[3]
        a = (c - f) / max(1e-9, np.linalg.norm(c - f))
        for s in np.linspace(0.0, FINGER_TIP_M, 4):
            p = c + a * s
            dxy = r + rules.GRIPPER_OPEN_HALF_M + m - math.hypot(p[0] - ox, p[1] - oy)
            dz = zt + m - p[2]
            if dxy > 0 and dz > 0 and p[2] > zb - 0.05:
                worst = max(worst, min(dxy, dz))
    return worst


def _approach_route(arm, q, path, pre, Rc, keep, log=print, ckeep=None):
    """joint-space approach q -> pre-grasp (path[0]); when its open gripper sweeps through the target object, a hover
    route instead: joint-space to a point above the pre-grasp (APPROACH_HOVER_M), then straight down to the pre-grasp"""
    import numpy as np
    # 12-09: the moving arm also keeps rules.ARM_ARM_CLEAR_M from the other (resting) arm; G2 has no self-collision
    # in genie (PLC-3 L11 / FRC-2 L3 / HRI L1 / HRI-1 L3 swept through it). _detour: straight joint path first, then
    # the hand on a straight line (_cart_route, 12-16), then shoulder-first / wrist-first legs; a branch without a clear route is rejected (next grasp branch)
    pair = arm_pair(arm)
    approach = _detour(arm, pair, q, path[0], cart=True)
    La = [arm.link_points(x) for x in approach]
    d = max(approach_object_intrusion(La, keep), approach_object_intrusion(La, ckeep))
    if d <= 0 and arms_clear(arm, approach):
        return approach
    if d <= 0:
        err = f"approach: arms {arms_gap(pair, approach, stride=2)[0]:.3f} m apart < {rules.ARM_ARM_CLEAR_M}"
    else:
        err = f"approach: open gripper {d:.3f} m into the target object"
    for h in rules.APPROACH_HOVER_M:
        try:
            up = arm.chain(path[0], [np.asarray(pre, float), np.asarray(pre, float) + [0, 0, h]], Rc)
            route = _detour(arm, pair, q, up[-1], cart=True)
        except PlanError as e:
            err = f"approach hover {h}: {e}"[:120]
            continue
        down = up[::-1][1:] + [np.asarray(path[0], float)]
        dh = max(approach_object_intrusion([arm.link_points(x) for x in route + down], keep),
                 approach_object_intrusion([arm.link_points(x) for x in route], ckeep))
        if dh > 0:
            err = f"approach hover {h}: {dh:.3f} m into the target object"
            continue
        if not arms_clear(arm, route + down):
            err = f"approach hover {h}: arms closer than {rules.ARM_ARM_CLEAR_M} m"
            continue
        log(f"[primitives] {err} -> hover {h} m above the pre-grasp")
        return route + down
    raise PlanError(err)


def _hover_alt(arm, q, path, pre, Rc, keep, used, stance):
    """second approach for the executor's stall recovery (rules.APPROACH_STALL_JERR): the highest hover route that
    clears the target object and the scene, when it differs from the route in use; None otherwise"""
    import numpy as np
    for h in sorted(rules.APPROACH_HOVER_M, reverse=True):
        try:
            up = arm.chain(path[0], [np.asarray(pre, float), np.asarray(pre, float) + [0, 0, h]], Rc)
            route = arm.interp(q, up[-1]) + up[::-1][1:] + [np.asarray(path[0], float)]
        except PlanError:
            continue
        if len(route) == len(used) and np.allclose(np.asarray(route), np.asarray(used)):
            return None
        L = [arm.link_points(x) for x in route]
        if approach_object_intrusion(L, keep) > 0 or not arms_clear(arm, route):
            continue
        if SCENE is not None and approach_clearance(L, stance, cap=rules.APPROACH_AXIS_SCENE_CLEAR_M + 0.05) < rules.APPROACH_AXIS_SCENE_CLEAR_M:
            continue
        return route
    return None


def nominal_center(gstep, stance):
    """the executor's reference point of the grasped object (base frame): what the hook reports as its position = its
    AABB centre. For an asymmetric object (jug with a handle: 1 cm off its origin, gstep aabb_c) that centre, else the
    origin at the box centre height (11-30 pour L0: with the origin the xy fix moved the grasp 1.16 cm off a 1.5 cm
    handle bar, closed on nothing)"""
    import numpy as np
    x, y = gstep["xyz"][0], gstep["xyz"][1]
    if gstep.get("aabb_c") is not None:
        yw = math.radians(gstep.get("yaw", 0.0))
        ac = gstep["aabb_c"]
        x, y = x + math.cos(yw) * ac[0] - math.sin(yw) * ac[1], y + math.sin(yw) * ac[0] + math.cos(yw) * ac[1]
    return np.array(_yaw_to_base(stance, [x, y, gstep.get("center_z", gstep["xyz"][2])]))


POUR_SHIFT_ELBOW_SLACK_M = 0.015   # executor correction: elbow may come this much inside ELBOW_ABS_Y_MIN (torso at 0.15)
POUR_SHIFT_JOINT_MARGIN = 0.01     # ... and joints this close to their limits (the plan keeps JOINT_MARGIN)


def pour_shift(arm, traj, d_hand):
    """the executor's in-hand correction of a pour trajectory: the jug sits d_hand (gripper frame) off where the plan put
    it, every hand pose moves by -R d_hand so the spout lands where planned (IK seeded along the trajectory). Margins
    relaxed for this few-cm correction (11-30: 2.9 cm back failed the plan's elbow margin by 1 mm)"""
    import numpy as np
    out, q = [], np.asarray(traj[0], float)
    for qi in traj:
        p, Rr = arm.fk(qi)
        q = arm.solve(np.asarray(p) - Rr.apply(d_hand), Rr, q)
        r = np.asarray(q[arm.sl])
        if arm.elbow_out(q) < -POUR_SHIFT_ELBOW_SLACK_M or np.any(r <= arm.lo + POUR_SHIFT_JOINT_MARGIN) or \
                np.any(r >= arm.hi - POUR_SHIFT_JOINT_MARGIN) or np.abs(np.asarray(q) - (out[-1] if out else q)).max() > 0.5:
            raise PlanError(f"pour shift: elbow {arm.elbow_out(q):.3f} / joint limits")
        out.append(np.asarray(q, float))
    return out


def _try_block(arm, block, stance, q, g, Rc, pre, path, gstep, strict=False, log=print):
    import numpy as np
    out = []
    approach = _approach_route(arm, q, path, pre, Rc, object_keepout(gstep, stance), log=log,
                               ckeep=container_keepout(gstep, stance))
    if SCENE is not None:              # the open gripper must not sweep through the table on the way (side reach class)
        cl = approach_clearance([arm.link_points(x) for x in approach], stance, cap=rules.APPROACH_AXIS_SCENE_CLEAR_M + 0.05)
        if cl < rules.APPROACH_AXIS_SCENE_CLEAR_M:
            raise PlanError(f"approach: wrist / gripper {cl:.3f} m from the scene < {rules.APPROACH_AXIS_SCENE_CLEAR_M}")
    o_nom = nominal_center(gstep, stance)
    if gstep.get("preshape_w"):        # jaws pre-closed to this opening (handle beside a body: the open jaw hits it)
        out.append(_grip(jaw_q(gstep["preshape_w"]), 3))
    out.append(_jt(approach, "approach"))
    alt = _hover_alt(arm, q, path, pre, Rc, object_keepout(gstep, stance), approach, stance)
    if alt is not None:                # executor: taken when the approach stalls (back along the executed part first)
        out[-1]["alt"] = [list(map(float, x)) for x in alt]
    out.append(_jt(path, "descend", slow=True, fix={"pre": list(pre), "g": list(g), "R": Rc.as_quat().tolist(),
                                                     "o_nom": list(o_nom), "obj": gstep.get("obj")}))
    out += [_grip("closed", 4), _grip("closed", 2)]
    g0op = block[0]["op"]
    q = path[-1]
    hand = np.asarray(g, float)
    off = np.asarray(g) - np.array(_yaw_to_base(stance, gstep["xyz"]))      # grasp point - object origin, grasp-stance base frame
    obj = {"off": off, "size": gstep.get("size", [0.05, 0.05, 0.1]), "bottom_offset": gstep.get("bottom_offset", 0.05),
           "round": gstep.get("round")}
    for bi, s in enumerate(block[1:], 1):
        op = s["op"]
        try:
            if op == "lift":
                # carry pose: first feasible option whose swept envelope (object + arm) clears the static scene along the
                # drive by CARRY_SCENE_CLEAR_M; without a scene the first feasible one (as reach_check's HostPlanner)
                poses = drive_poses(stance, block[bi + 1:]) if SCENE is not None else []
                seg, err, best = None, "", None
                R0 = None
                if s.get("turn"):                # lying item: turned upright on the way to the carry pose (turn_frame)
                    rot = turn_frame(Rc, gstep, stance, s["turn"]["roll"])
                    R0, Rc = Rc, rot * Rc
                    off = rot.apply(off)
                    obj = dict(obj, off=off)
                for opt in carry_options(s):
                    carry = carry_point(opt, hand, s)
                    try:
                        if R0 is not None:
                            up = arm.chain(q, [hand, hand + [0, 0, s["dz"]]], R0)
                            sg = up + arm.chain(up[-1], [hand + [0, 0, s["dz"]], carry], Rc, R0=R0)
                        else:
                            sg = arm.chain(q, [hand, hand + [0, 0, s["dz"]], carry], Rc)
                    except PlanError as e:
                        err = str(e)
                        continue
                    if not poses:
                        seg = (sg, carry, None)
                        break
                    cl, k = sweep_clearance(*carry_envelope(arm, sg[-1], carry, obj), poses)
                    if best is None or cl > best[2]:
                        best = (sg, carry, cl, opt, poses[k] if k >= 0 else None)
                    if cl >= rules.CARRY_SCENE_CLEAR_M:
                        seg = (sg, carry, cl)
                        break
                if seg is None and best is not None and not strict:
                    seg = best[:3]
                if seg is None:
                    raise PlanError("lift/carry: " + (f"best scene clearance {best[2]:.3f} m {best[3]} at base {best[4]}"
                                                      if best else err))
                if seg[2] is not None:
                    log(f"[primitives] carry {np.round(seg[1], 3).tolist()}: scene clearance {seg[2]:.3f} m over "
                        f"{len(poses)} drive poses")
                out += [_jt(seg[0], "lift_carry", slow=True), _grip("closed", 1)]
                q, hand = seg[0][-1], seg[1]
            elif op == "retreat":
                seg = arm.chain(q, [hand, hand + [0, 0, s["dz"]]], Rc)
                out.append(_jt(seg, "retreat", slow=True))
                q, hand = seg[-1], hand + [0, 0, s["dz"]]
            elif op == "navigate":            # holding an object: smaller base steps per inference (gentler accelerations)
                for w in s["path"]:
                    d = _drive(w, 0.03)
                    d.update(step=rules.CARRY_HOLD_STEP_M, yaw=rules.CARRY_HOLD_YAW_DEG, chunk=rules.CARRY_DRIVE_CHUNK,
                             max_n=200, name="carry")
                    out.append(d)
                out[-1]["tol"] = 0.015
                out.append(_grip("closed", 1))
                stance = list(s["path"][-1])
            elif op == "transit":
                t = np.array(_yaw_to_base(stance, s["target"]))
                dst = np.array([t[0], t[1], hand[2]])
                if s.get("obj_center"):
                    dst[:2] += np.asarray(off, float)[:2]
                seg = arm.chain(q, [hand, dst], Rc)
                out.append(_jt(seg, "transit", slow=True))
                q, hand = seg[-1], dst
            elif op == "upright":
                # turn the held item back by -roll about its own x axis (world: horizontal, the closing axis) while moving
                # to the spot above where it lay, then lower it upright (object origin = box centre)
                from scipy.spatial.transform import Rotation as _R
                psi = math.radians(float(gstep.get("yaw", 0.0)) - float(stance[2]))
                u = np.array([math.cos(psi), math.sin(psi), 0.0])
                rot = _R.from_rotvec(u * math.radians(-float(s["roll"])))
                Rf = rot * Rc
                o0 = np.array(_yaw_to_base(stance, gstep["xyz"]))
                size = list(gstep.get("size") or [0.05, 0.05, 0.1])
                sup = o0[2] - size[1] / 2.0
                o_lie = o0.copy()
                if s.get("target") is not None:     # place_in_upright: over the container centre, onto its floor
                    t = np.array(_yaw_to_base(stance, s["target"]))
                    o0[:2], sup = t[:2], float(t[2])
                c2 = rot.apply(-np.asarray(off, float))          # object origin relative to the hand after the turn
                origin_f = np.array([o0[0], o0[1], sup + float(gstep.get("bottom_offset", size[2] / 2.0)) + s["release_dz"]])
                hand_f = origin_f - c2
                above = hand_f + [0, 0, s["above"]]
                if s.get("target") is not None:
                    # place_in_upright. Two shapes, in order; the first that plans wins:
                    #   "target": lift the lying item straight up, carry it still lying to over the container, turn it
                    #             upright there. Only the branch that lowers it in has to serve the turn pose.
                    #   "spot":   turn it upright over its own spot, then carry the level hand across (the shape up to
                    #             12-11; one IK branch must serve both places, FINE-2 had 0 of 59 - but carrying level
                    #             at the turn height runs the elbow into its limit on other layouts, FINE-1 L0/L2).
                    # Each is tried from the height whose sweep clears the surface down to the plain approach height:
                    # high keeps the item off the table, low keeps the arm inside its joint limits.
                    # One combined turn + travel ran wrist joint 7 into its limit half way (s5 verify 12-05)
                    bot = float(gstep.get("bottom_offset", size[2] / 2.0))
                    r_sw = turn_sweep_r(off, size)
                    sup0 = float(o_lie[2]) - size[1] / 2.0
                    err, done = "no IK branch turns the item upright into the container", False
                    for mode in ("target", "spot"):
                        if done:
                            break
                        lo = (above[2] if mode == "target" else
                              max(float(hand[2]), sup0 + bot + UPRIGHT_IN_TURN_CLEAR_M - c2[2], above[2]))
                        for tz in turn_heights(float(sup) if mode == "target" else sup0, r_sw, lo):
                            if mode == "target":
                                turn_pt = np.array([above[0], above[1], tz])
                                up_pt = np.array([hand[0], hand[1], tz])
                                back = [turn_pt]
                            else:
                                turn_pt = np.array([hand[0], hand[1], tz])
                                back = [above, turn_pt]
                            # the turn itself as a joint-space move to an independently solved level-hand posture (a
                            # Cartesian march on the grasp's IK branch hit the elbow joint limit, 12-05); joint
                            # interpolation stays inside the joint limits, interp() checks the elbow
                            paths = arm.branches(hand_f, Rf, back, q, n=UPRIGHT_IN_IK_SEEDS)
                            for path in paths:
                                # the straight lift first (it keeps the item off the surface), else the plain move:
                                # on some layouts the vertical leg alone runs the elbow into its limit (FINE-1 L0)
                                ways = ([[hand, up_pt, turn_pt], [hand, turn_pt]] if mode == "target"
                                        else [[hand, turn_pt], None])
                                pre, turn = None, None
                                for pts in ways:
                                    try:
                                        pre = arm.chain(q, pts, Rc) if pts else []
                                        turn = arm.interp(pre[-1] if pre else q, path[0])
                                        break
                                    except PlanError as e:
                                        err, pre, turn = str(e), None, None
                                if turn is None:
                                    continue
                                log(f"[primitives] upright into {s.get('site') or 'container'}: turn over the "
                                    f"{mode} at {tz:.3f} m (sweep {r_sw:.3f} m)")
                                rest = path[1:] or path[-1:]
                                if mode == "target":
                                    tail = [_jt(rest, "down", slow=True)]
                                else:
                                    k_ab = next((k for k, x in enumerate(rest)
                                                 if np.allclose(arm.fk(x)[0], above, atol=0.003)), len(rest) // 2)
                                    tail = [_jt(rest[:k_ab + 1], "over_container", slow=True),
                                            _jt(rest[k_ab + 1:] or rest[-1:], "down", slow=True)]
                                out += ([_jt(pre, "lift_before_turn", slow=True)] if len(pre) else []) + \
                                       [_jt(turn, "upright_turn", slow=True)] + tail
                                q, hand, Rc, done = path[-1], hand_f, Rf, True
                                break
                            if done:
                                break
                    if not done:
                        raise PlanError(f"upright turn: {err}")
                    continue
                # the item's far end sweeps turn_sweep_r about the grasp as it comes upright: start the turning
                # march high enough that it misses the surface (12-11)
                last = None
                for az in turn_heights(float(sup), turn_sweep_r(off, size), above[2]):
                    lift_pt, ab = np.array([hand[0], hand[1], az]), np.array([above[0], above[1], az])
                    try:
                        pre = arm.chain(q, [hand, lift_pt], Rc)          # straight up, still lying
                        seg = arm.chain(pre[-1], [lift_pt, ab], Rf, R0=Rc)
                        down = arm.chain(seg[-1], [ab, hand_f], Rf)
                    except PlanError as e:
                        last = e
                        continue
                    break
                else:
                    raise PlanError(f"upright turn: {last}")
                out += [_jt(pre, "lift_before_turn", slow=True), _jt(seg, "upright_turn", slow=True),
                        _jt(down, "down", slow=True)]
                q, hand, Rc = down[-1], hand_f, Rf
            elif op in ("place", "place_in"):
                t = np.array(_yaw_to_base(stance, s["target"]))
                gd = np.array([t[0], t[1], t[2] + s["bottom_offset"] + s["release_dz"]]) + [0, 0, off[2]]
                gd[:2] += off[:2]
                pts, above = place_waypoints(hand, gd, s, stance)
                seg = arm.chain(q, pts, Rc)
                down = arm.chain(seg[-1], [above, gd], Rc)
                out += [_jt(seg, "above", slow=True), _jt(down, "down", slow=True)]
                if s.get("ref"):            # oracle_server place_fix: shifted by the reference object's measured offset
                    rq = Rc.as_quat().tolist()
                    rf = {"obj": s["ref"]["obj"], "xy": [float(v) for v in s["ref"]["xy"]], "R": rq}
                    if s["ref"].get("held"):    # the held item's own in-hand shift too (12-10 ST-1 L3: 4 cm, on the rim)
                        rf.update(held=s["ref"]["held"], held_xy=[float(v) for v in s["ref"]["held_xy"]])
                    out[-2]["place_fix"] = dict(rf, pts=[[float(v) for v in p] for p in pts], keep_first=True)
                    out[-1]["place_fix"] = dict(rf, pts=[[float(v) for v in above], [float(v) for v in gd]], keep_first=False)
                from . import dexhand
                if dexhand.ACTIVE not in (None, "gripper"):
                    # oracle_server: stop lowering when the item touches down (2-point pinch: it pivots when pressed)
                    out[-1]["touchdown"] = True
                q, hand = down[-1], gd
            elif op == "pour":
                segs, q, hand = _pour(arm, q, hand, Rc, s, gstep, stance, np.asarray(g, float), log=log)
                pf = {"obj": gstep.get("obj"), "o_nom": list(map(float, o_nom)), "g": list(map(float, g)), "R": Rc.as_quat().tolist()}
                for x in segs:                     # oracle_server: measured in-hand offset -> primitives.pour_shift
                    if x.get("kind") == "jt":
                        x["pour_fix"] = pf
                out += segs
            elif op == "twist":
                c = np.asarray(hand, float)[:2]    # about the hand centre: the closed jaws centre the cap on it
                blk, q, hand, Rc = _twist_cycles(arm, q, hand, Rc, c, float(s["deg"]), float(s["regrip_dz"]), log=log)
                out += blk
            elif op == "press_twist":
                sc = np.array(_yaw_to_base(stance, s["screw"]))
                tip_off = off                    # hand - tool origin (tip) in the grasp-stance base frame
                above = np.array([sc[0] + tip_off[0], sc[1] + tip_off[1], sc[2] + tip_off[2] + s["hover"]])
                down = above - [0, 0, s["hover"] + s["press"]]
                try:
                    seg = arm.chain(q, [hand, np.array([above[0], above[1], hand[2]]), above], Rc)
                    dn = arm.chain(seg[-1], [above, down], Rc)
                except PlanError as e:
                    raise PlanError(f"press_twist approach: {e}")
                out += [_jt(seg, "tool_over_screw", slow=True), _jt(dn, "tool_press", slow=True)]
                blk, q, hand, Rc = _twist_cycles(arm, dn[-1], down, Rc, np.asarray(down, float)[:2], float(s["deg"]), float(s["lift"]),
                                                 keep_closed=True, log=log)
                up = arm.chain(q, [hand, hand + [0, 0, 0.05]], Rc)
                out += blk + [_jt(up, "tool_up", slow=True)]
                q, hand = up[-1], hand + [0, 0, 0.05]
            elif op == "follow_joint":
                seg, hand = _arc(arm, q, hand, Rc, s, gstep, stance)
                out.append(_jt(seg, "follow_joint", slow=True))
                q = seg[-1]
            elif op == "push_to":
                out += [_drive(w, 0.03) for w in s["path"]]
                stance = list(s["path"][-1]) if s["path"] else stance
            elif op == "push":                   # held tool (TOOL templates): its leading edge slides the object
                from scipy.spatial.transform import Rotation as _R
                yaw_b = float(gstep.get("yaw", 0.0)) - float(stance[2])
                o2 = np.array(_yaw_to_base(stance, s["xyz"]))[:2]
                d2 = np.array(_yaw_to_base(stance, s["goal"]))[:2] - o2
                dl = tool_align(yaw_b, d2) if float(np.linalg.norm(d2)) > 1e-6 else 0.0
                err = None
                for a_ in ([dl, 0.0] if abs(dl) > 1e-3 else [0.0]):   # square the tool to the push; else as held
                    Rz = _R.from_euler("z", a_)
                    Rp = Rz * Rc
                    tool = {"off": Rz.apply(off), "size": obj["size"], "bottom_offset": obj["bottom_offset"],
                            "yaw_b": yaw_b + math.degrees(a_)}
                    try:
                        pre, a0, a1, post = push_points(s, stance, tool=tool, hand=hand)
                        seg = arm.chain(q, [hand, pre, a0], Rp, R0=Rc)
                        mv = arm.chain(seg[-1], [a0, a1], Rp)
                        up = arm.chain(mv[-1], [a1, post], Rc, R0=Rp)
                    except PlanError as e:
                        err = e
                        continue
                    if a_:
                        log(f"[primitives] tool push {s.get('obj')}: hand turned {math.degrees(a_):+.1f} deg, tool square to the push")
                    break
                else:
                    raise err
                out += [_jt(seg, "tool_down", slow=True), _jt(mv, "push", slow=True), _jt(up, "tool_up", slow=True)]
                q, hand = up[-1], np.asarray(post, float)   # tool_up turns back to Rc: off holds again
            elif op == "release":
                if g0op == "grasp_handle" or s.get("axis") or gstep.get("preshape_w"):
                    # back off along the gripper axis, keeping the orientation (a pre-shaped handle grasp: opened only to
                    # that width; straight up the inner finger would catch the handle's top bar)
                    _, Rn = arm.fk(q)
                    ret, err_r = None, None
                    for rr in (handle_retreats(s["retreat"]) if g0op == "grasp_handle" else [s["retreat"]]):
                        try:
                            ret = arm.chain(q, [hand, hand - Rn.apply([0, 0, rr])], Rn)
                            break
                        except PlanError as e:
                            err_r = e
                    if ret is None:
                        raise err_r
                    out += [_grip(jaw_q(gstep["preshape_w"]) if gstep.get("preshape_w") else "open", 3), _jt(ret, "release_retreat")]
                    q, hand = ret[-1], hand - Rn.apply([0, 0, rr])
                    continue
                # the open fingertips rise above the released object's top (bottles: 0.10 m left them around the neck)
                top_above = obj["size"][2] - obj["bottom_offset"] - off[2]          # object top above the hand
                dz = max(s["retreat"], top_above + FINGER_TIP_M + rules.RELEASE_TIP_CLEAR_M)
                try:
                    ret = arm.chain(q, [hand, hand + [0, 0, dz]], Rc)
                except PlanError:
                    dz = s["retreat"]
                    ret = arm.chain(q, [hand, hand + [0, 0, dz]], Rc)
                out += [_grip("open", 3), _jt(ret, "release_retreat")]
                q, hand = ret[-1], hand + [0, 0, dz]
            else:
                raise PlanError(f"primitive {op} not supported inside a block")
        except PlanError as e:      # name the step (s5 verify / s8 logs: which motion of the block failed)
            if str(e).startswith(op):
                raise
            raise PlanError(f"{op}: {e}") from None
    return out, stance, q


def handle_retreats(r: float) -> list:
    """back-off distances tried after releasing a door handle: the full retreat, then shorter ones (after a 70 deg arc
    the left arm's wrist is near its limits; 4 cm already clears the open fingers off a 1.6 cm bar)"""
    return [r] + [x for x in (0.06, 0.04) if x < r]


ARC_RIGID = True              # door arc on a pull bar (handle grip_d set, s5): the hand turns with the door (rigid grasp).
                              # The fallbacks (hand turning 75..0 % of the door) fought the held bar in the sim: 12-04
                              # microwave L0 x4 the arm lagged 0.4 rad at ~35 deg, the hand climbed the bar and tilted the
                              # 12.9 kg microwave. Handles without grip_d (BEHAVIOR fridges) keep the fallbacks.
DRAWER_MIN_M = 0.17           # follow_joint on a drawer may stop early once past this (cards judge 0.15 m)
DRAWER_STEP_M = 0.02


def slide_dir_base(gstep, stance):
    """drawer opening direction (world, layout handle.slide_dir) in the base frame of stance; None for hinged doors"""
    d = (gstep.get("handle") or {}).get("slide_dir")
    if d is None:
        return None
    c, sn = math.cos(math.radians(stance[2])), math.sin(math.radians(stance[2]))
    return [c * d[0] + sn * d[1], -sn * d[0] + c * d[1], 0.0]


def _slide(arm, q, hand, Rc, s, gstep, stance):
    """drawer pull: the hand moves straight along the joint axis by open_m, orientation kept; may stop past
    DRAWER_MIN_M when the arm runs out of reach"""
    import numpy as np
    d = np.asarray(slide_dir_base(gstep, stance), float)
    dist = float(s.get("open_m", 0.21))
    n = max(2, int(math.ceil(dist / DRAWER_STEP_M)))
    out, qq, p = [], q, np.asarray(hand, float)
    for k in range(1, n + 1):
        p1 = np.asarray(hand, float) + d * dist * k / n
        try:
            seg = arm.chain(qq, [p, p1], Rc)
        except PlanError:
            if dist * (k - 1) / n >= s.get("min_m", DRAWER_MIN_M):
                break
            raise PlanError(f"drawer pull @{k}/{n} ({dist * k / n:.2f} m): IK / limits")
        out += seg
        qq, p = seg[-1], p1
    return out, p


def _seg_hits(p0, p1, c, r: float) -> bool:
    """does the segment p0 -> p1 pass within r of the vertical axis through c (base frame xy)?"""
    import numpy as np
    a, b, cc = np.asarray(p0, float)[:2], np.asarray(p1, float)[:2], np.asarray(c, float)[:2]
    d = b - a
    t = 0.0 if float(d @ d) < 1e-12 else min(1.0, max(0.0, float((cc - a) @ d) / float(d @ d)))
    return bool(np.linalg.norm(a + t * d - cc) < r)


def _pour_clear_way(way, s, lip_off, T, mouth_z: float) -> bool:
    """is every leg of this approach clear of the receiver? The source is dragged along with the hand: it is clear
    when the leg stays outside both bodies' radii, or high enough that the source's bottom passes over the rim.
    The planner's own sweeps only know the static scene (the carry checks CARRY_SCENE_CLEAR_M against SceneCloud),
    so a placed receiver is invisible to them -- which is how 12-12 LIQ-2 L0 carried the mug through the bowl at
    t=21.4 s, 6 s before the pour, with the standoff and the over-rim lift both in the plan."""
    r = float(s.get("src_r") or 0.0) + float(s.get("dst_r") or 0.0)
    if r <= 0:
        return True
    for p0, p1 in zip(way, way[1:]):
        bot = min(p0[2], p1[2]) + float(lip_off[2]) - float(s.get("src_h") or 0.0)
        if bot > mouth_z + POUR_RIM_V_CLEAR_M / 2:
            continue                                   # over the rim for the whole leg
        if _seg_hits(p0, p1, T, r):
            return False
    return True


def _pour_geom(s, gstep, stance, g):
    """base-frame (lip offset from the hand, spout direction d, tilt axis a, lip target T) of a pour step; g = the
    grasp point (base frame, grasp stance = this stance: pour never drives)"""
    import numpy as np
    yw = math.radians(s["obj_yaw"] - stance[2])
    rot = lambda v: np.array([math.cos(yw) * v[0] - math.sin(yw) * v[1], math.sin(yw) * v[0] + math.cos(yw) * v[1], v[2]])
    o = np.array(_yaw_to_base(stance, s.get("obj_xyz") or gstep["xyz"]))
    lip_off = o + rot(s["lip_local"]) - g                       # lip - hand, constant while the hand keeps Rc
    d = rot([s["spout_local"][0], s["spout_local"][1], 0.0])
    d = d / np.linalg.norm(d)
    a = np.cross([0.0, 0.0, 1.0], d)
    T = np.array(_yaw_to_base(stance, s["mouth"])) + [0, 0, s["clear"]]
    # lip_back (tasks.pour.lip_back_m, 12-05 nine_liq2): past 90 deg the opening centre sits -r cos(th) ahead of the lip
    # and the jet carries further: keep the lip that far back towards the source so the stream lands mid-mouth
    T = T - d * float(s.get("lip_back", 0.0))
    return lip_off, d, a, T


def pour_lip(s, T, d, th: float):
    """lip position at tilt th (deg): back / up from T by the pre-pour offsets, reaching T at descend_deg"""
    import numpy as np
    f = max(0.0, 1.0 - th / float(s["descend_deg"]))
    # late_drop (tasks.pour.late_drop_m, 12-05 nine_liq2): from 90 to 100 deg (the bottom of the source is above the lip
    # by then) the lip goes down by this much: the clear kept for the table at the descend angle is a 3 cm fall
    # late_drop_deg (tasks.pour.late_drop_deg): the drop spread over this many degrees past 90 (12-16 hotel cola: tested
    # 90 -> 120 in tools/pour_sim_test.py --lower 0.08, 95 % in the cup; 10 deg is the nine_liq2 default)
    g = min(1.0, max(0.0, (th - 90.0) / max(1.0, float(s.get("late_drop_deg", 10.0))))) * float(s.get("late_drop", 0.0))
    return np.asarray(T, float) + np.array([0.0, 0.0, s.get("pre_up", 0.0) * f - g]) - np.asarray(d, float) * (s.get("pre_back", 0.0) * f)


def _pour(arm, q, hand, Rc, s, gstep, stance, g, log=print):
    """carry -> pre-pour (lip above the mouth, untilted) -> tilt about the lip -> hold -> back; returns (executor
    steps, q, hand at the pre-pour pose with Rc)"""
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    lip_off, d, a, T = _pour_geom(s, gstep, stance, g)
    pre = pour_lip(s, T, d, 0.0) - lip_off
    # come down onto the pre-pour pose from above the receiver's rim, never sideways into it: the pose itself hangs
    # the source beside the receiver with most of its body BELOW the rim (a 10 cm mug over a bowl whose mouth is 2 cm
    # under its lip hangs 8 cm low), so the lateral standoff is all that keeps them apart and any path that travels
    # at that height clips the rim (12-12 LIQ-2 L0: contacts ['Cup','Target'] at t=27.8 s, 7 s before the pour, with
    # the plan's own standoff intact)
    lift = max(0.0, float(s.get("src_h", 0.0)) + POUR_RIM_V_CLEAR_M - float(s["clear"]) - float(s.get("pre_up", 0.0)))
    over = pre + np.array([0.0, 0.0, lift])
    # the receiver is an obstacle the planner's scene sweeps cannot see, and the pre-pour pose hangs the source
    # beside it with most of its body below the rim: both ways in have to be checked against it, not just solved.
    # over the rim first (shortest), then radially in from outside it, which needs no extra height.
    mouth_z = float(T[2]) - float(s.get("clear", 0.0))
    u = np.array([pre[0] - T[0], pre[1] - T[1], 0.0])
    u = u / (np.linalg.norm(u) or 1.0)
    out_pt = pre + u * (float(s.get("dst_r") or 0.0) + float(s.get("src_r") or 0.0))
    ways = ([("over the rim", [hand, np.array([hand[0], hand[1], max(hand[2], over[2])]), over, pre])] if lift > 1e-4 else []) \
        + [("radially in", [hand, np.array([hand[0], hand[1], max(hand[2], out_pt[2])]), out_pt, pre]),
           ("straight in", [hand, np.array([hand[0], hand[1], max(hand[2], pre[2])]), pre])]
    seg, err, how, clear = None, None, "", False
    for how, way in ways:
        ok = _pour_clear_way(way, s, lip_off, T, mouth_z)
        if not ok and seg is not None:
            continue                                   # a solved clear way already won
        try:
            cand = arm.chain(q, way, Rc)
        except PlanError as e:
            err = e
            continue
        if ok:
            seg, clear = cand, True
            break
        if seg is None:
            seg, clear = cand, False                   # keep it only as the last resort
    if seg is None:
        raise PlanError(f"pour: pre-pour pose: {err}"[:160])
    if not clear:
        # every way in drags the source through the receiver: say so, because a silent fallback looks exactly like
        # the fix working (12-12 LIQ-2 L0 clipped the bowl 6 s before the pour with both fixes in the plan)
        log(f"[primitives] pour: no approach clears the receiver ({how}): the source passes through it below the rim")
    elif how != "over the rim":
        log(f"[primitives] pour: approaching the pre-pour pose {how} (no IK over the rim)")
    qq = seg[-1]
    tilt, n_ok = [], 0.0
    th_max, th_d = float(s["tilt_deg"]), float(s["descend_deg"])
    ths, th = [], 0.0
    while th < th_max - 1e-6:
        th = min(th_max, th + (POUR_FLOW_STEP_DEG if POUR_FLOW_DEG[0] <= th < POUR_FLOW_DEG[1] else POUR_STEP_DEG))
        ths.append(th)
    for th in ths:
        Rt = R.from_rotvec(a * math.radians(th))
        h = pour_lip(s, T, d, th) - Rt.apply(lip_off)
        why = ""
        try:
            q1 = arm.solve(h, Rt * Rc, qq)
        except arm.IKErr:
            q1, why = None, "IK no convergence"
        if q1 is not None:
            r = np.asarray(q1[arm.sl])
            lim = [j + 1 for j in range(7) if not (arm.lo[j] + JOINT_MARGIN < r[j] < arm.hi[j] - JOINT_MARGIN)]
            if lim or arm.elbow_out(q1) < 0:
                why = f"joints at limit {lim} elbow_out {arm.elbow_out(q1):.3f} j7 {r[6]:.2f} in [{arm.lo[6]:.2f}, {arm.hi[6]:.2f}]"
            elif np.abs(q1 - qq).max() > 0.5:
                why = f"joint jump {np.abs(q1 - qq).max():.2f} rad"
        if why:
            if n_ok >= s["min_tilt_deg"]:
                break
            raise PlanError(f"pour: tilt {th:.0f} deg: {why} (needs {s['min_tilt_deg']:.0f})")
        tilt.append(q1)
        qq, n_ok = q1, th
    back, end = tilt[::-1][1:] + [seg[-1]], pre
    try:                                        # out over the rim too, for whatever the next step does with the hand
        back, end = back + arm.chain(seg[-1], [pre, over], Rc), over
    except PlanError:
        pass
    out = [_jt(seg, "pour_pre", slow=True), _jt(tilt + [tilt[-1]] * int(s["hold_pts"]), "pour_tilt", slow=True),
           _jt(back, "pour_back", slow=True), _grip("closed", 1)]
    return out, back[-1], end


def _twist_arc(arm, q, hand, Rc, c, deg):
    """hand turned by deg (world z, + = counter-clockwise seen from above) about the vertical axis through c (base
    frame xy): position on the arc, orientation Rz(theta) * Rc; rejects IK branch jumps"""
    import numpy as np
    from scipy.spatial.transform import Rotation as _R
    n = max(1, int(math.ceil(abs(deg) / TWIST_STEP_DEG)))
    out, qk = [], np.asarray(q, float)
    p_prev, R_prev = np.asarray(hand, float), Rc
    for k in range(1, n + 1):
        Rz = _R.from_euler("z", math.radians(deg * k / n))
        d = np.asarray(hand, float) - [c[0], c[1], hand[2]]
        pk = np.array([c[0], c[1], hand[2]]) + Rz.apply(d)
        Rk = Rz * Rc
        seg = arm.march(p_prev, pk, Rk, qk, R0=R_prev, step=0.01)
        for a_, b_ in zip([qk] + seg[:-1], seg):
            if float(np.abs(np.asarray(b_)[arm.sl] - np.asarray(a_)[arm.sl]).max()) > TWIST_MAX_DQ:
                raise PlanError(f"twist: IK branch jump at {deg * k / n:.0f} deg")
        out += seg
        qk, p_prev, R_prev = seg[-1], pk, Rk
    return out, p_prev, R_prev


def _twist_cycles(arm, q, hand, Rc, c, total, dz, keep_closed=False, log=print):
    """FRC regrasp cycles for a total turn: turn (closed), then open + rise dz (keep_closed: rise only, the tool stays
    in the hand: its tip leaves the screw head), turn back, lower, close; the largest per-cycle turn whose forward and
    backward arcs both solve (TWIST_PER_DEG). Returns (executor steps, q, hand, R) after the last forward turn"""
    import numpy as np
    sign = 1.0 if total >= 0 else -1.0
    err = None
    for per in TWIST_PER_DEG:
        n = max(1, int(math.ceil(abs(total) / per - 1e-6)))
        d = total / n
        try:
            fwd, h1, R1 = _twist_arc(arm, q, hand, Rc, c, d)
            if n > 1:
                up = arm.chain(fwd[-1], [h1, h1 + [0, 0, dz]], R1)
                back, h0, R0 = _twist_arc(arm, up[-1], h1 + [0, 0, dz], R1, c, -d)
                dn = arm.chain(back[-1], [h0, h0 - [0, 0, dz]], R0)
                if float(np.abs(np.asarray(dn[-1])[arm.sl] - np.asarray(q)[arm.sl]).max()) > 0.15:
                    raise PlanError("twist: the turn back does not return to the grasp posture")
        except PlanError as e:
            err = e
            continue
        log(f"[primitives] twist {total:+.0f} deg: {n} cycle(s) of {d:+.0f} deg about ({c[0]:.3f}, {c[1]:.3f})")
        out = []
        for k in range(n):
            out += [_jt(fwd, "twist", slow=True), _grip("closed", 1)]
            if k < n - 1:
                if not keep_closed:
                    out.append(_grip("open", TWIST_OPEN_N))
                out += [_jt(up, "twist_rise", slow=True, tol=TWIST_SETTLE_RAD), _jt(back, "twist_back", slow=True, tol=TWIST_SETTLE_RAD),
                        _jt(dn, "twist_lower", slow=True, tol=TWIST_SETTLE_RAD)]
                if not keep_closed:
                    out += [_grip("closed", 3), _grip("closed", 1)]
        return out, fwd[-1], np.asarray(h1, float), R1
    raise PlanError(f"twist {total:+.0f} deg: no per-cycle turn solves ({err})")


def _arc(arm, q, hand, Rc, s, gstep, stance):
    """door arc: rotate the hand about the joint axis (vertical hinge at gstep.joint_pos world) by open_deg"""
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    if (gstep.get("handle") or {}).get("slide_dir") is not None:
        return _slide(arm, q, hand, Rc, s, gstep, stance)
    hinge = (gstep.get("handle") or {}).get("hinge_xy")
    if hinge is None:
        raise PlanError("follow_joint: layout.params.handle.hinge_xy (world) missing")
    hb = np.array(_yaw_to_base(stance, [hinge[0], hinge[1], hand[2]]))
    sign = float((gstep.get("handle") or {}).get("sign", 1.0))
    n = max(2, int(abs(s["open_deg"]) / 5))
    out, qq = [], q
    frac = 1.0
    # the bar is held grip_d ahead of the gripper centre (along its approach axis): that contact turns with the door and
    # the centre sits grip_d behind it along the hand's own axis (12-04 microwave: rotating the centre about the hinge
    # while the hand turned less than the door pulled the bar sideways, lifted and dragged the microwave)
    gd = float((gstep.get("handle") or {}).get("grip_d") or 0.0)
    contact = hand + Rc.apply([0.0, 0.0, gd])
    for k in range(1, n + 1):
        a = math.radians(sign * s["open_deg"] * k / n)
        c_a = hb + R.from_euler("z", a).apply(contact - hb)
        # a vertical bar handle leaves the rotation about the bar free: let the hand turn less than the door when needed
        fopts = [1.0] if (ARC_RIGID and gd) else sorted({frac, 0.75, 0.5, 0.25, 0.0}, key=lambda v: abs(v - frac))
        for f in fopts:
            Rt = R.from_euler("z", a * f) * Rc
            p = c_a - Rt.apply([0.0, 0.0, gd])
            try:
                q1 = arm.solve(p, Rt, qq)
            except arm.IKErr:
                continue
            if arm.ok(q1) and np.abs(q1 - qq).max() < 0.5:
                qq, frac = q1, f
                break
        else:
            done = abs(s["open_deg"]) * (k - 1) / n
            if done >= s.get("min_deg", DOOR_MIN_DEG):     # far enough for the card (60 deg + margin): stop here
                a = math.radians(sign * done)
                break
            raise PlanError(f"door arc @{k}/{n} ({math.degrees(a):.0f} deg): no orientation solves")
        out.append(qq.copy())
    return out, hb + R.from_euler("z", a).apply(contact - hb) - (R.from_euler("z", a * frac) * Rc).apply([0.0, 0.0, gd])


# ============================================================================ shopping cart: hold / push_to / release (container)
# Generalized tools/kosmo/g2m/ref_cart_drinks.py (hand-made G2m cart task): both grippers close on the cart, the arms
# are then held in joint space and the base drives the push path with the cart attached; open both, back the hands
# off along the fingers, arms home. Wheels are zero (stance hold) during every arm motion. bmkgen carts (s1 box
# colliders) are grasped on the top rim of the basket wall that faces the robot (s5 parks the robot at the cart's
# -x end, hold_m = robot front + 5 cm + half cart): fingers down / tilted towards the cart, pads closing across the
# 15 mm wall, so pushing and pulling are carried by the finger geometry, not by friction.
CART_WALL_T_M = 0.015         # basket wall thickness outside container_inner (s1 box colliders: wall_xn -0.398..-0.383)
CART_HAND_DY_M = (0.155, 0.13, 0.10)  # hands left / right of the cart centre line, first choice next to the corners:
                                      # finger edge (pads ~2.3 cm wide) ~7 mm from the side wall inside (inner half
                                      # width 0.174), so each side wall stops its hand sliding outwards and the cart
                                      # follows the robot sideways in turns (12-01 cap cart L1: at 0.13 m the cart was
                                      # dragged sideways through a 117 deg turn by pad friction alone, both hands slid off)
CART_PAD_M = 0.035            # rim this far along the fingers from the gripper centre (pads span 0.6..7.5 cm)
CART_TILTS_DEG = (0.0, 25.0, 45.0)    # finger axis tilted from straight down towards the cart
CART_PRE_M = 0.10             # pre-grasp back along the fingers
CART_RETREAT_UP_M = 0.08      # after backing off along the fingers, lift this much
CART_PUSH_STEP_M = 0.08      # base step per inference while pushing (0.12 until 12-01: stop-go steps loaded the rim grips)
CART_PUSH_YAW_DEG = 4.0       # (8 until 12-01: the cart kept turning after each stop-go step and left the rim grips)
CART_PUSH_YAW_TOL_DEG = 5.0   # push waypoint reached within this yaw (position 2-3 cm as before): 12-01 L0/L1 reached
                              # the position 5-6 deg short of the yaw and spent 200 inferences turning against the held
                              # cart until the rim grips tore
CART_PUSH_CHUNK = 30          # control steps per push inference


CART_FOLLOW_GAIN = 0.0        # push steps follow the cart: goal yaw = path yaw + this x the cart's yaw drift relative
                              # (OFF since 12-01 evening: the L1 failures it targeted were the cart crabbing into a
                              # booth edge and spawn kicks; with those fixed, following moved the goal while the base
                              # fought the cart. The drift is still logged per push step.)
CART_FOLLOW_MAX_DEG = 15.0    # to the base since the grip (capped). Proportional: at rest the misalignment shrinks to
                              # 1 / (1 + gain). 12-01 cap cart L1: pushed from behind the cart turned away ~1 deg per
                              # step (push instability) and pried the compliant fingers off the rim; a person pushing
                              # a cart turns with it. (An integral version wound up to 20 deg in 9 inferences and tore
                              # the grips off itself.)


def follow_yaw_offset(rel_yaw: float, rel_yaw0: float, gain: float = CART_FOLLOW_GAIN,
                      max_deg: float = CART_FOLLOW_MAX_DEG) -> float:
    """yaw offset (deg) of the push goals from the cart's yaw relative to the base now / at the grip (rad)"""
    e = math.degrees((rel_yaw - rel_yaw0 + math.pi) % (2 * math.pi) - math.pi)
    return max(-max_deg, min(max_deg, gain * e))


def _cart_grip_candidates(h: dict, stance) -> Dict[str, list]:
    """{side: [(g, Rc, pre, zf), ...]} in the base frame of `stance` for a hold step (rim of the near basket wall)"""
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    inner = h.get("inner") or {}
    if not inner.get("lo"):
        raise PlanError(f"hold {h.get('obj')}: asset has no container_inner (s1) - rim grasp needs the basket box")
    lo, hi = np.asarray(inner["lo"], float), np.asarray(inner["hi"], float)
    c = np.asarray(h["xyz"], float)
    yw = math.radians(h.get("yaw", 0.0))
    ex, ey = np.array([math.cos(yw), math.sin(yw), 0.0]), np.array([-math.sin(yw), math.cos(yw), 0.0])
    sx, sy, syaw = stance
    near = float((np.array([sx, sy, c[2]]) - c) @ ex)
    if near >= 0:
        raise PlanError(f"hold {h.get('obj')}: robot faces the cart's +x (handle) end; only the -x basket wall rim is implemented")
    xw = lo[0] - CART_WALL_T_M / 2                          # wall centre, cart frame
    toward = ex                                              # robot -> cart, world
    rl = np.array([-math.sin(math.radians(syaw)), math.cos(math.radians(syaw)), 0.0])
    lat = ey if ey @ rl >= 0 else -ey                        # cart lateral axis pointing to the robot's left
    Rb = R.from_euler("z", -syaw, degrees=True)
    out = {"left": [], "right": []}
    for dy in CART_HAND_DY_M:
        for side, sg in (("left", 1.0), ("right", -1.0)):
            rim = c + ex * xw + lat * sg * dy + np.array([0, 0, hi[2]])
            for t in CART_TILTS_DEG:
                zf = np.array([0, 0, -1.0]) * math.cos(math.radians(t)) + toward * math.sin(math.radians(t))
                g = rim - zf * CART_PAD_M
                pre = g - zf * CART_PRE_M
                for flip in (1.0, -1.0):
                    Rw = frame(zf, flip * lat)                  # centre-frame y (closing) = across the wall
                    out[side].append((np.array(_yaw_to_base(stance, g)), Rb * Rw, np.array(_yaw_to_base(stance, pre)),
                                      Rb.apply(zf)))
    return out


def side_violation(arm, traj, margin=SIDE_MARGIN_M, stride=2) -> float:
    """how far (m) the wrist / flange / gripper centre of `arm` get within `margin` of, or across, the base x-z plane
    over a joint trajectory (14-joint rows); <= 0 = they stay on the arm's own side"""
    import numpy as np
    traj = list(traj)
    if not traj:
        return -1.0
    sgn = 1.0 if arm.side == "left" else -1.0
    worst = -1.0
    for q in traj[::stride] + [traj[-1]]:
        L = np.asarray(arm.link_points(q), float)
        worst = max(worst, float(np.max(margin - sgn * L[2:, 1])))
    return worst


def _merge_arms(q0, parts):
    """parts [(arm, [q14, ...]), ...] -> one 14-joint trajectory taking each arm's own joints (shorter ones hold their end)"""
    import numpy as np
    n = max([len(v) for _, v in parts] or [0])
    out, q = [], np.asarray(q0, float)
    for k in range(n):
        q = q.copy()
        for arm, v in parts:
            if v:
                q[arm.sl] = np.asarray(v[min(k, len(v) - 1)], float)[arm.sl]
        out.append(q)
    return out


def _plan_cart(plan: dict, block: List[dict], stance0, q0, home, log):
    """hold .. push_to .. release with both arms -> executor steps; returns (steps, stance, q)"""
    import numpy as np
    h = block[0]
    waist = plan["init_state"]["body_state"]
    arms = {sd: Arm(sd, waist, plan["ik_cfg"], plan.get("posture")) for sd in ("left", "right")}
    cands = _cart_grip_candidates(h, stance0)
    sel, errs = {}, []
    for sd, arm in arms.items():
        for g, Rc, pre, zf in cands[sd]:
            for path in arm.branches(g, Rc, [pre], q0, n=120):
                try:
                    app = arm.interp(q0, path[0])
                    back = g - zf * CART_PRE_M
                    ret = arm.chain(path[-1], [g, back, back + [0, 0, CART_RETREAT_UP_M]], Rc)
                    hm = arm.interp(ret[-1], home)
                    sv = max(side_violation(arm, app), side_violation(arm, hm))
                    if sv > 0:
                        raise PlanError(f"joint move crosses the midline by {sv:.3f} m")
                except PlanError as e:
                    errs.append(f"{sd}: {e}"[:90])
                    continue
                sel[sd] = (app, path, ret, hm)
                break
            if sd in sel:
                break
        if sd not in sel:
            raise PlanError(f"hold {h.get('obj')}: no {sd}-arm branch reaches the cart rim and backs off: " + "; ".join(errs[-3:]))
        log(f"[primitives] cart hold {sd}: g {np.round(g, 3).tolist()} tilt {math.degrees(math.acos(max(-1.0, min(1.0, -zf[2])))):.0f} deg")
    L, Rr = arms["left"], arms["right"]
    pick = lambda k: [(L, sel["left"][k]), (Rr, sel["right"][k])]
    app = _merge_arms(q0, pick(0))
    desc = _merge_arms(app[-1], pick(1))
    out = [_jt(app, "cart_approach"), _jt(desc, "cart_descend", slow=True),
           {"kind": "grip", "grip": "closed", "n": 4, "both": True}, {"kind": "grip", "grip": "closed", "n": 2, "both": True}]
    stance = list(stance0)
    for s in block[1:]:
        if s["op"] == "push_to":
            for w in s["path"]:
                d = _drive(w, 0.03)
                d.update(step=CART_PUSH_STEP_M, yaw=CART_PUSH_YAW_DEG, chunk=CART_PUSH_CHUNK, max_n=200, name="push",
                         follow=h.get("obj"), yaw_tol_deg=CART_PUSH_YAW_TOL_DEG)
                out.append(d)
            if s["path"]:
                out[-1]["tol"] = 0.02
                stance = list(s["path"][-1])
            out.append({"kind": "grip", "grip": "closed", "n": 2, "both": True})
        elif s["op"] == "release":
            ret = _merge_arms(desc[-1], pick(2))
            hm = _merge_arms(ret[-1], pick(3))
            out += [{"kind": "grip", "grip": "open", "n": 3, "both": True}, _jt(ret, "cart_release", slow=True), _jt(hm, "cart_home")]
            return out, stance, np.asarray(hm[-1], float)
        else:
            raise PlanError(f"primitive {s['op']} not supported while holding the cart")
    raise PlanError("hold without release")


# ============================================================================ bimanual box lift: grasp2 / lift2 / place2 / release2
# BIM capability (cap_tasks bim_box_lift): an open box wider than one gripper. Each hand pinches the rim of one of the
# two opposite walls whose normal is closest to the robot's lateral axis (fingers straight down, pads closing across
# the wall, like the cart rim), both close, both lift BIM_LIFT_M, the base strafes with the arms held (navigate inside
# the block), both lower to the release height above the goal, open, back straight up, arms home. Wheels are zero
# (stance hold) during every arm motion. The hand-side keyframes are shared with reach_check.HostPlanner.bimanual.
def bim_wall_pair(step, stance):
    """([(rim point (3,) world, outward normal (3,) world) for the left hand, then the right], along-wall axis (3,)
    pointing away from the robot):
    the two walls of the box (asset container_inner + size, object frame) whose normal is closest to the lateral axis
    of a base at stance [x, y, yaw_deg]; rim = top of the box, wall centre = halfway between inner and outer face"""
    import numpy as np
    inner = step.get("inner") or {}
    size = [float(v) for v in step["size"]]
    yw = math.radians(float(step.get("yaw", 0.0)))
    ex, ey = np.array([math.cos(yw), math.sin(yw), 0.0]), np.array([-math.sin(yw), math.cos(yw), 0.0])
    sy = math.radians(float(stance[2]))
    lat = np.array([-math.sin(sy), math.cos(sy), 0.0])
    k = 0 if abs(ex @ lat) >= abs(ey @ lat) else 1
    axis, along = (ex, ey) if k == 0 else (ey, ex)
    half = size[k] / 2.0
    lo, hi = inner.get("lo"), inner.get("hi")
    w_pos = (float(hi[k]) + half) / 2.0 if hi else half - 0.01
    w_neg = (float(lo[k]) - half) / 2.0 if lo else -(half - 0.01)
    c = np.asarray(step["xyz"], float)
    top = float(step["xyz"][2]) - float(step["bottom_offset"]) + size[2]
    walls = []
    for off in (w_pos, w_neg):
        p = c + axis * off
        p[2] = top
        walls.append((p, axis * math.copysign(1.0, off)))
    walls.sort(key=lambda wv: -float((wv[0][:2] - np.asarray(stance[:2], float)) @ lat[:2]))
    fwd = np.array([math.cos(sy), math.sin(sy), 0.0])
    return walls, (along if along @ fwd >= 0 else -along)


def bim_squeeze(step) -> bool:
    return step.get("squeeze_m") is not None


def bim_retreat(step, g, pre, gp) -> list:
    """release back-off points (base frame) from the release point gp: straight up (rim pinch), or level out along
    the candidate's pre-grasp direction, then up (squeeze; the hand-box offset is fixed in the base frame while held)"""
    import numpy as np
    gp = np.asarray(gp, float)
    if not bim_squeeze(step):
        return [gp, gp + [0.0, 0.0, BIM_RETREAT_M]]
    u = np.asarray(pre, float) - np.asarray(g, float)
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    b = gp + u * BIM_SQUEEZE_BACK_M
    return [gp, b, b + [0.0, 0.0, BIM_RETREAT_M]]


def bim_squeeze_candidates(step, stance) -> Dict[str, list]:
    """squeeze mode: {side: [(g, Rc, pre, g_world), ...]}: the gripper centre FINGER_TIP_M + BIM_PRE_M ... outside the
    end face, fingertips step.squeeze_m past it; fingers level towards the box centre, closing axis vertical (both
    wrist flips); heights BIM_SQUEEZE_Z_FRAC x offsets along the face BIM_SQUEEZE_ALONG_M"""
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    size = [float(v) for v in step["size"]]
    yw = math.radians(float(step.get("yaw", 0.0)))
    ex, ey = np.array([math.cos(yw), math.sin(yw), 0.0]), np.array([-math.sin(yw), math.cos(yw), 0.0])
    sy = math.radians(float(stance[2]))
    lat = np.array([-math.sin(sy), math.cos(sy), 0.0])
    fwd = np.array([math.cos(sy), math.sin(sy), 0.0])
    k = 0 if abs(ex @ lat) >= abs(ey @ lat) else 1
    axis, along = (ex, ey) if k == 0 else (ey, ex)
    along = along if along @ fwd >= 0 else -along
    c = np.asarray(step["xyz"], float)
    bottom = float(step["xyz"][2]) - float(step["bottom_offset"])
    sq = float(step["squeeze_m"])
    Rb = R.from_euler("z", -float(stance[2]), degrees=True)
    faces = []
    for sgn in (1.0, -1.0):
        n = axis * sgn                                    # outward normal of the end face
        faces.append((c + n * size[k] / 2.0, n))
    faces.sort(key=lambda fv: -float((fv[0][:2] - np.asarray(stance[:2], float)) @ lat[:2]))
    out = {}
    for side, (f, n) in zip(("left", "right"), faces):
        lst = []
        for tilt in BIM_SQUEEZE_TILTS_DEG:          # fingers inwards, turned forward (the tip stays sq past the face)
            zf = -n * math.cos(math.radians(tilt)) + fwd * math.sin(math.radians(tilt))
            zf = zf / np.linalg.norm(zf)
            for zfrac in BIM_SQUEEZE_Z_FRAC:
                for a in BIM_SQUEEZE_ALONG_M:
                    tip = f + along * a - n * sq
                    tip[2] = bottom + zfrac * size[2]
                    gw = tip - zf * FINGER_TIP_M
                    prew = gw - zf * BIM_PRE_M
                    for flip in (1.0, -1.0):
                        Rw = frame(zf, flip * np.array([0.0, 0.0, 1.0]))
                        lst.append((np.array(_yaw_to_base(stance, gw)), Rb * Rw, np.array(_yaw_to_base(stance, prew)), gw))
        out[side] = lst
    return out


def bim_grip_candidates(step, stance) -> Dict[str, list]:
    """{side: [(g, Rc, pre, g_world), ...]}: g / pre in the base frame of stance, centre-frame y (closing) across the
    wall; finger tilts x pad depths x offsets along the wall x the two wrist flips (pre-grasp back along the fingers).
    A closed box (step.squeeze_m): bim_squeeze_candidates"""
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    if bim_squeeze(step):
        return bim_squeeze_candidates(step, stance)
    walls, along = bim_wall_pair(step, stance)
    Rb = R.from_euler("z", -float(stance[2]), degrees=True)
    out = {}
    for side, (rim, n) in zip(("left", "right"), walls):
        lst = []
        for t in BIM_TILTS_DEG:
            # finger axis in the wall plane, tilted from straight down towards the far end of the wall (forward)
            zf = np.array([0.0, 0.0, -1.0]) * math.cos(math.radians(t)) + along * math.sin(math.radians(t))
            for pad in BIM_PAD_M:
                for a in BIM_ALONG_M:
                    gw = rim + along * a - zf * pad
                    prew = gw - zf * BIM_PRE_M
                    for flip in (1.0, -1.0):
                        Rw = frame(zf, flip * np.cross(n, zf))
                        lst.append((np.array(_yaw_to_base(stance, gw)), Rb * Rw, np.array(_yaw_to_base(stance, prew)), gw))
        out[side] = lst
    return out


def bim_place_point(gw, gstep, place, stance1, stance0=None):
    """world grasp point of a hand -> that hand's release point in the base frame of stance1: the box origin goes from
    gstep.xyz to place.target (xy; z: target support + bottom_offset + release_dz), the hand keeps its offset to the box.
    The held box turns with the base: with stance0 (the grasp stance) the offset is rotated by the base yaw change
    (bim_carry drives to another table; the strafe-only bim_box_lift has no yaw change, 12-04 every carry branch
    failed IK because the hands were sent to the unrotated offsets)"""
    import numpy as np
    o0 = np.asarray(gstep["xyz"][:2], float)
    off = np.asarray(gw, float)[:2] - o0
    if stance0 is not None:
        d_yaw = math.radians(float(stance1[2]) - float(stance0[2]))
        c, s_ = math.cos(d_yaw), math.sin(d_yaw)
        off = np.array([c * off[0] - s_ * off[1], s_ * off[0] + c * off[1]])
    dz = float(place["target"][2]) - (float(gstep["xyz"][2]) - float(gstep["bottom_offset"])) + float(place.get("release_dz", RELEASE_DZ_M))
    xy = np.asarray(place["target"][:2], float) + off
    return np.array(_yaw_to_base(stance1, [xy[0], xy[1], float(gw[2]) + dz]))


def bim_box_intrusion(L, step, stance, margin=BIM_BOX_CLEAR_M):
    """how deep (m) the wrist and the fingers (gripper centre .. FINGER_TIP_M along the flange -> centre axis) of link
    point rows L (N, 5, 3) (Arm.link_points / HostPlanner.link_points, base frame of stance) enter the box of a grasp2
    step inflated by margin; (N,) array, <= 0 = clear"""
    import numpy as np
    L = np.asarray(L, float).reshape(-1, 5, 3)
    sx, sy, sz = (float(v) for v in step["size"])
    o = np.array(_yaw_to_base(stance, step["xyz"]))
    a = math.radians(float(step.get("yaw", 0.0)) - float(stance[2]))
    top = o[2] - float(step["bottom_offset"]) + sz
    c, f = L[:, 4], L[:, 3]
    ax = (c - f) / np.maximum(np.linalg.norm(c - f, axis=1, keepdims=True), 1e-9)
    pts = [L[:, 2]] + [c + ax * d for d in np.linspace(0.0, FINGER_TIP_M, 4)]
    worst = np.full(len(L), -1.0)
    for P in pts:
        dx, dy = P[:, 0] - o[0], P[:, 1] - o[1]
        lx, ly = math.cos(a) * dx + math.sin(a) * dy, -math.sin(a) * dx + math.cos(a) * dy
        d = np.minimum(np.minimum(sx / 2 + margin - np.abs(lx), sy / 2 + margin - np.abs(ly)), top + margin - P[:, 2])
        worst = np.maximum(worst, np.where(d > 0, d, -1.0))
    return worst


def bim_block_parts(block):
    """(lift dz, place2 step, base pose at the release) of a grasp2 .. release2 block; PlanError on other ops"""
    lift, place, stance1 = BIM_LIFT_M, None, None
    for s in block[1:]:
        if s["op"] == "lift2":
            lift = float(s["dz"])
        elif s["op"] == "place2":
            place = s
        elif s["op"] == "navigate":
            if s.get("path"):
                stance1 = [float(v) for v in s["path"][-1]]
        elif s["op"] != "release2":
            raise PlanError(f"primitive {s['op']} not supported inside a grasp2 .. release2 block")
    if place is None:
        raise PlanError("grasp2 without place2")
    return lift, place, stance1


def _plan_bimanual(plan: dict, block: List[dict], stance0, q0, home, log):
    """grasp2 .. release2 with both arms -> executor steps; returns (steps, stance, q). Each arm takes its first
    candidate x branch (nearest to the current posture) that approaches (joint interpolation), descends, lifts, lowers at
    the goal, backs off and returns home."""
    import numpy as np
    g0 = block[0]
    lift, place, stance1 = bim_block_parts(block)
    stance1 = stance1 or list(stance0)
    waist = plan["init_state"]["body_state"]
    arms = {sd: Arm(sd, waist, plan["ik_cfg"], plan.get("posture")) for sd in ("left", "right")}
    cands = bim_grip_candidates(g0, stance0)
    sel, errs = {}, []
    for sd, arm in arms.items():
        for g, Rc, pre, gw in cands[sd]:
            gp = bim_place_point(gw, g0, place, stance1, stance0)
            up, upp = g + [0, 0, lift], gp + [0, 0, lift]
            for path in arm.branches(g, Rc, [pre], q0, n=BIM_BRANCH_SEEDS):
                try:
                    hov = arm.chain(path[0], [pre, pre + [0, 0, BIM_HOVER_M]], Rc)
                    app = arm.interp(q0, hov[-1])
                    bi = float(bim_box_intrusion([arm.link_points(x) for x in app[::2] + app[-1:]], g0, stance0).max())
                    if bi > 0:
                        raise PlanError(f"approach: wrist / fingers {bi:.3f} m into the box")
                    down = hov[::-1][1:] + list(path)          # hover -> pre-grasp -> grasp, straight lines
                    lf = arm.chain(path[-1], [g, up], Rc)
                    low = arm.chain(lf[-1], [up, upp, gp], Rc)
                    ret = arm.chain(low[-1], bim_retreat(g0, g, pre, gp), Rc)
                    hm = arm.interp(ret[-1], home)
                    sv = max(side_violation(arm, app), side_violation(arm, hm))
                    if sv > 0:
                        raise PlanError(f"joint move crosses the midline by {sv:.3f} m")
                except PlanError as e:
                    errs.append(f"{sd}: {e}"[:90])
                    continue
                sel[sd] = (app, down, lf, low, ret, hm)
                log(f"[primitives] bimanual {sd}: g {np.round(g, 3).tolist()} release {np.round(gp, 3).tolist()}")
                break
            if sd in sel:
                break
        if sd not in sel:
            raise PlanError(f"grasp2 {g0.get('obj')}: no {sd}-arm branch pinches the wall, lifts, releases and backs off: "
                            + "; ".join(errs[-3:]))
    L, Rr = arms["left"], arms["right"]
    pick = lambda k: [(L, sel["left"][k]), (Rr, sel["right"][k])]  # noqa: E731
    app = _merge_arms(q0, pick(0))
    desc = _merge_arms(app[-1], pick(1))
    both = lambda g, n: {"kind": "grip", "grip": g, "n": n, "both": True}  # noqa: E731
    settle = _drive(stance0, BIM_SETTLE["tol"])
    settle.update({k: v for k, v in BIM_SETTLE.items() if k != "tol"}, name="settle")
    if bim_squeeze(g0):                 # closed grippers press the faces: closed before the approach
        out = [both("closed", 3), _jt(app, "bim_approach", slow=True), settle, _jt(desc, "bim_squeeze", slow=True),
               both("closed", 2)]
    else:
        out = [_jt(app, "bim_approach", slow=True), settle, _jt(desc, "bim_descend", slow=True), both("closed", 4),
               both("closed", 2)]
    q, stance = desc[-1], list(stance0)
    for s in block[1:]:
        if s["op"] == "lift2":
            lf = _merge_arms(q, pick(2))
            out += [_jt(lf, "bim_lift", slow=True), both("closed", 1)]
            q = lf[-1]
        elif s["op"] == "navigate":         # base strafes with the box; arms held in joint space
            for w in s["path"]:
                d = _drive(w, 0.03)
                d.update(step=rules.CARRY_HOLD_STEP_M, yaw=rules.CARRY_HOLD_YAW_DEG, chunk=rules.CARRY_DRIVE_CHUNK,
                         max_n=200, name="carry")
                out.append(d)
            if s["path"]:
                out[-1]["tol"] = 0.015
                stance = list(s["path"][-1])
            out.append(both("closed", 1))
        elif s["op"] == "place2":
            low = _merge_arms(q, pick(3))
            out.append(_jt(low, "bim_lower", slow=True))
            q = low[-1]
        elif s["op"] == "release2":
            ret = _merge_arms(q, pick(4))
            hm = _merge_arms(ret[-1], pick(5))
            out += [both("open", 3), _jt(ret, "bim_release_retreat", slow=True), _jt(hm, "bim_home")]
            return out, stance, np.asarray(hm[-1], float)
    raise PlanError("grasp2 without release2")


def bim_box_points(step, stance, lift=0.0, spacing=0.05):
    """(N, 3) samples on the side faces of a held box (step size / yaw / xyz origin at the footprint centre /
    bottom_offset) in the base frame of stance, raised by lift (drive sweep of the bimanual strafe)"""
    import numpy as np
    sx, sy, sz = (float(v) for v in step["size"])
    o = np.array(_yaw_to_base(stance, step["xyz"]))
    a = math.radians(float(step.get("yaw", 0.0)) - float(stance[2]))
    c, s = math.cos(a), math.sin(a)
    corners = [(-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2)]
    ring = []
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        n = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) / spacing)))
        ring += [(ax + (bx - ax) * k / n, ay + (by - ay) * k / n) for k in range(n)]
    zb = o[2] - float(step["bottom_offset"]) + lift
    return np.array([[o[0] + c * x - s * y, o[1] + s * x + c * y, z] for z in np.linspace(zb, zb + sz, 3) for x, y in ring])
