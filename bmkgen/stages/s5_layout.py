"""s5_layout: layout 设计与检验（移动 + 操作）
Input : tasks (artifacts/s4_tasks/tasks.json; until s4 has run: bmkgen/tests/fixtures/kosmo_tasks.json), scene_meta
        (+ nav_grid.npz, scene_extra.json), robot card (+ reach maps), assets (s1 meta, else bbox of the asset USD)
Output: artifacts/s5_layout/<task_id>/L*.json (Layout with checks), summary.json (accepted / rejected by reason),
        negative_controls.json (deliberately bad layouts that the checks must reject)
Sampler (code): per task LAYOUTS_PER_TASK layouts over different surfaces / positions / orders, stance first:
  pick an operating stance in front of the support (nav.stance_candidates: footprint clears furniture by
  ROBOT_START_CLEARANCE_M), place objects on the free region (scene_extra free_static minus the scene objects that stay,
  PLACE_EDGE_MARGIN_M, OBJECT_GAP_M) inside the reach zone of that stance; containers on the floor (cart) park beside
  the stance, baskets go on the surface; articulated objects (microwave) go on a counter, front to the aisle, stance
  0.78-0.90 m in front of them (G2 0.823 m measured); robot start = an aisle point >= MIN_NAV_DISTANCE_M of geodesic path
  from the first stance for mobile tasks (facing along the path), = the stance for static ones
Static checks (all code; a layout is kept only if all pass) - computed from the Layout alone (check_layout), so a
hand-edited layout is checked the same way:
  reach      : every grasp / place / drop / handle target reachable from its stance (kin.reachable when bmkgen/kin.py
               provides it, else the FALLBACK model below) with REACH_MARGIN_M slack
  nav        : A* path start -> stance_1 -> ... on the nav grid (clearance >= nav radius; floor objects added);
               push tasks also sweep robot + cart along the path; first leg >= MIN_NAV_DISTANCE_M for mobile tasks
  clearance  : robot footprint at start and at every stance, floor objects at t=0 vs furniture >= ROBOT_START_CLEARANCE_M
               (exact distance to the projected collision mesh); surface objects inside the free region with the edge
               margin and OBJECT_GAP_M apart; microwave door sweep free of objects
  judge_t0   : no checkpoint / goal of the card holds at t=0, and every distance leaf (near_point, near_polygon,
               footprint_near, on_polygon, in_local_box) is missed by JUDGE_T0_MARGIN
  robust     : every target still reachable and floor objects still clear when objects move ROBUST_PERTURB_M / _DEG
  (reach / robust: card model, but only the planner's arm and its grasp approach)
  plan       : the reference solution is plannable - primitives.build_plan + reach_check.HostPlanner (host replica of
               primitives.expand); optional container pass verify_expand runs the real expand (genie IK) on the
               accepted layouts and resamples the failures (PLAN_DEFAULTS, project `layout:` section).
               Arm-aware nav (drive_clearance): each drive leg sweeps the base box + both arms in the posture the oracle
               drives with (empty: current posture; holding: the carry pose it would pick, incl. the object) against
               the scene's static colliders; a failing leg is re-planned (yaw profile blend -> turn_first -> follow ->
               turn_last, then on a wider A* path; leg "yaw_mode" / path) before the layout is rejected (plan:drive /
               plan:carry); other stances / starts come from the next draws. Grasp branches whose joint-space
               approach sweeps the wrist / gripper within APPROACH_AXIS_SCENE_CLEAR_M of the scene are skipped (as
               primitives.expand does; plan:approach when none is left)
IRM stances (pick_place / fetch_from_shelf, default on with the plan check; layout.irm): object first, then the
stance - the object is drawn anywhere on the free region of its support, bmkgen/irm.py (inverse reachability map of
the planner's arm, cached per robot card in <out>/irm_cache) ranks stances that reach it (footprint clearance, main
region, arm / carry clearance at the stance, joint-6 margin) and the sampler takes one of the best IRM_TOP at random;
the goal spot likewise, its stance must reach the place with the grasp's base-frame hand class and is ranked by the
geodesic distance from stance 1. reach / robust use the IRM lookup for grasp and place targets (handles / drops keep
the card model). A task gets N_TRY_IRM draws and is given up after GIVE_UP_AFTER draws without an accepted layout
(11-27 bench: 56 % of IRM draws pass the plan check vs 5 % of random stances).
LLM (optional): semantic placement seeds - not used in v1; the sampler is code only.
"""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .. import nav, rules, sim_version
from ..schema import *  # noqa: F401,F403
from . import s1b_physics

needs_isaac = False
SIM_VERSION = True                  # the input hash includes the genie_sim / G2 control version (bmkgen/sim_version.py)
PROJECT_KEYS: list = ["assets", "robot", "layout"]   # layout: 12-05, its per_task / knobs changed nothing before
CODE_DEPS: list = ["nav.py", "kin.py", "reach_check.py", "primitives.py", "genie_task.py", "irm.py", "cap_tasks.py", "nest.py", "posture.py", "robots/g1_layouts.py",
]          # robot plugins (robots/<repo>): their files are hashed through pipeline._plugin_digest

PKG = Path(__file__).resolve().parents[1]
FIXTURE = PKG / "tests" / "fixtures" / "kosmo_tasks.json"
N_TRY = 120                      # sampling attempts per task
CHECK_ORDER = ("reach", "nav", "clearance", "judge_t0", "robust")
ZONE_R = (0.40, 0.70)            # objects are sampled in this ring in front of the stance ...
ZONE_ANG_DEG = 60.0              # ... within +-this of the stance heading
ORIENT_JITTER_DEG = 10.0         # layout.oriented_place: item yaw jitter about the short-side-to-robot pose
MW_STANCE_M = (0.75, 0.90)       # base centre to microwave centre along the door normal (G2 0.823, G1 0.87)
MW_HANDLE_SHIFT_M = (0.0, 0.10)
ART_INSET_M = (0.06, 0.30)       # door face of an articulated object back from the support edge (drawn per layout)
FLOOR_ART_DRAWS = 400            # floor spots tried for a fridge-like asset
FLOOR_ART_CLEAR_M = 0.03         # its footprint vs the static scene
FLOOR_ART_BACK_PROBE_M = 0.20    # clearance of the footprint moved this far back: small = backed against a wall
FLOOR_ART_HANDLE_X = (0.82, 0.94)  # handle in the robot base frame (right arm, G2): forward (12-04 grid T1b on mk_a2_frg, door block with a 10 cm retreat: x 0.56-0.72 0/6, 0.80 4-7/8, 0.86-0.92 at y -0.28 8/8)
FLOOR_ART_HANDLE_Y = (-0.32, -0.24)  # ... and to the right
DRAWER_HANDLE_X = (0.66, 0.82)   # drawer handle in the robot base frame (right arm pulls straight back towards the base)
DRAWER_HANDLE_Y = (-0.30, -0.12)
DRAWER_PULL_M = 0.21             # oracle pull (cards judge DRAWER_OPEN_M 0.15); capped at 85 % of the joint travel  # stance shifted towards the handle side (away from the door swing)
CART_GAP_M = 0.05                # robot front to the handle of the cart it pushes
PARK_GAP_M = 0.08                # robot to a parked cart beside it (> ROBOT_START_CLEARANCE_M)
DIVERSE_EXTRA_M = 0.25           # ... or their params.diverse_xy (a second layout variable: the parked cart) by this
POUR_DIST_M = (0.17, 0.24)       # pour: receiver centre this far from the jug origin along the spout direction
POUR_YAW_JITTER = 15.0           # pour: spout direction off the robot's lateral axis (deg)
POUR_ABOVE_M = 0.06              # pour: reach target this far above the receiver's top (the hand at the pour)
POUR_TRAY_TRIES = 60             # tasks.pour.tray: tray poses tried per jug + receiver spot
POUR_TRAY_REACH_M = 0.80         # ... the receiver's spot on it at most this far from the stance
POUR_TRAY_FOOT = 0.6             # ... a cup's foot radius / its half footprint (judge box)
POUR_STANCE_TRIES = 8            # pour: stances drawn per sample ...
POUR_SPOT_TRIES = 25             # ... jug spots tried in each
POUR_MIN_AREA_M2 = 0.015         # pour: stance prefilter (free area of the surface in its reach sector)
DIVERSE_M = 0.10                 # accepted layouts differ by at least this (primary object or stance)
# planner-consistent reachability (project `layout:` section overrides; env BMKGEN_S5_VERIFY=1 turns verify on):
#   plan_check        host replica of primitives.expand (reach_check.HostPlanner) on every layout that passed the
#                     static checks: the reference solution must be plannable (agreement with expand: 65/65 + 45/46, 11-26)
#   verify_expand     also run the real expand (genie IK, with the scene clearance like oracle_server --scene) in the
#                     container on the accepted layouts, resample on failure. Default on since the 11-26 acceptance batch:
#                     the host replica (kin DLS IK) accepted 3 layouts whose genie IK branches all hit the wrist (joint 6,
#                     +-1.01 rad) limit -> plan_error in s8; s8's offline genie check flagged exactly those 3
#   reject_unsupported reject layouts whose plan fails for a template reason the layout cannot fix (planner primitive
#                     unsupported / handle data missing); default: keep them and flag "plan.unsupported"
#   workers           sampling processes (0 = cpus - 2). Draws of all tasks run speculatively in parallel and are folded
#                     per task in seed order (_fill_parallel): the same layouts for any worker count
#   host              local | an ssh host (bmkgen/s5_remote.py, e.g. gpu4): sampling runs there, results come back
#   verify_host       where verify_expand runs (default: host; local = the geniesim4 container here); verify_procs
#                     expand processes (0 = reach_check.EXPAND_PROCS locally, the host's default remotely)
#   plan_timeout_s    seconds per genie expand in verify_expand (None = reach_check.PLAN_TIMEOUT_S); a plan that
#                     takes longer counts as not plannable and the layout is resampled
#   scene_cache       SceneCloud cache dir (default $BMKGEN_SCENE_CACHE or ~/.cache/bmkgen/scene_cloud), content-keyed
#   irm_midline_w     IRM stance penalty for grasp targets towards the body midline (default rules.IRM_MIDLINE_W)
#   drive_clearance   arm-aware nav inside the plan check: every drive leg sweeps base box + both arms (+ the held
#                     object at the carry pose the oracle picks) against the static scene colliders (primitives.SceneCloud
#                     of the project scene USD, as oracle_server --scene) >= DRIVE_SCENE_CLEAR_M / CARRY_SCENE_CLEAR_M;
#                     a failing leg is re-planned (yaw profile, wider A* path) before the layout is rejected
#   plan_mode_prior   once a task has accepted layouts, each drive / carry leg starts with the yaw profile the accepted
#                     layouts ended with at that site (most common first, then the default order), and a draw gets at
#                     most plan_prior_attempts host-expand attempts once the prior is confident: >= plan_prior_min_acc
#                     accepted layouts and at every re-planned site the top profile >= plan_prior_share of them
#                     (12-07 A/B: an unconditional cap 2 lost grs3 layouts 5/6 -> 2/6, whose carry replans end on mixed
#                     profiles after 1-4 attempts) (12-07 profile: failed plan checks are 95-99 % of s5
#                     CPU, replans 58-78 %; slot accepted draws all needed 4-5 attempts and ended turn_first / follow,
#                     plc3 accepted draws all passed at attempt 1)
#   feas_prior        learned feasibility prior (bmkgen/feas_prior.py): a per-task logistic regression on the layout
#                     geometry, trained online from the task's plan-checked draws, skips draws that score below the
#                     feas_q quantile of the labelled ones once >= feas_min_pos passes among >= feas_min_n labelled
#                     draws, lowered to feas_loo x the lowest leave-one-out rank of a passing draw (weak features skip
#                     little); a feas_eps share of seeds is always plan-checked (exploration). Labels are appended to
#                     artifacts/s5_feas/<task>.jsonl; feas_warm also trains from that file (earlier runs)
#   ik_seed_lib       plan check: seed each grasp candidate's IK with this many nearest configurations of the arm's
#                     FK sample library (bmkgen/reach_check.py lib_seeds, the seeding bmkgen/irm.py already used)
#                     instead of 240 uniform random seeds; 0 = the planner's random seeds. That one call is 60-75 %
#                     of all s5 IK rows (12-12 profile: 480 rows x 57 of 500 calls on nine_art_mw) and the fused
#                     kernel is 42 % of the plan check's CPU. 12-12 A/B (tools/plan_check_agree.py): over 103 layouts
#                     of nine_art_mw / nine_grs / nine_cart_plc1 / nine_fine / feas1_mobile_fetch, 96 seeds left every
#                     verdict unchanged at 21-47 % less CPU (IK rows -70 to -90 %); the wider kosmo_teahouse run (235
#                     accepted layouts + 346 draws, 1327 -> 832 s CPU, x1.6) then showed it is NOT verdict-neutral:
#                     568/581 agree, 9 verdicts turn reject -> accept (mostly carry / drive - the library seeds find a
#                     grasp branch the random ones missed) and 4 turn accept -> reject. Both directions are search
#                     coverage, not a looser test - the check only ever accepts a branch that passes every geometric
#                     test - so a flip to accept removes a false rejection and a flip to reject costs one redraw.
#                     The plan check itself is deterministic (581/581 over two runs of the same code), so the churn is
#                     the seed set, not noise. At 48 and 24 seeds 2 / 3 of 41 verdicts flip, so 96 is the value used.
#                     Unset (the default) means IK_SEED_LIB_G2 on a G2 card and 0 on every other robot: over 13
#                     projects / ~2600 plan checks with their rejected draws (12-12) the saving is a G2 one (x1.2
#                     nine_slot, x1.6 feas5, x1.8 kosmo / hri1, x1.9 liq1 / cap_teahouse_bim, x2.0 nine_fine), while
#                     G1 (x1.0 grs, x0.8 cart_plc1) and R1 Pro (x1.0 grs2, x0.9 plc2) only ever lost time, at
#                     identical verdicts. Set it per project to override either way
#   ik_seed_rand      uniform random seeds kept alongside the library ones (0 = none; see reach_check.SEED_RAND for
#                     what they buy back)
#   ik_seed_gate_m    optional unreachable-candidate gate on that query (0 = off, see reach_check.SEED_GATE_M)
#   ik_backend        IK backend of the s5 plan checks (bmkgen/kin_fast.py: cpu = fused C++ build, numpy, cuda, auto);
#                     env BMKGEN_IK wins; restored after s5 so later stages keep theirs (12-08 combined A/B with
#                     feas_prior on: s5 wall 1500 -> 835 s over plc3/grs3/slot/hri, same layouts)
#   plan_precheck     lazy collision checking in the host expand (reach_check.HostPlanner.lazy_precheck): before a
#                     carrying grasp block's IK, the held object + wrist capsule of every grasp candidate x carry option
#                     (no IK needed) and the holding drive legs (base + idle arm) are swept against the scene with the
#                     same thresholds; a block that must fail is rejected without IK and replanned as before
#                     (default on; 12-08 A/B, same accepted layouts: CPU grs3 -42 %, plc3 -60 %, slot -27 %, hri -11 %)
#   cand_prefilter    candidate pre-filter (World.fit_surfaces, after BEHAVIOR-1K's _filter_object_scope): a template that
#                     picks a support surface at random tests every candidate ONCE per task - can the asset stand on it
#                     at any (stance, inset) at all - and the draws then sample only among the survivors. Before, every
#                     draw rediscovered the same geometric fact ("<asset> does not fit on <surface>"); 12-10 hinge runs
#                     spent 532 draws on it (def_nine_art_mw 328 of 750). No survivor -> the task fails at once with
#                     "fits on no candidate surface" instead of burning n_try draws
#   fit_retries       in-draw local resample (after Sceniris's "only resample the failed env"): when the drawn
#                     (stance, inset) of an articulated support does not fit, redraw just those two up to this many
#                     times instead of throwing the whole draw away (0 = off, the old one-shot behaviour)
#   constraint_gen    cart templates (shelf_to_cart, cart_to_surface) draw two near stances only when the turn
#                     between them clears the scene (bmkgen/s5_constraints.py: drive envelope, yaw profiles and threshold
#                     of the plan check); constraint_raw_share of the draws (seeded) stay unconstrained. The cart park gap
#                     / stance >= FLOOR_OBJ_DRIVE_CLEAR_M from the cart applies always. 12-08 A/B (6 workers): plc3 12/12
#                     in 124 vs 1226 tries, CPU -91 %; grs3 6/6 vs 5/6, CPU -76 %; other templates unchanged
#   (robot plugins read their own layout keys here, e.g. curobo_prefilter / curobo_python of the R1 Pro
#                     plugin robots/galaxea_r1pro: RobotPlugin.s5_accept_check)
PLAN_DEFAULTS = {"plan_check": True, "verify_expand": True, "reject_unsupported": False, "verify_rounds": 3, "workers": 0,
                 "verify_reserve": 1, "give_up_any": None, "plan_attempts_max": 8,
                 "plan_carry_replans_max": 3,  # PLAN_ATTEMPTS_MAX / PLAN_CARRY_REPLANS_MAX
                 "drive_clearance": True, "irm": True, "host": "local", "verify_host": None, "verify_procs": 0,
                 "plan_timeout_s": None, "plan_mode_prior": False, "plan_prior_attempts": 2,
                 "plan_prior_min_acc": 3, "plan_prior_share": 0.75,
                 "feas_prior": True, "feas_warm": False, "feas_q": 0.5, "feas_eps": 0.15, "feas_min_pos": 3,
                 "feas_min_n": 100, "feas_refit": 25, "feas_l2": 1.0, "feas_loo": 0.8,
                 "plan_precheck": True, "cand_prefilter": True, "fit_retries": 8, "hinge_card": False,
                 "constraint_gen": True, "constraint_raw_share": 0.15, "ik_backend": "cpu",
                 "ik_seed_lib": None, "ik_seed_rand": 0, "ik_seed_gate_m": 0.0}
IK_SEED_LIB_G2 = 96              # layout.ik_seed_lib None = this on a G2 card, 0 on any other robot. 12-12, 13 projects
                                 # / ~2600 plan checks incl. rejected draws: the FK library seeds pay off on the G2
                                 # (x1.2 nine_slot .. x2.0 nine_fine) and not elsewhere - G1 x1.0 / x0.8, R1 Pro x1.0 /
                                 # x0.9, same verdicts throughout. Their nearest library configurations seem to crowd
                                 # into one branch, so the replans cost more than the IK rows save.
IRM_TEMPLATES = ("pick_place", "fetch_from_shelf")
IRM_TOP = 3                      # the sampler picks one of the best IRM_TOP stances at random (layout diversity)
IRM_SCENE_TOP = 12               # stances ranked by the IRM that get the scene-clearance test per query
IRM_BEARING_MAX_DEG = 55.0       # grasp / place target bearing from the base heading (12-01 store: every stance with the
                                 # target 71-80 deg to the side failed in genie - the arm hits the counter on the way;
                                 # all successes were <= 41 deg)
SHELF_CLOSE_CLEAR_M = 0.06   # layout.shelf_close_stance: base footprint to the shelf base
SHELF_FRONT_M = 0.18             # place_on onto a shelf layer: goal centre within this of the aisle-side edge (12-01: goals
                                 # 9-29 cm deep, 0.75-0.87 m from the base, were not reached under the layer above)
PLACE_REACH_MAX_M = 0.74         # place_on onto a shelf layer: goal to base centre (12-01: 0.75-0.87 m failed, the counter
                                 # grasps at 0.65-0.78 m / 0.93 m high worked)
IRM_SPOT_TRIES = 6               # object / goal spots drawn per layout until one has an IRM stance
N_TRY_IRM = 30                   # draws per task with IRM stances (P(0 of 30) < 1e-3 at the 25 % worst kept-task rate)
GIVE_UP_AFTER = 10               # ... and the task is given up after this many draws without an accepted layout
GIVE_UP_ANY_MIN = 300            # any template: no accepted layout after max(this, GIVE_UP_ANY_SHARE x n_try) draws ->
GIVE_UP_ANY_SHARE = 0.5          # the task is infeasible as set up; stop and report (12-06: HRI-1 ran 1500 draws for 0)
PLAN_ATTEMPTS_MAX = 8            # plan_check: host-expand attempts per draw (1 + replans), and carry replans per draw
PLAN_CARRY_REPLANS_MAX = 3       # (12-06 diag, 23 projects: accepted draws needed <= 7 attempts / <= 3 carry replans;
                                 # failed carry draws ran 8-11 attempts -> grs3 -46 %, plc3 -9 % plan time, none lost)
VERIFY_RESERVE = 1               # with verify_expand: sample per_task + this many, verify all in one round, keep per_task
VERIFY_BATCH_MAX = 8             # verify refill: at most this many layouts per task per round (layout.verify_batch)
                                 # (12-04: grs3 / fine / liq3 / dfm2 needed 2-3 verify rounds of 70-250 s each)

# FALLBACK reach model, used only while bmkgen/kin.py has no `reachable` (another stage writes it); same interface.
FALLBACK_R = (0.35, 0.75)        # horizontal distance from the base centre
FALLBACK_Z = (0.60, 1.30)        # height above the floor
FALLBACK_ANG = {"right": (-100.0, 40.0), "left": (-40.0, 100.0)}   # deg, 0 = straight ahead, + = left


ZONE_ANG_OTHER_DEG = 40.0        # sector half angle for robots other than the G2 (shorter arms: +-60 deg puts objects
                                 # beside the body, out of reach; 11-30 G1 / ARX demos)


def reach_zone(card, fp=None):
    """(object ring, stance-to-edge range, sector half angle) for the robot: the G2 constants for a G2 card (genie root
    prim /genie) or a card without reach summaries; else from the card's counter-height top-grasp reach xmax (s3
    summary counter_slice_x_range; side reach when there is no top reach) and the footprint front f: the base stands
    >= f + ROBOT_START_CLEARANCE_M from the edge, objects lie between 5 cm past that and 0.95 xmax within
    +-ZONE_ANG_OTHER_DEG, the stance range ends 10 cm short of the ring's outer radius (an object >= 10 cm in from the edge)"""
    if card is None or card.root_prim == "/genie":
        return ZONE_R, rules.STANCE_TO_EDGE_M, ZONE_ANG_DEG
    def _x(ap):
        xs = [((v.get("summary") or {}).get(ap) or {}).get("counter_slice_x_range") for v in (card.reach or {}).values()
              if isinstance(v, dict)]
        return max((x[1] for x in xs if x), default=None)
    xmax = _x("top") or _x("side")
    if not xmax:
        return ZONE_R, rules.STANCE_TO_EDGE_M, ZONE_ANG_DEG
    front = fp.front if fp is not None else float(card.footprint_radius_m or 0.25)
    lo = round(front + rules.ROBOT_START_CLEARANCE_M, 3)
    zone = (round(lo + 0.05, 3), round(max(lo + 0.10, 0.95 * float(xmax)), 3))
    return zone, (lo, round(max(lo, zone[1] - 0.10), 3)), ZONE_ANG_OTHER_DEG


# ============================================================================= reach
def _fallback_reach(arm: str, p, approach="top") -> Tuple[bool, float]:
    """FALLBACK (not kinematics): annulus FALLBACK_R in front of the base, height FALLBACK_Z. Returns (ok, margin m)."""
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    r = math.hypot(x, y)
    ang = math.degrees(math.atan2(y, x))
    lo, hi = FALLBACK_ANG["left" if "left" in arm.lower() else "right"]
    m_ang = min(ang - lo, hi - ang) * math.pi / 180 * max(r, 0.1)
    m = min(r - FALLBACK_R[0], FALLBACK_R[1] - r, z - FALLBACK_Z[0], FALLBACK_Z[1] - z, m_ang)
    return m >= 0, m


def reach(card, p_base, approach: str = "top", margin: float = 0.0, fixed: Optional[dict] = None,
          arms: Optional[List[str]] = None) -> dict:
    """target p_base in the base frame (x forward, y left, z above the floor). Uses kin.reachable(card, arm, p_base,
    approach, fixed) when available (switches automatically once kin.py provides it), else the FALLBACK model.
    fixed = pinned joints (the planner's body posture); arms = arms to try (default: all arms of the card)."""
    arms = arms or ([a.name for a in card.arms] if card is not None and card.arms else ["right_arm", "left_arm"])
    try:
        from .. import kin
        kfun = getattr(kin, "reachable", None)
    except Exception:
        kfun = None
    if kfun is not None and card is not None:
        try:
            for arm in arms:
                r = (kfun(card, arm, np.asarray(p_base, float), approach, fixed=fixed) if fixed else
                     kfun(card, arm, np.asarray(p_base, float), approach))
                ok, res = _norm_kin(r)
                if ok:
                    return {"ok": True, "arm": arm, "model": "kin", "residual": res}
            return {"ok": False, "arm": None, "model": "kin"}
        except Exception as e:  # noqa: BLE001 - kin is written in parallel; never crash the stage on it
            err = f"{type(e).__name__}: {e}"
        else:
            err = None
    else:
        err = None
    best = {"ok": False, "arm": None, "model": "fallback", "margin": -9.0}
    for arm in arms:
        ok, m = _fallback_reach(arm, p_base, approach)
        if m > best["margin"]:
            best = {"ok": m >= margin, "arm": arm, "model": "fallback", "margin": round(m, 4)}
    if err:
        best["kin_error"] = err[:200]
    return best


def _norm_kin(r) -> Tuple[bool, Optional[float]]:
    if isinstance(r, dict):
        return bool(r.get("ok", r.get("reachable", False))), r.get("residual", r.get("pos_err"))
    if isinstance(r, (tuple, list)):
        return bool(r[0]), (float(r[1]) if len(r) > 1 and r[1] is not None else None)
    return bool(r), None


# ============================================================================= world
class AssetInfo:
    def __init__(self, aid, lo, hi, category="unknown", container_inner=None, handle=None, front=(0.0, -1.0), slide=None):
        self.id, self.lo, self.hi = aid, np.asarray(lo, float), np.asarray(hi, float)
        self.slide = slide          # drawer (prismatic joint): {joint, travel, closing (asset frame)}; None = hinged door
        self.grip_d = 0.0           # pull bar: bar centre ahead of the gripper centre along the approach (door arc)
        self.category = category
        self.container_inner = container_inner
        self.handle = None if handle is None else np.asarray(handle, float)
        self.front = np.asarray(front, float)

    @property
    def size(self):
        return self.hi - self.lo

    @property
    def radius(self):
        return float(math.hypot(*self.size[:2]) / 2)

    @property
    def on_floor(self):
        return self.size[2] > 0.5 or self.category in ("shopping_cart", "cart")


def _rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def rect_poly(xy, yaw, lo, hi):
    from shapely.geometry import Polygon
    c = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]) @ _rot(yaw).T + np.asarray(xy)[:2]
    return Polygon(c)


def rect_fp(lo, hi, name="obj") -> Tuple[nav.Footprint, np.ndarray]:
    """footprint about the rect centre + the centre offset in the object frame"""
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    hx, hy = (hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2
    return nav.Footprint(name, hx, hx, hy), np.array([cx, cy])


class World:
    """everything s5 reads, loaded once"""

    def __init__(self, ctx):
        self.ctx = ctx
        d = ctx.art / "s2_scene"
        self.meta = SceneMeta.load(d / "scene_meta.json")
        self.extra = json.loads((d / "scene_extra.json").read_text()) if (d / "scene_extra.json").exists() else {}
        self.support = json.loads((d / "sim_support.json").read_text()) if (d / "sim_support.json").exists() else {}
        self.grid = nav.NavGrid.load(d / "nav_grid.npz")
        self.nav_radius = float(self.extra.get("nav_radius", nav.G2_NAV_RADIUS))
        cp = ctx.art / "s3_robot" / "robot_card.json"
        self.card = RobotCard.load(cp) if cp.exists() else None
        self.fp = nav.footprint_from_card(self.card)
        self.zone_r, self.stance_dist, self.zone_ang = reach_zone(self.card, self.fp)
        self.assets: Dict[str, AssetInfo] = {}
        self._stances: Dict[str, list] = {}
        self._dfield: Dict[tuple, np.ndarray] = {}
        self._free: Dict[tuple, Any] = {}
        self._fitc: Dict[tuple, Any] = {}
        self._main = None
        self.reach_model = "fallback"
        try:
            from .. import kin
            if getattr(kin, "reachable", None) and self.card is not None:
                self.reach_model = "kin"
        except Exception:
            pass
        # planner model (bmkgen/primitives.py expand): one arm, waist pinned at the init body_state
        self.cfg = dict(PLAN_DEFAULTS, **((getattr(ctx.p, "raw", None) or {}).get("layout") or {}))
        # layout.tuck_under {surface: inset m}: the base may go under this table top (nav.NavGrid.tucked), for a high
        # top on a slim pedestal; 12-16 room_tidy: S04's reach band was 10 cm short with the chassis held off its edge
        for sname, inset in (self.cfg.get("tuck_under") or {}).items():
            self.grid = self.grid.tucked(self.surface(sname).polygon, float(inset))
            print(f"[s5] base may tuck under {sname}: obstacle outline shrunk by {float(inset):.2f} m")
        if self.cfg.get("zone_r"):                     # layout.zone_r [lo, hi] m (12-09: long items on a table the stance keeps 0.49 m off)
            self.zone_r = tuple(float(v) for v in self.cfg["zone_r"])
        if self.cfg.get("zone_ang"):                   # layout.zone_ang deg (same)
            self.zone_ang = float(self.cfg["zone_ang"])
        # layouts drawn per task: project layout.per_task, default rules.LAYOUTS_SAMPLED (8): the BMK takes the first
        # accept.bmk_layouts (5) that pass s8, the rest are reserves the batch only runs when a layout fails (oracle.enough)
        rules.LAYOUTS_PER_TASK = int(self.cfg.get("per_task") or rules.LAYOUTS_SAMPLED)
        if os.environ.get("BMKGEN_S5_VERIFY"):
            self.cfg["verify_expand"] = os.environ["BMKGEN_S5_VERIFY"] not in ("0", "false", "")
        self.rc, self.body_fixed, self.plan_arms = None, None, None
        self._metas: Optional[Dict[str, AssetMeta]] = None
        self._planner = None
        self._scene = None
        self._irm = None
        self._hinge_cards = None
        self.plan_model = "g2"
        if self.card is not None and self._plugin() is not None:
            # robot plugin (robots/<repo>: Unitree G1, Galaxea R1 Pro + Wuji ...): its plan model (reference-solution IK), stance ring and
            # cfg switches (RobotPlugin.s5_setup); s5_plan_check decides each layout
            self._plugin().s5_setup(self)
        elif self.reach_model == "kin" and self.card.root_prim != "/genie":
            # the plan check runs the reference-solution planner (bmkgen/primitives.py): G2 arms and genie robot config
            ctx.log(f"[s5] plan check off: the reference-solution planner models the G2 only ({self.card.robot_id})")
            self.cfg["plan_check"] = False
        elif self.reach_model == "kin":
            try:
                from .. import genie_task
                self.rc = genie_task.robot_cfg(ctx.p, self.card)
                bs = self.rc["init_state"]["body_state"]
                names = [n for a in self.card.arms for n in a.joints if "body_joint" in n]
                self.body_fixed = {n: float(bs[int(n.split("body_joint")[1]) - 1]) for n in dict.fromkeys(names)}
                self.plan_arms = [a.name for a in self.card.arms if a.name.lower().startswith(self.rc["arm"][0])] or None
            except Exception as e:  # noqa: BLE001 - no planner model: the reach check stays the card model
                ctx.log(f"[s5] planner model unavailable ({type(e).__name__}: {e}); plan check off")
                self.cfg["plan_check"] = False

    # ---------------------------------------------------------------- planner model
    def _plugin(self):
        """robot plugin owning this robot's stage logic (bmkgen/robot_api.py), None for the core robots"""
        if not hasattr(self, "_plug"):
            from .. import robot_api
            self._plug = robot_api.stage_plugin(getattr(self.ctx.p, "robot", None))
        return self._plug

    def metas(self) -> Dict[str, AssetMeta]:
        """s1 AssetMeta of every annotated asset (what primitives.build_plan reads)"""
        if self._metas is None:
            self._metas = {}
            for f in sorted((self.ctx.art / "s1_annotate").glob("*.json")):
                try:
                    a = AssetMeta.load(s1b_physics.meta_path(self.ctx.art, f))   # s1b physics copy when it exists
                    self._metas[a.asset_id] = a
                except Exception:  # noqa: BLE001
                    pass
        return self._metas

    def ik_seed_lib(self) -> int:
        """layout.ik_seed_lib: FK-library IK seeds per grasp candidate, 0 = the planner's 240 uniform random seeds.
        Unset (None) means IK_SEED_LIB_G2 on a G2 card and 0 on every other robot, where it was measured not to pay."""
        v = os.environ.get("BMKGEN_IK_SEED_LIB")
        v = int(v) if v not in (None, "") else self.cfg.get("ik_seed_lib")
        if v is None:
            v = IK_SEED_LIB_G2 if getattr(self.card, "root_prim", "") == "/genie" else 0
        return int(v)

    def planner(self):
        if self._planner is None:
            from .. import reach_check
            st = self.rc["init_state"]
            self._planner = reach_check.HostPlanner(self.card, self.rc["arm"], st["body_state"], st["init_arm"],
                                                    scene=self.scene(), precheck=bool(self.cfg.get("plan_precheck")),
                                                    seed_lib=self.ik_seed_lib(),
                                                    seed_gate_m=float(os.environ.get("BMKGEN_IK_SEED_GATE")
                                                                      or self.cfg.get("ik_seed_gate_m")
                                                                      or reach_check.SEED_GATE_M),
                                                    seed_rand=int(os.environ.get("BMKGEN_IK_SEED_RAND")
                                                                  or self.cfg.get("ik_seed_rand") or 0))
        return self._planner

    def scene(self):
        """primitives.SceneCloud of the scene USD's static colliders (what oracle_server --scene loads), with its
        distance field built; None when drive_clearance is off or the scene cannot be read"""
        if self._scene is None and self.cfg.get("drive_clearance"):
            usd = ((getattr(self.ctx.p, "raw", None) or {}).get("scene") or {}).get("usd")
            try:
                import time
                from .. import primitives
                t0 = time.time()
                sc = primitives.SceneCloud.cached(usd, self.cfg.get("scene_cache"), log=self.ctx.log)
                self._scene = sc
                self.ctx.log(f"[s5] scene cloud {len(sc.pts)} points ({time.time() - t0:.0f} s): arm-aware drive check on")
            except Exception as e:  # noqa: BLE001 - no scene: the old nav check only
                self.ctx.log(f"[s5] scene cloud of {usd} unavailable ({type(e).__name__}: {e}); drive clearance off")
                self.cfg["drive_clearance"] = False
        return self._scene

    def hinge_cards(self):
        """bmkgen.hinge_card.HingeCards of this world (layout.hinge_card)"""
        if self._hinge_cards is None:
            from .. import hinge_card
            self._hinge_cards = hinge_card.HingeCards(self)
        return self._hinge_cards

    def irm_map(self):
        """bmkgen.irm.IRM of the planner's arm (built once per robot card, ~12 min CPU) or None (off / no planner)"""
        if self._irm is None and self.cfg.get("irm") and self.cfg.get("plan_check") and self.rc is not None:
            try:
                from .. import irm
                self._irm = irm.IRM.load_or_build(self.card, self.rc, self.ctx.out / "irm_cache", log=self.ctx.log)
                self._irm.midline_w = float(self.cfg.get("irm_midline_w", rules.IRM_MIDLINE_W))
            except Exception as e:  # noqa: BLE001 - random stances as before
                self.ctx.log(f"[s5] IRM unavailable ({type(e).__name__}: {e}); random stances")
                self.cfg["irm"] = False
        return self._irm if (self.cfg.get("irm") and self.cfg.get("plan_check")) else None

    def headroom(self, s: Surface) -> float:
        """height of the nearest surface above s that covers >= 30 % of it (inf when none)"""
        from shapely.geometry import Polygon
        P = Polygon(s.polygon)
        h = [t.top_z - s.top_z for t in self.meta.surfaces if t.top_z > s.top_z + 0.05
             and Polygon(t.polygon).intersection(P).area > 0.3 * P.area]
        return min(h) if h else float("inf")

    def grasp_step(self, aid: str, xyz, yaw_deg: float, side_fwd: bool = False) -> dict:
        """the planner's grasp step of an object (primitives.build_plan obj_step)"""
        m = self.metas().get(aid)
        a = self.asset(aid)
        size = list(m.size_m) if m is not None and any(m.size_m) else [float(v) for v in a.size]
        bot = m.bottom_offset_m if m is not None else size[2] / 2
        out = {"op": "grasp", "obj": _name(aid), "asset_id": aid, "xyz": [float(v) for v in xyz], "yaw": float(yaw_deg),
               "size": size, "bottom_offset": bot, "grasps": [g.to_dict() for g in (m.grasps if m is not None else [])],
               "round": abs(size[0] - size[1]) < 0.01}
        sh = self.shelf_info((float(xyz[0]), float(xyz[1])), float(xyz[2]) - bot)
        if sh is not None:
            out["shelf"] = sh
        elif side_fwd:                     # to be placed onto a shelf layer: level grasp along the base +x
            out["side_fwd"] = True
        return out

    def shelf_info(self, xy, bottom_z: float) -> Optional[dict]:
        """an object resting on a shelf layer with another layer above (headroom < rules.SHELF_HEADROOM_M): the
        inward direction of its nearest aisle-side edge and the distance to that edge (primitives shelf front
        grasp); None elsewhere"""
        from shapely.geometry import Point, Polygon
        key = (round(xy[0], 3), round(xy[1], 3), round(bottom_z, 3))
        if not hasattr(self, "_shelf_info"):
            self._shelf_info = {}
        if key in self._shelf_info:
            return self._shelf_info[key]
        res = None
        hr_max = float(self.cfg.get("shelf_headroom_m", rules.SHELF_HEADROOM_M))   # layout knob, default rules
        for s in self.meta.surfaces:
            if s.kind != "shelf" or abs(s.top_z - bottom_z) > 0.03:
                continue
            P = Polygon(s.polygon)
            if not P.buffer(0.02).contains(Point(xy)):
                continue
            above = [t.top_z - s.top_z for t in self.meta.surfaces if s.top_z + 0.05 < t.top_z < s.top_z + hr_max
                     and Polygon(t.polygon).intersection(P).area > 0.3 * P.area]
            if not above:
                break
            best = None
            # simplified outline: scanned layers have staircase outlines (S08 lobby: 410 vertices, ~3 cm steps along a
            # diagonal front) whose short axis-aligned steps pass right by the item (front_d ~0 for every spot)
            Ps = P.simplify(0.04, preserve_topology=True)
            pts = list(Ps.exterior.coords)[:-1] if Ps.geom_type == "Polygon" and len(Ps.exterior.coords) > 3 else list(s.polygon)
            for a, b in zip(pts, pts[1:] + pts[:1]):
                dx, dy = b[0] - a[0], b[1] - a[1]
                L = math.hypot(dx, dy)
                if L < 1e-6:
                    continue
                n = (dy / L, -dx / L)
                mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                if P.contains(_pt((mid[0] + 0.02 * n[0], mid[1] + 0.02 * n[1]))):
                    n = (-n[0], -n[1])
                if not self.on_main((mid[0] + 0.45 * n[0], mid[1] + 0.45 * n[1])):
                    continue
                d = abs((xy[0] - a[0]) * n[0] + (xy[1] - a[1]) * n[1])
                if best is None or d < best[0]:
                    best = (d, n)
            if best is not None:
                res = {"in": [round(-best[1][0], 4), round(-best[1][1], 4)], "front_d": round(float(best[0]), 4),
                       "headroom": round(float(min(above)), 3)}
            break
        self._shelf_info[key] = res
        return res

    def grasp_approach(self, prim_asset: Optional[str]):
        """approach the planner uses for an object grasp: "top" when the asset's first grasp is a top grasp
        (primitives._grasp_candidates), else None (keep the layout target's approach)"""
        m = self.metas().get(prim_asset) if prim_asset else None
        if m is None or not m.grasps:
            return None
        g = m.grasps[0]
        return "top" if g.kind == "top" or (g.approach and g.approach[2] < -0.9) else None

    @property
    def base_z(self) -> float:
        """kin works in the card's base_link frame (base_height_m above the floor); the fallback model in floor height"""
        return self.meta.floor_z + (self.card.base_height_m if self.reach_model == "kin" and self.card is not None else 0.0)

    # ---------------------------------------------------------------- surfaces
    def surface(self, name, hints=None) -> Surface:
        for s in self.meta.surfaces:
            if s.name == name:
                return s
        # s2 lets the LLM name surfaces (name_surfaces), so the same table is "S03" with the LLM off and
        # "conference_table" with it on. A project binds src: S03 and keeps working only until s2 re-runs -- 12-12,
        # adding two assets to dt_cloth_in re-ran s1b, which re-ran s2, and every draw died on "surface 'S03' not in
        # scene_meta" with the layout untouched. The code id is the stable key and s2 already stores it.
        for s in self.meta.surfaces:
            if str(((self.extra.get("surfaces") or {}).get(s.name) or {}).get("id") or "") == name:
                return s
        h = (hints or {}).get(name)
        if h:
            from shapely.geometry import Point, Polygon
            best, bd = None, 1e9
            for s in self.meta.surfaces:
                if abs(s.top_z - h["top_z"]) > 0.03 or len(s.polygon) < 3:
                    continue
                d = Polygon(s.polygon).distance(Point(*h["xy"]))
                if d < bd:
                    best, bd = s, d
            if best is not None and bd < 0.5:
                return best
        raise KeyError(f"surface {name!r} not in scene_meta (and no matching surface_hints)")

    def plane_z(self, s: Surface, xy) -> float:
        pl = self.extra.get("surfaces", {}).get(s.name, {}).get("plane")
        if pl:
            z = pl[0] * xy[0] + pl[1] * xy[1] + pl[2]
            if abs(z - s.top_z) < 0.02:
                return float(z)
        return s.top_z

    def free_region(self, s: Surface, removed=()):
        """placeable area of a surface: static free cells minus the footprints of scene objects that stay"""
        key = (s.name, tuple(sorted(removed)))
        if key not in self._free:
            self._free[key] = self._free_region(s, removed)
        return self._free[key]

    def _free_region(self, s: Surface, removed=()):
        from shapely.geometry import Polygon, box, shape
        e = self.extra.get("surfaces", {}).get(s.name, {})
        gj = e.get("free_static_geojson") or e.get("free_geojson")
        g = shape(gj) if gj else Polygon(s.free_polygon)
        for prim, o in self.extra.get("objects", {}).items():
            if prim in removed:
                continue
            lo, hi = o["bbox_lo"], o["bbox_hi"]
            if hi[2] < s.top_z - 0.02 or lo[2] > s.top_z + 0.40:
                continue
            g = g.difference(box(lo[0], lo[1], hi[0], hi[1]).buffer(0.01))
        cells = (self.support.get("surfaces") or {}).get(s.name)
        if cells:                          # the simulator's colliders cannot hold objects there (bmkgen/sim_support.py)
            from ..sim_support import unsupported
            bad = unsupported(cells, float(self.support.get("res", rules.SUPPORT_GRID_M)),
                              float((self.support.get("shift") or {}).get(s.name, 0.0)))
            if bad is not None:
                g = g.difference(bad.buffer(rules.SUPPORT_CELL_PAD_M))
        return g.buffer(0)

    def fit_surfaces(self, a, cands, f_loc, removed=(), insets=ART_INSET_M, n=5):
        """layout.cand_prefilter: the candidate surfaces `a` can stand on at all, as _open_articulated places it -
        tested once per (asset, candidate set) and cached. BEHAVIOR-1K filters a task's candidate parents the same way
        (_filter_object_scope: try the predicate once per candidate, drop the ones that can never satisfy it)."""
        key = (a.id, tuple(s.name for s in cands), tuple(sorted(removed)))
        if key in self._fitc:
            return self._fitc[key]
        keep = []
        for s in cands:
            st = self.stances(s)
            if not st:
                continue
            region = self.free_region(s, removed)
            ok = False
            for q in st:
                for ins in np.linspace(insets[0], insets[1], n):
                    c, yaw, _ = _art_pose(q, f_loc, a, float(ins))
                    if _art_fits(region, c, yaw, a):
                        ok = True
                        break
                if ok:
                    break
            if ok:
                keep.append(s)
        self._fitc[key] = keep
        return keep

    def scene_prims_of(self, aid) -> List[str]:
        return [o.prim for o in self.meta.objects if o.asset_id == aid]

    # ---------------------------------------------------------------- assets
    def asset(self, aid) -> AssetInfo:
        if aid in self.assets:
            return self.assets[aid]
        meta = None
        for p in (self.ctx.art / "s1b_physics" / f"{aid}.meta.json", self.ctx.art / "s1_annotate" / f"{aid}.json",
                  self.ctx.art / "s0_ingest" / aid / "meta.json"):
            if p.exists():
                try:
                    meta = AssetMeta.load(p)
                    break
                except Exception:
                    pass
        path = next((a.get("path") for a in (self.ctx.p.assets or []) if a.get("id") == aid), None)
        lo = hi = None
        handle, front, slide, grip_d = None, (0.0, -1.0), None, 0.0
        if path:
            try:
                lo, hi, handle, front, slide, grip_d = _usd_info(self.ctx.local(path))
                sc = float(next((a.get("scale") for a in (self.ctx.p.assets or []) if a.get("id") == aid), None) or 1.0)
                if abs(sc - 1.0) > 1e-9:      # project asset scale (s0 scales the wrapper; this reads the source)
                    lo, hi = np.asarray(lo, float) * sc, np.asarray(hi, float) * sc
                    handle = None if handle is None else np.asarray(handle, float) * sc
                    grip_d = float(grip_d) * sc
            except Exception as e:  # noqa: BLE001
                self.ctx.log(f"[s5] bbox of {aid} from {path} failed: {e}")
        # project assets[].art_handle {handle: [x, y, z], front: [x, y]} (asset frame, m): the door to open on a run of
        # doors (12-09 tea-room base cabinets: no pull prim, the first door at the wall end gave front -x)
        ah = next((a.get("art_handle") for a in (self.ctx.p.assets or []) if a.get("id") == aid and a.get("art_handle")), None)
        if ah:
            handle = np.asarray(ah["handle"], float)
            front = tuple(float(v) for v in ah["front"][:2])
        if meta is not None and any(meta.size_m):
            sz = np.asarray(meta.size_m, float)
            if lo is None:
                lo, hi = -sz / 2, sz / 2
                if meta.origin == "bottom":
                    lo[2], hi[2] = 0.0, sz[2]
        if lo is None:
            lo, hi = np.array([-0.04, -0.04, -0.06]), np.array([0.04, 0.04, 0.06])
        cat = meta.category if meta is not None else ("shopping_cart" if "cart" in aid else "unknown")
        inner = meta.container_inner if meta is not None and meta.container_inner else None
        if inner is None and ("cart" in aid or cat in ("shopping_cart", "cart", "basket")):
            # default (s1 not run yet): basket = bbox shrunk 10 % in xy, upper 58 % of the height (cart measured: 0.074..0.414)
            inner = {"lo": [lo[0] * 0.89, lo[1] * 0.89, lo[2] + 0.59 * (hi[2] - lo[2])], "hi": [hi[0] * 0.89, hi[1] * 0.89, hi[2]],
                     "source": "default"}
        info = AssetInfo(aid, lo, hi, cat, inner, handle, front, slide)
        info.grip_d = float(grip_d or 0.0)
        info.sweep = (ah or {}).get("sweep") if path else None   # art_handle.sweep {hinge: [x, y], width: m}: one door of a run
        self.assets[aid] = info
        return info

    # ---------------------------------------------------------------- stances / starts
    def stances(self, s: Surface) -> list:
        """stance candidates of a surface that connect to the main walkable region (not behind walls)"""
        if s.name not in self._stances:
            c = nav.stance_candidates(s, self.fp.front, self.stance_dist, self.grid, step=0.10, n_dist=4, fp=self.fp)
            self._stances[s.name] = [q for q in c if self.on_main(q["xy"])]
        return self._stances[s.name]

    def on_main(self, xy, snap=0.40) -> bool:
        if self._main is None:
            lab, n = self.grid.components(self.nav_radius)
            if n == 0:
                self._main = np.zeros(self.grid.shape, bool)
            else:
                cnt = np.bincount(lab.ravel())
                cnt[0] = 0
                self._main = lab == int(np.argmax(cnt))
        i, j = self.grid.to_cell(xy)
        r = int(math.ceil(snap / self.grid.res))
        sub = self._main[max(0, i - r): i + r + 1, max(0, j - r): j + r + 1]
        return bool(sub.any())

    def dfield(self, xy, grid=None) -> np.ndarray:
        key = (round(xy[0], 2), round(xy[1], 2), id(grid))
        if key not in self._dfield:
            self._dfield[key] = nav.distance_field(grid or self.grid, xy, self.nav_radius)
        return self._dfield[key]


def _usd_info(path):
    """bbox in the asset frame (Z up, metres) + handle centre and door front axis for articulated assets"""
    from pxr import Usd, UsdGeom
    p = Path(path)
    if p.is_dir():
        c = sorted(x for x in p.iterdir() if x.suffix in (".usd", ".usda", ".usdc"))
        p = c[0]
    st = Usd.Stage.Open(str(p))
    mpu = UsdGeom.GetStageMetersPerUnit(st)
    root = st.GetDefaultPrim() or st.GetPseudoRoot()
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    r = bc.ComputeWorldBound(root).ComputeAlignedRange()
    lo, hi = np.array(r.GetMin()) * mpu, np.array(r.GetMax()) * mpu
    if UsdGeom.GetStageUpAxis(st) == "Y":
        lo, hi = np.array([lo[0], -hi[2], lo[1]]), np.array([hi[0], -lo[2], hi[1]])
    handle, front, grip_d = None, (0.0, -1.0), 0.0
    hp = [q for q in st.Traverse() if any(k in q.GetName().lower() for k in ("pull", "handle"))]
    if hp:
        xc = UsdGeom.XformCache()
        P = []
        for q in Usd.PrimRange(hp[0]):
            if q.IsA(UsdGeom.Mesh) and UsdGeom.Mesh(q).GetPointsAttr().Get():
                M = np.asarray(xc.GetLocalToWorldTransform(q))
                P.append(np.asarray(UsdGeom.Mesh(q).GetPointsAttr().Get(), float) @ M[:3, :3] + M[3, :3])
    if hp and P:
        P = np.concatenate(P)
        handle = (P.min(0) + P.max(0)) / 2 * mpu
        half = (hi - lo) / 2
        cen = (hi + lo) / 2
        rel = (handle - cen)[:2] / np.maximum(half[:2], 1e-3)
        ax = int(np.argmax(np.abs(rel)))
        f = np.zeros(2)
        f[ax] = np.sign(rel[ax])
        front = tuple(f)
        # a pull bar on the door face: grasp centre so the closed fingertips stop DRAWER_TIP_CLEAR_M in front of the face
        # behind the bar (12-04 Kosmo microwave: centre at the bar centre put the tips 3 cm into the door, the descend
        # pushed the 12.9 kg microwave 3 cm back, the arc then tore at the handle and lifted the microwave)
        Pm = P * mpu
        ext = Pm.max(0) - Pm.min(0)
        face = float((Pm[:, ax] * f[ax]).min())
        from .. import primitives as PRM
        w = float(min(ext[1 - ax], ext[2]))
        bar_c = float(handle[ax] * f[ax])
        # measured closed tip depth (as the drawer knob): with the linkage model (1 cm deeper) the pads held only the
        # outer 1.7 cm of the 2.3 cm bar and it slipped out on the second grip step (12-05 microwave L7, 1 of 3 runs)
        handle[ax] = f[ax] * (face + DRAWER_TIP_CLEAR_M + PRM.tip_depth_measured(w))
        grip_d = float(handle[ax] * f[ax] - bar_c)        # bar centre this far ahead of the gripper centre
    slide = None
    if handle is None:                         # no handle prim (BEHAVIOR-1K fridges): from the first revolute door
        try:
            handle, front = _door_handle(st, root, lo, hi, mpu)
        except Exception:  # noqa: BLE001 - keep the defaults
            pass
    if handle is None:                         # no hinged door: a drawer (BEHAVIOR-1K nightstands / cabinets)
        try:
            handle, front, slide = _drawer_handle(st, mpu)
        except Exception:  # noqa: BLE001 - keep the defaults
            pass
    return lo, hi, handle, front, slide, grip_d


DRAWER_TIP_M = 0.006       # drawer handle: visual points within this of the frontmost point = the handle tip
DRAWER_GRIP_IN_M = 0.010   # no face found: assume the face this far behind the handle tip
DRAWER_TIP_CLEAR_M = 0.006  # closed fingertips this far in front of the drawer face


def _drawer_handle(st, mpu):
    """drawer of the first prismatic joint: front = its opening direction (horizontal, asset frame); handle = the
    frontmost visual points of the drawer link (knob / bar tip), grasp point 1 cm behind the tip; closing = vertical
    unless the handle is a vertical bar. Returns (handle, front, slide) with slide = {joint, travel, closing}."""
    from pxr import Gf, UsdGeom, UsdPhysics
    jt = next((q for q in st.Traverse() if q.IsA(UsdPhysics.PrismaticJoint)), None)
    if jt is None:
        return None, (0.0, -1.0), None
    j = UsdPhysics.PrismaticJoint(jt)
    b0 = st.GetPrimAtPath(j.GetBody0Rel().GetTargets()[0])
    drw = st.GetPrimAtPath(j.GetBody1Rel().GetTargets()[0])
    xc = UsdGeom.XformCache()
    M0 = np.asarray(xc.GetLocalToWorldTransform(b0))
    r0 = j.GetLocalRot0Attr().Get() or Gf.Quatf(1)
    e = Gf.Vec3d(*[1.0 if k == (j.GetAxisAttr().Get() or "X") else 0.0 for k in "XYZ"])
    a_j = np.array(Gf.Rotation(Gf.Quatd(r0)).TransformDir(e))
    ax_w = a_j @ M0[:3, :3]
    ax = int(np.argmax(np.abs(ax_w[:2])))
    f = np.zeros(2)
    f[ax] = np.sign(ax_w[ax])
    P = []
    for q in Usd_range(drw):
        if q.IsA(UsdGeom.Mesh) and "visual" in str(q.GetPath()).lower() and UsdGeom.Mesh(q).GetPointsAttr().Get():
            Mq = np.asarray(xc.GetLocalToWorldTransform(q))
            P.append(np.asarray(UsdGeom.Mesh(q).GetPointsAttr().Get(), float) @ Mq[:3, :3] + Mq[3, :3])
    if not P:
        return None, (0.0, -1.0), None
    P = np.concatenate(P) * mpu
    v = P[:, ax] * f[ax]
    tip = P[v > v.max() - DRAWER_TIP_M]
    h = (tip.min(0) + tip.max(0)) / 2
    ext = tip.max(0) - tip.min(0)
    lat = 1 - ax
    closing = [0.0, 0.0, 1.0]
    if ext[lat] < 1.5 * ext[2]:              # vertical bar or knob: fingers close sideways (as the fridge bar)
        closing = [0.0, 1.0, 0.0] if ax == 0 else [1.0, 0.0, 0.0]
    # drawer face = the frontmost points outside the handle's (lateral, z) box; the handle target is the gripper centre
    # link, whose closed fingertips reach finger_tip_depth(w) further: centre = face + DRAWER_TIP_CLEAR_M + that depth, so
    # the tips stop just in front of the face and the pads close on the protruding knob (12-04 kanola L2: centre 1 cm
    # behind the knob tip put the tips into the face, the open fingers jammed on it and never closed)
    pad = 0.01
    out = (np.abs(P[:, lat] - h[lat]) > ext[lat] / 2 + pad) | (np.abs(P[:, 2] - h[2]) > ext[2] / 2 + pad)
    face = float(v[out].max()) if out.any() else float(v.max()) - DRAWER_GRIP_IN_M
    from .. import primitives as PRM
    w = float(ext[2] if closing[2] else ext[lat])
    # measured closed tip depth (genie hook, rules.G2_TIP_DEPTH_BY_GAP): the linkage model is ~1 cm deeper, which left
    # only ~1.2 cm of the 2.8 cm kanola knob between the pads and the round knob squeezed out (L5 12-04)
    depth = PRM.tip_depth_measured(w)
    h[ax] = f[ax] * (face + DRAWER_TIP_CLEAR_M + depth)
    protrude = float(v.max()) - face
    hi_lim = j.GetUpperLimitAttr().Get()
    travel = float(hi_lim) * mpu if hi_lim is not None else 0.25
    return h, tuple(f), {"joint": jt.GetName(), "travel": travel, "closing": closing,
                         "handle_ext": [round(float(x), 4) for x in ext], "protrude_m": round(protrude, 4)}


def Usd_range(prim):
    from pxr import Usd
    return Usd.PrimRange(prim)


DOOR_HANDLE_PROTRUDE_M = 0.015   # handle bar: door visual points at least this far in front of the door face
DOOR_HANDLE_Z = (0.55, 1.10)   # handle height above the asset bottom (G2 reach band; a 1.6 m fridge door: mid 0.8 m)


def _door_handle(st, root, lo, hi, mpu):
    """front axis = the side the door link sits on (its centre farthest from the body centre, in half extents); handle =
    on the door's outer face at its free edge (far from the hinge), inset 12 % of the door width, at mid door height
    clamped to DOOR_HANDLE_Z"""
    from pxr import Usd, UsdGeom, UsdPhysics
    jt = next((q for q in st.Traverse() if q.IsA(UsdPhysics.RevoluteJoint)), None)
    if jt is None:
        return None, (0.0, -1.0)
    j = UsdPhysics.Joint(jt)
    door = st.GetPrimAtPath(j.GetBody1Rel().GetTargets()[0])
    base = st.GetPrimAtPath(j.GetBody0Rel().GetTargets()[0])
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    r = bc.ComputeWorldBound(door).ComputeAlignedRange()
    dlo, dhi = np.array(r.GetMin()) * mpu, np.array(r.GetMax()) * mpu
    cen, half = (hi + lo) / 2, (hi - lo) / 2
    dc = (dhi + dlo) / 2
    rel = (dc - cen)[:2] / np.maximum(half[:2], 1e-3)
    ax = int(np.argmax(np.abs(rel)))
    f = np.zeros(2)
    f[ax] = np.sign(rel[ax]) or -1.0
    # hinge: the joint frame on the base body, in the asset frame
    xc = UsdGeom.XformCache()
    M = np.asarray(xc.GetLocalToWorldTransform(base))
    hp = (np.asarray(j.GetLocalPos0Attr().Get(), float) @ M[:3, :3] + M[3, :3]) * mpu
    lat = 1 - ax                                   # the other horizontal axis
    # a handle bar on the door: visual points >= 1.5 cm in front of the door face (sub-test T4 12-01: BEHAVIOR dszchb
    # bar at x 0.37-0.38, 0.87-1.11 m up; juwaoh is a flat glass door: nothing to grip, it cannot be opened)
    P = []
    for q in Usd.PrimRange(door):
        if q.IsA(UsdGeom.Mesh) and "visual" in str(q.GetPath()).lower() and UsdGeom.Mesh(q).GetPointsAttr().Get():
            Mq = np.asarray(xc.GetLocalToWorldTransform(q))
            P.append(np.asarray(UsdGeom.Mesh(q).GetPointsAttr().Get(), float) @ Mq[:3, :3] + Mq[3, :3])
    if P:
        P = np.concatenate(P) * mpu
        v = P[:, ax] * f[ax]
        prot = P[v > np.percentile(v, 80) + DOOR_HANDLE_PROTRUDE_M]
        if len(prot) >= 20:
            return (prot.min(0) + prot.max(0)) / 2, tuple(f)
    free = dlo[lat] if abs(hp[lat] - dlo[lat]) > abs(hp[lat] - dhi[lat]) else dhi[lat]
    width = dhi[lat] - dlo[lat]
    h = np.zeros(3)
    h[lat] = free - np.sign(free - hp[lat]) * 0.12 * width
    h[ax] = dhi[ax] if f[ax] > 0 else dlo[ax]
    h[2] = float(np.clip((dlo[2] + dhi[2]) / 2 - lo[2], *DOOR_HANDLE_Z)) + lo[2]
    return h, tuple(f)


# ============================================================================= helpers
def _art_pose(q, f_loc, a, inset: float):
    """(centre, yaw, outward normal) of an articulated object placed at stance `q` with its door face `inset` m back
    from the surface edge - the placement _open_articulated draws, as a function so the pre-filter uses the same one"""
    n = -np.array([math.cos(q["yaw"]), math.sin(q["yaw"])])
    depth = float(abs(np.dot(f_loc, (a.hi - a.lo)[:2])) / 2)
    center = np.asarray(q["edge_xy"]) - n * (depth + inset)
    yaw = math.atan2(n[1], n[0]) - math.atan2(f_loc[1], f_loc[0])
    yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
    return center, yaw, n


def _art_fits(region, center, yaw, a) -> bool:
    """the object's footprint is inside the surface's free region (the test _open_articulated rejects a draw on)"""
    return bool(region.buffer(0.75 * rules.SURFACE_RAY_GRID_M).contains(
        rect_poly(center, yaw, a.lo, a.hi).buffer(0.01)))


def _sector(xy, yaw, r=ZONE_R, ang=ZONE_ANG_DEG):
    from shapely.geometry import Polygon
    a = np.radians(np.linspace(-ang, ang, 25)) + yaw
    outer = [(xy[0] + r[1] * math.cos(t), xy[1] + r[1] * math.sin(t)) for t in a]
    inner = [(xy[0] + r[0] * math.cos(t), xy[1] + r[0] * math.sin(t)) for t in a[::-1]]
    return Polygon(outer + inner)


def _sample_point(rng, region, tries=300):
    from shapely.geometry import Point
    if region is None or region.is_empty:
        return None
    x0, y0, x1, y1 = region.bounds
    for _ in range(tries):
        p = (rng.uniform(x0, x1), rng.uniform(y0, y1))
        if region.contains(Point(p)):
            return p
    return None


def _to_base(stance, xyz, z0=0.0):
    """world target -> base frame (x forward, y left); z0 = height of the base frame above the world origin"""
    x, y, yaw = stance
    d = np.asarray(xyz[:2], float) - [x, y]
    c, s = math.cos(-yaw), math.sin(-yaw)
    return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], float(xyz[2]) - z0])


def _name(aid):
    return "".join(w.capitalize() for w in str(aid).split("_"))


def _target_xyz(tg, plc: Dict[str, Placement], floor: Dict[str, dict], perturb=None, stance=None):
    """world xyz of a target; perturb = (prim, (dx, dy), dyaw_deg) moves one object. A drop into a container goes
    to the point of its inner box (inset 10 cm) nearest to the stance, as the oracle does."""
    if tg.get("obj") is None:
        return np.asarray(tg["xyz"], float)
    if tg.get("kind") == "drop" and stance is not None and "inner_lo" in tg:
        prim = tg["obj"]
        f = plc[prim] if prim in plc else None
        xy = np.asarray(f.xyz[:2] if f else floor[prim]["xy"], float)
        z = float(f.xyz[2] if f else floor[prim].get("z", 0.0))
        yaw = math.radians(f.yaw_deg if f else floor[prim]["yaw_deg"])
        if perturb and perturb[0] == prim:
            xy = xy + np.asarray(perturb[1], float)
            yaw += math.radians(perturb[2])
        lo, hi = np.asarray(tg["inner_lo"]), np.asarray(tg["inner_hi"])
        loc = _rot(-yaw) @ (np.asarray(stance[:2]) - xy)
        q = np.clip(loc, np.minimum(lo[:2] + 0.10, (lo[:2] + hi[:2]) / 2), np.maximum(hi[:2] - 0.10, (lo[:2] + hi[:2]) / 2))
        w = _rot(yaw) @ q + xy
        return np.array([w[0], w[1], z + hi[2] + 0.08])
    prim = tg["obj"]
    if prim in plc:
        p = plc[prim]
        xy, z, yaw = np.asarray(p.xyz[:2], float), float(p.xyz[2]), math.radians(p.yaw_deg)
    else:
        f = floor[prim]
        xy, z, yaw = np.asarray(f["xy"], float), float(f.get("z", 0.0)), math.radians(f["yaw_deg"])
    if perturb and perturb[0] == prim:
        xy = xy + np.asarray(perturb[1], float)
        yaw += math.radians(perturb[2])
    loc = np.asarray(tg.get("local", (0, 0, 0)), float)
    w = _rot(yaw) @ loc[:2] + xy
    return np.array([w[0], w[1], z + loc[2]])


def _approach(tg, plc, floor, stance, perturb=None):
    """approach as kin takes it: "top" / "side", or a base-frame 3-vector (targets store vectors in the object frame)"""
    ap = tg.get("approach", "top")
    if isinstance(ap, str):
        return ap
    v = np.asarray(ap, float)
    prim = tg.get("obj")
    yaw = 0.0
    if prim in plc:
        yaw = math.radians(plc[prim].yaw_deg)
    elif prim in floor:
        yaw = math.radians(floor[prim]["yaw_deg"])
    if perturb and perturb[0] == prim:
        yaw += math.radians(perturb[2])
    xy = _rot(yaw - stance[2]) @ v[:2]
    return [float(xy[0]), float(xy[1]), float(v[2])]


# ============================================================================= samplers
class Sampler:
    def __init__(self, world: World, task: TaskSpec, rng):
        self.w, self.t, self.rng = world, task, rng
        self.b = task.bindings
        self.hints = self.b.get("surface_hints", {})
        self._prims = set()

    def uprim(self, aid) -> str:
        """unique /World/Objects prim for an asset (the same asset placed twice got the same prim before)"""
        base = f"/World/Objects/{_name(aid)}"
        p, k = base, 1
        while p in self._prims:
            k += 1
            p = f"{base}_{k}"
        self._prims.add(p)
        return p

    def surf(self, key):
        return self.w.surface(self.b[key], self.hints)

    def stance(self, s: Surface, need_targets=None, need_area=0.0, removed=(), radius=0.05):
        c = self.w.stances(s)
        if not c:
            raise SampleError(f"no stance at {s.name}")
        if need_area > 0:
            reg = self.w.free_region(s, removed).buffer(-(radius + rules.PLACE_EDGE_MARGIN_M))
            c = [q for q in c if reg.intersection(_sector(q["xy"], q["yaw"], self.w.zone_r, self.w.zone_ang)).area >= need_area]
            if not c:     # told apart from "no stance": 12-05 HRI-3 moved to a table whose sectors were all too small
                raise SampleError(f"no stance at {s.name} with a free placing sector >= {need_area:.3f} m2")
        if need_targets is not None:
            c = [q for q in c if np.min(np.linalg.norm(np.asarray(need_targets)[:, :2] - q["xy"], axis=1)) < 0.85]
            if not c:
                raise SampleError(f"no stance near the targets on {s.name}")
        q = c[int(self.rng.integers(len(c)))]
        return (q["xy"][0], q["xy"][1], q["yaw"])

    def place_objs(self, s: Surface, stance, aids, removed=(), taken=None, prims=None) -> List[Placement]:
        region = self.w.free_region(s, removed)
        zone = _sector(stance[:2], stance[2], self.w.zone_r, self.w.zone_ang)
        out, taken = [], list(taken or [])
        for aid in aids:
            a = self.w.asset(aid)
            r = a.radius
            if self.oriented:
                p, yaw = self._oriented_spot(a, region, zone, stance, taken)
                if p is None:
                    raise SampleError(f"no free spot for {aid} on {s.name} (oriented)")
                z = self.w.plane_z(s, p) - a.lo[2] + 0.002
                prim = prims[len(out)] if prims else self.uprim(aid)
                out.append(Placement(prim, aid, (round(p[0], 4), round(p[1], 4), round(z, 4)), round(yaw, 2), s.name))
                taken.append((p, r))
                continue
            reg = region.buffer(-(r + rules.PLACE_EDGE_MARGIN_M)).intersection(zone)
            for (q, rq) in taken:
                reg = reg.difference(_pt(q).buffer(r + rq + rules.OBJECT_GAP_M))
            p = _sample_point(self.rng, reg)
            if p is None:
                raise SampleError(f"no free spot for {aid} on {s.name}")
            yaw = float(self.rng.uniform(-180, 180))
            z = self.w.plane_z(s, p) - a.lo[2] + 0.002
            prim = prims[len(out)] if prims else self.uprim(aid)
            out.append(Placement(prim, aid, (round(p[0], 4), round(p[1], 4), round(z, 4)), round(yaw, 2), s.name))
            taken.append((p, r))
        return out

    @property
    def oriented(self) -> bool:
        """layout.oriented_place (12-10 sr33): items stand with their short footprint side towards the stance and are
        kept on the table by their rectangle, not their circumscribed circle. The G2 base centre stays >= 0.49 m off
        the edge and its top-down reach ends ~0.70 m ahead (tools/cloth_reachmap.py), so the circle buffer of a 21 x 5 cm
        price tag (r 0.11) left a 0.06 m band and a 47 x 40 cm basket (r 0.31) none"""
        return bool(self.w.cfg.get("oriented_place"))

    def eff_radius(self, a) -> float:
        """edge buffer of an item: half its short side when oriented, else its circumscribed radius"""
        return 0.5 * float(min(a.size[0], a.size[1])) if self.oriented else a.radius

    def oriented_yaw(self, a, stance) -> float:
        """item yaw (deg) with its short footprint axis along the stance heading (+-ORIENT_JITTER_DEG, either way round)"""
        base = math.degrees(stance[2]) + (0.0 if a.size[0] <= a.size[1] else 90.0)
        return float(base + (180.0 if self.rng.random() < 0.5 else 0.0) + self.rng.uniform(-ORIENT_JITTER_DEG, ORIENT_JITTER_DEG))

    def _oriented_spot(self, a, region, zone, stance, taken, tries=60):
        """(xy, yaw) of an oriented item inside region (its rectangle) with its centre in zone, clear of taken"""
        m = rules.PLACE_EDGE_MARGIN_M
        reg = region.buffer(-(self.eff_radius(a) + m)).intersection(zone)
        for (q, rq) in taken:
            reg = reg.difference(_pt(q).buffer(a.radius + rq + rules.OBJECT_GAP_M))
        inner = region.buffer(-m + 1e-6)
        for _ in range(tries):
            p = _sample_point(self.rng, reg)
            if p is None:
                return None, None
            yaw = self.oriented_yaw(a, stance)
            if inner.contains(rect_poly(p, math.radians(yaw), a.lo, a.hi)):
                return p, yaw
        return None, None

    def start_for(self, goal_xy, fp=None, grid=None, cart=None, dist=None):
        """aisle point MIN_NAV+ of geodesic path from goal (or `dist` = (lo, hi) m), facing along the path"""
        g = grid or self.w.grid
        D = self.w.dfield(goal_xy, g)
        lo, hi = dist or (rules.MIN_NAV_DISTANCE_M + 0.2, rules.MIN_NAV_DISTANCE_M + 3.0)
        ii, jj = np.nonzero((D >= lo) & (D <= hi))
        if not len(ii):
            raise SampleError("no aisle point at the minimum nav distance")
        for _ in range(40):
            k = int(self.rng.integers(len(ii)))
            i, j = ii[k], jj[k]
            # heading: towards the neighbour with the smallest distance (downhill)
            best, bd = None, D[i, j]
            for di in (-2, 0, 2):
                for dj in (-2, 0, 2):
                    a, b = i + di, j + dj
                    if 0 <= a < D.shape[0] and 0 <= b < D.shape[1] and D[a, b] < bd:
                        best, bd = (di, dj), D[a, b]
            if best is None:
                continue
            yaw = math.atan2(best[1], best[0]) + math.radians(float(self.rng.uniform(-20, 20)))
            xy = g.to_world((i, j))
            if g.rect_clearance(xy, yaw, fp or self.w.fp) < rules.ROBOT_START_CLEARANCE_M:
                continue
            if cart is not None:
                cxy = np.asarray(xy) + _rot(yaw) @ [cart, 0.0]
                cfp = self._cart_fp()
                if g.rect_clearance(cxy, yaw, cfp) < rules.ROBOT_START_CLEARANCE_M:
                    continue
            return (float(xy[0]), float(xy[1]), yaw)
        raise SampleError("no collision-free start pose")

    def _cart_fp(self):
        a = self.w.asset(self.b.get("cart") or self.b.get("container"))
        f, _ = rect_fp(a.lo, a.hi, "cart")
        return f

    # ---------------------------------------------------------------- templates
    def sample(self) -> Layout:
        from .. import cap_tasks
        if cap_tasks.is_cap(self.t.template):
            return cap_tasks.sample(self)
        fn = getattr(self, "_" + self.t.template, None)
        if fn is None:
            raise SampleError(f"template {self.t.template} not supported by s5")
        return fn()

    def _pick_place(self):
        if self.w.irm_map() is not None and self.t.template in IRM_TEMPLATES:
            return self._pick_place_irm()
        src, dst = self.surf("src" if "src" in self.b else "shelf"), self.surf("dst")
        aid = self.b["obj"]
        a = self.w.asset(aid)
        removed = self.w.scene_prims_of(aid)
        st1 = self.stance(src, need_area=0.005, removed=removed, radius=self.eff_radius(a))
        plc = self.place_objs(src, st1, [aid], removed)
        if self.t.requires_mobile:
            st2 = self.stance(dst, need_area=0.005, removed=removed, radius=a.radius)
        else:
            st2 = st1
        rg = self.eff_radius(a) if (self.oriented and st2 is st1) else a.radius
        region = self.w.free_region(dst, removed).buffer(-(rg + rules.PLACE_EDGE_MARGIN_M)).intersection(_sector(st2[:2], st2[2], self.w.zone_r, self.w.zone_ang))
        if dst.name == src.name:
            region = region.difference(_pt(plc[0].xyz[:2]).buffer(0.30))
        g = _sample_point(self.rng, region)
        if g is None:
            raise SampleError(f"no goal spot on {dst.name}")
        gz = self.w.plane_z(dst, g)
        app = "side" if a.size[2] > 1.4 * max(a.size[:2]) else "top"
        sites = [{"stance": _st(st1), "targets": [{"kind": "grasp", "obj": plc[0].prim, "local": [0, 0, 0], "approach": app}]},
                 {"stance": _st(st2), "targets": [{"kind": "place", "obj": None, "xyz": [g[0], g[1], gz - a.lo[2] + 0.01], "approach": "top"}]}]
        if not self.t.requires_mobile:
            sites = [{"stance": _st(st1), "targets": sites[0]["targets"] + sites[1]["targets"]}]
        start = self.start_for(st1[:2]) if self.t.requires_mobile else st1
        geo = {"goal_polygon": dst.polygon, "goal_top_z": dst.top_z, "goal_xy": [round(g[0], 4), round(g[1], 4)],
               "furniture": [src.polygon] + ([dst.polygon] if dst.name != src.name else [])}
        return self._layout(start, plc, sites, geo, removed=removed, primary=plc[0].xyz[:2])

    _fetch_from_shelf = _pick_place

    def bearing(self, xy) -> tuple:
        """(xy, max deg) for irm.stances(bearing=...): the _irm_pick bearing limit, applied before the IRM ranking"""
        return ((float(xy[0]), float(xy[1])),
                float((self.w.ctx.p.raw.get("layout") or {}).get("irm_bearing_max_deg", IRM_BEARING_MAX_DEG)))

    def face(self, s: "Surface", work=None):
        """face= for irm.stances: the base heads at the work. layout.face_work_max_deg (12-16 hotel: the user wants the
        robot facing what it works on; the IRM alone turned the G2 40-55 deg away, the work at its right side): the
        heading within that of the centre of the task's work points `work` (grasped objects + place targets: facing the
        grasp alone left the place 60 deg off and the carry across the body failed the posture check).
        layout.face_surface_max_deg: squarely at the support s instead. Neither set: None (unchanged)"""
        lay = self.w.ctx.p.raw.get("layout") or {}
        if lay.get("face_work_max_deg") is not None and work:
            c = np.mean(np.asarray([w_[:2] for w_ in work], float), axis=0)
            return ((float(c[0]), float(c[1])), float(lay["face_work_max_deg"]))
        if lay.get("face_surface_max_deg") is not None:
            return (s.polygon, float(lay["face_surface_max_deg"]))
        return None

    def _irm_pick(self, cands, target_xy=None, max_dist=None):
        if target_xy is not None and max_dist is not None:
            cands = [c for c in cands if math.hypot(target_xy[0] - c["stance"][0], target_xy[1] - c["stance"][1]) <= max_dist]
            if not cands:
                raise SampleError(f"no IRM stance within {max_dist:g} m of the target")
        if target_xy is not None:
            def bearing(c):
                x, y, yaw = c["stance"][0], c["stance"][1], c["stance"][2]
                return abs((math.degrees(math.atan2(target_xy[1] - y, target_xy[0] - x)) - yaw + 180.0) % 360.0 - 180.0)
            bmax = float((self.w.ctx.p.raw.get("layout") or {}).get("irm_bearing_max_deg", IRM_BEARING_MAX_DEG))
            cands = [c for c in cands if bearing(c) <= bmax]
            if not cands:
                raise SampleError(f"no IRM stance with the target within {bmax:g} deg of the heading")
        c = cands[int(self.rng.integers(min(IRM_TOP, len(cands))))]
        return c, (c["stance"][0], c["stance"][1], math.radians(c["stance"][2]))

    def _pick_place_irm(self):
        """object first, then IRM stances (see the module doc)"""
        from .. import irm as I, primitives as PR
        w, M = self.w, self.w.irm_map()
        src, dst = self.surf("src" if "src" in self.b else "shelf"), self.surf("dst")
        aid = self.b["obj"]
        a = self.w.asset(aid)
        removed = self.w.scene_prims_of(aid)
        mobile = bool(self.t.requires_mobile)
        q = dict(grid=w.grid, fp=w.fp, k=IRM_TOP, scene=w.scene(), walkable=w.on_main, scene_top=IRM_SCENE_TOP, robust=True)
        reg_src = w.free_region(src, removed).buffer(-(a.radius + rules.PLACE_EDGE_MARGIN_M))
        reg_dst = w.free_region(dst, removed).buffer(-(a.radius + rules.PLACE_EDGE_MARGIN_M))
        if dst.kind == "shelf":
            reg_dst = reg_dst.intersection(self._front_strip(dst, SHELF_FRONT_M))
        st1 = st2 = None
        # onto a shelf layer under another layer: a level hand (a top-grasp hand + wrist does not fit under the layer)
        self._side_fwd = dst.kind == "shelf" and w.headroom(dst) < rules.SHELF_HEADROOM_M
        for _ in range(IRM_SPOT_TRIES):
            p = _sample_point(self.rng, reg_src)
            if p is None:
                raise SampleError(f"no free spot for {aid} on {src.name}")
            yaw = float(self.rng.uniform(-180, 180))
            z = w.plane_z(src, p) - a.lo[2] + 0.002
            tg = I.Target.from_grasp_step(w.grasp_step(aid, (p[0], p[1], z), yaw, side_fwd=self._side_fwd))
            hand_dz = tg.obj["bottom_offset"] + PR.RELEASE_DZ_M + tg.obj["off"][2]      # place: hand above the support
            if mobile:
                c1 = M.stances([tg], bearing=self.bearing(p), face=self.face(src, [p]), **q)
                if not c1:
                    continue
                pick1, st1 = self._irm_pick(c1, p)
                region = reg_dst.difference(_pt(p).buffer(0.30)) if dst.name == src.name else reg_dst
                for _ in range(IRM_SPOT_TRIES):
                    g = _sample_point(self.rng, region)
                    if g is None:
                        raise SampleError(f"no goal spot on {dst.name}")
                    pt = I.Target(xyz=[g[0], g[1], dst.top_z + hand_dz], kind="place", classes_base=[pick1["classes"][0]])
                    c2 = M.stances([pt], dfield=w.dfield(st1[:2], w.grid), bearing=self.bearing(g), face=self.face(dst, [g]), **q)
                    if c2:
                        reach = float((self.w.ctx.p.raw.get("layout") or {}).get("place_reach_max_m", PLACE_REACH_MAX_M))
                        _, st2 = self._irm_pick(c2, g, reach if dst.kind == "shelf" else None)
                        break
                if st2 is not None:
                    break
            else:                                  # one stance for both: the goal near the object
                region = reg_dst.intersection(_pt(p).buffer(0.9))
                if dst.name == src.name:
                    region = region.difference(_pt(p).buffer(0.30))
                g = _sample_point(self.rng, region)
                if g is None:
                    continue
                pt = I.Target(xyz=[g[0], g[1], dst.top_z + hand_dz], kind="place", frames=tg.frames)
                c1 = M.stances([tg, pt], bearing=self.bearing(p), face=self.face(src, [p, g]), **q)
                if c1:
                    _, st1 = self._irm_pick(c1, p)
                    st2 = st1
                    break
        if st1 is None or st2 is None:
            raise SampleError(f"no IRM stance for {aid} on {src.name}")
        if dst.kind == "shelf" and (self.w.ctx.p.raw.get("layout") or {}).get("shelf_close_stance"):
            st2 = self._close_stance(g, st2)
        prim = f"/World/Objects/{_name(aid)}"
        plc = [Placement(prim, aid, (round(p[0], 4), round(p[1], 4), round(z, 4)), round(yaw, 2), src.name)]
        gz = w.plane_z(dst, g)
        app = "side" if a.size[2] > 1.4 * max(a.size[:2]) else "top"
        sites = [{"stance": _st(st1), "targets": [{"kind": "grasp", "obj": prim, "local": [0, 0, 0], "approach": app}]},
                 {"stance": _st(st2), "targets": [{"kind": "place", "obj": None, "xyz": [g[0], g[1], gz - a.lo[2] + 0.01], "approach": "top"}]}]
        if not mobile:
            sites = [{"stance": _st(st1), "targets": sites[0]["targets"] + sites[1]["targets"]}]
        start = self.start_for(st1[:2]) if mobile else st1
        geo = {"goal_polygon": dst.polygon, "goal_top_z": dst.top_z, "goal_xy": [round(g[0], 4), round(g[1], 4)],
               "furniture": [src.polygon] + ([dst.polygon] if dst.name != src.name else [])}
        L = self._layout(start, plc, sites, geo, removed=removed, primary=plc[0].xyz[:2])
        L.params["stance_source"] = "irm"
        return L

    def _close_stance(self, g, st):
        """shelf place (layout.shelf_close_stance): the IRM stance moved along the line towards the goal until the base
        is SHELF_CLOSE_CLEAR_M from the shelf base, heading squarely at the goal. 12-02 sub-test: the IRM stance left
        the G2 front 25 cm from the shelf base and 19 deg skewed; the hand stalled 5 cm short of the shelf edge and the
        item fell. The plan check (IK) still decides whether the goal is reached from there."""
        g = np.asarray(g[:2], float)
        q = np.asarray(st[:2], float)
        d = g - q
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return st
        u = d / n
        yaw = math.atan2(u[1], u[0])
        best = None
        for k in range(0, 40):
            c = q + u * (0.01 * k)
            if self.w.grid.rect_clearance(c, yaw, self.w.fp) < SHELF_CLOSE_CLEAR_M:
                break
            best = c
        if best is None:
            raise SampleError("no clear square stance in front of the shelf goal")
        return (float(best[0]), float(best[1]), yaw)

    def _front_strip(self, s: Surface, depth: float):
        """the part of a surface within `depth` of its aisle-side edges (edges whose outside, 0.45 m out, is main floor)"""
        from shapely.geometry import LineString, Polygon
        poly = Polygon(s.polygon)
        pts = list(s.polygon)
        strips = []
        for a, b in zip(pts, pts[1:] + pts[:1]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dy)
            if L < 1e-6:
                continue
            n = (dy / L, -dx / L)
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if poly.contains(_pt((mid[0] + 0.02 * n[0], mid[1] + 0.02 * n[1]))):
                n = (-n[0], -n[1])
            if self.w.on_main((mid[0] + 0.45 * n[0], mid[1] + 0.45 * n[1])):
                strips.append(LineString([a, b]).buffer(depth))
        if not strips:
            return poly
        from shapely.ops import unary_union
        return unary_union(strips).intersection(poly)

    def _container_on_floor(self, st, side):
        """cart parked beside the stance, long axis pointing away from the robot"""
        a = self.w.asset(self.b.get("container") or self.b.get("cart"))
        cfp, coff = rect_fp(a.lo, a.hi)
        lat = max(self.w.fp.front, self.w.fp.half_width) + PARK_GAP_M + cfp.front
        yaw = st[2] + side * math.pi / 2
        xy = np.asarray(st[:2]) + _rot(st[2]) @ [0.0, side * lat]
        return xy, yaw, a

    def _drop_target(self, a: AssetInfo, prim):
        inner = a.container_inner or {"lo": list(a.lo), "hi": list(a.hi)}
        lo, hi = np.asarray(inner["lo"]), np.asarray(inner["hi"])
        return {"kind": "drop", "obj": prim, "local": [float(lo[0] + 0.12), float((lo[1] + hi[1]) / 2), float(hi[2] + 0.08)],
                "approach": "top", "inner_lo": lo.tolist(), "inner_hi": hi.tolist()}

    def _put_in_container(self):
        src = self.surf("src")
        objs = list(self.b["objs"])
        self.rng.shuffle(objs)
        cid = self.b["container"]
        ca = self.w.asset(cid)
        removed = self.w.scene_prims_of(cid) + sum((self.w.scene_prims_of(o) for o in objs), [])
        rmax = max(self.w.asset(o).radius for o in objs)
        st = self.stance(src, need_area=len(objs) * (2 * rmax + rules.OBJECT_GAP_M) ** 2, removed=removed, radius=rmax)
        cprim = f"/World/Objects/{_name(cid)}"
        floor = {}
        if ca.on_floor:
            side = 1 if self.rng.random() < 0.5 else -1
            cxy, cyaw, _ = self._container_on_floor(st, side)
            floor[cprim] = {"asset_id": cid, "xy": [round(cxy[0], 4), round(cxy[1], 4)], "yaw_deg": round(math.degrees(cyaw), 2),
                            "z": round(self.w.meta.floor_z - ca.lo[2] + rules.FLOOR_SPAWN_CLEAR_M, 4), "lo": ca.lo.tolist(), "hi": ca.hi.tolist()}
            plc = self.place_objs(src, st, objs, removed)
        else:
            plc_c = self.place_objs(src, st, [cid], removed)
            plc_c[0].prim = cprim
            plc = plc_c + self.place_objs(src, st, objs, removed, taken=[(plc_c[0].xyz[:2], ca.radius)])
        tg = [{"kind": "grasp", "obj": p.prim, "local": [0, 0, 0], "approach": "side"} for p in plc if p.asset_id in objs]
        tg.append(self._drop_target(ca, cprim))
        inner = ca.container_inner or {}
        geo = {"basket_lo": inner.get("lo"), "basket_hi": inner.get("hi"), "furniture": [src.polygon]}
        return self._layout(st, plc, [{"stance": _st(st), "targets": tg}], geo, floor=floor, removed=removed,
                            primary=plc[0].xyz[:2])

    def _pour(self):
        """fluid source (jug) + receiver on one surface, one stance (bmkgen/fluid.py, primitives pour). The jug's spout
        (+x of the asset: the handle is its -x side) points to the robot's left (+-POUR_YAW_JITTER), so the right hand
        pinches the handle from the front and pours by rolling the wrist; the receiver stands POUR_DIST_M along the
        spout direction (+- lateral jitter). Targets: grasp jug, drop above the receiver (reach of the pour), place back."""
        src = self.surf("src")
        jid, cid = self.b["obj"], self.b["container"]
        ja, ca = self.w.asset(jid), self.w.asset(cid)
        removed = self.w.scene_prims_of(jid) + self.w.scene_prims_of(cid)
        arm_sign = 1.0 if self.b.get("arm", "right") == "right" else -1.0       # left arm: mirrored (spout to the right)
        region = self.w.free_region(src, removed)
        # round containers (cups, bowls, jugs): the footprint circle is half the larger side, not the bbox diagonal
        # (12-10 LIQ-3: a 19 cm bowl counted 13.3 cm, jug + bowl then needed >= 0.25 m apart, beyond POUR_DIST_M: no
        # layout in 1500 draws); the centre distance range grows with the two radii
        rj, rc = 0.5 * float(max(ja.size[:2])), 0.5 * float(max(ca.size[:2]))
        dmin = max(POUR_DIST_M[0], rj + rc + rules.OBJECT_GAP_M)
        dist = (dmin, dmin + (POUR_DIST_M[1] - POUR_DIST_M[0]))
        found = tray = None
        for _ in range(POUR_STANCE_TRIES):          # the reach sector of one stance is small (11-30: mostly 0.01-0.09 m2)
            st = self.stance(src, need_area=POUR_MIN_AREA_M2, removed=removed, radius=min(rj, rc))
            zone = _sector(st[:2], st[2], self.w.zone_r, self.w.zone_ang)
            reg_j = region.buffer(-(rj + rules.PLACE_EDGE_MARGIN_M)).intersection(zone)
            reg_c = region.buffer(-(rc + rules.PLACE_EDGE_MARGIN_M)).intersection(zone)
            if reg_j.is_empty or reg_c.is_empty:
                continue
            for _ in range(POUR_SPOT_TRIES):
                p = _sample_point(self.rng, reg_j)
                if p is None:
                    break
                yaw = math.degrees(st[2]) + arm_sign * 90.0 + float(self.rng.uniform(-POUR_YAW_JITTER, POUR_YAW_JITTER))
                d = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
                q = np.asarray(p) + d * float(self.rng.uniform(*dist)) + np.array([-d[1], d[0]]) * float(self.rng.uniform(-0.03, 0.03))
                face = self.face(src, [p, q]) if self.w.ctx.p.raw.get("layout", {}).get("face_work_max_deg") is not None else None   # layout.face_work_max_deg: the base heads at the two containers
                if face and abs((math.degrees(math.atan2(face[0][1] - st[1], face[0][0] - st[0]) - st[2]) + 180.0) % 360.0
                                - 180.0) > face[1]:
                    continue
                if reg_c.contains(_pt(q)) and _pt(p).distance(_pt(q)) >= rj + rc + rules.OBJECT_GAP_M:
                    if self.b.get("tray"):
                        tray = self._pour_tray(region, st, p, q, rj, rc)
                        if tray is None:
                            continue
                    found = (st, p, q, yaw)
                    break
            if found:
                break
        if found is None:
            raise SampleError(f"no jug + receiver spots in one stance's reach on {src.name}")
        st, p, q, yaw = found
        jprim, cprim = f"/World/Objects/{_name(jid)}", f"/World/Objects/{_name(cid)}"
        zj = self.w.plane_z(src, p) - ja.lo[2] + 0.002
        zc = self.w.plane_z(src, q) - ca.lo[2] + 0.002
        plc = [Placement(jprim, jid, (round(p[0], 4), round(p[1], 4), round(zj, 4)), round(yaw, 2), src.name),
               Placement(cprim, cid, (round(q[0], 4), round(q[1], 4), round(zc, 4)), round(float(self.rng.uniform(-180, 180)), 2), src.name)]
        tg = [{"kind": "grasp", "obj": jprim, "local": [0, 0, 0], "approach": "side"},
              {"kind": "drop", "obj": cprim, "local": [0.0, 0.0, float(ca.hi[2] + POUR_ABOVE_M)], "approach": "side"},
              {"kind": "place", "obj": None, "xyz": [p[0], p[1], zj + 0.01], "approach": "side"}]
        geo = {"src_polygon": src.polygon, "src_top_z": src.top_z, "furniture": [src.polygon]}
        L = self._layout(st, plc, [{"stance": _st(st), "targets": tg}], geo, removed=removed, primary=plc[0].xyz[:2])
        L.params["targets"] = {"src": [round(p[0], 4), round(p[1], 4), round(self.w.plane_z(src, p), 4)]}    # put the jug back here
        L.params["round_footprint"] = [jprim, cprim]
        if tray is not None:                        # the tray and the spot in it the receiver goes to
            tid, (txy, tyaw, spot) = self.b["tray"], tray
            ta = self.w.asset(tid)
            tprim = f"/World/Objects/{_name(tid)}"
            tz = self.w.plane_z(src, txy) - ta.lo[2] + 0.002
            L.placements.append(Placement(tprim, tid, (round(txy[0], 4), round(txy[1], 4), round(tz, 4)), round(tyaw, 2), src.name))
            inn = ta.container_inner
            base = POUR_TRAY_FOOT * rc                # the receiver's origin: its foot wholly on the tray's floor
            L.params.setdefault("geo", {}).update(
                tray_lo=[round(inn["lo"][0] + base, 4), round(inn["lo"][1] + base, 4), round(inn["lo"][2] - 0.01, 4)],
                tray_hi=[round(inn["hi"][0] - base, 4), round(inn["hi"][1] - base, 4), round(inn["lo"][2] - float(ca.lo[2]) + 0.02, 4)])
            L.params["card_objs"] = dict(L.params.get("card_objs") or {}, tray=tprim)
            L.params["targets"]["tray_local"] = [round(float(v), 4) for v in spot]
        return L

    def _pour_tray(self, region, st, p, q, rj, rc):
        """((x, y), yaw deg, receiver spot in the tray frame) of a tray beside the source p and the receiver q, or None:
        its rectangle on the free surface, clear of both, long or short side to the robot; the spot = a point of its
        floor within the reach zone, towards the robot"""
        ta = self.w.asset(self.b["tray"])
        inn = ta.container_inner
        if not inn:
            raise SampleError(f"{self.b['tray']}: no container_inner (the tray's floor)")
        inside = region.buffer(-0.01)
        h = np.array([math.cos(st[2]), math.sin(st[2])])
        left = np.array([-h[1], h[0]])
        for _ in range(POUR_TRAY_TRIES):
            x, y = float(self.rng.uniform(0.45, 0.95)), float(self.rng.uniform(-0.45, 0.45))
            txy = np.asarray(st[:2]) + h * x + left * y
            tyaw = math.degrees(st[2]) + float(self.rng.choice([0.0, 90.0])) + float(self.rng.uniform(-20, 20))
            rect = rect_poly(txy, math.radians(tyaw), ta.lo, ta.hi)
            if not inside.contains(rect) or rect.distance(_pt(p)) < rj + rules.OBJECT_GAP_M or rect.distance(_pt(q)) < rc + rules.OBJECT_GAP_M:
                continue
            m = rc + 0.005                            # the whole receiver, handle included, over the tray's floor
            lo, hi = np.array(inn["lo"][:2]) + m, np.array(inn["hi"][:2]) - m
            if (hi < lo).any():
                raise SampleError(f"{self.b['tray']}: too small for the receiver")
            R = _rot(math.radians(tyaw))
            spots = [np.array([u, v]) for u in np.linspace(lo[0], hi[0], 5) for v in np.linspace(lo[1], hi[1], 5)]
            dist = lambda s_: float(np.linalg.norm(txy + R @ s_ - np.asarray(st[:2])))
            spots = sorted([s_ for s_ in spots if dist(s_) <= POUR_TRAY_REACH_M], key=dist)
            if spots:
                return (float(txy[0]), float(txy[1])), tyaw, spots[min(len(spots) - 1, int(self.rng.integers(6)))]
        return None

    def _push_then_load(self):
        src = self.surf("src")
        objs = list(self.b["objs"])
        self.rng.shuffle(objs)
        cid = self.b["cart"]
        removed = self.w.scene_prims_of(cid) + sum((self.w.scene_prims_of(o) for o in objs), [])
        rmax = max(self.w.asset(o).radius for o in objs)
        st = self.stance(src, need_area=len(objs) * (2 * rmax + rules.OBJECT_GAP_M) ** 2, removed=removed, radius=rmax)
        side = 1 if self.rng.random() < 0.5 else -1
        pxy, pyaw, ca = self._container_on_floor(st, side)
        cfp, _ = rect_fp(ca.lo, ca.hi)
        if self.w.grid.rect_clearance(pxy, pyaw, cfp) < rules.ROBOT_START_CLEARANCE_M:
            raise SampleError("cart park pose collides")
        hold = self.w.fp.front + CART_GAP_M + cfp.back
        push_end = (float(pxy[0] - hold * math.cos(pyaw)), float(pxy[1] - hold * math.sin(pyaw)), pyaw)
        plc = self.place_objs(src, st, objs, removed)
        # the start is drawn until the card's t=0 judge is clean (cart not already "at the counter"); check_layout
        # re-verifies it, so this only saves sampling attempts
        L, turned = None, []
        for _ in range(12):
            comb = nav.cart_push_footprint(self.w.fp, cfp.front + cfp.back, cfp.half_width, CART_GAP_M)
            start = self.start_for(push_end[:2], fp=comb, cart=hold)
            from .. import genie_task
            # face along the push path (what the cart sweep checks and genie_task._leg_path "push" executes): the
            # start_for heading is 45 deg quantized + 20 deg jitter (12-01 cap cart L1: 49 deg crab, cart hit a booth)
            path, _ = nav.astar(self.w.grid, start[:2], push_end[:2], self.w.nav_radius)
            h = genie_task.push_heading([(float(p[0]), float(p[1])) for p in path]) if path is not None else None
            if h is None:
                continue
            start = (start[0], start[1], h)
            if (self.w.grid.rect_clearance(start[:2], h, comb) < rules.ROBOT_START_CLEARANCE_M or
                    self.w.grid.rect_clearance(np.asarray(start[:2]) + _rot(h) @ [hold, 0.0], h, self._cart_fp())
                    < rules.ROBOT_START_CLEARANCE_M):
                continue
            turn = abs((math.degrees(pyaw - start[2]) + 180.0) % 360.0 - 180.0)
            if turn > rules.CART_PUSH_MAX_TURN_DEG:            # heading change start -> push end (rules: hands slid off)
                turned.append(round(turn))
                continue
            cxy = np.asarray(start[:2]) + _rot(start[2]) @ [hold, 0.0]
            cprim = f"/World/Objects/{_name(cid)}"
            floor = {cprim: {"asset_id": cid, "xy": [round(cxy[0], 4), round(cxy[1], 4)], "yaw_deg": round(math.degrees(start[2]), 2),
                             "z": round(self.w.meta.floor_z - ca.lo[2] + rules.FLOOR_SPAWN_CLEAR_M, 4), "lo": ca.lo.tolist(), "hi": ca.hi.tolist(),
                             "held": True, "hold_m": hold}}
            park = {cprim: {"xy": [round(pxy[0], 4), round(pxy[1], 4)], "yaw_deg": round(math.degrees(pyaw), 2),
                            "z": round(self.w.meta.floor_z - ca.lo[2] + 0.002, 4)}}       # settled height
            tg = [{"kind": "grasp", "obj": p.prim, "local": [0, 0, 0], "approach": "side"} for p in plc]
            d = self._drop_target(ca, cprim)
            d["xyz"] = _target_xyz(d, {}, park, stance=st).tolist()
            d["obj"] = None                           # drop point is in the cart's parked pose, not its start pose
            tg.append(d)
            inner = ca.container_inner or {}
            items = np.mean([p.xyz[:2] for p in plc], axis=0)
            geo = {"basket_lo": inner.get("lo"), "basket_hi": inner.get("hi"), "cart_lo": ca.lo.tolist(), "cart_hi": ca.hi.tolist(),
                   "counter_polygon": src.polygon, "items_xy": [round(items[0], 4), round(items[1], 4)], "furniture": [src.polygon]}
            sites = [{"stance": _st(push_end), "targets": [], "push": True}, {"stance": _st(st), "targets": tg}]
            L = self._layout(start, plc, sites, geo, floor=floor, removed=removed, primary=plc[0].xyz[:2])
            L.params["cart_park"] = park[cprim]
            if judge_t0(self.w, self.t, L)["ok"]:
                break
        if L is None:
            raise SampleError(f"cart push turns more than {rules.CART_PUSH_MAX_TURN_DEG:g} deg from every start ({turned})")
        return L

    def _open_articulated(self):
        aid = self.b["art"]
        a = self.w.asset(aid)
        prims = self.w.scene_prims_of(aid)
        if a.on_floor and not prims and not self.w.cfg.get("art_on_counter"):   # layout.art_on_counter (12-09 mini fridge 0.53 m on the hotel counter)
            return self._open_floor_art(aid, a)
        sup = None
        if prims:
            o = self.w.extra.get("objects", {}).get(prims[0], {})
            sup = o.get("support")
        # its own support (where the scene has it) and every table / counter at 0.6-1.0 m (hand-made L1-L4: booth tables)
        cands = [s for s in self.w.meta.surfaces if s.name == sup or (s.kind in ("counter", "table") and 0.6 <= s.top_z - self.w.meta.floor_z <= 1.0)]
        if self.w.cfg.get("art_support") and not prims:   # layout.art_support: the support it stands on (12-10 sr33 ART-5:
            # a 0.89 m fridge on a 0.6 m table puts its handles at 1.1-1.2 m, no bending; the 0.6-1.0 m band picks higher ones)
            cands = [s for s in self.w.meta.surfaces if s.name == self.w.cfg["art_support"]]
        if not cands:
            raise SampleError(f"no counter for {aid}")
        f_loc = a.front
        in_place = bool(self.w.cfg.get("art_in_place")) and bool(prims)
        if not in_place and self.w.cfg.get("cand_prefilter"):   # layout.cand_prefilter: drop candidates it can never
            fit = self.w.fit_surfaces(a, cands, f_loc, removed=prims)   # stand on, once per task instead of per draw
            if not fit:
                raise SampleError(f"{aid} fits on no candidate surface")
            cands = fit
        if in_place:
            # layout.art_in_place: the scene's own articulated object stays where the scene has it (a scan / 3DGS scene
            # shows it there); the layouts vary the robot stance and start only (SimReady office microwave 12-08)
            o = next(o for o in self.w.meta.objects if o.prim == prims[0])
            P = np.asarray(o.pose, float).reshape(4, 4)                 # column-vector convention, row-major
            center = P[:2, 3].copy()
            yaw = math.atan2(P[1, 0], P[0, 0])
            n = _rot(yaw) @ np.asarray(f_loc[:2], float)
            n = n / (np.linalg.norm(n) or 1.0)                          # outward normal of the door face
            s = next((x for x in self.w.meta.surfaces if x.name == sup), None) or cands[0]
        else:
            s = cands[int(self.rng.integers(len(cands)))]
            c = self.w.stances(s)
            if not c:
                raise SampleError(f"no stance at {s.name}")
            # layout.fit_retries: redraw just the stance and the inset while the object hangs off the surface, instead
            # of throwing the draw away (Sceniris resamples only the instances whose placement failed, not the batch)
            reg_fit = self.w.free_region(s, prims)
            center = yaw = n = None
            for _ in range(1 + max(0, int(self.w.cfg.get("fit_retries") or 0))):
                q = c[int(self.rng.integers(len(c)))]
                inset = float(self.rng.uniform(*ART_INSET_M))
                center, yaw, n = _art_pose(q, f_loc, a, inset)
                if _art_fits(reg_fit, center, yaw, a):
                    break
            else:
                raise SampleError(f"{aid} does not fit on {s.name}")
        # handle side: lateral sign of the handle in the world
        h = a.handle if a.handle is not None else np.array([0.4 * a.hi[0], a.lo[1], 0.0])
        hw = _rot(yaw) @ h[:2]
        lat_dir = np.array([-n[1], n[0]])
        hs = 1.0 if np.dot(hw, lat_dir) > 0 else -1.0
        st = None
        yaw_r = math.atan2(-n[1], -n[0])
        fwd, left = -n, np.array([-math.sin(yaw_r), math.cos(yaw_r)])
        h_w = center + hw
        z = float(P[2, 3]) if in_place else self.w.plane_z(s, center) - a.lo[2] + 0.002
        prim = prims[0] if prims else f"/World/Objects/{_name(aid)}"
        plc = [Placement(prim, aid, (round(center[0], 4), round(center[1], 4), round(z, 4)), round(math.degrees(yaw), 2), s.name)]
        tg = [{"kind": "handle", "obj": prim, "local": [float(v) for v in h], "approach": [float(-f_loc[0]), float(-f_loc[1]), 0.0],
               **({"grip_d": round(a.grip_d, 4)} if a.grip_d else {})}]
        geo = {"front": [round(n[0], 4), round(n[1], 4)], "furniture": [s.polygon]}

        def make(st_):
            start_ = self.start_for(st_[:2]) if self.t.requires_mobile else st_     # mobile: drive to the stance first
            L_ = self._layout(start_, plc, [{"stance": _st(st_), "targets": tg}], geo, removed=prims, primary=center)
            L_.params["door"] = {"joint": self.b.get("joint"), "hinge_side": -hs, "front_local": list(map(float, f_loc))}
            return L_

        card = None
        if self.w.cfg.get("hinge_card") and self.w.cfg.get("plan_check") and self.w.rc is not None:
            # layout.hinge_card: the handle offset in the base frame comes from the asset's hinge card
            # (bmkgen/hinge_card.py, scene-free door block feasibility on a grid, built once per asset / height)
            from .. import hinge_card as HC

            def make_card_layout(st_):
                L_ = self._layout(st_, plc, [{"stance": _st(st_), "targets": tg}], geo, removed=prims, primary=center)
                L_.params["door"] = {"joint": self.b.get("joint"), "hinge_side": -hs, "front_local": list(map(float, f_loc))}
                return L_
            z_rel = float(z + (h[2] if len(h) > 2 else 0.0) - self.w.meta.floor_z)
            key = HC.card_key(self.w, aid, str(self.b.get("joint")), z_rel, float(self.w.cfg.get("open_deg") or 70.0))
            card = self.w.hinge_cards().get(key, lambda: HC.build_card(self.w, self.t, make_card_layout, h_w, fwd, left, yaw_r))
            if not card.get("ok"):
                self.w.hinge_cards().stats["empty"] += 1
                raise SampleError(f"hinge card: no feasible handle cell for {aid} {card.get('kinds')}")
        if card is not None:
            self.w.hinge_cards().stats["draws"] += 1
            for _ in range(12):
                xb, yb = HC.draw(card, self.rng)
                sxy = h_w - fwd * xb - left * yb
                if self.w.grid.rect_clearance(sxy, yaw_r, self.w.fp) >= rules.ROBOT_START_CLEARANCE_M:
                    st = (float(sxy[0]), float(sxy[1]), yaw_r)
                    break
        elif self.w.cfg.get("door_handle_window", True) and hs > 0:
            # handle right of the hinge (as seen by the robot): the right arm's door window of the floor fridges (sub-test
            # T1b 12-01). The centre-distance rule put the handle at base y -0.11: the 70 deg arc then crossed the body
            # (hand at base x 0.38, y +0.11), the arm lagged 0.56 rad, slid up the bar and dragged the microwave (12-04 L0/L2)
            wx = self.w.cfg.get("door_handle_x") or FLOOR_ART_HANDLE_X
            wy = self.w.cfg.get("door_handle_y") or FLOOR_ART_HANDLE_Y
            for _ in range(12):
                xb, yb = float(self.rng.uniform(*wx)), float(self.rng.uniform(*wy))
                sxy = h_w - fwd * xb - left * yb
                if self.w.grid.rect_clearance(sxy, yaw_r, self.w.fp) >= rules.ROBOT_START_CLEARANCE_M:
                    st = (float(sxy[0]), float(sxy[1]), yaw_r)
                    break
        else:
            for d in self.rng.permutation(np.linspace(MW_STANCE_M[0], MW_STANCE_M[1], 7)):
                shift = float(self.rng.uniform(*MW_HANDLE_SHIFT_M))
                sxy = center + n * d + lat_dir * hs * shift
                if self.w.grid.rect_clearance(sxy, yaw_r, self.w.fp) >= rules.ROBOT_START_CLEARANCE_M:
                    st = (float(sxy[0]), float(sxy[1]), yaw_r)
                    break
        if st is None:
            raise SampleError(f"no stance in front of {aid}")
        region = self.w.free_region(s, prims)
        # tolerance: the free polygon is a union of ray cells, an edge not along x / y is a staircase up to one cell inside
        # the real edge (SimReady office counter at 13.5 deg 12-08: 9 of 77 placements fitted with 1e-6)
        if not in_place and not region.buffer(0.75 * rules.SURFACE_RAY_GRID_M).contains(rect_poly(center, yaw, a.lo, a.hi).buffer(0.01)):
            raise SampleError(f"{aid} does not fit on {s.name}")
        return make(st)

    def _open_floor_art(self, aid, a):
        """a floor-standing articulated object (fridge, display fridge): on free floor with its back near a wall, the
        door swing (door width in front) and a robot stance in front of it free; added as a floor object (nav
        obstacle). The stance rule is the microwave's, measured from the front face instead of the centre."""
        f_loc = a.front
        fp, c_off = rect_fp(a.lo, a.hi, aid)
        ax = int(np.argmax(np.abs(f_loc)))
        depth = float((a.hi - a.lo)[ax])
        width = float((a.hi - a.lo)[1 - ax])
        free_ij = np.argwhere(self.w.grid.free)
        if not len(free_ij):
            raise SampleError("no free floor")
        best = []
        for _ in range(FLOOR_ART_DRAWS):
            cxy = np.asarray(self.w.grid.to_world(free_ij[int(self.rng.integers(len(free_ij)))]), float)
            n_ang = float(self.rng.integers(8)) * math.pi / 4
            n = np.array([math.cos(n_ang), math.sin(n_ang)])          # outward door normal (world)
            yaw = (n_ang - math.atan2(f_loc[1], f_loc[0]) + math.pi) % (2 * math.pi) - math.pi
            if self.w.grid.rect_clearance(cxy, yaw, fp) < FLOOR_ART_CLEAR_M:
                continue
            sw = nav.Footprint("swing", width / 2, width / 2, width / 2)        # door swing square in front
            if self.w.grid.rect_clearance(cxy + n * (depth / 2 + width / 2 + 0.02), n_ang, sw) < 0.0:
                continue
            back = self.w.grid.rect_clearance(cxy - n * FLOOR_ART_BACK_PROBE_M, yaw, fp)   # small = wall behind
            best.append((back, cxy, n, yaw))
        if not best:
            raise SampleError(f"no floor spot for {aid}")
        best.sort(key=lambda b: b[0])
        back, center, n, yaw = best[int(self.rng.integers(min(5, len(best))))]
        h = a.handle if a.handle is not None else np.array([0.4 * a.hi[0], a.lo[1], 0.0])
        org = center - _rot(yaw) @ c_off                                 # asset origin (the floor dict stores it)
        hw = _rot(yaw) @ h[:2]
        lat_dir = np.array([-n[1], n[0]])
        hs = 1.0 if np.dot(hw + org - center, lat_dir) > 0 else -1.0
        # stance from the handle: the handle in the robot base frame inside FLOOR_ART_HANDLE_X/Y (the right arm's door
        # window, sub-test T1b 12-01: x 0.66-0.76, y -0.23..-0.33 planned grasp + 70 deg arc + retreat; the microwave
        # rule put a left-side fridge handle at y +0.17 = out of reach)
        st = None
        yaw_r = math.atan2(-n[1], -n[0])
        fwd, left = -n, np.array([-math.sin(yaw_r), math.cos(yaw_r)])
        h_w = org + hw
        wx, wy = (DRAWER_HANDLE_X, DRAWER_HANDLE_Y) if a.slide else (FLOOR_ART_HANDLE_X, FLOOR_ART_HANDLE_Y)
        for _ in range(12):
            xb, yb = float(self.rng.uniform(*wx)), float(self.rng.uniform(*wy))
            sxy = h_w - fwd * xb - left * yb
            if self.w.grid.rect_clearance(sxy, yaw_r, self.w.fp) >= rules.ROBOT_START_CLEARANCE_M:
                st = (float(sxy[0]), float(sxy[1]), yaw_r)
                break
        if st is None:
            raise SampleError(f"no stance in front of {aid}")
        prim = f"/World/Objects/{_name(aid)}"
        floor = {prim: {"asset_id": aid, "xy": [round(org[0], 4), round(org[1], 4)], "yaw_deg": round(math.degrees(yaw), 2),
                        "z": round(self.w.meta.floor_z - a.lo[2] + 0.002, 4), "lo": a.lo.tolist(), "hi": a.hi.tolist(),
                        "fixed": True}}
        lat_loc = [0.0, 1.0, 0.0] if ax == 0 else [1.0, 0.0, 0.0]        # vertical door bar: fingers close sideways
        if a.slide:
            lat_loc = list(map(float, a.slide["closing"]))
        tg = [{"kind": "handle", "obj": prim, "local": [float(v) for v in h], "approach": [float(-f_loc[0]), float(-f_loc[1]), 0.0],
               "closing": lat_loc}]
        geo = {"front": [round(n[0], 4), round(n[1], 4)], "furniture": [], "back_clearance_m": round(float(back), 3)}
        start = st
        if self.t.requires_mobile:
            start = self.start_for(st[:2])
        L = self._layout(start, [], [{"stance": _st(st), "targets": tg}], geo, floor=floor, primary=center)
        L.params["door"] = {"joint": self.b.get("joint"), "hinge_side": -hs, "front_local": list(map(float, f_loc))}
        if a.slide:
            L.params["door"].update(kind="prismatic", travel=a.slide["travel"])
            L.params["open_m"] = round(min(DRAWER_PULL_M, 0.85 * a.slide["travel"]), 3)
        return L

    def _open_then_pick(self):
        L = self._open_articulated()
        a = self.w.asset(self.b["art"])
        oa = self.w.asset(self.b["obj"])
        mw = L.placements[0]
        inner_z = a.lo[2] + 0.04 - oa.lo[2]
        p_in = _rot(math.radians(mw.yaw_deg)) @ [(a.lo[0] + a.hi[0]) / 2 * 0.5, (a.lo[1] + a.hi[1]) / 2] + mw.xyz[:2]
        pin = Placement(f"/World/Objects/{_name(oa.id)}", oa.id, (round(p_in[0], 4), round(p_in[1], 4), round(mw.xyz[2] + inner_z, 4)),
                        0.0, mw.prim)
        L.placements.append(pin)
        L.params["sites"][0]["targets"].append({"kind": "grasp", "obj": pin.prim, "local": [0, 0, 0], "approach": [float(-a.front[0]), float(-a.front[1]), 0.0]})
        dst = self.surf("dst")
        st2 = self.stance(dst)
        g = _sample_point(self.rng, self.w.free_region(dst).buffer(-(oa.radius + rules.PLACE_EDGE_MARGIN_M)).intersection(_sector(st2[:2], st2[2], self.w.zone_r, self.w.zone_ang)))
        if g is None:
            raise SampleError(f"no goal spot on {dst.name}")
        L.params["sites"].append({"stance": _st(st2), "targets": [{"kind": "place", "obj": None,
                                                                    "xyz": [g[0], g[1], self.w.plane_z(dst, g) - oa.lo[2] + 0.01], "approach": "top"}]})
        L.params["geo"].update(goal_polygon=dst.polygon, goal_top_z=dst.top_z, goal_xy=[round(g[0], 4), round(g[1], 4)])
        st0 = L.params["sites"][0]["stance"]
        if self.t.requires_mobile:
            s = self.start_for(st0[:2])
            L.robot_xy, L.robot_yaw_deg = (round(s[0], 4), round(s[1], 4)), round(math.degrees(s[2]), 2)
        return L

    def _layout(self, start, plc, sites, geo, floor=None, removed=(), primary=None) -> Layout:
        st0 = sites[0]["stance"]
        return Layout(task_id=self.t.task_id, name="", robot_xy=(round(start[0], 4), round(start[1], 4)),
                      robot_yaw_deg=round(math.degrees(start[2]), 2), placements=plc,
                      stance_xy=(st0[0], st0[1]), stance_yaw_deg=st0[2],
                      params={"geo": geo, "sites": sites, "floor_objects": floor or {}, "moved_scene_objects": list(removed),
                              "primary_xy": [float(primary[0]), float(primary[1])] if primary is not None else None,
                              "robot_footprint": [self.w.fp.front, self.w.fp.back, self.w.fp.half_width],
                              "nav_radius": self.w.nav_radius, "requires_mobile": self.t.requires_mobile,
                              "shelf_grasp": self._shelf_grasps(plc), **self._shelf_place(plc, geo)})

    def _shelf_place(self, plc, geo) -> dict:
        """place onto a shelf layer under another layer: side_fwd (prims grasped level along the base +x) and
        place_shelf (World.shelf_info of the goal spot) for the planner"""
        if not getattr(self, "_side_fwd", False) or not geo.get("goal_xy"):
            return {}
        info = self.w.shelf_info(tuple(geo["goal_xy"]), float(geo.get("goal_top_z", 0.0)))
        aid = self.b.get("obj")
        prims = [p.prim for p in plc if p.asset_id == aid][:1]
        return {"side_fwd": prims, **({"place_shelf": info} if info else {})}

    def _shelf_grasps(self, plc) -> dict:
        """prim -> World.shelf_info of the placements resting on a shelf layer under another layer (planner: shelf
        front grasp, primitives._grasp_candidates)"""
        out = {}
        for p in plc:
            try:
                sh = self.w.grasp_step(p.asset_id, p.xyz, p.yaw_deg).get("shelf")
            except Exception:  # noqa: BLE001 - assets without metadata (floor objects): no shelf grasp
                sh = None
            if sh is not None:
                out[p.prim] = sh
        return out


class SampleError(Exception):
    pass


def _st(st):
    return [round(float(st[0]), 4), round(float(st[1]), 4), round(math.degrees(st[2]), 2)]


def _pt(xy):
    from shapely.geometry import Point
    return Point(float(xy[0]), float(xy[1]))


# ============================================================================= checks
def _irm_reach(w: World, tg, plc, floor, st, p, perturb, gcls) -> Optional[dict]:
    """IRM lookup of a grasp (object frames from the asset's grasps, perturbed pose) or a place (the hand classes
    the grasp reached, hand height from the grasp offset); None = not an IRM target (card model instead)"""
    from .. import irm as I, primitives as PR
    M = w.irm_map()
    arm = (w.plan_arms or [None])[0]
    stance = [st[0], st[1], math.degrees(st[2])]
    if tg.get("kind") == "grasp":
        prim = tg.get("obj")
        if prim not in plc:
            return None
        pl = plc[prim]
        yaw = pl.yaw_deg + (perturb[2] if perturb and perturb[0] == prim else 0.0)
        side = prim in ((gcls or {}).get("side_fwd") or [])        # level grasp for a shelf place (as the sampler)
        gst = w.grasp_step(pl.asset_id, p, yaw, side_fwd=side)
        lie = ((gcls or {}).get("lie") or {}).get(prim)
        if lie is not None:                                        # lying on its side (upright template)
            gst["lie"] = lie
        sh = ((gcls or {}).get("shelf") or {}).get(prim)
        if sh is not None and "shelf" not in gst:                  # inside an appliance (cooler_pick): the sampler shelf grasp
            gst["shelf"] = sh
        t = I.Target.from_grasp_step(gst)
        cls = M.target_classes(t, stance)
        if gcls is not None and perturb is None and cls and prim in (gcls.get("turn") or []):
            # turned upright in the hand on the lift (cart_to_surface bind.lie): the place has the level hand along
            # the base +x of the side_fwd shelf place
            gl = w.grasp_step(pl.asset_id, p, yaw)
            gl.pop("shelf", None)
            gl["side_fwd"] = True
            tl = I.Target.from_grasp_step(gl)
            gcls.update(classes=sorted(set(gcls.get("classes", [])) | set(tl.classes_base or [])),
                        hand_dz=tl.obj["bottom_offset"] + PR.RELEASE_DZ_M + tl.obj["off"][2], lo_z=float(w.asset(pl.asset_id).lo[2]))
        elif gcls is not None and perturb is None:
            gcls.update(classes=sorted(set(gcls.get("classes", [])) | set(cls)),
                        hand_dz=t.obj["bottom_offset"] + PR.RELEASE_DZ_M + t.obj["off"][2], lo_z=float(w.asset(pl.asset_id).lo[2]))
        return {"ok": bool(cls), "arm": arm, "model": "irm", "classes": cls}
    if tg.get("kind") == "place" and tg.get("obj") is None and gcls is not None:
        if not gcls.get("classes"):
            return {"ok": False, "arm": arm, "model": "irm", "classes": []}
        z = p[2] + gcls["lo_z"] - 0.01 + gcls["hand_dz"]          # target xyz = object origin 1 cm above the support
        t = I.Target(xyz=[p[0], p[1], z], kind="place", classes_base=gcls["classes"])
        cls = M.target_classes(t, stance)
        return {"ok": bool(cls), "arm": arm, "model": "irm", "classes": cls}
    return None


def _reach_tg(w: World, tg, plc, floor, st, p, perturb, margin, gcls=None) -> dict:
    """reach of one layout target (cheap prefilter; the plan check decides): the card model (waist searched), but
    only with the arm(s) the planner uses (rc["arm"]; primitives.build_plan / expand always plan with it) and, for
    object grasps, the planner's approach (top grasp when the asset's first grasp is top).
    Pinning the waist here (kin.reachable(..., fixed=body)) was too strict as a prefilter: with REACH_MARGIN_M and the
    robust perturbations it rejected ~95 % of the samples on kosmo_teahouse, most of which expand can plan.
    With the IRM (World.irm_map) grasp and place targets use its lookup (pinned waist, hand classes; gcls carries
    the grasp's classes to the place)."""
    if w.irm_map() is not None:
        r = _irm_reach(w, tg, plc, floor, st, p, perturb, gcls)
        if r is not None:
            return r
    ap = _approach(tg, plc, floor, st, perturb)
    if w.body_fixed is not None and tg.get("kind") == "grasp":
        prim = tg.get("obj")
        aid = plc[prim].asset_id if prim in plc else (floor.get(prim) or {}).get("asset_id")
        ap = w.grasp_approach(aid) or ap
    return reach(w.card, _to_base(st, p, w.base_z), ap, margin, arms=w.plan_arms)


def _mode_prior(acc: List[Layout], min_acc: int = 3, share: float = 0.75) -> Optional[dict]:
    """layout.plan_mode_prior: {"n": accepted layouts, "sites": {site key: [[yaw mode, wide], ...] most common first},
    "confident": >= min_acc layouts and each site's top profile >= share of them} from the yaw profile each accepted
    layout's legs ended with (a site never re-planned kept the default profile)"""
    if not acc:
        return None
    from .. import genie_task
    default = (genie_task.YAW_MODES[0], False)
    cnt: Dict[str, Dict[tuple, int]] = {}
    for L in acc:
        dd = (((L.checks or {}).get("plan") or {}).get("detail") or {})
        last = {}
        for x in dd.get("replans") or []:
            for k in x.get("sites") or []:
                if k is not None and x.get("to"):
                    last[k] = tuple(x["to"])
        for k, to in last.items():
            cnt.setdefault(k, {})[to] = cnt.setdefault(k, {}).get(to, 0) + 1
    sites, top = {}, 1.0
    for k, c in cnt.items():
        c[default] = c.get(default, 0) + len(acc) - sum(c.values())
        sites[k] = [list(m) for m, n in sorted(c.items(), key=lambda x: -x[1]) if n > 0]
        top = min(top, max(c.values()) / len(acc))
    return {"n": len(acc), "sites": sites, "confident": len(acc) >= min_acc and top >= share}


def plan_check(w: World, task: TaskSpec, L: Layout, prior: Optional[dict] = None) -> dict:
    """reference-solution feasibility: primitives.build_plan on the layout (needs L.checks.nav legs), then the host
    replica of primitives.expand (reach_check.HostPlanner). detail.kind: "ik" (layout problem), "build" /
    "unsupported" (template / planner limitation the layout cannot fix), "crash"."""
    if getattr(w, "plan_model", "g2") != "g2" and w._plugin() is not None:
        r = w._plugin().s5_plan_check(w, task, L)       # robot plugin plan check (RobotPlugin.s5_plan_check)
        if r is not None:
            return r
    from .. import genie_task, reach_check
    legs = ((L.checks.get("nav") or {}).get("detail") or {}).get("legs") or []
    keys = genie_task.layout_nav(task, L).get("site_keys") or []
    leg_of = {k: next((g for g in legs if g.get("to") == i + 1), None) for i, k in enumerate(keys)}
    opts = [(m, False) for m in genie_task.YAW_MODES] + [(m, True) for m in genie_task.YAW_MODES]
    tried, replans, secs = {}, [], []
    started = []                          # legs the prior started on a non-default profile (recorded as a replan at 0)
    import time as _time
    last = min(rules.DRIVE_REPLAN_MAX, int(w.cfg.get("plan_attempts_max") or PLAN_ATTEMPTS_MAX) - 1)
    order_of = {}                         # site key -> yaw profiles in try order (plan_mode_prior: accepted first)
    if prior and prior.get("confident"):
        last = min(last, max(1, int(w.cfg.get("plan_prior_attempts") or 2)) - 1)
    if prior:
        for k, ms in (prior.get("sites") or {}).items():
            first = [tuple(m) for m in ms if tuple(m) in opts]
            order_of[k] = first + [o for o in opts if o not in first]
            g = leg_of.get(k)
            if first and first[0] != opts[0] and g is not None and g.get("length"):
                if first[0][1] and not ("path_wide" in g and _wide_path(w, L, [g])):
                    continue
                g["yaw_mode"] = first[0][0]
                started.append({"sites": [k], "kind": "prior", "to": list(first[0]), "error": ""})
                if first[0][1]:
                    g.setdefault("path_grid", g["path"])
                    g["path"], g["length"] = g["path_wide"], g["length_wide"]
    carry_max = int(w.cfg.get("plan_carry_replans_max", PLAN_CARRY_REPLANS_MAX))
    for attempt in range(last + 1):
        t_a = _time.time()
        plan = reach_check.build_plans(task, {"L": L}, w.meta, w.metas(), w.rc)["L"]
        r = reach_check.host_check(w.card, plan, w.planner())
        secs.append(round(_time.time() - t_a, 2))
        if r["ok"]:
            r = _floor_drive_check(w, L, plan) or r
        if r["ok"] or r.get("kind") not in ("drive", "carry") or attempt == last:
            break
        if r.get("kind") == "carry" and sum(1 for x in replans if x["kind"] == "carry") >= carry_max:
            break
        # re-plan the leg(s) the sweep failed on: next yaw profile, then the same profiles on a wider A* path
        sites = [r.get("site")] if r.get("kind") == "drive" else (r.get("sites") or [])
        lg = [leg_of.get(k) for k in sites if leg_of.get(k) is not None and leg_of[k].get("length")]
        if not lg:
            break
        order = order_of.get(sites[0]) or opts
        k = tried.get(id(lg[0]), 0) + 1
        while k < len(order) and order[k][1] and not _wide_path(w, L, lg):
            k += 1
        if k >= len(order):
            break
        tried[id(lg[0])] = k
        for g in lg:
            g["yaw_mode"], wide = order[k]
            if wide and "path_wide" in g:
                g.setdefault("path_grid", g["path"])
                g["path"], g["length"] = g["path_wide"], g["length_wide"]
        replans.append({"sites": sites, "kind": r["kind"], "to": list(order[k]), "error": r.get("error", "")[:160]})
    replans = started + replans
    kind = r.get("kind", "") if not r["ok"] else ""
    unsupported = kind in ("build", "unsupported")
    ok = r["ok"] or (unsupported and not w.cfg.get("reject_unsupported"))
    if legs:
        nd = L.checks["nav"]["detail"]
        nd["first_leg_m"] = legs[0]["length"] if legs[0].get("length") is not None else nd.get("first_leg_m")
        if L.params.get("nav_any_leg"):  # carry_nav: the carry leg is the navigation (as check_layout)
            nd["first_leg_m"] = max([g.get("length") or 0.0 for g in legs] or [0.0])
        if ok and task.requires_mobile and (nd["first_leg_m"] or 0.0) < rules.MIN_NAV_DISTANCE_M:
            ok, kind = False, "drive"
    return {"ok": bool(ok), "detail": {"model": "host_expand", "plannable": bool(r["ok"]), "kind": kind,
                                       "unsupported": unsupported, "error": r.get("error", "")[:1600],
                                       "drives": r.get("drives") or [], "replans": replans, "secs": secs,
                                       "prior": bool(prior)}}


def _floor_drive_check(w: World, L: Layout, plan: dict):
    """base box swept along every navigate step (primitives.drive_poses) vs the layout's floor objects (not the held
    cart): >= rules.FLOOR_OBJ_DRIVE_CLEAR_M. The arm-aware sweep (reach_check.HostPlanner.drive_check) only sees the
    static scene cloud, so a path past a floor obstacle could scrape it (12-05 nine_nav nav_avoid L0: the base stopped
    against a carton 10 cm short of a waypoint) -> failure dict (kind drive, replanned like a scene hit) or None"""
    from shapely.geometry import Polygon
    from .. import primitives as PR
    polys = []
    for prim, f in (L.params.get("floor_objects") or {}).items():
        if f.get("held"):
            continue
        cfp, off = rect_fp(f["lo"], f["hi"])
        yaw = math.radians(f["yaw_deg"])
        polys.append((prim, Polygon(cfp.corners(np.asarray(f["xy"]) + _rot(yaw) @ off, yaw))))
    if not polys:
        return None
    for s in plan.get("steps") or []:
        if s.get("op") != "navigate" or not s.get("path"):
            continue
        for p in PR.drive_poses(list(s["path"][0]), [s], start=True):
            rb = Polygon(w.fp.corners(p[:2], math.radians(p[2])))
            for prim, q in polys:
                d = rb.distance(q)
                if d < rules.FLOOR_OBJ_DRIVE_CLEAR_M:
                    return {"ok": False, "kind": "drive", "site": s.get("site"),
                            "error": f"drive to {s.get('site')}: base {d:.3f} m from floor object {prim} < "
                                     f"{rules.FLOOR_OBJ_DRIVE_CLEAR_M} at base {[round(v, 2) for v in p]}"}
    return None


def _wide_path(w: World, L: Layout, lg) -> bool:
    """A* with nav radius + DRIVE_WIDE_PATH_EXTRA_M for the legs lg (stored as path_wide / length_wide)"""
    ok = True
    for g in lg:
        if "path_wide" in g:
            continue
        if g.get("path_wide_failed"):
            ok = False
            continue
        pts = [(L.robot_xy[0], L.robot_xy[1])] + [tuple(s["stance"][:2]) for s in L.params.get("sites", [])]
        a, b = pts[g["from"]], pts[g["to"]]
        path, length = nav.astar(_obstacle_grid(w, L), a, b, w.nav_radius + rules.DRIVE_WIDE_PATH_EXTRA_M)
        if path is None:
            g["path_wide_failed"] = True
            ok = False
            continue
        g["path_wide"] = [[round(x, 3), round(y, 3)] for x, y in path[:: max(1, len(path) // 40)]] + \
            [[round(path[-1][0], 3), round(path[-1][1], 3)]]
        g["length_wide"] = round(length, 3)
    return ok


def _obstacle_grid(w: World, L: Layout):
    """nav grid with the layout's floor objects (not the held cart) as obstacles"""
    rects = []
    for prim, f in (L.params.get("floor_objects") or {}).items():
        if f.get("held"):
            continue
        cfp, off = rect_fp(f["lo"], f["hi"])
        cxy = np.asarray(f["xy"]) + _rot(math.radians(f["yaw_deg"])) @ off
        rects.append(cfp.corners(cxy, math.radians(f["yaw_deg"])))
    return w.grid.with_obstacles(rects) if rects else w.grid


_LEAF_WARNED = set()


def _leaf_none(why: str):
    """the open leaf could not be built: say so once. A silent [] here is a nav grid that thinks the door is shut,
    which is exactly the bug this function exists to fix (12-13)."""
    if why not in _LEAF_WARNED:
        _LEAF_WARNED.add(why)
        print(f"[s5] open leaf NOT added to the nav grid: {why}")
    return []


OPEN_LEAF_MARGIN_M = 0.04      # padding on the swept leaf before the base is allowed near it


def _open_leaf_quads(w: World, L: Layout, n: int = 8):
    """The floor wedge the leaf sweeps while the door is open, as quads for NavGrid.with_obstacles.

    why: the nav grid carries the appliance's CLOSED footprint, so the drive from the loading stance to the
    shutting stance was planned straight through the open door. 12-13 L2: arm_home took the leaf from 44 to 76
    deg and this drive took it from 76 to its 106 deg stop, after which the close sweep had nothing to push.
    """
    P = L.params
    d = P.get("door") or {}
    if not d.get("full"):
        return _leaf_none("params.door.full is not set")
    tgh = next((t for s in (P.get("sites") or []) for t in (s.get("targets") or []) if t.get("kind") == "handle"), None)
    if not tgh or not tgh.get("obj") or not tgh.get("approach"):
        return _leaf_none(f"no handle target with obj+approach ({tgh})")
    pl = next((q for q in L.placements if q.prim == tgh["obj"]), None)
    if pl is None:
        return _leaf_none(f"no placement for {tgh['obj']} ({[q.prim for q in L.placements]})")
    a = None
    for get in (lambda: w.assets[pl.asset_id], lambda: w.asset(pl.asset_id)):
        try:
            a = get()
            break
        except Exception:  # noqa: BLE001
            continue
    if a is None or getattr(a, "handle", None) is None:
        return _leaf_none(f"asset {pl.asset_id} has no handle in the s5 world")
    # the hinge from the bbox and the handle, not from the USD joint: s5's AssetInfo carries no usd path, so
    # reading the revolute anchor there always came back None and the leaf was silently never added (12-13).
    # The hinge is the door's other lateral edge, in the same front plane as the handle.
    f = np.asarray(a.front, float)[:2]
    f = f / max(1e-9, float(np.linalg.norm(f)))
    lat = np.array([-f[1], f[0]])
    ctr_l = (np.asarray(a.lo, float)[:2] + np.asarray(a.hi, float)[:2]) / 2
    hv = np.asarray(a.handle, float)[:2] - ctr_l
    half_lat = abs(lat[0]) * (a.hi[0] - a.lo[0]) / 2 + abs(lat[1]) * (a.hi[1] - a.lo[1]) / 2
    v_lat = float(hv @ lat)
    hinge_l = ctr_l + float(hv @ f) * f + (-1.0 if v_lat >= 0 else 1.0) * half_lat * lat
    yaw = math.radians(float(pl.yaw_deg))
    R = _rot(yaw)
    org = np.asarray(pl.xyz[:2], float)        # the asset ORIGIN: lo / hi / handle are all relative to it
    hinge = org + R @ hinge_l
    hand = org + R @ np.asarray(a.handle, float)[:2]
    v = hand - hinge
    W = float(np.linalg.norm(v))
    if W < 0.05:
        return _leaf_none(f"hinge and handle are {W:.3f} m apart")
    u0 = v / W
    # which way the leaf swings: the one that carries it OUT along the door's outward normal (approach points at
    # the door from the robot), derived instead of taken from hinge_side so a mirrored asset cannot block the
    # free side of the appliance and make every drive unplannable
    n_out = -(R @ np.asarray(tgh["approach"], float)[:2])   # approach is in the ASSET frame: rotate it to world
    sign = 1.0 if float(np.array([-u0[1], u0[0]]) @ n_out) > 0 else -1.0
    deg = float(P.get("push_deg") or P.get("open_deg") or 60.0)
    W += OPEN_LEAF_MARGIN_M
    quads, prev = [], hinge + W * u0
    for k in range(1, n + 1):
        ang = math.radians(sign * deg * k / n)
        c_, s_ = math.cos(ang), math.sin(ang)
        u = np.array([c_ * u0[0] - s_ * u0[1], s_ * u0[0] + c_ * u0[1]])
        q = hinge + W * u
        quads.append(np.array([hinge, prev, q, hinge]))
        prev = q
    return quads


def check_layout(w: World, task: TaskSpec, L: Layout) -> Dict[str, dict]:
    P = L.params
    plc = {p.prim: p for p in L.placements}
    floor = P.get("floor_objects", {})
    sites = P.get("sites", [])
    fp = nav.Footprint("robot", *P.get("robot_footprint", [w.fp.front, w.fp.back, w.fp.half_width]))
    g_obs = _obstacle_grid(w, L)
    out = {}

    # ---------------- reach
    det, ok = [], True
    gcls: dict = {"side_fwd": list(L.params.get("side_fwd") or []), "lie": dict(L.params.get("lie") or {}),
                  "turn": list(L.params.get("turn_upright") or []),
                  "shelf": dict(L.params.get("shelf_grasp") or {})}   # IRM: hand classes the grasp reached (the place keeps them)
    for si, s in enumerate(sites):
        st = (s["stance"][0], s["stance"][1], math.radians(s["stance"][2]))
        for tg in s["targets"]:
            p = _target_xyz(tg, plc, floor, stance=st)
            if getattr(w, "plan_model", "g2") != "g2" or L.params.get("reach_by_plan"):
                # G1 / plugin robots: their plan check (oracle IK) decides reach; reach_by_plan: the template already
                # host-planned the whole chain from this stance (art_put_close), the IRM prefilter has no side-grasp
                # classes for a level grasp into a cavity
                det.append({"site": si, "kind": tg["kind"], "obj": tg.get("obj"), "xyz": [round(v, 3) for v in p],
                            "ok": True, "model": "template chain: plan check" if L.params.get("reach_by_plan") else f"{w.plan_model}: plan check"})
                continue
            r = _reach_tg(w, tg, plc, floor, st, p, None, rules.REACH_MARGIN_M, gcls)
            det.append({"site": si, "kind": tg["kind"], "obj": tg.get("obj"), "xyz": [round(v, 3) for v in p], **r})
            ok &= r["ok"]
    out["reach"] = {"ok": bool(ok), "detail": {"model": w.reach_model, "targets": det}}

    # ---------------- nav
    legs, ok = [], True
    leaf = _open_leaf_quads(w, L)          # art_put_close: every leg after the door site drives past an open leaf
    g_open = g_obs.with_obstacles(leaf) if leaf else g_obs
    pts = [(L.robot_xy[0], L.robot_xy[1], math.radians(L.robot_yaw_deg))] + \
          [(s["stance"][0], s["stance"][1], math.radians(s["stance"][2])) for s in sites]
    held = next((f for f in floor.values() if f.get("held")), None)
    for k in range(len(pts) - 1):
        a, b = pts[k], pts[k + 1]
        if math.hypot(a[0] - b[0], a[1] - b[1]) < 0.05:
            legs.append({"from": k, "to": k + 1, "length": 0.0, "ok": True})
            continue
        g_leg = g_open if (leaf and k >= 1) else g_obs     # the door is open from the moment the robot leaves it
        path, length = nav.astar(g_leg, a[:2], b[:2], w.nav_radius)
        leg = {"from": k, "to": k + 1, "length": round(length, 3) if path else None, "ok": path is not None,
               **({"past_open_door": True} if g_leg is g_open and leaf else {})}
        if path is not None and held is not None and sites[k].get("push"):
            cfp, _ = rect_fp(held["lo"], held["hi"])
            comb = nav.cart_push_footprint(fp, cfp.front + cfp.back, cfp.half_width, CART_GAP_M)
            worst = _sweep(g_obs, path, comb, skip_end=1.0)
            leg["cart_sweep_min_clear"] = round(worst, 3)
            leg["ok"] = worst >= 0.0
        if path is not None:
            leg["path"] = [[round(x, 3), round(y, 3)] for x, y in path[:: max(1, len(path) // 40)]] + [[round(path[-1][0], 3), round(path[-1][1], 3)]]
        legs.append(leg)
        ok &= leg["ok"]
    if L.params.get("must_cross"):       # nav_cross: some planned leg passes over the threshold strip
        from shapely.geometry import LineString, Polygon
        strip = Polygon(L.params["must_cross"])
        crossed = any(len(lg.get("path") or []) > 1 and LineString(lg["path"]).intersects(strip) for lg in legs)
        ok &= crossed
    first = legs[0]["length"] if legs and legs[0]["length"] is not None else 0.0
    if L.params.get("nav_any_leg"):      # carry_nav: starts at the grasp stance, the longest leg is the navigation
        first = max([lg["length"] or 0.0 for lg in legs] or [0.0])
    if task.requires_mobile:
        ok &= first >= rules.MIN_NAV_DISTANCE_M
    out["nav"] = {"ok": bool(ok), "detail": {"legs": legs, "first_leg_m": first,
                                             **({"crossed": bool(crossed)} if L.params.get("must_cross") else {}), "min_required_m": rules.MIN_NAV_DISTANCE_M if task.requires_mobile else 0.0,
                                             "radius": w.nav_radius}}

    # ---------------- clearance
    cl = {}
    held_rect = None
    if held is not None:
        held_rect = rect_fp(held["lo"], held["hi"])[0]
    cl["robot_start"] = round(g_obs.rect_clearance(L.robot_xy, math.radians(L.robot_yaw_deg), fp), 4)
    ok = cl["robot_start"] >= rules.ROBOT_START_CLEARANCE_M
    for si, (x, y, yaw) in enumerate(pts[1:]):
        c = g_obs.rect_clearance((x, y), yaw, fp)
        cl[f"stance_{si}"] = round(c, 4)
        ok &= c >= rules.ROBOT_START_CLEARANCE_M
    for prim, f in floor.items():
        cfp, off = rect_fp(f["lo"], f["hi"])
        yaw = math.radians(f["yaw_deg"])
        c = w.grid.rect_clearance(np.asarray(f["xy"]) + _rot(yaw) @ off, yaw, cfp)
        cl[f"floor:{prim}"] = round(c, 4)
        # fixed floor objects (fridge against a wall, person): not pushed around, only kept out of the scene geometry
        ok &= c >= (FLOOR_ART_CLEAR_M if f.get("fixed") else rules.ROBOT_START_CLEARANCE_M)
        if not f.get("held"):                       # robot at start vs a parked cart
            rc = _rect_rect_dist(fp, L.robot_xy, math.radians(L.robot_yaw_deg), cfp, np.asarray(f["xy"]) + _rot(yaw) @ off, yaw)
            cl[f"robot_vs:{prim}"] = round(rc, 4)
            ok &= rc >= rules.ROBOT_START_CLEARANCE_M - 1e-6
    from shapely.geometry import Point
    moved = set(P.get("moved_scene_objects", []))
    surf_fp = []
    for p in L.placements:
        if not p.support or p.support.startswith("/"):
            continue
        if w.cfg.get("art_in_place") and p.prim in w.scene_prims_of(p.asset_id):
            continue        # the scene's own articulated object left where it stands (12-09 tea-room chiller: own footprint)
        a = w.asset(p.asset_id)
        try:
            s = w.surface(p.support, task.bindings.get("surface_hints"))
        except KeyError:
            cl[f"place:{p.prim}"] = "unknown support"
            ok = False
            continue
        region = w.free_region(s, moved)
        if p.prim in (P.get("round_footprint") or ()):   # pour / nest_in (12-10): bowls / cups are round, the bbox diagonal circle
            poly = _pt(p.xyz[:2]).buffer(0.5 * float(max(a.size[0], a.size[1])))   # is sqrt 2 too big for a 76 cm desk
        else:
            poly = rect_poly(p.xyz[:2], math.radians(p.yaw_deg), a.lo, a.hi) if a.handle is not None or a.size[0] > 0.2 or w.cfg.get("oriented_place") else _pt(p.xyz[:2]).buffer(a.radius)   # oriented_place: its rectangle (the circle failed every edge-near price tag, 12-10)
        # bim2 (12-13): a task whose whole point is the table edge sets its own margin -- the sweep
        # BMK puts the debris within a broom stroke of the edge on purpose
        mg = float(P.get("place_edge_margin_m", rules.PLACE_EDGE_MARGIN_M)) if a.radius < 0.15 else 0.01
        inside = region.buffer(1e-6).contains(poly.buffer(mg))
        # a bare False says the item is not on its surface but not by how much or on which side, and the two fixes
        # (move it 5 cm / pick a smaller asset / the asset's origin is not its centre) look nothing alike (12-13)
        if inside:
            cl[f"place:{p.prim}"] = True
        else:
            out_ = poly.buffer(mg).difference(region)
            ib, fb = poly.bounds, region.bounds
            cl[f"place:{p.prim}"] = ("off {} by {:.3f} m2 over x[{:.2f},{:.2f}] y[{:.2f},{:.2f}]; "
                                     "item x[{:.2f},{:.2f}] y[{:.2f},{:.2f}] (+{:.3f} margin); "
                                     "free x[{:.2f},{:.2f}] y[{:.2f},{:.2f}]").format(
                p.support, out_.area, *(lambda ob: (ob[0], ob[2], ob[1], ob[3]))(
                    out_.bounds if not out_.is_empty else (0.0, 0.0, 0.0, 0.0)),
                ib[0], ib[2], ib[1], ib[3], mg, fb[0], fb[2], fb[1], fb[3])
        ok &= inside
        surf_fp.append((p.prim, poly))
    gaps = []
    flush = {pr for pr in (P.get("flush_prims") or ())}   # decals set into the surface: objects may rest on them
    for i in range(len(surf_fp)):
        for j in range(i + 1, len(surf_fp)):
            if surf_fp[i][0] in flush or surf_fp[j][0] in flush:
                continue
            d = surf_fp[i][1].distance(surf_fp[j][1])
            gaps.append(d)
            ok &= d >= float(P.get("min_object_gap_m", rules.OBJECT_GAP_M)) - 1e-6   # dense picks set it lower
    cl["min_object_gap"] = round(min(gaps), 4) if gaps else None
    if "door" in P and L.placements:
        mw = L.placements[0]
        a = w.asset(mw.asset_id)
        sweep = _door_sweep(mw, a, P["door"])
        hit = [pr for pr, po in surf_fp if pr != mw.prim and po.intersects(sweep)]
        for prim, o in w.extra.get("objects", {}).items():
            if prim in moved or prim == mw.prim:
                continue
            from shapely.geometry import box
            if (o["bbox_hi"][2] > mw.xyz[2] - 0.15 and o["bbox_lo"][2] < mw.xyz[2] + float(a.hi[2])    # 12-09: above the door top = clear
                    and box(o["bbox_lo"][0], o["bbox_lo"][1], o["bbox_hi"][0], o["bbox_hi"][1]).intersects(sweep)):
                hit.append(prim)
        cl["door_sweep_blocked_by"] = hit
        ok &= not hit
    out["clearance"] = {"ok": bool(ok), "detail": cl}
    if not ok and os.environ.get("BMKGEN_S5_CLEAR_DIAG"):   # which clearance item rejects a fixed layout
        with open(os.environ["BMKGEN_S5_CLEAR_DIAG"], "a") as fh:
            fh.write(json.dumps({"task": task.task_id, **{k: v for k, v in cl.items() if v is not True}}, default=str) + "\n")

    # ---------------- judge at t=0
    out["judge_t0"] = judge_t0(w, task, L)

    # ---------------- robust
    fails, n = [], 0
    d, dy = rules.ROBUST_PERTURB_M, float(w.cfg.get("robust_perturb_deg", rules.ROBUST_PERTURB_DEG))   # layout.robust_perturb_deg (12-09: a counter appliance)
    perts = [(d, 0, 0), (-d, 0, 0), (0, d, 0), (0, -d, 0), (0, 0, dy), (0, 0, -dy)]
    for prim in list(plc) + [k for k, f in floor.items() if not f.get("held") and not f.get("fixed")]:   # fixed: never moves
        for (px, py, pyaw) in perts:
            for si, s in enumerate(sites):
                st = (s["stance"][0], s["stance"][1], math.radians(s["stance"][2]))
                for tg in s["targets"]:
                    if tg.get("obj") != prim or getattr(w, "plan_model", "g2") != "g2" or L.params.get("reach_by_plan"):   # plan check jitter
                        continue
                    n += 1
                    p = _target_xyz(tg, plc, floor, (prim, np.array([px, py]), pyaw), stance=st)
                    r = _reach_tg(w, tg, plc, floor, st, p, (prim, None, pyaw), 0.0, gcls)
                    if not r["ok"]:
                        fails.append({"obj": prim, "perturb": [px, py, pyaw], "kind": tg["kind"]})
            if prim in floor:
                f = floor[prim]
                cfp, off = rect_fp(f["lo"], f["hi"])
                yaw = math.radians(f["yaw_deg"] + pyaw)
                c = w.grid.rect_clearance(np.asarray(f["xy"]) + [px, py] + _rot(yaw) @ off, yaw, cfp)
                n += 1
                if c < 0:
                    fails.append({"obj": prim, "perturb": [px, py, pyaw], "kind": "floor_clear", "clear": round(c, 3)})
    out["robust"] = {"ok": not fails, "detail": {"tests": n, "failures": fails[:20]}}
    return out


def _sweep(g, path, fp, skip_end=1.0, step=0.10, look=0.6, skip_start=0.3,
           yaw_off=(0, -3, 3, -6, 6, -10, 10), lat_off=(0, -0.03, 0.03, -0.06, 0.06)):
    """min footprint clearance along a path. Heading = direction to the path point `look` m ahead (a pushed cart
    turns smoothly); at every sample the pusher may steer +-10 deg / shift +-6 cm off the grid path (A* paths are not
    centred to the cm), so the value is min over samples of the best steering. The first / last metres are the start
    pose (checked exactly) and the final park manoeuvre."""
    P = np.asarray(path, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    if total < 1e-6:
        return 9.0
    ss = np.arange(0, total, step)
    X = np.stack([np.interp(ss, cum, P[:, 0]), np.interp(ss, cum, P[:, 1])], 1)
    m = max(1, int(round(look / step)))
    worst = 9.0
    for k in range(len(ss)):
        if ss[k] < skip_start or ss[k] > total - skip_end:
            continue
        j = min(k + m, len(ss) - 1)
        if j == k:
            continue
        yaw = math.atan2(X[j, 1] - X[k, 1], X[j, 0] - X[k, 0])
        nrm = np.array([-math.sin(yaw), math.cos(yaw)])
        best = -9.0
        for dy in yaw_off:
            for dl in lat_off:
                best = max(best, g.rect_clearance(X[k] + nrm * dl, yaw + math.radians(dy), fp))
                if best >= 0.02:
                    break
            if best >= 0.02:
                break
        worst = min(worst, best)
    return worst


def _rect_rect_dist(f1, xy1, y1, f2, xy2, y2):
    from shapely.geometry import Polygon
    return Polygon(f1.corners(xy1, y1)).distance(Polygon(f2.corners(xy2, y2)))


def _door_sweep(mw: Placement, a: AssetInfo, door: dict):
    """quarter disc (+20 deg) swept by the door in front of the hinge, world xy"""
    from shapely.geometry import Polygon
    f = np.asarray(door.get("front_local", (0, -1)), float)
    lat = np.array([-f[1], f[0]])
    hs = float(door.get("hinge_side", -1))
    half = (a.hi - a.lo)[:2] / 2
    cen = (a.hi + a.lo)[:2] / 2
    hinge = cen + f * abs(np.dot(f, half)) + lat * hs * abs(np.dot(lat, half))
    R = 2 * abs(np.dot(lat, half)) * 0.95
    sw = getattr(a, "sweep", None)
    if sw:            # 12-09: a run of doors (tea-room base cabinets 5.4 m): the opened door's own hinge and width
        hinge = np.asarray(sw["hinge"][:2], float)
        R = float(sw["width"]) * 0.95
    pts = [hinge]
    closed = -lat * hs
    for t in np.radians(np.linspace(0, 110, 12)):
        # rotate the closed door direction towards the front
        sgn = 1.0 if np.cross(np.append(closed, 0), np.append(f, 0))[2] > 0 else -1.0
        c, s = math.cos(sgn * t), math.sin(sgn * t)
        dvec = np.array([c * closed[0] - s * closed[1], s * closed[0] + c * closed[1]])
        pts.append(hinge + dvec * R)
    yaw = math.radians(mw.yaw_deg)
    W = [tuple(_rot(yaw) @ p + mw.xyz[:2]) for p in pts]
    return Polygon(W).buffer(0)


# ----------------------------------------------------------------------------- judge t0
DIST_LEAVES = ("near_point", "near_polygon", "footprint_near", "on_polygon", "in_local_box")


def judge_t0(w: World, task: TaskSpec, L: Layout) -> dict:
    """evaluates the card's checkpoints + goal on the t=0 state. Fails when (a) any checkpoint / the goal holds, or
    (b) any distance leaf in positive position is met with thresholds inflated by JUDGE_T0_MARGIN."""
    env = _judge_env(w, task, L)
    M = rules.JUDGE_T0_MARGIN
    leaves, unknown = [], set()

    def ev(e, pos=True, margin=1.0):
        if not isinstance(e, dict) or not e:
            return False
        (op, arg), = list(e.items())[:1]
        if op == "all":
            return all([ev(x, pos, margin) for x in arg])
        if op == "any":
            return any([ev(x, pos, margin) for x in arg])
        if op == "not":
            return not ev(arg, not pos, margin)
        if op in ("holding", "lifted", "displaced", "tilted", "step_ok", "step_done", "step_lost", "ever", "event"):
            return False
        if op == "released":
            return True
        if op == "coverage_le":          # sim-only signals (stain, FEM cloth: bmkgen/cloth.py): never counted as met at t=0,
            return not pos               # in either polarity (a negated leaf is treated as unmet too)
        if op == "joint_ge":
            return 0.0 >= float(arg.get("deg", 0)) / margin
        if op in DIST_LEAVES and arg.get("obj") in keep_objs and pos:
            return True          # a state the card requires to persist (item stays on the plate): true at t=0 on purpose
        if op in DIST_LEAVES:
            v, info = _leaf(env, op, arg, margin)
            if pos and margin > 1.0:
                leaves.append({"op": op, "obj": arg.get("obj"), "met_with_margin": bool(v), **info})
            return v
        unknown.add(op)
        return False

    keep_objs = set(task.bindings.get("t0_keep") or [])
    held = []
    # sequential cards: a later checkpoint (put it back where it was) may hold at t=0, its gate keeps it from counting;
    # the goal of such a card is that checkpoint (step_ok) - leaves are not re-checked
    skip = set(task.bindings.get("t0_skip_steps") or [])
    cps = [cp for cp in task.checkpoints or [] if cp.get("id") not in skip]
    for cp in cps:
        if ev(cp.get("expr", {})):
            held.append(cp.get("id"))
    if task.success and ev(task.success):
        held.append("goal")
    for cp in cps:
        ev(cp.get("expr", {}), True, M)
    if task.success:
        ev(task.success, True, M)
    viol = [x for x in leaves if x["met_with_margin"]]
    return {"ok": not held and not viol, "detail": {"checkpoints_met_at_t0": held, "leaves": leaves, "margin": M,
                                                    "violations": viol, "unknown_ops": sorted(unknown)}}


def _judge_env(w, task, L):
    b = task.bindings
    by_asset = {}
    for p in L.placements:
        by_asset.setdefault(p.asset_id, []).append({"xy": np.asarray(p.xyz[:2], float), "z": float(p.xyz[2]),
                                                     "yaw": math.radians(p.yaw_deg), "asset": p.asset_id})
    for prim, f in L.params.get("floor_objects", {}).items():
        by_asset.setdefault(f["asset_id"], []).append({"xy": np.asarray(f["xy"], float), "z": float(f.get("z", 0)),
                                                        "yaw": math.radians(f["yaw_deg"]), "asset": f["asset_id"]})
    objs = {}
    for k in ("obj", "cart", "container", "art"):
        if k in b and b[k] in by_asset:
            objs[k] = by_asset[b[k]][0]
    for i, a in enumerate(b.get("objs", []), 1):
        if a in by_asset:
            objs[f"d{i}"] = by_asset[a][0]
    byprim = {p.prim: p for p in L.placements}
    for role, prim in (L.params.get("card_objs") or {}).items():      # capability templates: explicit roles
        if prim in byprim:
            p = byprim[prim]
            objs[role] = {"xy": np.asarray(p.xyz[:2], float), "z": float(p.xyz[2]), "yaw": math.radians(p.yaw_deg), "asset": p.asset_id}
    return {"objs": objs, "geo": L.params.get("geo", {}), "w": w}


def _res(env, v):
    if isinstance(v, str) and v.startswith("$geo."):
        return env["geo"].get(v[5:])
    if isinstance(v, str) and v.startswith("$"):
        return env["objs"].get(v[1:].split(".")[0])
    return v


def _leaf(env, op, arg, m):
    from shapely.geometry import Polygon
    o = _res(env, arg.get("obj"))
    if o is None:
        return False, {"note": "object not in layout"}
    w = env["w"]
    a = w.asset(o["asset"])
    pt = _pt(o["xy"])
    if op == "near_point":
        xy = _res(env, arg.get("xy"))
        if xy is None:
            return False, {"note": "xy missing"}
        d = float(np.linalg.norm(o["xy"] - np.asarray(xy, float)))
        thr = float(arg["dist_m"]) * m
        return d <= thr, {"dist": round(d, 3), "threshold": round(thr, 3)}
    if op == "near_polygon":
        poly = _res(env, arg.get("polygon"))
        if not poly:
            return False, {"note": "polygon missing"}
        d = Polygon(poly).distance(pt)
        thr = float(arg.get("dist_m", 0)) * m
        return (d <= thr) if thr > 0 else Polygon(poly).contains(pt), {"dist": round(d, 3), "threshold": round(thr, 3)}
    if op == "on_polygon":
        poly = _res(env, arg.get("polygon"))
        tz = _res(env, arg.get("top_z"))
        if not poly or tz is None:
            return False, {"note": "polygon missing"}
        bottom = o["z"] + a.lo[2]
        gap = float(arg.get("gap_cm", 2.0)) / 100 * m
        v = Polygon(poly).contains(pt) and abs(bottom - float(tz)) <= gap
        return v, {"bottom_z": round(bottom, 3), "top_z": tz, "inside": Polygon(poly).contains(pt)}
    if op == "footprint_near":
        poly = _res(env, arg.get("polygon"))
        lo, hi = _res(env, arg.get("lo")), _res(env, arg.get("hi"))
        if not poly or lo is None:
            return False, {"note": "geometry missing"}
        d = rect_poly(o["xy"], o["yaw"], lo, hi).distance(Polygon(poly))
        thr = float(arg.get("max_cm", 30)) / 100 * m
        return d <= thr, {"dist": round(d, 3), "threshold": round(thr, 3)}
    if op == "in_local_box":
        fr = _res(env, arg.get("frame"))
        lo, hi = _res(env, arg.get("lo")), _res(env, arg.get("hi"))
        if fr is None or lo is None:
            return False, {"note": "frame missing"}
        c, s = math.cos(-fr["yaw"]), math.sin(-fr["yaw"])
        dxy = o["xy"] - fr["xy"]
        loc = np.array([c * dxy[0] - s * dxy[1], s * dxy[0] + c * dxy[1], o["z"] - fr["z"]])
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        cen, half = (lo + hi) / 2, (hi - lo) / 2 * m
        v = bool(np.all(np.abs(loc - cen) <= half))
        return v, {"local": [round(x, 3) for x in loc]}
    return False, {}


# ============================================================================= stage api
def provided(ctx) -> bool:
    return False


def load_tasks(ctx) -> Tuple[List[TaskSpec], str]:
    p = ctx.art / "s4_tasks" / "tasks.json"
    src = str(p)
    if not p.exists():
        p, src = FIXTURE, f"fixture {FIXTURE}"
    return [TaskSpec.from_dict(d) for d in json.loads(p.read_text())], src


# s5 rejection reason (substring) -> what to change; the first match in this order for the most frequent reason
# (12-05: HRI-3 0/8 took 30 min to trace to the IRM top-k x bearing filter; the reason text alone did not say)
SHORT_HINTS = [
    ("of the heading", "IRM stances face away from the target: raise IRM_SCENE_TOP / IRM_TOP (more candidates) or "
                       "IRM_BEARING_MAX_DEG, or use a source surface the robot can stand square to"),
    ("free placing sector", "every stance's placing sector on that surface is too cluttered / small: a larger or emptier "
                            "surface, fewer distractors, or a smaller object"),
    ("no free spot", "the objects do not fit the surface's free area in the arm's zone: fewer distractors, a larger "
                     "surface, or ITEM_ZONE_DEG"),
    ("no stance near the targets", "stances exist but none within 0.85 m of the targets: targets nearer the surface edge"),
    ("no IRM stance within", "no IRM stance near enough to the target: the target sits too deep / high for the arm"),
    ("no IRM stance", "the IRM has no base pose reaching the grasp: a lower / nearer placement, or another surface"),
    ("no stance at", "the surface has no standing spot next to it (walls / furniture around it, or the robot footprint "
                     "does not fit): another surface, or check the scene's free floor there"),
    ("place_reach", "the place pose is out of reach: for place_in the item is released over the container's RIM "
                     "(a hand lowered to the inner floor hits the wall), so rim height + half the item needs to be "
                     "within the arm's top-grasp reach - a lower container, or a shorter item"),
    ("bim_reach", "no two-hand grasp of the box: raise the tilt / along candidates, and make sure the reach model "
                  "offers the hand turned 180 deg about its approach axis (bmkgen/traj_check.py equivalent_grasps) - "
                  "a wrist at its limit rejects every candidate otherwise"),
    ("plan:ik", "IK fails on the sampled poses: target out of reach (too high / deep) for the stance"),
    ("clearance", "robot or arm collides with the scene at the stance: a more open surface side"),
    ("reach", "targets outside the arm's reach from the stance"),
    ("nav", "no drivable route to the stance: check the 2.5D map / doorways"),
]


def check_why(c: str, checks: dict) -> str:
    """the failed check's own numbers: which field failed, by how much, against what it needed

    Why: the rejection histogram names the check ("clearance x60") but not the field or the margin, and the fixes
    differ completely - a stance 2 cm too close to the table, an item placed over the surface edge, and a door
    sweep blocked by a second object all land in the same bucket. 12-13: a day of probes on a bucket name.
    """
    d = (checks.get(c) or {}).get("detail") or {}
    if not isinstance(d, dict):
        return ""
    need = rules.ROBOT_START_CLEARANCE_M
    worst, parts = None, []
    for k, v in d.items():
        if isinstance(v, bool):
            if not v:
                parts.append(f"{k}=false")
        elif isinstance(v, (int, float)):
            thr = rules.OBJECT_GAP_M if k == "min_object_gap" else need
            if v < thr and (worst is None or v - thr < worst[1] - worst[2]):
                worst = (k, float(v), float(thr))
        elif isinstance(v, str):
            parts.append(f"{k}={v}")
        elif isinstance(v, list) and v:
            parts.append(f"{k}={v[:3]}")
    if worst:
        parts.insert(0, "%s %+.3f m (need %+.3f)" % (worst[0], worst[1], worst[2]))
    for k in ("kind", "error"):
        if d.get(k):
            parts.append(f"{k}={str(d[k])[:120]}")
    if not parts:                       # never return nothing: a silent bucket is what this whole change is against
        parts = [f"detail={ {k: v for k, v in list(d.items())[:6]} }"]
    return "; ".join(parts[:4])


def short_hint(rej: dict, tries: int):
    """(reason, count, hint) for the most frequent rejection of a task that came up short; None without rejections"""
    rs = {k: v for k, v in (rej or {}).items() if k != "duplicate" and not k.startswith("any:")}
    if not rs:
        return None
    k, n = max(rs.items(), key=lambda kv: kv[1])
    hint = next((h for sub, h in SHORT_HINTS if sub in k), "see the rejection counts")
    return k, n, hint


def asset_variant_layouts(ctx, w, acc: list, tdir: Path, task=None) -> list:
    """project layout.asset_variants {asset id: [variant ids]} (12-10 dfm_table, user rule: the layouts of a BMK keep the
    SAME start positions and differ in the asset's style): copies of the first sampled layout, one per further variant,
    the asset swapped (same prim, pose, stance, targets). Variants must match the asset's size (s0 / s1 bbox within
    VARIANT_SIZE_TOL_M): pose, grasp points and judge geometry are then the same. Sample with per_task 1.
    Cloth templates (cloth_put: cloth into a container, 12-10 BMK-3) also take variants of another size: each asset keeps
    its xy / yaw, sits on the support by its own bottom, and params.cloth / targets.container / the grasp height are
    derived again from the new assets (cap_tasks._cloth_cfg, _container_target); footprints must not overlap. Draw L0
    with the largest container so the smaller ones fit its spot."""
    import copy
    var = (((getattr(ctx.p, "raw", None) or {}).get("layout") or {}).get("asset_variants")) or {}
    if not var or not acc:
        return []
    base = acc[0]
    n = max(len(v) for v in var.values())
    out = []
    used = {L.name for L in acc}
    for k in range(1, n):
        swap = {a: vs[k] for a, vs in var.items() if k < len(vs) and vs[k] != a}
        if not any(pl.asset_id in swap for pl in base.placements):
            continue
        same = all(max(abs(float(x) - float(y)) for x, y in zip(w.asset(a).size, w.asset(b).size)) <= VARIANT_SIZE_TOL_M
                   for a, b in swap.items())
        tp = None
        if task is not None:
            from ..cap_tasks import CAP_TEMPLATES
            tp = CAP_TEMPLATES.get(task.template)
        if not same and not (tp and tp.get("sampler") == "cloth_put"):
            raise ValueError(f"layout.asset_variants {swap}: sizes differ and template "
                             f"{getattr(task, 'template', None)} has no variant re-derivation")
        L = copy.deepcopy(base)
        L.name = next(f"L{j}" for j in range(100) if f"L{j}" not in used)
        used.add(L.name)
        for pl in L.placements:
            if pl.asset_id in swap:
                old = w.asset(pl.asset_id)
                pl.asset_id = swap[pl.asset_id]
                if not same:            # same bottom height: the origin moves with the asset's own bottom offset
                    z = float(pl.xyz[2]) + float(old.lo[2]) - float(w.asset(pl.asset_id).lo[2])
                    pl.xyz = (pl.xyz[0], pl.xyz[1], round(z, 4))
        if not same:
            _variant_rederive(w, tp, base, L)
        L.params["asset_variant"] = {"of": base.name, "swap": swap}
        L.save(tdir / f"{L.name}.json")
        out.append(L)
        ctx.log(f"[s5] {tdir.name}: {L.name} = {base.name} with {swap}")
    return out


VARIANT_SIZE_TOL_M = 0.005


def _variant_rederive(w, tp, base, L) -> None:
    """cloth_put variant of another size: judge params, container target and grasp height from the swapped assets"""
    from .. import cap_tasks as CT
    from shapely.geometry import Polygon  # noqa: F401
    bind = L.params.get("card_objs") or {}
    by_prim = {pl.prim: pl for pl in L.placements}
    tpl, cpl = by_prim.get(bind.get("obj")), by_prim.get(bind.get("container"))
    if tpl is None or cpl is None:
        raise ValueError(f"{L.name}: variant re-derivation needs card_objs obj + container")
    ta, ca = w.asset(tpl.asset_id), w.asset(cpl.asset_id)
    pt = rect_poly(tpl.xyz[:2], math.radians(tpl.yaw_deg), ta.lo, ta.hi)
    pc = rect_poly(cpl.xyz[:2], math.radians(cpl.yaw_deg), ca.lo, ca.hi)
    if pt.distance(pc) < rules.OBJECT_GAP_M:
        raise ValueError(f"{L.name}: {tpl.asset_id} and {cpl.asset_id} footprints overlap at the L0 spots "
                         f"(gap {pt.distance(pc):.3f} m): draw L0 with the largest variants")

    class _S:
        pass
    S = _S()
    S.w = w
    L.params["cloth"] = CT._cloth_cfg(S, tp, tpl, ca, cpl)
    L.params.setdefault("targets", {})["container"] = CT._container_target(S, ca, cpl)
    top = float(tpl.xyz[2]) + float(ta.lo[2])
    for site in L.params.get("sites") or []:
        for tg in site.get("targets") or []:
            if tg.get("kind") == "cloth_grasp":
                tg["xyz"] = [round(float(tpl.xyz[0]), 4), round(float(tpl.xyz[1]), 4), round(top + 0.03, 4)]


def run(ctx) -> dict:
    """s5 with the plan checks on layout.ik_backend (default cpu) unless env BMKGEN_IK is set (workers fork)"""
    from .. import kin_fast
    old = kin_fast.backend()
    if not os.environ.get("BMKGEN_IK"):
        lay = (getattr(ctx.p, "raw", None) or {}).get("layout") or {}
        kin_fast.set_backend(str(lay.get("ik_backend") or PLAN_DEFAULTS["ik_backend"]))
    try:
        return _run(ctx)
    finally:
        kin_fast.set_backend(old)


def _run(ctx) -> dict:
    for k in [k for k in ctx.review.items if k.startswith("s5.")]:   # stale items of earlier runs
        ctx.review.items.pop(k)
    w = World(ctx)
    tasks, src = load_tasks(ctx)
    if os.environ.get("BMKGEN_S5_TASKS"):    # only these tasks (comma list; bmkgen/s5_doctor.py probes)
        sel = {x.strip() for x in os.environ["BMKGEN_S5_TASKS"].split(",") if x.strip()}
        tasks = [t for t in tasks if t.task_id in sel]
    ctx.log(f"[s5] {len(tasks)} tasks from {src}; reach model: {w.reach_model}; footprint {w.fp}")
    # say it now, not 1500 draws from now: an asset outside the measured envelope fails one draw at a time and every
    # rejection count blames the sampler instead (12-11/12 dt_cloth_in, a day of it)
    from .. import asset_fit
    _rid = str(((ctx.p.raw.get("robot") or {}).get("id")) or "")
    _strict = str((w.cfg or {}).get("asset_fit", "")).lower() == "strict"
    for _t in tasks:
        try:
            _s = w.surface(_t.bindings.get("src"), (_t.bindings or {}).get("surface_hints") or {})
        except Exception:
            continue
        asset_fit.report(ctx, w, _t, float(_s.top_z), _rid, _strict,
                         ((ctx.p.raw.get("layout") or {}).get("asset_variants") or {}))
    out = ctx.art / "s5_layout"
    skip = rejected_seeds(ctx, out)          # layouts later stages rejected (repair loop): never drawn again
    key = _input_key(ctx)
    prev = _previous(ctx, out, key)          # same inputs (repair round): keep every layout that was not rejected
    if prev is None and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"tasks_source": src, "reach_model": w.reach_model, "tasks": {}, "input_key": key,
               "incremental": prev is not None, "applied_rejections": _applied_now(ctx, out, prev),
               "plan_check": {k: w.cfg.get(k) for k in PLAN_DEFAULTS} if w.cfg.get("plan_check") else False}
    first_ok = {}
    states = {}
    import time
    t0 = time.time()
    for ti, t in enumerate(tasks):
        states[t.task_id] = {"task": t, "rng": np.random.default_rng(1000 + ti), "acc": [], "rej": {}, "tries": 0,
                             "done": False, "skip": skip.get(t.task_id, {})}
        if prev is not None:                 # continue the task's draw stream after the kept layouts
            pv = prev["tasks"].get(t.task_id) or {}
            stt = states[t.task_id]
            stt["acc"] = pv.get("layouts", [])
            stt["rej"] = dict(pv.get("rejected") or {})
            stt["tries"] = int(pv.get("tries", 0))
            for _ in range(stt["tries"]):
                stt["rng"].integers(1 << 30)
            stt["done"] = not pv.get("kept", False) or len(stt["acc"]) >= rules.LAYOUTS_PER_TASK
            stt["tries_cap"] = stt["tries"] + int(w.cfg.get("n_try_repair", N_TRY_REPAIR))
    if prev is not None:
        ctx.log(f"[s5] incremental: kept {sum(len(v['acc']) for v in states.values())} layouts, resampling "
                f"{sum(not v['done'] for v in states.values())} tasks ({prev['n_rejected']} rejected layouts)")
    if w.cfg.get("plan_check") and w.plan_model == "g2":
        w.scene()                            # built once before the sampling workers fork
        _warm_ik(w)                          # IK kernel build + seed library: once here, not in every worker
        w.irm_map()
    _feas_warm(ctx, w, states)
    _fill_all(w, states, list(states), n_workers(w), ctx.log, ctx=ctx)
    timing = {"sample_s": round(time.time() - t0, 1)}
    if w.cfg.get("plan_check") and w.cfg.get("verify_expand"):
        t1 = time.time()
        timing["verify"] = _verify_rounds(ctx, w, states)
        timing["verify_s"] = round(time.time() - t1, 1)
    for st in states.values():               # the verify reserve: keep per_task (in acceptance order)
        if len(st["acc"]) > rules.LAYOUTS_PER_TASK:
            st["rej"]["reserve_unused"] = st["rej"].get("reserve_unused", 0) + len(st["acc"]) - rules.LAYOUTS_PER_TASK
            st["acc"] = st["acc"][:rules.LAYOUTS_PER_TASK]
    summary["timing"] = timing
    _feas_save(ctx, w, states)
    for t in tasks:
        st = states[t.task_id]
        acc, rej, tries = st["acc"], st["rej"], st["tries"]
        tdir = out / t.task_id
        # variant copies a previous round saved come back through _previous: drop them and derive them again from
        # this round's base layout, or every repair round added one more full set (12-14 review)
        old_var = [L for L in acc if (L.params or {}).get("asset_variant")]
        if old_var:
            acc = st["acc"] = [L for L in acc if not (L.params or {}).get("asset_variant")]
            for L in old_var:
                if L.name:
                    (tdir / f"{L.name}.json").unlink(missing_ok=True)
        used = {L.name for L in acc if L.name}
        free = (f"L{k}" for k in range(100) if f"L{k}" not in used)
        for L in acc:                        # kept layouts keep their name (downstream reuses their results)
            if not L.name:
                L.name = next(free)
            L.save(tdir / f"{L.name}.json")
        acc += asset_variant_layouts(ctx, w, acc, tdir, task=t)
        unsup = sorted({L.checks["plan"]["detail"]["error"][:120] for L in acc
                        if (L.checks.get("plan") or {}).get("detail", {}).get("unsupported")})
        summary["tasks"][t.task_id] = {"template": t.template, "mobile": t.requires_mobile, "accepted": len(acc),
                                       "tries": tries, "rejected": rej,
                                       "first_leg_m": [a.checks["nav"]["detail"]["first_leg_m"] for a in acc],
                                       "plan_unsupported": unsup}
        whys = {k: v for k, v in (st.get("why") or {}).items() if v}
        ctx.log(f"[s5] {t.task_id}: {len(acc)}/{rules.LAYOUTS_PER_TASK} layouts in {tries} tries; rejected {rej}"
                + (f"; first example of each: {whys}" if whys else ""))
        summary["tasks"][t.task_id]["why"] = whys
        if acc:
            first_ok[t.task_id] = (t, acc[0])
        if unsup:
            ctx.review.add(f"s5.plan_unsupported.{t.task_id}", "s5_layout",
                           f"{t.task_id}: kept, but the oracle planner cannot plan this template: {unsup[0]}",
                           proposed=unsup, source="code", blocking=False)
        if len(acc) < rules.LAYOUTS_PER_TASK:
            h = short_hint(rej, tries)
            why = f"; mostly '{h[0]}' ({h[1]}/{tries} tries) -> {h[2]}" if h else ""
            summary["tasks"][t.task_id]["short_hint"] = list(h) if h else None
            ctx.log(f"[s5] {t.task_id}: SHORT {len(acc)}/{rules.LAYOUTS_PER_TASK}{why}")
            ctx.review.add(f"s5.short.{t.task_id}", "s5_layout", f"only {len(acc)} layouts for {t.task_id}{why}",
                           proposed=rej, source="code", blocking=False)
    summary["negative_controls"] = negative_controls(w, first_ok)
    summary["sim_version"] = sim_version.short(sim_version.describe(ctx.p.raw, ctx.local))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    (out / "negative_controls.json").write_text(json.dumps(summary["negative_controls"], indent=1))
    # a task without enough valid layouts is dropped (recorded), not a stage failure: downstream stages only use
    # tasks listed in kept_tasks.json; the stage fails only when no task survives or a negative control slips through
    # project layout.min_layouts: keep a task with fewer than per_task layouts (A-track BMKs need 2 of 3 drawn)
    need = int(((getattr(ctx.p, "raw", None) or {}).get("layout") or {}).get(
        "min_layouts", min(rules.LAYOUTS_PER_TASK, rules.LAYOUTS_MIN_KEEP)))
    kept = [k for k, v in summary["tasks"].items() if v["accepted"] >= max(1, need)]
    dropped = {k: v.get("rejections", v.get("reasons", {})) for k, v in summary["tasks"].items() if k not in kept}
    (out / "kept_tasks.json").write_text(json.dumps({"kept": kept, "dropped": dropped}, indent=1, ensure_ascii=False))
    for k in dropped:
        ctx.review.add(f"s5.dropped.{k}", "s5_layout", f"task {k} dropped: fewer than {max(1, need)} valid layouts",
                       proposed=summary["tasks"][k].get("accepted"), source="code")
    ok = bool(kept) and all(v["rejected_as_expected"] for v in summary["negative_controls"])
    return {"ok": bool(ok), "kept": len(kept), "dropped": len(dropped), "accepted": {k: v["accepted"] for k, v in summary["tasks"].items()},
            "negative_controls": [(n["name"], n["failed_checks"]) for n in summary["negative_controls"]]}


N_TRY_REPAIR = 30                # incremental run: extra draws per task that lost layouts


def _input_key(ctx) -> Optional[str]:
    """the stage's pipeline input hash (code, rules, project, upstream outputs); None outside the pipeline"""
    try:
        import sys
        from ..pipeline import _hash_inputs
        return _hash_inputs(ctx, sys.modules[__name__], "s5_layout")
    except Exception:  # noqa: BLE001
        return None


def _applied_now(ctx, out: Path, prev) -> List[str]:
    """rejections that need no (further) replacement: on a full resample every current one (the sampler skips their
    seeds anyway), incrementally the ones _previous applied"""
    if prev is not None:
        return prev["applied"]
    try:
        from .. import repair
        rej = repair.rejected_layouts(ctx) or {}
    except Exception:  # noqa: BLE001
        rej = {}
    return sorted(f"{tid}/{n}/{i.get('round')}/{i.get('stage')}/{i.get('kind')}" for tid, v in rej.items() for n, i in v.items())


def _previous(ctx, out: Path, key: Optional[str]) -> Optional[dict]:
    """the previous run's accepted layouts minus the ones later stages rejected (bmkgen.repair), when that run had the
    same inputs (a repair round): {"tasks": {tid: {"layouts", "tries", "rejected", "kept"}}, "n_rejected"}; else None"""
    sp = out / "summary.json"
    if not key or not sp.exists():
        return None
    try:
        summ = json.loads(sp.read_text())
    except ValueError:
        return None
    if summ.get("input_key") != key:
        return None
    try:
        from .. import repair
        rej = repair.rejected_layouts(ctx) or {}
    except Exception:  # noqa: BLE001
        rej = {}
    kept = set(json.loads((out / "kept_tasks.json").read_text()).get("kept", [])) if (out / "kept_tasks.json").exists() else set()
    applied = set(summ.get("applied_rejections") or [])     # rejections of earlier rounds: already replaced
    res, n_rej = {}, 0
    for tid, v in (summ.get("tasks") or {}).items():
        lays = []
        for f in sorted((out / tid).glob("L*.json")):
            info = (rej.get(tid) or {}).get(f.stem)
            rk = f"{tid}/{f.stem}/{(info or {}).get('round')}/{(info or {}).get('stage')}/{(info or {}).get('kind')}"
            if info is not None and rk not in applied:
                n_rej += 1
                applied.add(rk)
                f.unlink()                   # replaced by a new draw under the same name
                continue
            lays.append(Layout.load(f))
        res[tid] = {"layouts": lays, "tries": v.get("tries", 0), "rejected": v.get("rejected") or {}, "kept": tid in kept}
    return {"tasks": res, "n_rejected": n_rej, "applied": sorted(applied)}


REJECTED_SEEDS = "s5_rejected_seeds.json"     # artifacts/: seeds of layouts rejected downstream (survives s5 reruns)


def rejected_seeds(ctx, out: Path) -> Dict[str, Dict[str, str]]:
    """{task_id: {seed: reason}} of layouts that later stages rejected (bmkgen.repair.rejected_layouts names them by
    layout name, which s5 reassigns each run). Each new rejection is mapped to the seed of the layout file it named
    (the previous s5 output, still on disk) once, and kept in artifacts/s5_rejected_seeds.json. The sampler skips
    those seeds, so a rejected layout is replaced by the next draw while the task's other layouts stay the same."""
    try:
        from .. import repair
        rej = repair.rejected_layouts(ctx) or {}
    except Exception:  # noqa: BLE001 - no repair module / file: nothing rejected
        rej = {}
    sp = ctx.art / REJECTED_SEEDS
    store = json.loads(sp.read_text()) if sp.exists() else {"seeds": {}, "seen": []}
    seen = set(store.get("seen", []))
    for tid, lays in rej.items():
        for lname, info in (lays or {}).items():
            info = info if isinstance(info, dict) else {"kind": str(info)}
            key = f"{tid}/{lname}/{info.get('round')}/{info.get('stage')}/{info.get('kind')}"
            if key in seen:
                continue
            f = out / tid / f"{lname}.json"
            if not f.exists():
                continue
            seed = json.loads(f.read_text()).get("seed")
            if seed is None:
                continue
            store["seeds"].setdefault(tid, {})[str(seed)] = f"{info.get('stage')}:{info.get('kind')}"
            seen.add(key)
    store["seen"] = sorted(seen)
    if rej or sp.exists():
        sp.write_text(json.dumps(store, indent=1))
    return store["seeds"]


_POOL_W: Optional["World"] = None
_POOL_T: Dict[str, "TaskSpec"] = {}


def _warm_ik(w: "World"):
    """build what every sampling worker would otherwise build itself: the fused IK library (kin_fast, g++ ~2 s) and
    the planner's FK seed library (~1 s), so the forked children inherit them copy-on-write"""
    from .. import kin_fast, reach_check
    try:
        kin_fast.warm(str(w.cfg.get("ik_backend") or PLAN_DEFAULTS["ik_backend"]))
    except Exception as e:  # noqa: BLE001
        w.ctx.log(f"[s5] IK kernel warm-up skipped: {type(e).__name__}: {e}")
    if w.cfg.get("plan_check") and w.ik_seed_lib():
        try:
            pl = w.planner()
            if pl is not None:
                import time as _t
                t0 = _t.time()
                pl.seed_tree(pl.side)
                w.ctx.log(f"[s5] IK seed library ({reach_check.SEED_LIB_N} poses) {_t.time() - t0:.1f} s")
        except Exception as e:  # noqa: BLE001
            w.ctx.log(f"[s5] IK seed library skipped: {type(e).__name__}: {e}")


def n_workers(w: "World") -> int:
    """sampling processes: project layout.workers, 0 = every CPU but two (at least 1)"""
    return int(w.cfg.get("workers") or max(1, (os.cpu_count() or 1) - 2))


def _fill_all(w: World, states: Dict[str, dict], ids: List[str], workers: int, log=print, ctx=None):
    """_fill for the given tasks. Every draw is a pure function of (task, seed) (_draw) and the seeds of a task come
    from its own rng in order, so draws of all tasks run speculatively in parallel worker processes and their results
    are folded per task in seed order (_fold): the accepted layouts, tries and rejection counts are the same for any
    number of workers (layout.workers). With project layout.host the whole pass runs on that machine
    (bmkgen/s5_remote.py) and the states come back."""
    ids = [t for t in ids if not states[t]["done"]]
    if not ids:
        return
    if ctx is not None and (w.cfg.get("host") or "local") != "local":
        from .. import s5_remote
        try:
            s5_remote.fill(ctx, w, states, ids, log=log)
            return
        except Exception as e:  # noqa: BLE001 - the remote host is an accelerator: sample here instead
            log(f"[s5] remote sampling on {w.cfg.get('host')} failed ({type(e).__name__}: {str(e)[:300]}); local")
    _fill_parallel(w, states, ids, workers, log)


def _task_limits(w: World, st: dict) -> Tuple[int, Optional[int]]:
    """(max draws, give-up count) of a task (_fill semantics)"""
    t = st["task"]
    irm_mode = w.irm_map() is not None and t.template in IRM_TEMPLATES
    n_try = int(w.cfg.get("n_try_irm", N_TRY_IRM)) if irm_mode else int(w.cfg.get("n_try", N_TRY))
    give_up = int(w.cfg.get("give_up_after", GIVE_UP_AFTER)) if irm_mode else None
    if (getattr(t, "bindings", None) or {}).get("fixed"):
        n_try = 1    # bind.fixed (push / nest / bim, 12-10): every draw is the same layout, the rest are duplicates
    n_try = max(n_try, st.get("tries_cap", 0)) if st.get("tries_cap") else n_try
    return n_try, give_up


def _seed(st: dict, k: int) -> int:
    """seed of the task's k-th draw from now (k = 0: the next one): drawn from the task rng in order and buffered,
    so speculative draws that were not used stay the next draws of a later pass (verify refill)"""
    buf = st.setdefault("seed_buf", [])
    while len(buf) <= k:
        buf.append(int(st["rng"].integers(1 << 30)))
    return buf[k]


def want_layouts(w: World) -> int:
    """layouts sampled per task: per_task, plus the verify reserve when the genie verify runs (all verified in one
    round, the first per_task that pass are kept)"""
    res = 0
    if w.cfg.get("plan_check") and w.cfg.get("verify_expand"):
        r = w.cfg.get("verify_reserve")
        res = VERIFY_RESERVE if r is None else int(r)
    return rules.LAYOUTS_PER_TASK + max(0, res)


def verify_refill_want(w: World, states: Dict[str, dict], st: dict) -> int:
    """layouts a task holds after a verify refill: the passing ones plus enough new draws that, at the task's genie
    pass rate so far, the missing ones are likely all found in the next round. Sampling a draw costs ~10 ms of host
    planning, a verify round ~40 s (fixed cost + the slowest plan, which is a rejected one) whatever its size (48+
    procs), and the old refill drew only the missing count: 12-10 dt_cloth_in s5 doctor probes needed up to 11
    rounds at ~50 % pass. Rate: the task's (pass, verified) with a prior of 2 pseudo-draws at the pooled rate of all
    tasks; floor 0.15. Capped at layout.verify_batch (VERIFY_BATCH_MAX) new layouts; 0 = the old refill."""
    per = rules.LAYOUTS_PER_TASK
    have = len(st["acc"])
    miss = max(0, per - have)
    if not miss:
        return have
    ok_all = sum((x.get("vstat") or [0, 0])[0] for x in states.values())
    n_all = sum((x.get("vstat") or [0, 0])[1] for x in states.values())
    prior = (ok_all + 1) / (n_all + 2)
    ok, n = st.get("vstat") or [0, 0]
    rate = max(0.15, (ok + 2 * prior) / (n + 2))
    cap = w.cfg.get("verify_batch")
    cap = VERIFY_BATCH_MAX if cap is None else int(cap)          # 0: only the missing ones (before 12-14)
    return have + max(miss, min(cap, math.ceil(miss / rate)))


def give_up_any(w: World, n_try: int) -> Optional[int]:
    """draws without an accepted layout after which any task is given up (layout.give_up_any; 0 = never)"""
    g = w.cfg.get("give_up_any")
    if g is not None:
        return int(g) or None
    return max(GIVE_UP_ANY_MIN, int(GIVE_UP_ANY_SHARE * n_try))


def _settled(w: World, st: dict) -> bool:
    """no further draw is folded into this task (and mark it done when it gives up); _fill's loop condition"""
    n_try, give_up = _task_limits(w, st)
    if st["done"] or len(st["acc"]) >= st.get("want", want_layouts(w)) or st["tries"] >= n_try:
        return True
    if give_up and st["tries"] >= give_up and not st["acc"]:
        st["rej"][f"gave_up_after_{give_up}"] = st["rej"].get(f"gave_up_after_{give_up}", 0) + 1
        st["done"] = True
        return True
    ga = give_up_any(w, n_try)
    if ga and st["tries"] >= ga and not st["acc"] and not st.get("tries_cap"):
        st["rej"][f"gave_up_no_layout_after_{ga}"] = st["rej"].get(f"gave_up_no_layout_after_{ga}", 0) + 1
        st["done"] = True
        return True
    return False


def _sim_key(L: Layout) -> dict:
    """what _similar compares (sent to the sampling workers instead of the layouts)"""
    return {"primary_xy": L.params.get("primary_xy"), "stance_xy": L.stance_xy, "robot_xy": L.robot_xy,
            "diverse_xy": L.params.get("diverse_xy")}


def _similar_keys(a: dict, b: dict) -> bool:
    pa, pb = a["primary_xy"], b["primary_xy"]
    d1 = math.dist(pa, pb) if pa and pb else 9
    d2 = math.dist(a["stance_xy"], b["stance_xy"])
    d3 = math.dist(a["robot_xy"], b["robot_xy"])
    ea, eb = a.get("diverse_xy"), b.get("diverse_xy")
    if ea and eb and math.dist(ea, eb) >= DIVERSE_EXTRA_M:
        return False
    return d1 < DIVERSE_M and d2 < DIVERSE_M and d3 < 0.3


def _draw(w: World, t: TaskSpec, seed: int, skip, acc_keys=None, prior=None, feas=None) -> dict:
    """one draw of a task: sample, static checks, plan check - a pure function of (task, seed, World). acc_keys: the
    task's accepted layouts when the draw was issued (_sim_key): a draw similar to one of them is a duplicate when it
    is folded (accepted layouts only grow), so its plan check is skipped (12-04 dfm2: 137 of 173 draws duplicates)"""
    try:
        S = Sampler(w, t, np.random.default_rng(seed))
        S.acc_keys = list(acc_keys or [])        # templates with given layouts (serve_hot_drink, tidy_chain) take the next one
        if w.cfg.get("constraint_gen"):          # bmkgen/s5_constraints.py; a seeded share of the draws stays raw
            from .. import s5_constraints
            S.cg_on = not s5_constraints.raw_draw(w, seed)
        L = S.sample()
    except SampleError as e:
        return {"kind": "sample", "key": "sample: " + str(e).split(" on ")[0].split(" for ")[0]}
    except KeyError as e:
        return {"kind": "binding", "key": f"binding: {e}"}
    L.seed = seed
    if str(seed) in (skip or {}):
        return {"kind": "skip"}
    checks = check_layout(w, t, L)
    L.checks = checks
    bad = [c for c in CHECK_ORDER if not checks[c]["ok"]]
    if bad:
        return {"kind": "bad", "bad": bad, "why": check_why(bad[0], checks)}
    if acc_keys and any(_similar_keys(_sim_key(L), k) for k in acc_keys):
        return {"kind": "ok", "L": L, "dup": True}
    if w.cfg.get("plan_check"):          # computed even if the fold finds a duplicate drawn later (then unused)
        F = None
        if w.cfg.get("feas_prior"):      # layout.feas_prior: skip draws the task's learned gate scores low
            from .. import feas_prior as FP
            F = FP.features(w, t, L)
            sk, sc = FP.skip(feas, F, seed)
            if sk:
                checks["plan"] = {"ok": False, "detail": {"model": "feas_prior", "kind": "feas_skip",
                                                          "score": round(sc, 4), "thr": round(feas["thr"], 4)}}
                return {"kind": "ok", "L": L, "feas_skip": True}
        checks["plan"] = plan_check(w, t, L, prior) if prior else plan_check(w, t, L)
        if F is not None:
            return {"kind": "ok", "L": L, "feat": F}
    return {"kind": "ok", "L": L}


def _fold(w: World, st: dict, d: dict):
    """apply the next draw's result to the task state exactly as the serial loop did"""
    acc, rej = st["acc"], st["rej"]

    def bump(k):
        rej[k] = rej.get(k, 0) + 1

    st["tries"] += 1
    st["seed_buf"].pop(0)
    kind = d["kind"]
    if kind == "sample":
        bump(d["key"])
    elif kind == "binding":
        bump(d["key"])
        st["done"] = True
    elif kind == "skip":
        bump("repair_rejected")
    elif kind == "bad":
        bump(d["bad"][0])
        st.setdefault("why", {}).setdefault(d["bad"][0], d.get("why") or "")
        for c in d["bad"]:
            bump(f"any:{c}")
    else:
        L = d["L"]
        if d.get("feas_skip"):
            bump("feas_skip")
            return
        if d.get("feat") is not None:     # feas_prior label (also for a draw the fold finds duplicate)
            st.setdefault("feas", []).append((d["feat"], int(bool(L.checks["plan"]["ok"]))))
            st.setdefault("feas_new", []).append({"seed": L.seed, "ok": bool(L.checks["plan"]["ok"]),
                                                  "kind": L.checks["plan"]["detail"].get("kind"), "f": d["feat"]})
        if d.get("dup") or any(_similar(L, a) for a in acc):
            bump("duplicate")
            return
        if os.environ.get("BMKGEN_S5_DIAG") and (L.checks.get("plan") or {}).get("detail"):
            dd = L.checks["plan"]["detail"]
            with open(os.environ["BMKGEN_S5_DIAG"], "a") as fh:
                fh.write(json.dumps({"task": st["task"].task_id, "ok": L.checks["plan"]["ok"], "kind": dd.get("kind"),
                                     "error": dd.get("error", "")[:200], "secs": dd.get("secs"),
                                     "replans": [(x["kind"], x["error"][:120]) for x in dd.get("replans") or []],
                                     "stance": [round(float(v), 2) for v in (L.stance_xy or L.robot_xy)[:2]],
                                     "primary": [round(float(v), 2) for v in (L.params.get("primary_xy") or [])[:2]]})
                         + "\n")
        if w.cfg.get("plan_check"):
            if not L.checks["plan"]["ok"]:
                bump("plan")
                k_ = f"plan:{L.checks['plan']['detail'].get('kind') or 'other'}"
                bump(k_)
                # the plan check had no example either: 'plan:ik x118' says the reference solution does not plan
                # but not which motion or by how much, which is the same blind alley the other buckets were in
                d_ = L.checks["plan"]["detail"]
                st.setdefault("why", {}).setdefault(k_, str(d_.get("why") or d_.get("error") or d_.get("step") or d_)[:220])
                return
            if L.checks["plan"]["detail"].get("replans"):
                bump("replanned")
            plug = getattr(w, "_plugin", lambda: None)()   # robot plugin check before acceptance (serial; R1 Pro: the
            cf = plug.s5_accept_check(w, st["task"], L) if plug is not None else None   # cuRobo pre-plan)
            if cf is not None:
                L.checks["plan"] = cf
                bump("plan")
                bump(f"plan:{cf['detail'].get('kind') or 'curobo'}")
                return
        acc.append(L)


def _draw_job(job):
    tid, seed, skip, keys, prior, feas = job
    if feas:
        return _draw(_POOL_W, _POOL_T[tid], seed, skip, keys, prior=prior, feas=feas)
    return _draw(_POOL_W, _POOL_T[tid], seed, skip, keys, prior=prior) if prior else \
        _draw(_POOL_W, _POOL_T[tid], seed, skip, keys)


def _feas_of(w: World, st: dict) -> Optional[dict]:
    """layout.feas_prior: the task's gate (feas_prior.gate) from its labelled draws, refit every feas_refit labels"""
    if not (w.cfg.get("plan_check") and w.cfg.get("feas_prior")):
        return None
    D = st.get("feas") or []
    c = st.get("feas_gate")
    if c is not None and len(D) - c[0] < int(w.cfg.get("feas_refit") or 25) and \
            (c[1] is not None or sum(y for _, y in D) <= c[2]):
        return c[1]
    from .. import feas_prior as FP
    g = FP.gate([f for f, _ in D], [y for _, y in D], w.cfg)
    st["feas_gate"] = (len(D), g, sum(y for _, y in D))
    return g


def _feas_warm(ctx, w: World, states: Dict[str, dict]):
    """layout.feas_warm: labels of earlier runs (artifacts/s5_feas/<task>.jsonl) start each task's gate data"""
    if not (w.cfg.get("feas_prior") and w.cfg.get("feas_warm")) or ctx is None:
        return
    for tid, st in states.items():
        p = ctx.art / "s5_feas" / f"{tid}.jsonl"
        if p.exists():
            rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            st["feas"] = [(r["f"], int(bool(r["ok"]))) for r in rows] + list(st.get("feas") or [])


def _feas_save(ctx, w: World, states: Dict[str, dict]):
    if not w.cfg.get("feas_prior") or ctx is None:
        return
    d = ctx.art / "s5_feas"
    for tid, st in states.items():
        new = st.pop("feas_new", None)
        if new:
            d.mkdir(parents=True, exist_ok=True)
            with open(d / f"{tid}.jsonl", "a") as fh:
                for r in new:
                    fh.write(json.dumps(r) + "\n")


def _prior_of(w: World, st: dict) -> Optional[dict]:
    if not (w.cfg.get("plan_check") and w.cfg.get("plan_mode_prior")):
        return None
    return _mode_prior(st["acc"], int(w.cfg.get("plan_prior_min_acc", 3)), float(w.cfg.get("plan_prior_share", 0.75)))


def _fill_parallel(w: World, states: Dict[str, dict], ids: List[str], workers: int, log=print):
    """speculative draw scheduler: keeps up to ~2 x workers draws in flight, spread over the unsettled tasks (a task
    gets a deeper window once few tasks are left), folds each task's results in seed order"""
    global _POOL_W, _POOL_T
    import time
    t0 = time.time()
    if workers <= 1:
        for tid in ids:
            st = states[tid]
            while not _settled(w, st):
                pr = _prior_of(w, st)
                fz = _feas_of(w, st)
                keys = [_sim_key(a) for a in st["acc"]]
                if fz:
                    _fold(w, st, _draw(w, st["task"], _seed(st, 0), st.get("skip"), keys, prior=pr, feas=fz))
                    continue
                _fold(w, st, _draw(w, st["task"], _seed(st, 0), st.get("skip"), keys, prior=pr) if pr else
                      _draw(w, st["task"], _seed(st, 0), st.get("skip"), keys))
        return
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    import multiprocessing as mp
    _POOL_W, _POOL_T = w, {tid: states[tid]["task"] for tid in ids}
    active = [tid for tid in ids if not _settled(w, states[tid])]
    issued = {tid: 0 for tid in active}       # draws in flight or done but not folded (k = 0 .. issued-1 from now)
    done: Dict[str, Dict[int, dict]] = {tid: {} for tid in active}
    fut_of = {}
    n_draws = n_spec = 0
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            while active:
                cap = 2 * workers
                per = max(2, -(-cap // max(1, len(active))))
                for tid in sorted(active, key=lambda x: issued[x]):
                    st = states[tid]
                    n_try, _ = _task_limits(w, st)
                    while len(fut_of) < cap and issued[tid] < per and st["tries"] + issued[tid] < n_try:
                        k = issued[tid]
                        f = ex.submit(_draw_job, (tid, _seed(st, k), st.get("skip"), [_sim_key(a) for a in st["acc"]],
                                                  _prior_of(w, st), _feas_of(w, st)))
                        fut_of[f] = (tid, k)
                        issued[tid] += 1
                if not fut_of:
                    break
                fin, _ = wait(list(fut_of), return_when=FIRST_COMPLETED)
                for f in fin:
                    tid, k = fut_of.pop(f)
                    n_draws += 1
                    if tid in done:
                        done[tid][k] = f.result()
                for tid in list(active):         # fold every task's results that are next in order
                    st, res = states[tid], done[tid]
                    while 0 in res and not _settled(w, st):
                        _fold(w, st, res.pop(0))
                        issued[tid] -= 1
                        done[tid] = res = {k - 1: v for k, v in res.items()}
                        for f2, (t2, k2) in list(fut_of.items()):
                            if t2 == tid:
                                fut_of[f2] = (t2, k2 - 1)
                    if _settled(w, st):
                        active.remove(tid)
                        n_spec += len(res) + sum(1 for t2, _ in fut_of.values() if t2 == tid)
                        for f2, (t2, _) in list(fut_of.items()):
                            if t2 == tid:
                                f2.cancel()
                                del fut_of[f2]
                        del done[tid]
    finally:
        _POOL_W, _POOL_T = None, {}
    log(f"[s5] sampled {len(ids)} tasks with {workers} workers: {n_draws} draws ({n_spec} speculative unused) "
        f"in {time.time() - t0:.0f} s")


def _verify_rounds(ctx, w: World, states: Dict[str, dict]) -> List[dict]:
    """container pass: the real primitives.expand (genie IK) on every accepted, not yet verified layout of all tasks
    in one batch; failures are dropped and the task resampled (host checks), up to cfg.verify_rounds rounds"""
    from .. import reach_check
    log = []
    for rnd in range(int(w.cfg.get("verify_rounds", 3))):
        plans, where = {}, {}
        for tid, st in states.items():
            for i, L in enumerate(st["acc"]):
                if "verify" in L.checks:
                    continue
                pc = (L.checks.get("plan") or {}).get("detail") or {}
                # the planner cannot plan the template at all: nothing to verify (FEM cloth: the host replica has no
                # cloth op, genie's IK in primitives._plan_cloth decides)
                if pc.get("unsupported") and not st["task"].template.startswith("dfm_cloth"):
                    L.checks["verify"] = {"ok": True, "detail": {"skipped": "plan unsupported"}}
                    continue
                key = f"{tid}#{id(L)}"
                plans.update(reach_check.build_plans(st["task"], {key: L}, w.meta, w.metas(), w.rc))
                where[key] = (tid, L)
        if not plans:
            break
        try:
            scene = ((getattr(ctx.p, "raw", None) or {}).get("scene") or {}).get("usd") if w.cfg.get("drive_clearance") else None
            vh = w.cfg.get("verify_host") or w.cfg.get("host") or "local"
            res = None
            if vh != "local":
                from .. import s5_remote
                try:
                    res = s5_remote.verify(ctx, w, plans, scene, log=ctx.log)
                except Exception as e:  # noqa: BLE001 - the remote host is an accelerator: the local container instead
                    ctx.log(f"[s5] remote verify on {vh} failed ({type(e).__name__}: {str(e)[:300]}); local container")
            if res is None:
                res = reach_check.verify(plans, ctx.out / "tmp_reach", ctx.p.path_map, log=ctx.log, scene=scene,
                                         procs=int(w.cfg.get("verify_procs") or reach_check.EXPAND_PROCS),
                                         plan_timeout=w.cfg.get("plan_timeout_s"))
        except Exception as e:  # noqa: BLE001 - the container is optional: keep the host decision, but say so
            ctx.log(f"[s5] verify_expand failed ({type(e).__name__}: {e}); host plan check stands")
            log.append({"round": rnd, "error": str(e)[:300]})
            ctx.review.add("s5.verify_expand", "s5_layout", "genie IK recheck of the accepted layouts did not run "
                           f"({type(e).__name__}: {str(e)[:200]}); s8 may hit plan errors the host replica missed",
                           source="code", blocking=False)
            break
        refill = set()
        n_bad = 0
        for key, (tid, L) in where.items():
            r = res.get(key) or {"ok": False, "error": "no result"}
            L.checks["verify"] = {"ok": bool(r["ok"]), "detail": {"model": "genie_expand", "error": r.get("error", "")[:1600],
                                                                  "sec": r.get("sec"), "kind": r.get("kind", "")}}
            if not r["ok"]:
                n_bad += 1
                err = str(r.get("error") or "")[:1600]
                ctx.log(f"[s5] verify {tid} {L.name}: {err}")
                st = states[tid]
                st["acc"].remove(L)
                st["rej"]["verify_expand"] = st["rej"].get("verify_expand", 0) + 1
                if r.get("kind") == "posture":            # bmkgen/posture.py: only non-human reference postures
                    st["rej"]["verify_expand:posture"] = st["rej"].get("verify_expand:posture", 0) + 1
                if len(st["acc"]) < rules.LAYOUTS_PER_TASK:   # the verify reserve covers the rest (want_layouts)
                    refill.add(tid)
            vs = states[tid].setdefault("vstat", [0, 0])
            vs[0] += int(bool(r["ok"])); vs[1] += 1
        log.append({"round": rnd, "verified": len(where), "failed": n_bad})
        ctx.log(f"[s5] verify round {rnd}: {len(where) - n_bad}/{len(where)} plannable in genie; resampling {len(refill)} tasks")
        if not refill:
            break
        for tid in refill:
            states[tid]["want"] = verify_refill_want(w, states, states[tid])
        ctx.log("[s5] verify refill: " + ", ".join(f"{tid} {len(states[tid]['acc'])}->{states[tid]['want']}"
                                                   for tid in sorted(refill)))
        _fill_all(w, states, sorted(refill), n_workers(w), ctx.log, ctx=ctx)
    else:
        # the last round's refills were never verified (12-10 sr33 DFM-2: two such layouts went to s8 and failed the
        # same plan error twice): drop them, the task is short in s5 instead of failing in s8
        for tid, st in states.items():
            unv = [L for L in st["acc"] if "verify" not in L.checks]
            for L in unv:
                st["acc"].remove(L)
            if unv:
                st["rej"]["verify_unchecked"] = st["rej"].get("verify_unchecked", 0) + len(unv)
                ctx.log(f"[s5] {tid}: {len(unv)} layout(s) from the last refill not verified (verify_rounds "
                        f"{w.cfg.get('verify_rounds', 3)}): dropped")
    return log


def _similar(a: Layout, b: Layout) -> bool:
    pa, pb = a.params.get("primary_xy"), b.params.get("primary_xy")
    d1 = math.dist(pa, pb) if pa and pb else 9
    d2 = math.dist(a.stance_xy, b.stance_xy)
    d3 = math.dist(a.robot_xy, b.robot_xy)
    ea, eb = a.params.get("diverse_xy"), b.params.get("diverse_xy")    # e.g. the parked cart (cap cart templates)
    if ea and eb and math.dist(ea, eb) >= DIVERSE_EXTRA_M:
        return False
    return d1 < DIVERSE_M and d2 < DIVERSE_M and d3 < 0.3


# ----------------------------------------------------------------------------- negative controls
def booth_backrest_point(w: World, near_xy, hmin=0.85, hmax=1.05) -> Optional[Tuple[float, float]]:
    """the point of the backrest-height furniture (booth backrests ~0.95 m) closest to near_xy, on its outline"""
    from shapely.geometry import Polygon
    from shapely.ops import nearest_points
    best, bd = None, 9e9
    for f in w.meta.furniture:
        if not (hmin <= f.height <= hmax) or len(f.footprint) < 3:
            continue
        P = Polygon(f.footprint).buffer(0)
        d = P.distance(_pt(near_xy))
        if d < bd:
            q = nearest_points(P.exterior, _pt(near_xy))[0]
            best, bd = (q.x, q.y), d
    return best


def negative_controls(w: World, first_ok: dict) -> List[dict]:
    """deliberately bad copies of accepted layouts; each must be rejected by the named check"""
    import copy
    res = []
    for tid, (t, L) in first_ok.items():
        if t.template in ("pick_place", "fetch_from_shelf"):
            st = L.params["sites"][-1]["stance"]                 # stance at the goal table (booth)
            p = booth_backrest_point(w, st[:2])
            if p:
                B = copy.deepcopy(L)
                B.robot_xy = (round(p[0], 4), round(p[1], 4))
                ch = check_layout(w, t, B)
                bad = [k for k in CHECK_ORDER if not ch[k]["ok"]]
                res.append({"name": "robot_start_in_booth_backrest", "task": tid, "robot_xy": B.robot_xy, "expect": "clearance",
                            "failed_checks": bad, "clearance": ch["clearance"]["detail"].get("robot_start"),
                            "rejected_as_expected": "clearance" in bad})
        if t.template == "push_then_load":
            B = copy.deepcopy(L)
            items = np.asarray(B.params["geo"]["items_xy"])
            (prim, f), = [(k, v) for k, v in B.params["floor_objects"].items() if v.get("held")]
            # cart 0.8 m from the drinks, robot behind its handle (same heading as the layout)
            yaw = math.radians(f["yaw_deg"])
            v = np.asarray(f["xy"]) - items
            v = v / (np.linalg.norm(v) + 1e-9)
            cxy = items + v * 0.8
            f["xy"] = [round(cxy[0], 4), round(cxy[1], 4)]
            rxy = cxy - _rot(yaw) @ [f.get("hold_m", 0.78), 0.0]
            B.robot_xy = (round(rxy[0], 4), round(rxy[1], 4))
            ch = check_layout(w, t, B)
            bad = [k for k in CHECK_ORDER if not ch[k]["ok"]]
            res.append({"name": "cart_within_0.9m_of_items_at_t0", "task": tid, "cart_xy": f["xy"], "expect": "judge_t0",
                        "failed_checks": bad, "judge_violations": ch["judge_t0"]["detail"]["violations"],
                        "rejected_as_expected": "judge_t0" in bad})
    return res
