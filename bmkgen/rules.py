"""Experience rules from building the Kosmo tea-room BMKs (open microwave, thermos -> orange, drinks -> cart).

Each rule is a number or a check the generator applies automatically; the comment says which incident it comes from.
Change them here, not in the stages.
"""

# ---------------------------------------------------------------- assets (stage s0/s1)
UP_AXIS = "Z"                      # genie_sim objects came Y-up -> every asset is normalized to Z-up metres
MAX_DYNAMIC_MASS_KG = 30.0         # the shopping cart was authored at 158 kg; anything above this is flagged
MIN_DYNAMIC_MASS_KG = 0.010          # lighter rigid bodies jitter in PhysX at 60 Hz (s1 floor for estimated masses)
# a mass authored in the asset USD outside [lo / F, hi * F] of s1's material estimate is not trusted (12-01: scraper 1.0 kg
# vs 0.04-0.06, chips 0.55 vs 0.04-0.07, paper cup 0.165 vs 0.003-0.006, carton 8.9 vs 0.25-0.46: slipped out of the jaw).
# 1.5 (was 3): the ceramic bowl's 1.06 kg (1.8x the 0.47-0.59 estimate) slid 33 mm down its wall in the s1b grasp
# test; the tea-room fruit / drinks / apple USD masses are all within 0.8-1.16x
USD_MASS_IMPLAUSIBLE_FACTOR = 1.5
USD_MASS_NOTE = "mass_kg authored in the asset USD"   # s0 -> s1 marker
USD_MU_NOTE = "friction authored in the asset USD"     # s0 -> s1 marker: outside the material's mu range -> estimate
GRASP_FINGER_CLEAR_M = 0.015         # a jaw contact needs this much free space outside it along the closing line
GRASP_SUPPORT_CLEAR_M = 0.003        # the lower jaw (contact - finger thickness along the closing axis) stays this far
                                     # above the support plane (12-01: plate rim pinches put a finger 8 mm into the table)
CART_MASS_KG = 12.0               # wheeled containers (BMK1 Kosmo cart)
CART_FLOOR_FRICTION = (0.15, 0.15) # (static, dynamic): rolling approximated when the asset has no wheel joints.
                                   # 0.08 / 0.05 until 12-01: the cart coasted on after every push step and the two
                                   # rim grips had to stop it; the material is on every cart collider (min combine), so
                                   # pad-on-wall friction was 0.05 too -> both hands slid off the 15 mm basket wall
                                   # while turning (cap bim_cart_push L1 s8). 0.15 = K03's tested casters (front 0.10 /
                                   # rear 0.20, ~18 N rolling resistance at 12 kg)
DENSITY_BY_CATEGORY = {            # kg/m^3 of the *solid* volume, used when no mass is provided
    "fruit": 850, "bottle": 1000, "can": 300, "box": 250, "kettle": 350, "cup": 400,
    "cart": 120, "appliance": 400, "default": 500,
}
FRICTION_BY_MATERIAL = {           # (static, dynamic) used when no physics material is provided
    "fruit": (0.5, 0.4), "plastic": (0.5, 0.4), "metal": (0.4, 0.3), "glass": (0.4, 0.3),
    "paper": (0.6, 0.5), "rubber": (0.9, 0.8), "default": (0.5, 0.4),
}
RESTITUTION_DEFAULT = 0.05
# convex decomposition filled the cart basket -> dynamic objects with a cavity get box colliders fitted
# to the walls (or a provided simple collider); single-piece objects get one convex hull
COLLIDER_FOR_CAVITY = "boxes"
COLLIDER_DEFAULT = "convex_hull"
# hinge static friction 0.654 N*m let the microwave door drift open 4-9 deg on a slightly tilted counter
MIN_HINGE_STATIC_FRICTION_NM = 1.5
MIN_SLIDE_STATIC_FRICTION_N = 2.0   # prismatic joints (drawers): joint friction floor (s1b physics.usda); a 1 kg drawer holds on a 10 deg tilt

# ---------------------------------------------------------------- grasps
GRASP_MARGIN_M = 0.010             # object width must be <= gripper max width - margin
GRASP_MIN_FINGER_CLEARANCE_M = 0.015
GRIPPER_FORCE_DEFAULT = 4          # G2m 90d: 4 for small objects (the thermos needed 15)
HANDLE_MIN_THICKNESS_M = 0.012     # the thermos handle was too thin / close to the body for parallel jaws

# ---------------------------------------------------------------- scene (stage s2)
SURFACE_RAY_GRID_M = 0.02          # raycast grid used to find free placement area (free_space_probe)
SURFACE_FLAT_TOL_M = 0.006         # a cell is free when its hit height is within this of the surface height
FURNITURE_CLEARANCE_M = 0.05       # booth backrest reached 13 cm further than the table edge suggested

# ---------------------------------------------------------------- robot (stage s3)
REACH_GRID_M = 0.04
REACH_POS_TOL_M = 0.010            # IK residual above this = not reachable (cart variants failed at 1.1-4.4 cm)
REACH_ROT_TOL_DEG = 10.0
WAIST_YAW_SEARCH_DEG = (-10, 70)   # 40 deg max left the far drink of BMK3 variants unreachable

# ---------------------------------------------------------------- layouts (stage s5)
PLACE_EDGE_MARGIN_M = 0.04         # object footprint must stay this far inside the free polygon
OBJECT_GAP_M = 0.06                # min gap between neighbouring objects on a surface (finger clearance)
ROBOT_START_CLEARANCE_M = 0.05     # robot (incl. arms in the start posture) to furniture at t=0
                                   # (L3/L4 cart starts were 8-37 mm inside the booth backrest)
JUDGE_T0_MARGIN = 1.25             # every distance threshold of the task must be missed by this factor at t=0
                                   # (cart started 0.62 m from the drinks, threshold 0.9 m -> free checkpoint)
ROBUST_PERTURB_M = 0.03            # layout must stay reachable when objects move by this much
ROBUST_PERTURB_DEG = 30.0
REACH_MARGIN_M = 0.03              # targets must be reachable with this much IK slack (not just at the limit)
STANCE_TO_EDGE_M = (0.35, 0.60)    # base centre to support edge distances the stance search tries (G2 footprint 0.75 x 0.64 m)
MIN_NAV_DISTANCE_M = 1.5           # mobile tasks: the robot must really drive (start -> first stance path length)
NAV_GRID_M = 0.05
AISLE_MIN_M = 0.81                 # narrowest aisle the G2m passed in Kosmo
LAYOUTS_PER_TASK = 5
VARIANTS_PER_LAYOUT = 30
EVAL_LAYOUT = "L4"                 # held out (unseen layout) for evaluation, like K01/K03

# ---------------------------------------------------------------- physics check (stage s7)
SETTLE_S = 2.0
PRESETTLE_S = 0.5
DRIFT_MM = 5.0
TILT_DEG = 3.0
PEN_MM = 5.0
PHYSICS_HZ = 120.0
CONTROL_HZ = 30.0

# ---------------------------------------------------------------- oracle (stage s8)
TRANSIT_CLEAR_M = 0.15             # lift over the tallest remaining neighbour by this much
LAST_ITEM_LOW_TRANSIT_M = 0.03     # nothing left to clear: cross just above the pre-grasp height
PRE_GRASP_BACK_M = 0.10
LIFT_M = 0.10
OPEN_FINGERS_BEFORE_DETACH = True  # detaching first made PhysX de-penetrate and fling the bottle
ORACLE_RUNS = 3                    # every layout: 3 runs, results must be identical (determinism)

# ---------------------------------------------------------------- judge (stage s9)
T_MAX_FACTOR = 2.0                 # t_max = oracle duration x 2 (rounded up to 10 s)
T_HOLD_S = 2.0
NULL_POLICIES = ("stand_still", "flail", "declare_done")   # must all fail with the expected tags
# s9 flail null policy: sweep this many seconds, then hold still (early stop fast-forwards the judge to t_max). History
# 2026-11-26..29: 105 flail episodes, all ran the full t_max (7200 steps = 240 s), none reached any checkpoint (all
# timeout + never_grasped); 0 = sweep for the whole episode (oracle.flail_s overrides)
FLAIL_S = 60.0

# ---------------------------------------------------------------- process
# change one thing -> rerun only what depends on it; the pipeline hashes every stage's inputs
FREEZE_TASK_BEFORE_LAYOUT = True   # thermos -> orange late change cost every downstream stage

# ---------------------------------------------------------------- physics parameters (stage s1b)
# assets often come without physics: estimate (code + LLM), check plausibility, verify + calibrate in Isaac
PHYS_DENSITY_RANGE = (50.0, 3000.0)        # kg/m^3 on the solid (convex hull) volume
PHYS_DENSITY_RANGE_HOLLOW = (10.0, 3000.0) # containers / articulated cabinets: the hull is mostly air
PHYS_MU_RANGE = (0.05, 1.2)
PHYS_RESTITUTION_RANGE = (0.0, 0.6)
PHYS_HINGE_FRICTION_NM_MAX = 6.0
PHYS_AGREE_FACTOR = 1.5                    # code and LLM estimates agree within this factor -> their mean
PHYS_CALIB_ROUNDS = 3
FLOOR_SPAWN_CLEAR_M = 0.03                 # s5: objects standing on the floor (carts, floor containers) spawn this far
                                           # above scene floor_z; the scanned Kosmo floor runs -1.1 .. +2.8 cm (12-01:
                                           # a cart spawned 2 mm above floor_z sat 5 mm inside the floor at its high side,
                                           # depenetration slid it 17 cm in s7). The settle before the episode drops it.
CART_PUSH_MAX_TURN_DEG = 75.0              # s5 push_then_load / bim_cart_push: heading change from the start to the
                                           # push end (12-01 cap cart: 55 deg pushed fine 3 of 3, through 117 deg the cart
                                           # over-rotated after every stop-go push step and pulled out of the rim grips)
PHYS_CART_MASS_BOUNDS = (6.0, 30.0)        # wheeled container (rolling approximation) calibration range
PHYS_CART_FLOOR_MU_BOUNDS = (0.03, 0.2)
PHYS_INCLINE_MU_TOL = 0.3                  # slide angle: |tan - mu| <= tol * mu + 0.03
PHYS_GRASP_SLIP_MM = 5.0                   # lift + hold 3 s + shake in the G2 gripper
PHYS_GRASP_ROT_DEG = 5.0
# the load may first sag into the grip once (lift + 0.5 s) and must then stay put: PHYS_GRASP_SLIP_MM / _ROT_DEG are
# measured from that pose. 12-01: the bowl's wall slid 32 mm into the jaw (same at 0.54 and 1.06 kg), wedged there and
# moved < 0.4 mm in the carry tugs; tool_carry carried it 2/2
PHYS_GRASP_SAG_MM = 40.0
# judge hook (evaluate_sim_bmk geniesim_hook): "holding" = finger contact and the gripper joint this far (rad) from its
# open end. The hook's default 0.15 is the omnipicker calibration; on the G2 jaw a 65 mm lemon closes it only 0.141
# (12-01: per_attr_pick 0/2, the lemon in the bowl but grasp_1 never fired). Open fingers sit within 1e-5 of the
# limit, the widest graspable object (max width - GRASP_MARGIN_M) closes ~0.055. s8 passes it as BMK_GRIP_DELTA and
# genie_task.write_contract writes it as the contract's grip_delta, so exported packages carry it (the hook reads it
# from the contract since evaluate_sim_bmk branch grip-delta-contract; older hooks ignore the key and use 0.15)
JUDGE_GRIP_DELTA = 0.03
PHYS_GRASP_PUSH_MM = 10.0                  # closing pushed the thermos 13.6 mm away when the pinch was too deep
PHYS_CARRY_ACC = 1.0                       # m/s^2, G2 base acceleration while carrying
PHYS_PLACE_ROLL_M = 0.02                   # round fruit must not roll away after release (flat and 1 deg tilt)
PHYS_DOOR_FORCE_N = (5.0, 40.0)            # handle force that opens the door 60 deg within 3 s
PHYS_DOOR_DRIFT_DEG = 1.0                  # closed door, support tilted 1 deg, 2 s (microwave drifted 4-9 deg)
PHYS_PUSH_MAX_N = 60.0                     # cart 25.7 kg on mu 0.5 could not be pushed
PHYS_PUSH_MIN_N = 2.0                      # ... and must not roll away by itself
PHYS_PUSH_TIP_DEG = 5.0
PHYS_GPU_FREE_MB = 4000                    # the workstation GPU is shared

# ---------------------------------------------------------------- oracle on generated tasks (stage s8, 2026-11-26)
BASE_LINK_Z_M = 0.04               # IK frame base_link is 4 cm above the floor (hook: gripper centre world z - base frame z
                                   # = 0.0385); world z used as base z put grasps 3.6 cm high and dropped placed objects 4 cm
FINGER_TIP_BELOW_CENTER_M = 0.05   # G2 90d fingertips below gripper_*_center_link (closed on 5-6 cm bottles: 0.039-0.049)
GRASP_SUPPORT_CLEAR_M = 0.015      # top grasp: fingertips at least this far above the support surface
SHELF_HEADROOM_M = 0.60      # shelf front grasp: a layer above within this height -> grasp level from the aisle side
                             # (a top grasp needs object + pre-grasp + gripper + wrist > 0.5 m; store layers 0.45-0.48 m)
SIDE_GRASP_MIN_ABOVE_SUPPORT_M = 0.035   # side grasp: gripper centre at least this far above the support surface
CARRY_SCENE_CLEAR_M = 0.04         # carried object + arm vs static scene colliders along the drive (grape juice L0 hit a
                                   # booth backrest: nav paths only keep the base 0.37 m clear, the hand is 0.6 m forward)
CARRY_STRICT_BRANCHES = 12         # grasp branches tried with the clearance requirement before taking the best clearance
CARRY_DRIVE_STEP_M = 0.4           # base step per inference while holding (free driving: 1.0 m -> up to 0.9 m/s)
CARRY_DRIVE_YAW_DEG = 30.0
CARRY_DRIVE_CHUNK = 30             # control steps per inference while holding (free driving: 90)

# ---------------------------------------------------------------- arm-aware drive clearance (stage s5, 2026-11-26)
DRIVE_SCENE_CLEAR_M = 0.04         # base box + both arms (+ held object) vs static scene colliders along every drive leg
                                   # (cola L1 fell in a 0.78 m bar aisle: the idle left arm stood 0.46 m out to the side
                                   # and the base turned while driving; s5 only kept the base centre 0.37 m clear)
G2_BASE_BOX_M = ((-0.375, -0.318, 0.0), (0.382, 0.318, 0.35))   # wheeled base in base_link (robot USD bbox of
                                   # /genie/base_link: x -0.375..0.382, y +-0.318, z 0.038..0.39 above the floor)
FLOOR_OBJ_DRIVE_CLEAR_M = 0.10    # s5: base box vs the layout's floor objects (obstacles) along every drive leg
DRIVE_WIDE_PATH_EXTRA_M = 0.06     # s5 re-plan: A* with the nav radius + this when no yaw profile clears a leg
DRIVE_REPLAN_MAX = 10              # s5 re-plan attempts (yaw profile / wider path per failing leg) per layout

# ---------------------------------------------------------------- acceptance batch fixes (stage s8, 2026-11-27)
# Round fruit slipped out in lift / carry (orange 5 of 10 layouts lost:grasp / never_grasped, 11-26 batch, e.g. run
# 20261126-131354 orange center_north L0): the support clamp (fingertips FINGER_TIP_BELOW_CENTER_M + GRASP_SUPPORT_CLEAR_M
# above the table) lifted the top grasp of the 6.4 cm orange to its top (gripper centre 3.2 cm above the centre, grip
# stopped at -0.19, pads on the upper hemisphere). The hand-made K02 orange (6/6, force 4 and 8) grasped 1.5 cm above the
# centre and 1 cm forward (pad -0.024 in a frame that used world z as base z, +0.0385 = +0.0145) with the fingertips
# a few mm above the table: pads wrap below the equator.
ROUND_SPHERE_MAX_ASPECT = 1.3      # "round" (|sx - sy| < 1 cm) object with height <= this x width = sphere-like (fruit)
ROUND_GRASP_ABOVE_CENTER_M = 0.015 # sphere-like top grasp: gripper centre this far above the object centre
ROUND_TIP_CLEAR_M = 0.003          # ... fingertips (width-dependent depth, finger_tip_depth) at least this above the support
# G2 90d finger linkage (URDF G2_crsB_90D: outer_joint1 pivot x 0.030141 z 0.10415 in gripper_r_base_link, support joint
# 0.040359 / 0.037365 further, 0.91 rad closing travel; max opening 89.6 mm): the fingertip moves along the approach
# axis as the jaw width changes. FINGER_TIP_BELOW_CENTER_M was measured closed on 5-6 cm bottles -> reference width.
G2_FINGER_PIVOT_X_M = 0.030141
G2_FINGER_PIVOT_Z_M = 0.10415
G2_FINGER_LINK_M = (0.040359, 0.037365)
G2_FINGER_PAD_INSET_M = 0.025841   # pivot x + link x - pad face = half the max opening (0.0448)
FINGER_TIP_REF_WIDTH_M = 0.055
# Tall bottles knocked over before the grasp (grape / orange juice 16.7 cm, 4 of 50 layouts, e.g. run 20261126-141908
# grape juice bar L0): the pre-grasp 0.12 m above a centre grasp left the open fingertips 4 mm above the bottle top,
# the joint-space approach ended moving sideways at that height and pushed the bottle 10 cm (descend fix saturated at
# +-3 cm, gripper closed on air). Top grasps: pre-grasp high enough that the fingertips clear the object top.
PRE_GRASP_TOP_CLEAR_M = 0.03       # open fingertips (FINGER_TIP_BELOW_CENTER_M below the centre) above the object top
# orange juice booth_west L0 (run 20261126-145053) fell 4 s into the first leg: one 2.4 m waypoint with a 50 deg turn,
# the executor clamped translation to 1.0 m per inference but sent the whole 50 deg turn at once (yaw reached -111 vs
# -88 planned, then tipped near the booth). s5's "blend" yaw profile assumes yaw proportional to path length.
DRIVE_YAW_PROPORTIONAL = True      # per-inference yaw command = remaining turn x (translation step / remaining distance)
# judge t_max from the measured oracle duration (11-26 batch: oracles used 45-96 s of control steps; the s4 guess was a
# flat 120 s per template): t_max = max successful oracle duration (control steps / hz) x T_MAX_FACTOR, rounded up
T_MAX_ROUND_S = 10.0
T_MAX_MIN_S = 30.0

# ---------------------------------------------------------------- s5 approach / cross-body rules (stage s5 + oracle, 2026-11-28)
# never_grasped, side class (5 of 11 never_grasped in the 11-26..28 batches, 4 with the target beside the robot, base
# x 0.14-0.19 / y -0.65..-0.78, e.g. cola south_booth_middle L2 run 20261128-041039, cola bar_inner L4 run
# 20261128-035844): the joint-space approach home -> pre-grasp swept the open gripper through the table edge (URDF
# collision meshes of arm_r_link3..gripper 0.000-0.019 m from the static scene; the arm then stalled at joint error
# 0.48-0.75 rad). Successful runs keep >= 0.020 m (mesh) / the wrist..gripper-centre axis >= 0.034 m. primitives.expand
# skips approach branches below this, reach_check.HostPlanner (s5 plan check) the same, so s5 resamples such layouts.
APPROACH_AXIS_SCENE_CLEAR_M = 0.03   # wrist (link6) .. flange .. gripper centre axis vs static scene along the approach
# never_grasped, midline class (4 of 11: cola center_south L2 run 20261127-032448_oracle_r1, grape center_south L4,
# grape booth_west L1, orange center_south L3): targets at base y -0.17..+0.03 (not on the left), the IK branch turns
# arm joint 1 by ~2.4 rad and the right hand swings across the chest to y +0.15..+0.30 (the reported "left" position
# is where the hand stalled, joint error 0.47-1.15 rad, against the tucked left gripper / torso). The commanded paths of
# the successful runs in that region cross the same space (kinematic hull penetration of the left gripper 0-3.5 cm in
# both groups), so no geometric clearance threshold separates them (approach scene clearance 0.116-0.151 m too).
# Those layouts predate the IRM sampler (11-27): of the 215 pick_place layouts it kept on 11-27, 0 % have the grasp
# target at base y > -0.2 and 7 % at y > -0.3 (94 are side reaches, see above), so the class no longer arises. The IRM
# keeps an optional soft stance penalty for targets towards the midline, off by default: at weight 0.35 it pushed
# borderline tasks into worse stances (full s5 11-28: 41 kept tasks at 0.35 vs 42 at 0, orange booth_east -> bar_inner
# lost its 5 layouts) with no midline layouts left to remove. Penalty = w x clip((y_side - IRM_MIDLINE_Y_M) / IRM_MIDLINE_RAMP_M, 0, 1),
# y_side = target base y mirrored for the left arm; project layout.irm_midline_w sets w.
IRM_MIDLINE_Y_M = -0.30              # grasp target base y (mirrored for the left arm) above which the penalty starts
IRM_MIDLINE_RAMP_M = 0.25            # ... full penalty at IRM_MIDLINE_Y_M + this (-0.05 m)
IRM_MIDLINE_W = 0.0                  # default weight (units of the IRM cell score, W_IRM = 1): off
# ---------------------------------------------------------------- physics ranges + solver settings (s1 / s1b / s7 / s8 / s10, 2026-11-28)
# Asked for numbers directly, language models give unreliable masses / friction coefficients (2025-26 evaluations of
# LLM physical-parameter estimation); here the LLM only names a material class + structure, code computes the values
# from the mesh and these tables, and the spread of N independent answers becomes the parameter range (Phys2Real:
# weight a prior by its uncertainty; BayesSim / DROPO: randomize over a parameter distribution, not one value).
PHYS_LLM_VOTES = 3                 # same material question asked N times (project physics.llm_votes, 3-5)
# material -> density (lo, nominal, hi) kg/m^3 of the material itself, friction (lo, nominal, hi) static mu against a
# wood / laminate table, dynamic = static x mu_d_ratio, wall thickness of a hollow object of this material (m).
# Densities: Engineering ToolBox "Densities of solids" (PP 900, HDPE 950, PET 1380, glass 2400-2600, aluminium 2700,
# steel 7850, paper / cardboard 500-900, wood 400-800, rubber 900-1300, ceramic 2000-2500); fruit flesh 800-1000
# (apples float: ~800; citrus ~950). Static friction ranges: Engineering ToolBox "Friction coefficients" (plastic /
# glass / metal / rubber / wood on wood, dry) clipped to the PhysX range; the nominals keep FRICTION_BY_MATERIAL
# (BMK1-verified values) so assets estimated before keep their friction. Wall thickness: PET bottle 0.3-0.5 mm, can
# 0.1 mm, glass 2-4 mm, sheet metal of appliances ~1 mm, cardboard ~1.5 mm.
PHYS_MATERIALS = {
    "plastic":  {"density": (900.0, 1050.0, 1400.0), "mu": (0.30, 0.50, 0.60), "mu_d_ratio": 0.8, "wall_m": 0.0005},
    "glass":    {"density": (2400.0, 2500.0, 2600.0), "mu": (0.25, 0.40, 0.50), "mu_d_ratio": 0.75, "wall_m": 0.003},
    "steel":    {"density": (7750.0, 7850.0, 7950.0), "mu": (0.25, 0.40, 0.60), "mu_d_ratio": 0.75, "wall_m": 0.0008},
    "metal":    {"density": (2700.0, 5000.0, 7900.0), "mu": (0.25, 0.40, 0.60), "mu_d_ratio": 0.75, "wall_m": 0.001},
    "aluminium": {"density": (2650.0, 2700.0, 2750.0), "mu": (0.25, 0.40, 0.55), "mu_d_ratio": 0.75, "wall_m": 0.0001},
    "paper":    {"density": (500.0, 700.0, 900.0), "mu": (0.40, 0.60, 0.70), "mu_d_ratio": 0.83, "wall_m": 0.0015},
    "wood":     {"density": (400.0, 600.0, 800.0), "mu": (0.30, 0.45, 0.60), "mu_d_ratio": 0.8, "wall_m": 0.01},
    "rubber":   {"density": (900.0, 1100.0, 1300.0), "mu": (0.70, 0.90, 1.10), "mu_d_ratio": 0.89, "wall_m": 0.003},
    "ceramic":  {"density": (2000.0, 2300.0, 2500.0), "mu": (0.30, 0.45, 0.60), "mu_d_ratio": 0.8, "wall_m": 0.005},
    "fruit":    {"density": (800.0, 900.0, 1000.0), "mu": (0.35, 0.50, 0.65), "mu_d_ratio": 0.8, "wall_m": 0.0},
}
PHYS_LIQUID_DENSITY = (1000.0, 1030.0, 1060.0)    # water .. juice / soda (sugar 10-12 %)
# structure of the object (LLM answer) -> how the mass is computed from the solid (hull / watertight) volume V and
# the hull surface area A:  solid: rho V;  filled_liquid: rho A t + rho_liq (V - A t) fill;  hollow_empty: rho A t;
# frame / appliance (mostly air inside the outer shape): rho V f with the structure's volume fraction below
PHYS_STRUCTURES = ("solid", "filled_liquid", "hollow_empty", "frame", "appliance")
# material volume share of the convex hull (lo, nominal, hi). frame = wire / tube construction (shopping cart: 12-15 kg
# of steel in a ~0.2 m^3 hull = 0.8 %); appliance = sheet-metal housing with parts inside (microwave 12.9 kg in a
# 0.044 m^3 hull = 3.7 % steel). Calibrated on the two Kosmo assets of this kind (s1 vote run 2026-11-28).
PHYS_VOLUME_FRACTION = {"frame": (0.003, 0.008, 0.015), "appliance": (0.02, 0.04, 0.07)}
PHYS_FILL_DEFAULT = 0.9            # filled_liquid without a usable fill answer (sealed retail drinks ~0.9-0.95)
PHYS_FILL_SPREAD = 0.1             # +- added to the fill answers' spread for the mass range
PHYS_RESTITUTION_RANGE_DEFAULT = (0.0, 0.05, 0.15)   # table-top drops of the BMK objects: 0-0.1 (no bounce observed)
PHYS_MIN_MATERIAL_AGREEMENT = 0.6  # fewer equal answers than this share -> review item (range = union of the answers)
PHYS_MAX_REL_RANGE = 1.0           # mass range (hi - lo) / nominal above this -> review item

# s1b robustness: the tests that depend on mass / friction are rerun at the lower corner (every ranged parameter at
# its lower bound) and the upper corner; a failing corner is pulled halfway to the nominal value, at most this many
# times, then that side is fixed to the nominal value and a review item says so.
PHYS_RANGE_TESTS = ("settle", "grasp_hold", "carry", "place_roll", "push")
PHYS_RANGE_NARROW_ROUNDS = 2
PHYS_RANGE_PARAMS = ("mass_kg", "static_friction", "dynamic_friction", "restitution")

# PhysX solver settings per object class, as calibrated in evaluate_sim_bmk kosmo/physics/physics_overrides.usda
# (BMK1, 2026-11-24/25): drinks 16 position / 2 velocity iterations, CCD, max depenetration 1 m/s, contact offset 4 mm
# rest 0 (no flinging on de-penetration, fast drops into the thin basket floor); thermos articulation 32 / 4,
# depenetration 0.5; shopping cart 16 / 2, depenetration 1.0, caster contact offset 1 cm; microwave cabinet
# articulation 4 velocity iterations: PhysX default 1 let the cabinet twist ~29 deg and the door swing to 32.7 deg
# during the 0.5 s settle at 200 Hz (G1 floating base, maxinsights 2ad4c5b). None = leave the asset / PhysX default.
SOLVER_BY_CLASS = {
    "small_rigid": {"pos_iters": 16, "vel_iters": 2, "ccd": True, "max_depenetration": 1.0,
                    "contact_offset": 0.004, "rest_offset": 0.0},
    "articulated": {"pos_iters": 32, "vel_iters": 4, "ccd": False, "max_depenetration": 0.5,
                    "contact_offset": None, "rest_offset": None},
    "wheeled_container": {"pos_iters": 16, "vel_iters": 2, "ccd": False, "max_depenetration": 1.0,
                          "contact_offset": 0.01, "rest_offset": 0.0},
    # (12-01: an angular_damping 8/s tried here did not help - the L1 cause was crabbing into a booth edge - and it
    # resisted the turns the robot makes while pushing; removed)
    "large_rigid": {"pos_iters": 16, "vel_iters": 2, "ccd": False, "max_depenetration": 1.0,
                    "contact_offset": None, "rest_offset": None},
    # robot: what the robot USD runs with, recorded in the physics card and kept in the s1b gripper rig (genie loads
    # its own robot USD; generative-sim-bmk does not edit it). G2 robot_full_body_collision.usda: articulation root /genie has
    # no iteration counts (PhysX defaults 32 / 1), /genie/base_link authors 32 / 1 (checked 2026-11-28).
    "robot": {"pos_iters": 32, "vel_iters": 1, "ccd": False, "max_depenetration": None,
              "contact_offset": None, "rest_offset": None},
}
SMALL_RIGID_MAX_MASS_KG = 3.0      # graspable-size objects (s1b grasp tests use the same limit)
# articulated warm-up hold (s1b, every articulated asset): free on a table at the project's physics rate, settle
# PHYS_WARMUP_S like genie's warm-up, every joint must stay within PHYS_WARMUP_JOINT_DEG of its start
PHYS_WARMUP_S = 0.5
PHYS_WARMUP_HOLD_S = 1.5
PHYS_WARMUP_JOINT_DEG = 1.0
PHYS_INCIDENT_HZ = 200.0           # the microwave 32.7 deg incident ran at 200 Hz (regression test condition)
PHYS_TEST_WORKERS = 3              # s1b: parallel Kit processes for the test scenes (project physics.workers); with
                                   # the corner tests one process took 180 s for the 7 Kosmo assets (old tests: 98 s)
GENIE_PHYSICS_STEP_DEFAULT = 60    # = genie_task.G2_DEFAULTS["physics_step"] (app.physics_step of every G2m task yaml;
                                   # hook diag: 16380 ticks in 273 s); s1b used a fixed PHYSICS_HZ 120 before

# ---------------------------------------------------------------- in-hand drops (stage s8 oracle, 2026-11-28)
# Second acceptance (code 24ca9ef, 11-28): 40 of 214 pick_place oracle runs ended lost:grasp / dropped_in_transit.
# From the hook states.jsonl (object / gripper / base per frame) + server logs, NOT a grip-force problem: in every run
# that held the object its pose in the hand stayed constant (< 2 mm) through lift and carry until a contact event.
# Causes, measured:
#  1. palm jam (bottles 16.7 cm, cola 11.5 cm): top grasps at the object centre (s1 grasp pos) need 8.3 cm of the
#     bottle above gripper_*_center_link, the swiftpicker palm (URDF base_link mesh top z 0.127, centre link 0.178)
#     is 5.1 cm above it -> every bottle descend stalled 1.3-5.3 cm above the planned grasp (median joint error
#     0.036-0.061 rad vs 0.001 for the orange) with the palm pressing the cap at 130-340 N; the lift trajectory then
#     restarted from the planned (lower) grasp and pushed down again: grape juice bar_inner L2 run 20261128-042930
#     squirted out after 12 s of pressing; off-centre jams shoved bottles 10-13 cm. Place used the same wrong in-hand
#     offset: the bottle reached the table early, the 0.10 m retreat from the planned (lower) hand left the open
#     fingers around the neck, "released" never held (4 bottle runs judged lost at the release).
G2_PALM_ABOVE_CENTER_M = 0.051     # swiftpicker palm face above gripper_*_center_link (URDF base_link.STL max z)
TOP_GRASP_PALM_CLEAR_M = 0.010     # top grasp: object top at least this far below the palm
#  2. approach sweep: the joint-space approach home -> pre-grasp dips the hand to the object's height 10-35 cm beside
#     it before rising to the pre-grasp (cola bar_inner L1 run 20261128-064541: hand z 0.61-0.67 in base_link at y
#     -0.34..-0.59 next to a can at z 0.56-0.68) and the open fingers hit and shoved the object 9-13 cm (12 runs).
#     Approaches whose open gripper (centre .. fingertips, inflated by the open half-width) enters the object's
#     cylinder + margin are replaced by a hover route: joint-space to a point above the pre-grasp, vertical down.
GRIPPER_OPEN_HALF_M = 0.055        # open fingers: half opening 0.0448 + finger thickness
APPROACH_OBJECT_CLEAR_M = 0.015    # open gripper vs the target object's cylinder (xy radius and top) on the approach
APPROACH_HOVER_M = (0.10, 0.20, 0.30)   # hover heights above the pre-grasp tried for the hover route
#  3. retreat after release: the open fingertips must rise above the object top
RELEASE_TIP_CLEAR_M = 0.02         # fingertips this far above the released object's top after the retreat
#  4. the executor starts vertical lift / retreat trajectories at the measured hand height (skips leading points below
#     it), so a hand that stalled above the planned pose is not pushed down into the object / table first
LIFT_START_TOL_M = 0.003

# ---------------------------------------------------------------- carry drive collisions (stage s8 oracle, 2026-11-28 night)
# 4-5 of the 40 drops: the carried object hit furniture while the base drove (contact force on the object 50 ->
# 125-173 N, the fingers were pushed open), e.g. cola center_north -> booth_middle L0 run 20261128-042324. With
# CARRY_DRIVE_STEP_M 0.4 m / CARRY_DRIVE_YAW_DEG 30 per 1 s inference the base peaked at 0.75 m/s and 60-96 deg/s
# (median over 119 carrying runs, successes and drops alike) and left the planned polyline by 12 cm (median) /
# 20-25 cm (p90) while the planner keeps the swept object + arm only CARRY_SCENE_CLEAR_M (4 cm) off the scene.
# Holding an object: half the translation and 40 % of the turn per inference. Same 41 layouts on the 4-GPU devbox (11-29):
# 0.4 / 30: oracle ok 30, lost:grasp 7, carrying peaks 0.75 m/s / 62 deg/s (median); 0.2 / 12: ok 32, lost:grasp 3
# (0.42 m/s / 28 deg/s; 2 of the 3 were the episode ending at the card t_max right at the release); 0.3 / 18: ok 30,
# lost:grasp 6. The card t_max (3600 steps) binds: successful oracles use 2250-2670 steps (median), 0.2 / 12 adds
# ~400; s8 runs with the card t_max (s9 calibrates it only after a success), so s8 needs its own budget.
CARRY_HOLD_STEP_M = 0.2            # base step per inference while holding (was CARRY_DRIVE_STEP_M)
CARRY_HOLD_YAW_DEG = 12.0          # base turn per inference while holding (was CARRY_DRIVE_YAW_DEG)
# Approach stalls (8 of the 40 drops, joint error 0.45-0.74 rad at the end of the approach, the hand 30-40 cm short
# of the target, no scene contact in the hook and no self-collision flag): neither the arm's scene clearance along the
# planned approach (forearm / wrist / gripper capsules vs SceneCloud: stalled 0.03-0.2 m, successes overlap) nor the
# elbow keep-out / wrist position separate them from the 204 completed approaches, so s5 cannot reject them in
# advance. The executor recovers instead: on a stalled approach it backs off along the executed part and takes the
# hover route primitives prepared (approach step "alt"). 11-29 check (41 layouts): triggered on 1 layout (orange
# bar_inner -> center_south L4, joint error 0.93-0.95 rad), the hover route stalled as well; root cause still open.
APPROACH_STALL_JERR = 0.1          # rad: approach waypoint timed out with this joint error = stalled
# Orange "placed" failures (6 of the 40, judged lost:grasp at the release): the orange rests on the island top at
# the s2 height (centre z 0.783 in every run, untilted AABB bottom 0.7500 = goal_top_z 0.75; goal_top_z = s2's
# median ray height of the surface, correct), but it was tipped ~35 deg by an open finger during the descend (top
# grasp shifted TOP_GRASP_FWD_M along the closing axis: 5-10 mm vs 7.8 mm finger clearance) and the judge's AABB of
# the tipped mesh reaches 2.3 cm below the top (> on_polygon gap 2 cm). primitives now shifts only along the pads.

# BEHAVIOR-1K (OmniGibson) object USDs, 2026-11-29 feasibility run: base_link plus virtual "meta__<kind>_*" links
# (fillable volume, toggle button, heat source ...) on fixed joints under an articulation root, and a placeholder
# mass of 1 kg on base_link (OmniGibson sets mass from the category density at load). s0 ignores the meta links,
# treats the object as one rigid body and flags the mass for s1 (volume x density).
OMNIGIBSON_META_LINK_PREFIX = "meta__"

# s7: a scene-provided object (not placed by bmkgen) that drifts / tilts beyond DRIFT_MM / TILT_DEG fails the layout only
# when it starts within this xy distance of a placed object (it may be pushed by it); farther ones are scene defects
# (genie_sim laboratory_2 clutter tips over by itself in every layout, 2026-11-29) reported as s7 "scene_unstable".
S7_SCENE_NEAR_M = 0.25

# s7: a placed object whose first recorded height differs from its placement by more than this fell (or was pushed up)
# before the settle window: the cola of the home_b_aligned feasibility run started on the floor (table collider off).
S7_START_DZ_M = 0.03

# s2 sim support probe (bmkgen/sim_support.py): vertical PhysX rays against the simulator's own colliders on every
# surface; s4 / s5 drop cells that cannot hold an object. Feasibility run 2026-11-29: home_b kitchen cabinet collider
# 3 cm above its mesh (convexDecomposition), laboratory "stool" = chair whose convex hull slopes seat -> backrest.
SUPPORT_GRID_M = 0.02            # ray spacing
SUPPORT_DZ_M = 0.01              # |collider top - surface top_z| above this: the cell does not support the object
SUPPORT_MAX_SLOPE_DEG = 8.0      # steeper collider normal: objects slide (the chair hull)
SUPPORT_RAY_ABOVE_M = 0.08       # ray start above top_z (s2 surfaces have >= 10 cm free space above)
SUPPORT_RAY_BELOW_M = 0.10       # ray length below top_z (no hit within: a hole in the collider)
SUPPORT_CELL_PAD_M = 0.005       # bad cells grow by this before they are cut from the free region

# s1: with s0 cavity box colliders, a grasp is kept only when both finger contacts lie within this distance of a box
# (measuring jug: every grasp was on the handle, which has no collider; the fingers closed on nothing, 2026-11-29)
GRASP_COLLIDER_TOL_M = 0.004
GRASP_COLLIDER_STROKE_M = 0.012   # scan this far beyond each finger contact along the closing line
# grasps on kept provided colliders (a cup handle next to the cavity boxes): the G2 finger pads are 23 mm wide (support
# link +-11.5 mm along the jaw axis, robot_full_body_collision.usda); the grasp moves out along that axis until the pads
# clear the body boxes by HANDLE_PAD_CLEAR_M. 12-06 ego cup (handle bar 9 mm, 4 mm from the body): centred on the bar
# the pads hit the body and pushed the cup 19 mm (s1b close_push); 6-7.5 mm further out: push 0.7 mm, slip 0.4 mm, held
G2_PAD_HALF_WIDTH_M = 0.0115
HANDLE_PAD_CLEAR_M = 0.0015
SUPPORT_MAX_SHIFT_M = 0.05       # a uniform collider offset up to this moves the surface to the simulator height; more: cells cut

# ---------------------------------------------------------------- small / low objects dropped at the lift (stage s8 oracle, 2026-11-29)
# feas3_fine / feas4_deformable acceptance (code 449b6d6 + feas patch, batches 20261129_141057 / _141055 on the 4-GPU devbox):
# 13 of 14 lost:grasp runs lost the object 1.8-6.6 s after the grip closed, while the arm lifted, base at rest (hook
# states.jsonl: base speed 0.00, object never rose) - none in the drive. Not friction / grip force: the pads never
# held the object. The support clamp (gripper centre >= support + FINGER_TIP_BELOW_CENTER_M + GRASP_SUPPORT_CLEAR_M =
# 6.5 cm) left the real closed fingertips 2.0 cm above the support: pen (2.0 cm tall) and screwdriver (2.6 cm) runs
# closed fully (finger joint -0.908, contact force 0.1-1 N = weight only; pen L1 run 20261129-062103: support_link
# bottom 2.2 mm above the pen top), the 3 cm sponge was pinched at its top edge (q -0.44, 36-44 N, slid out on the lift).
# Measured fingertip depth (lowest point of gripper_r_support_link1/2 below gripper_r_center_link, hand pointing down)
# vs finger joint q over 62 oracle runs / 29k frames (feas2/3/4 hooks, spread p10-p90 <= 1 mm except q -0.7: 2 mm);
# jaw gap = support-link centre distance - 0.028 m (0.0897 m open, 3.2 mm closed as the s1b rig reports):
#   q   0.00 -0.10 -0.20 -0.30 -0.40 -0.45 -0.50 -0.60 -0.75 -0.90
#   d  .0271 .0309 .0347 .0378 .0395 .0411 .0420 .0434 .0447 .0445
# FINGER_TIP_BELOW_CENTER_M / finger_tip_depth (0.050 at 55 mm, 0.055 closed) are ~1 cm deeper than this; they stay for
# the clearances that use them (pre-grasp, release retreat, sphere-like grasps tuned on the K02 orange).
G2_TIP_DEPTH_BY_GAP = ((0.003, 0.0445), (0.018, 0.0447), (0.036, 0.0434), (0.046, 0.0420), (0.052, 0.0411),
                       (0.059, 0.0395), (0.065, 0.0378), (0.075, 0.0347), (0.085, 0.0309), (0.0897, 0.0271))
PAD_MIN_ENGAGE_M = 0.015          # top grasp: lowered only when the closed tips cover less than this of the object height
                                   # (dropped runs: pen -0.3 mm, screwdriver 5 mm, sponge 6 mm; held objects of the
                                   # feas1-5 / teahouse plans: cola, mug, jug, cup, bottles >= 33 mm -> unchanged)
TIP_PAST_CONTACT_M = 0.006         # top grasp: closed fingertips at least this far below the s1 contact point (pads cover it)
TIP_SUPPORT_CLEAR_M = 0.004        # ... but never closer than this to the support (hook hand height was 2.6 mm above the
                                   # planned one in the pen runs; open tips are 1.7 cm higher than closed ones)
# pen cup (8 cm wide, 9.1 cm tall: sphere_like by its aspect) with s1 grasps on the wall (3.7 cm off the axis, 15 mm):
# the sphere branch turned the closing axis by 45 / 90 deg and shifted it 1 cm, an open finger landed on the rim (115 N,
# descend stalled at joint error 0.096, cup tipped; 3 of 4 failed runs, L3 succeeded with yaw 0). Round handling only
# for grasps within this fraction of the smaller footprint side from the axis.
TOP_GRASP_CENTRED_FRAC = 0.2
# The lowered top grasp keeps the pre-grasp at its old height (only the vertical descend gets longer): first grip run
# (code f175d3f, batch 20261130_001117) had screwdriver L2 / L3 (same layouts as the baseline, where the approach
# reached the pre-grasp) stall in the joint-space approach (joint error 0.38 rad, hand 3 cm above the table) with the
# pre-grasp 1.5 cm lower.
PRE_GRASP_KEEP_HEIGHT = True
# oracle descend fix (xy correction of the grasp to the object's measured position): grip run 2026-11-30 screwdriver
# (BEHAVIOR-1K irtslw) L0-L3 all saturated at the 3 cm clip (e.g. [-2.3, -3.0] cm) with the object unmoved, while pen /
# pen cup / sponge needed <= 0.94 cm: the hook's object point of the BEHAVIOR asset is not the layout centre. An offset
# already present at the episode start larger than this is treated as a frame offset; only the motion since the start
# is corrected.
FIX_START_OFFSET_MAX_M = 0.015

# ---------------------------------------------------------------------------- human-like arm postures (bmkgen/posture.py)
# 12-04: the user saw reference solutions with the arms raised over the head / crossed; planner + s5 + s8 now reject
# postures no person would take. Per robot family (substring of the robot id / ik_cfg path). Thresholds from
# tools/posture_stats.py over 1034 existing G2 reference arm trajectories (31 projects, docs/posture.md): rejection
# rate of each criterion alone on that set: elbow_high 2.2 %, over_head 0.8 %, behind 7.7 %, cross 3.2 %,
# elbow_flip 2.6 %, comfort 7.0 %, jump 2.1 % (any: ~20 %; the planner then picks another branch).
POSTURE_CHECK = True               # env BMKGEN_POSTURE=0 switches it off
POSTURE_BRANCH_W = 2.0             # branch cost = max |dq| to the current posture [rad] + W x soft penalty [m]
POSTURE_RULES = {
    "g2": {
        "torso_link": "body_link5",
        "links": {"shoulder": "arm_{s}_link2", "elbow": "arm_{s}_link4", "wrist": "arm_{s}_link6"},
        "ee_link": "gripper_{s}_center_link",
        "joints": "idx{i}{k}_arm_{s}_joint{k}",          # i = 2 (left) / 6 (right), k = 1..7
        "body_joints": ["idx01_body_joint1", "idx02_body_joint2", "idx03_body_joint3", "idx04_body_joint4",
                        "idx05_body_joint5"],
        # G2 top grasps lift the elbow 0.1-0.3 m above link2 (median 0.22: the arm hangs from a sideways shoulder);
        # 0.25 beyond the hand height leaves the carry poses with the elbow next to the head (kosmo / feas2 lift_carry)
        "elbow_up_m": 0.25,
        "head_above_shoulder_m": 0.30,   # head top ~0.41 above link2: hand at the eyes (tote approach swung to 0.46)
        "over_head_slack_m": 0.10,       # ... unless the motion's own end point is up there (+ this)
        "behind_x_m": -0.15,             # hand / wrist 0.15 m behind the spine axis (side-back reach: cap low counter
                                         # transit 0.3 m behind, tote approach swing 0.5 m behind)
        "cross_m": 0.20,                 # right hand 0.20 m left of the midline (approach swings across the belly)
        "elbow_flip_m": 0.10,            # elbow 0.10 m above the shoulder-wrist line ...
        "elbow_flip_deg": 120.0,         # ... pointing up and inward (0 = outward, 90 = up)
        "comfort": {3: 2.9, 5: 2.9},     # |q| of the upper-arm / forearm rotations (hardware 3.07 rad)
        "jump_rad": 0.7,                 # between consecutive trajectory points (2 cm march / 0.06 rad interpolation)
    },
}

# FRC twisting assets (tools/frc_assets.py, 12-04): articulated cap / lid / screw on a vertical revolute joint with a
# static friction effort (PhysX has no threads). s0 accepts them as articulated and looks for no door handle.
TWIST_ART_KEYS = ("twist_bottle", "jam_jar", "screw_board")


# ---- ego input (bmkgen/ego, 2026-12-05, episode 01M86JQFFRG8MJBDT9RQZNMQ3E: three white cups carried ~2 m from a
# worktop and hung on a rack). First values; each to be re-measured on more episodes.
EGO_HOLD_GAP_FRAMES = 10          # held_by flickers to 0 for a few frames inside one carry (30 Hz) -> merge gaps <= 1/3 s
EGO_MIN_HOLD_FRAMES = 8           # holds shorter than ~0.25 s are touches / track noise, not a grasp
EGO_HOLD_WRIST_MAX_M = 0.25       # object origin to wrist while held: cup handle grasps put the origin 0.08-0.15 m from the MANO wrist
EGO_HOLD_KP_MAX_M = 0.06         # nearest hand keypoint to the object while held: 12-05 cup carry right fingers 2.5-3.3 cm from the handle, left 4-4.5 cm from the body
EGO_FLOOR_FOOT_PCT = 5            # floor = low percentile of the per-frame lowest SMPL-X foot joint (robust to wrong legs)
EGO_FOOT_JOINT_SOLE_M = 0.03      # SMPL-X foot joint (10/11) sits ~3 cm above the sole
EGO_PLANE_TOL_M = 0.03            # map points within +-3 cm of a surface height count as that surface
EGO_SUPPORT_SEARCH_M = 1.0        # footprint of the start surface: map points within 1 m of the objects
EGO_SUPPORT_RADIUS_M = 0.06       # map points under an object (cup radius ~4 cm + margin) = it stands on something
EGO_SUPPORT_DEPTH_M = 0.04        # ... no deeper than 4 cm below its bottom
EGO_MIN_SUPPORT_POINTS = 3        # fewer map points under it -> unsupported
EGO_HUNG_TILT_DEG = 15.0          # an unsupported object tilted more than this rests on a hook, not on a surface
EGO_HANDLE_VERTEX_PCT = 3.0       # handle = the 3 % of mesh vertices farthest from the body axis
EGO_HANDLE_MIN_RADIUS_RATIO = 1.25   # ... only if they stick out >= 25 % beyond the body radius (else: no handle)

# ego scene synthesis (bmkgen/ego/synth.py, 12-06 example: fused stereo scan 3.0 M points, 2 counters + clutter)
EGO_SCENE_RES_M = 0.02          # support face occupancy grid (scan point spacing on the counters ~5 mm, holes behind clutter)
EGO_SUPPORT_CLOSE_CELLS = 8     # support face closing (cells): bridges scan gaps up to ~2x8 cells (12-06 end counter: 20 cm gap)
EGO_OBST_RES_M = 0.03           # clutter grid on a support
EGO_OBST_MIN_PTS = 5            # scan points per clutter cell (single stray points are stereo noise)
EGO_OBST_MIN_CELLS = 3          # clutter components smaller than this are dropped
EGO_OBST_MIN_H_M = 0.02         # points this far above the support top count as clutter
EGO_OBST_MAX_H_M = 1.0          # ... up to this height (higher = wall cabinets, not modelled)
EGO_OBST_EXCLUDE_R_M = 0.09     # scan points this close (xy) to a tracked object's start / end pose are that object
EGO_GOAL_GAP_M = 0.04           # goal spot clear of clutter boxes / other goals by this (beyond the object radius)
EGO_FLOOR_MARGIN_M = 3.0        # floor slab beyond the supports and the walked path
EGO_SCAN_VOXEL_M = 0.015        # backdrop point cloud voxel (12-06: 3.0 M -> ~0.4 M points)
EGO_SCAN_BACKDROP = False       # 12-07: the scan points left after the box prune (wall / cabinet fragments, plant, items on the
                                # clutter boxes) still showed as balls in every view; off: the scene is the boxes only
EGO_SCAN_BOX_MARGIN_M = 0.03    # backdrop points within this of a scene box (counter, floor, clutter) are dropped: the
                                # box shows that surface already (12-07: ~70 % of the points, the "balls" on the counters)
EGO_DOME_LIGHT = 400.0          # backdrop scene lights (the genie scenes ship their own); 12-07: 800 / 1500 with the
EGO_SUN_LIGHT = 750.0           # scan colours taken as linear washed the replay videos out (white cups on white counters)
EGO_G2_MAX_SUPPORT_TOP_M = 0.90  # ego build: supports above this are lowered for G2. 12-06 IRM sweep (fixed waist, top grasp of the
                                 # 6 cm cup, robust stances within 55 deg of the heading, 3 recorded cup spots): top 0.80 m 3/4/9,
                                 # 0.85 6/6/9, 0.90 3/4/7, 0.95 0/0/2, 1.00 0/0/0; recorded worktop 1.13 m: none
EGO_MIN_NAV_M = 0.3              # ego layouts: shortest drive (the recorded scene decides; 12-06 cups: 1.55 m aisle between the two
                                 # counters, the G2 turns around with ~0.4-0.9 m of base travel; MIN_NAV_DISTANCE_M 1.5 m cannot hold)
EGO_MIN_OBJECT_GAP_M = 0.03      # ego layouts: neighbour gap check (recorded spots kept; 12-06 cups stood 5 cm apart < OBJECT_GAP_M;
                                 # whether the fingers clear the neighbour is left to the s8 reference run)
EGO_HOOK_Z_M = 1.00              # ego hang version: hook rods above this (recorded 1.11-1.13 m) are lowered to it (G2 reach;
                                 # 12-07 s5: at 1.05 m, 45 cm behind the counter front, 0/120 layouts reached)
EGO_RACK_FRONT_M = 0.25          # ... and the hook points brought forward to this far behind the end support's front edge
EGO_HOOK_MIN_GAP_M = 0.12        # ... and spread to at least this apart along the rack (recorded 7 cm: hung cups would touch)
EGO_RACK_CLUTTER_CLEAR_M = 0.03  # end clutter boxes end this far behind the rack plate back face (skew margin)
EGO_ROD_LEN_M = 0.13             # rod length from the back plate (5 mm square bar)
EGO_ROD_W_M = 0.005
EGO_HOOK_HOLE_FROM_PLATE_M = 0.095   # the handle hole ends this far from the plate: the G2 fingers reach 7.5 cm along the rod
EGO_HANG_HOLE = (0.0425, 0.0, 0.010)  # handle hole point in the cup frame (delivered colliders: Bowl hull to x 0.038, handle
                                      # bar from 0.046-0.053, z 0.002-0.020)
EGO_HANG_GRASP = (0.062, 0.0, 0.015)  # handle grasp for hanging: the pads (+-11.5 mm about the grasp) start at x 0.0505, 5.5 mm
                                      # off the 5 mm rod through the hole (s1b 12-06: x 0.060-0.0615 held)
EGO_HANG_HOLE_BOX = ((0.038, -0.009, 0.002), (0.048, 0.009, 0.020))   # judge hang_hole (local box)
EGO_HANG_DAMPING = 3.0           # cup angular damping: 12-06 H2 undamped it swung 28-109 deg > 4 s, 3.0 settles in ~5 s at 73 deg
EGO_MAX_BRANCH_DQ = 2.8          # ego layouts: bind.at.max_branch_dq (primitives.BRANCH_DQ_MAX). 12-06 cups: the plans
                                 # that swung the right shoulder 3.5-3.6 rad to a cup 0.75 m away turned the base 25 deg
                                 # (gripper 13 cm off the handle) and knocked cups off the worktop; direct plans were <= 2.6
EGO_APPROACH_CLEAR_M = 0.05     # ego layouts: bind.at.approach_clear_m (primitives.APPROACH_CLEAR_M). 12-07 hang cup 2: the
                                 # approach axis passed 3.2 cm from the worktop edge (rule 0.03), the open gripper caught on
                                 # it and the right shoulder stalled 0.56 rad -> 2/3 never_grasped, the hover alt was blocked
                                 # by the shoulder limit
EGO_APPROACH_LIFT_M = (0.15, 0.25)   # ego layouts: bind.at.approach_lift_m (primitives.APPROACH_LIFT_M), lift-first approach
EGO_HANG_TURN_MAX_DEG = 65.0    # ego hang: bind.at.hang_turn_max_deg (12-07: -56 deg planned, -77/-86 deg release hit j1)
EGO_YAW_ALT_DEG = (90.0, -90.0, 180.0)  # ego layouts: turns tried (30 % of the draws) when the recorded heading cannot be grasped
                                 # (12-06 cup 2: recorded / +-15..45 deg all plan:posture, +-90 deg plannable; with the handle
                                 # grasp its handle pointed to the back of the counter: 0/120 layouts, 180 deg added)
