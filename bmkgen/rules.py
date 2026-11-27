"""Experience rules from building the Kosmo tea-room BMKs (open microwave, thermos -> orange, drinks -> cart).

Each rule is a number or a check the generator applies automatically; the comment says which incident it comes from.
Change them here, not in the stages.
"""

# ---------------------------------------------------------------- assets (stage s0/s1)
UP_AXIS = "Z"                      # genie_sim objects came Y-up -> every asset is normalized to Z-up metres
MAX_DYNAMIC_MASS_KG = 30.0
CART_MASS_KG = 12.0               # wheeled containers (BMK1 Kosmo cart)
CART_FLOOR_FRICTION = (0.08, 0.05) # (static, dynamic): rolling approximated when the asset has no wheel joints         # the shopping cart was authored at 158 kg; anything above this is flagged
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
PHYS_CART_MASS_BOUNDS = (6.0, 30.0)        # wheeled container (rolling approximation) calibration range
PHYS_CART_FLOOR_MU_BOUNDS = (0.03, 0.2)
PHYS_INCLINE_MU_TOL = 0.3                  # slide angle: |tan - mu| <= tol * mu + 0.03
PHYS_GRASP_SLIP_MM = 5.0                   # lift + hold 3 s + shake in the G2 gripper
PHYS_GRASP_ROT_DEG = 5.0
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
