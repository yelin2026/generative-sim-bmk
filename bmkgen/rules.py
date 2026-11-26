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
