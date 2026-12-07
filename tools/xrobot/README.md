# xrobot: the same BMK layout on another wheeled bimanual robot

Retargets a G2 oracle episode onto another robot in the **same layout** (same scene, objects and hooks), so the
actions of different robots can be compared. Robot in scope: **Galaxea R1 Pro** (`robots/r1pro.json`).

## R1 Pro model files

| what | where |
|---|---|
| source | Hugging Face dataset `behavior-1k/omnigibson-robot-assets`, `models/r1pro` (MIT), ~179 MB |
| fetch | `tools/xrobot/download_r1pro.sh [dest]` |
| GPU workstation | `/data/yelin/robot_models/r1pro/hf/models/r1pro/` (`XROBOT_MODELS=/data/yelin/robot_models/r1pro/hf/models`) |
| mm-dev4 | `/mnt/training/robot_learning/users/yelin/sim/tmp/robot_models/r1pro/` (`XROBOT_MODELS=.../sim/tmp/robot_models`) |

Contents: `usd/r1pro.usda` (sim model), `urdf/r1pro_original_mirror.urdf` (kinematics; 31 collision meshes missing,
so it is not used for simulation), `curobo/*.yaml`, `misc/`, `r1pro.yaml`.

Facts checked in Isaac (12-07):
- articulation root `base_footprint_x`; the USD has virtual base joints x / y / z / rx / ry / rz -> the base follows
  a planned path by joint targets; root fixed to the world, z / roll / pitch locked.
- all USD drives have stiffness 0 (OmniGibson sets gains at runtime) and max force 18-100: `run_xrobot.py` sets
  stiffness `drive_kp`, max force `joint_max_force` (torso sagged 0.7 rad with the USD 100 N m) and turns off
  self collision. With that the robot stands still (0.1-0.3 mm drift in 2 s).
- torso 4 joints, arms 7 joints, gripper 2 prismatic fingers along the gripper y (0 closed, 0.05 open), approach
  -z of `right_gripper_link`; finger tips at z -0.079, pad centre (TCP) at z -0.065.

## Pipeline

1. `extract_ref.py <s6 plan.json> <G2 hook episode> ref.json` (genie host python, `PYTHONPATH=<repo>`): robot-agnostic
   action reference per 0.1 s: base pose, pinch point (TCP) in the world, approach / closing directions, jaw state.
   The G2 axes come from the planned grasp; the pinch point from the object grasp point at the first closed sample.
2. `scene_boxes.py <background.usda> boxes.json --skip floor end_clutter_1` (optional): scene AABBs for the planner.
3. `plan_xrobot.py robots/r1pro.json ref.json plan.json [boxes.json]` (`PYTHONPATH=<repo>`, `XROBOT_MODELS`): IK on
   the robot URDF (`bmkgen.kin`, arm + torso, warm-started, global re-solve when a branch gets stuck at a limit), base =
   G2 base path + one searched offset (reachability, link-sphere collisions, joint path), retimed so no joint moves
   faster than `retime_vmax`.
4. `run_xrobot.py --robot robots/r1pro.json --plan plan.json --scene <background.usda> --cup <physics.usda>
   --cup_xyz .. --cup_wxyz .. --out dir` (genie host python, one GPU): plays the plan in the layout scene, writes
   `states.jsonl` (10 Hz: base, joints, TCP, object) and `result.json` (lifted / hung, robot-scene contacts).
5. `track.py <dir> r1pro <layout>`: TCP / base / joint tracking against the plan and the G2 reference.

Helpers: `robot_inspect.py --usd <robot.usd> [--kp 1e4 --fix_root]` (load check), `finger_bbox.py` (TCP from the finger
geometry).

## End effectors

`robots/r1pro.json` -> `end_effectors`: `gripper` (default, the R1 parallel gripper) and `wuji_hand` (Wuji Hand 2.2
right, github wuji-technology/wuji-description v2026.12.7, MIT; models under `$XROBOT_MODELS/wuji_hand2_2/`). Pick one
with `--ee` in `plan_xrobot.py` and `run_xrobot.py` (a plan remembers its end effector; the run refuses another one).
`wuji_hand`: the R1 gripper / wrist camera links are dropped, the hand is merged into the robot articulation (46 dofs,
20 hand dofs). Thumb-index pinch; middle / ring / pinky stay curled into the palm (half-curled they hung below the pinch
point and pushed the cup 1-5 cm on the way down).

## Wuji hang-cup recipe (ego hang cup 3, L1; 12-07)

```
# 1. G2 retry segment (28 s -> first close) replaced by a clean approach: 8 cm above the grasp, straight down
ref_clean_approach.py ref_L1v2.json ref_clean.json 28 6
# 2. plan + a first run (the grasp is deterministic), then the cup-in-hand correction for the carry / hang
plan_xrobot.py robots/r1pro.json ref_clean.json plan.json robots/scene_ego_hang_cup3_L1_hooks.json --ee wuji_hand
run_xrobot.py ... --plan plan.json --ee wuji_hand --no_robot_gravity --no_wheel_collision --rest_z 0.896 --out run1
ref_hang_correct.py ref_clean.json plan.json run1/states.jsonl ref_hang.json 46 2
# 3. final plan with a second base offset for the hang phase, run
plan_xrobot.py robots/r1pro.json ref_hang.json plan_hang.json robots/scene_ego_hang_cup3_L1_hooks.json --ee wuji_hand --split 60
run_xrobot.py ... --plan plan_hang.json --ee wuji_hand --no_robot_gravity --no_wheel_collision --rest_z 0.896 --out hang
```
Result (mm-dev4 `sim/tmp/xrobot/wuji_v5/hang2`): grasped, lifted, carried 1.9 m with no robot-scene contact, hung;
final cup 0.3 cm from the G2 final cup. `ref_grasp_test.py` makes the grasp sub-test reference (teleport 8 cm above the
grasp, straight in, close, lift 10 cm).

## Status / pitfalls (12-07)

- **Fixed base**: the USD articulation root sits on the link `base_footprint_x`, which PhysX treats as a floating base;
  the world joint did not hold it (only the wheels on the floor did: base 1.5-2 cm off). `run_xrobot.py` moves the
  articulation root onto the world joint. Always run with `--no_robot_gravity --no_wheel_collision` (torso sag
  ~0.03 rad; wheel-floor friction against the base joints): TCP tracking median 2.4 -> 0.3 cm. An empty stage is no
  control experiment (another PhysicsScene, joints lag).
- `plan_xrobot.py`: per sample up to 12 IK candidates (continued from every beam track + random seeds), beam Viterbi
  over the episode (reachable > proxy-collision-free > small joint jumps), torso kept inside `torso_search`; `--split T`
  searches a second base offset for the samples after T (blended over 4 s).
- The R1 hand holds the cup 2.4 cm / 20 deg off the G2 grip: replaying the G2 hand path leaves the cup 5-8 cm off the
  hook, hence `ref_hang_correct.py`.
- `hung` judge: the L1 place worktop is 2.6 cm lower than the start one; pass `--rest_z` (cup z resting on the place
  surface, 0.896 for L1) or a hung cup reads as not hung.
- The gripper runs before these fixes (not lifting) were on the floating base; not re-run yet.
