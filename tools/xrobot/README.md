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

## Status (12-07)

- R1 Pro loads and holds still; every reference sample of the ego hang-cup L1 episode is reachable (IK <= 1 mm,
  0.2 deg); the run follows the G2 base path, TCP tracking mostly 1-2 cm, 85 s episode in ~30 s wall.
- Not lifting yet: on the approach the R1 wrist camera / fingers touch the worktop and push the cup (the G2 approach
  path is not clear for the R1 wrist), and the L1 reference came from a G2 run with the 6.7 mm pinch offset (fixed in
  the ego branch, 9f77e83): re-extract from a new G2 run.
