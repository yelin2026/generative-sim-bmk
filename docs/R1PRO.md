# Galaxea R1 Pro + Wuji Hand 2.2 in bmkgen (robot.preset r1pro) — interface contract (12-07)

Branch `galax-dex` (worktree ~/codes/create_bmk_wt/galax_dex, from g1-nine + main). Same architecture as the G1
(robot.preset g1): bmkgen builds task USDs + a manifest (s6), the episodes run in plain Isaac Sim through the
evaluate_sim_bmk runner `tools/r1pro/run_episode.py` (judged by BmkJudgeHook), reference solution
`bmkgen/oracle_server_r1pro.py`, acceptance `tools/r1_accept.py` (s7–s9 equivalent, from tools/g1_accept.py).

## Files and owners (parallel work: touch only your own files)
| part | files |
|---|---|
| robot model | assets `robot/galaxea_r1pro/{r1pro,wuji_hand2_2}` (copy of the xrobot models), combined USD `robot/galaxea_r1pro/r1pro_wuji.usda` (built by `tools/r1pro/build_r1pro_wuji.py`) |
| bmkgen side (preset, s3/s5/s6, projects) | `bmkgen/robot_presets.py` (R1PRO entry), `bmkgen/robots/r1pro.py`, `bmkgen/robots/r1pro_task.py`, `bmkgen/robots/r1pro_reach.py`, hooks in `stages/s5_layout.py` / `s6_build.py` (`kind == "r1pro"`), `projects/galax_*.yaml` |
| hand / grasp | `bmkgen/robots/r1pro_hand.py` (grasp types, hand joint targets, TCP per grasp type, width limits), `tools/r1pro/hand_subtests.py` |
| runner + adapter (evaluate_sim_bmk) | `bmk/adapters/isaac_r1pro.py`, `tools/r1pro/run_episode.py` |
| oracle + accept | `bmkgen/oracle_server_r1pro.py`, `tools/r1pro_episode.sh`, `tools/r1_accept.py` |

## Robot in the task USD
- `/World/Robot` = reference to the combined USD, Xform at the layout start (x, y, yaw); base on the virtual joints
  `base_footprint_{x,y,rz}_joint` (relative to that start), z / rx / ry locked; articulation root on a world fixed joint;
  robot links without gravity, wheels without collision (xrobot findings: TCP tracking 0.3 cm).
- Right arm only (`right_arm_joint1..7`), torso `torso_joint1..4`, left arm parked (`other_arm`), Wuji right hand
  20 dofs (`r_*`) merged into the articulation.

## Manifest `manifest_r1pro.json` (per layout, like manifest_g1.json)
task, task_id, layout, template, spec, card_id, platform `r1pro_wuji`, bindings, robot [x, y, yaw_deg], arm `right`,
route, stances, scene_usd (relative to the assets root), instruction(_zh), t_max_steps, control_hz (30),
physics_hz (120), objects, plan (path of `<layout>_plan_r1pro.json`), contract, files.

## Plan `<layout>_plan_r1pro.json` (s6, read by the oracle)
Like g1_task.plan: task_id, layout, template, arm, start, kind (`nav` | pick/place), sites
[{key grasp|place|goal, stance [x, y, yaw_deg], xyz (place), mode place|drop}], obj, obj_prim, asset_id, size_m,
bottom_offset_m, com, grasps (object frame: kind, pos, approach, closing, width_m, score, filtered to the Wuji
limits of r1pro_hand), grasp_mode, `torso_hint` (optional) instead of the G1 pelvis_z.

## Policy protocol `r1pro-bmk/0.1` (websocket msgpack, one request per control step decision, like the G1 runner)
obs: t, step, task, instruction(_en), joint_names, q, dq, base_pose [x, y, yaw_deg] (world),
ee_pose {right: [x,y,z,qw,qx,qy,qz] TCP world}, hand {right: 0..1}, truth (with --truth: objects, hand) , images (with --cams).
action: optional rows of
- `q`: {"joint_names": [...], "q": [[...]]} absolute targets (torso / arms / hand joints),
- `base`: rows [x, y, yaw_deg] world targets (runner rate-limits to 0.6 m/s, 90 deg/s),
- `hand`: rows of closure 0 (open) .. 1 (closed) with optional `grasp_type` (`pinch` | `power`, default from r1pro_hand),
- `done`: true.
Hook gripper state: joint `r_index_finger_mcp_flex`, BMK_GRIP_OPEN lower, BMK_GRIP_DELTA from r1pro_hand.
