# Robot plugins (`bmkgen/robot_api.py`)

Robot-specific code that is not the default robot lives in its own repository, a git submodule under `robots/`:

| submodule | repository | plugin | robots |
|---|---|---|---|
| `robots/galaxea_r1pro` | `yelin2026/bmk-robot-galaxea-r1pro` (private) | `galaxea_r1pro` | Galaxea R1 Pro + its gripper (preset `r1pro`) or Wuji Hand 2.2 (`hand: wuji`) |
| `robots/agibot_g2` | `yelin2026/bmk-robot-agibot-g2` (private) | `agibot_g2` | Agibot G2 + Sharpa Wave (`robot.hand: sharpa`), + Wuji (`wuji`, experimental) |
| `robots/unitree_g1` | `yelin2026/bmk-robot-unitree-g1` (private) | `unitree_g1` | Unitree G1 + Dex1 gripper (preset `g1`; dexterous hands not supported) |

```bash
git submodule update --init robots/galaxea_r1pro robots/agibot_g2 robots/unitree_g1
```

Without plugins create_bmk behaves as before for its own robots: **G2 + 90d gripper (default), own URDF robots**
(the Unitree G1 is a plugin since 12-08: `robots/unitree_g1`). No plugin is imported for those (`robot_api.plugin_for()` returns None without looking).

## Selecting a robot

```yaml
robot: {preset: r1pro}                              # the plugin that offers preset r1pro (galaxea_r1pro)
robot: {plugin: galaxea_r1pro, preset: r1pro}       # the same, explicit
robot: {hand: sharpa}                               # G2 + Sharpa (agibot_g2); or {preset: g2_sharpa}
```

A plugin owns a robot section when the section names it (`plugin`), one of its presets, its `robot.kind` (R1 Pro:
`r1pro`) or its `robot.hand`. Plugins are found in `robots/*/bmk_robot_*/` and in `BMKGEN_ROBOT_PLUGINS` (dirs or
module names, `:`-separated). A plugin package imports the core as `bmkgen.*`; the core never imports a plugin by name.

## Hooks (`RobotPlugin`, every hook optional: None / no-op = the core's behaviour)

| area | hook | used by |
|---|---|---|
| project | `presets{name: section}`, `expand_robot(robot)` (before site paths), `finalize_project(d)` (after) | `robot_presets.expand`, `pipeline.Project.load` |
| capability | `sim_backends{backend: stages built here}` | `robot_presets.builds_here` (R1 Pro: s6 only, episodes via its `r1_accept.py`) |
| s1b | `s1b_rig(ctx, card, cfg)` | `s1b_physics._rig` |
| s3 | `s3_profile`, `s3_base`, `s3_check_usd_z`, `s3_gripper`, `s3_control`, `s3_fk_note`, `s3_spec_sheet` | `s3_robot.run` |
| s5 | `stance_geom{kind: geometry}` / `uses_stance_samplers` (store samplers without IRM), `s5_setup(world)`, `s5_plan_check(world, task, layout)`, `s5_accept_check(world, task, layout)` (last check before acceptance, serial) | `cap_tasks.sample`, `robots/g1_layouts.geom`, `s5_layout.World`, `plan_check` |
| s6 | `s6_build(ctx, tasks, keep, scene, assets, card, errors)` | `s6_build.run` |
| oracle | `oracle_server`, `episode_script` (paths in the plugin repo) | the plugin's accept tool |
| hands | `hands{name: preset}`, `hand_model(name)`, `hand_rig(name, usd, side, force)`, `hand_robot_defaults(name, assets)` | `bmkgen/dexhand.py` (planner geometry switch, s1b rig, project defaults) |
| export | `export(project_path, task_id, **kw)` | the plugin's export module |

Hand model (`hand_model(name)`, written by the plugin's build script): `wmax_m`, `w_open_m`, `grip_q_closed`,
`sides.<right|left>.e2c` (flange -> pinch centre, 4x4) and `.tips` (per opening `w`: `tip_below_center_m`, `x_min_m`,
`open_half_m`, `palm_above_center_m`). `dexhand.activate()` patches `rules` / `primitives` (finger depth by gap, palm,
open half width, `jaw_q`) and the G2 planner keeps working with the hand as a pinch jaw.

## Reference-solution traps every arm hits

Three failures that cost days on the ARX X5 (12-11..13) and are not robot specific. Each is enforced in code now,
so a new plugin gets them for free; the entries say where.

**1. Keyframe reachable is not trajectory reachable.** Solving each keyframe on its own picks the cheapest IK
solution per keyframe, and neighbouring keyframes can land on different IK branches (a wrist at its limit). An
executor seeds every row from the row before and cannot cross a branch, so the arm stops dead at the start of a
segment while the plan's cost looks perfect. Walk the chain the way the executor will:
`bmkgen/traj_check.py track_chain(ik, Ts, q0)` - and drop the candidate when it is not `ok`. A reference solution
that logs its own residual should use `traj_check.residual_report`, which is the line `exec_doctor` reads back:
the doctor's `ik_branch_discontinuity` monitor recognises the signature (a clean plan, an arm that never moved,
nothing in the way) and says what to change.

**2. A wrist at its limit: try the equivalent grasp first.** A parallel jaw is symmetric, so the hand turned 180
degrees about its approach axis is the SAME grasp with the wrist on the other side of its range. Enumerate both
(`traj_check.equivalent_grasps`, `traj_check.flip_grasp`) before widening tolerances. On the X5's two-arm box lift
this alone took the plan from 5/12 to 12/12 under +-5 mm / +-2 deg of pose noise. The doctor proposes it as the
`objects.<asset>.grasp_flip` knob (`repair.KNOBS`, honoured in `primitives.obj_step`).

**3. Containers.** Only `s1_annotate.CONTAINERS` categories get a `container_inner` cavity, and the category comes
from the LLM, which calls a bowl "other" often enough to matter. Without a cavity `cap_tasks._box_of` falls back to
the bounding box + 10 cm and "inside" quietly becomes "anywhere above it": s4 now writes a review item when a
capability card binds a container with no cavity, and the fix is to give the category in the project
(`assets[].provided.annotation.category`). Two more container rules: release the item OVER the rim, never lower it
to the inner floor (a hand that dips into the container hits its wall), and remember that this makes the container
height part of the reach budget - rim height plus half the item must be within the arm's top-grasp reach, which is
why `place_reach` is the usual s5 rejection for a tall container (see `s5_layout.SHORT_HINTS`).

## Hashes, remote runs, batches

- Stage input hashes add `plugin=<name>:<content digest>` for a project with a plugin (`pipeline._plugin_digest`);
  core-robot projects hash as before. `robot_api.py` is dispatch (`_NOT_INPUTS`), not a stage input.
- `s5_remote` / `s1b_remote` ship `robots/*/bmk_robot_*/` next to `bmkgen/` (`robot_api.plugin_code_entries`).
- `tools/sim_batch.py` snapshots export each checked-out `robots/<repo>` submodule at its HEAD (git archive skips
  submodules); `videos.py` rsyncs `robots/` too.
- Sim hosts that run a plugin's own episodes (R1 Pro) need the create_bmk copy there **with** `robots/<repo>`.

## Robots x end effectors: generation and evaluation

| robot | end effector | project yaml | runs in | `bmkgen.cli export` package | evaluate_sim_bmk |
|---|---|---|---|---|---|
| Agibot G2 | 90d gripper (default) | no `robot:` / `{preset: g2}` | genie_sim (s7-s11 here) | `bmkgen-eval/1` (export_eval) | `tools/bmk.sh install-bmk` + `run` |
| Agibot G2 | Sharpa Wave | `{hand: sharpa}` / `{preset: g2_sharpa}` (robots/agibot_g2) | genie_sim | `bmkgen-eval/1` + `hand` (requires the hand robot USD) | same; genie robot cfg in genie_sim_maxinsights >= ae3bd24 |
| Agibot G2 | Wuji (experimental) | `{hand: wuji}` / `{preset: g2_wuji}` | genie_sim | `bmkgen-eval/1` + `hand` | same |
| Unitree G1 | Dex1 two-finger | `{preset: g1}` (robots/unitree_g1) | plain Isaac (`robots/unitree_g1/tools/g1_accept.py`) | `bmkgen-eval-g1/1` (plugin export) | `tools/bmk_package.py install`; `tools/g1/run_episode.py` / `tools/g1/a2a/devbox_batch.sh` |
| Galaxea R1 Pro | its parallel gripper (default) | `{preset: r1pro}` (robots/galaxea_r1pro) | plain Isaac (`robots/galaxea_r1pro/tools/r1_accept.py`) | `bmkgen-eval-r1pro/1` (plugin export) | `tools/bmk_package.py install`; `tools/r1pro/run_episode.py --hand-cfg configs/r1pro_gripper.json` |
| Galaxea R1 Pro | Wuji Hand 2.2 | `{preset: r1pro, hand: wuji}` | same | same | same, `--hand-cfg configs/r1pro_hand.json` |

`python3 tools/bmk_package.py check <package> [--validate]` in evaluate_sim_bmk (>= 8af29f9) checks without installing
that a package of any of the three formats loads on that machine: checksums, manifest, cards, contract, base assets,
genie robot cfg + robot USD (G2) or the runner files (G1 / R1 Pro), scene USDs and their dependencies.
Not covered yet: the G1 with dexterous hands (only Dex1; a
`robot.hand` other than gripper / dex1 on the G1 is an error). Shared by the G1 and R1 Pro plugins and kept in the core:
`bmkgen/robots/g1_layouts.py` (store samplers without an IRM, geometry per robot kind) and `tools/g1_episode_args.py`
(manifest -> episode arguments).

## Writing a plugin for another robot

```
bmk-robot-<vendor>-<robot>/
  bmk_robot_<vendor>_<robot>/__init__.py      from .plugin import PLUGIN
  bmk_robot_<vendor>_<robot>/plugin.py        class X(bmkgen.robot_api.RobotPlugin): name, presets, kinds, hooks
  tools/                                      asset build scripts (no generated USD / meshes in git)
  projects/                                   project templates
```
Start from `robots/galaxea_r1pro` (own planner, own episode runner) or `robots/agibot_g2` (end effector on the G2).
Add it with `git submodule add <url> robots/<dir>`.

## Phase 2 (not done)

The G2 90d gripper is still the core's default robot: `primitives.py` (planner), `oracle_server.py` (reference
solution), `irm.py`, `reach_check.py`, `genie_task.py` and the s3 G2 profile are written for it. Phase 2 moves those
G2 parts behind the same hooks into `robots/agibot_g2`.
