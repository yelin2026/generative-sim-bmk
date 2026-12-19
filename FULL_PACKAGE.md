# BMK delivery, full version: evaluation + generator + R1 Pro plugin

This is the full version of the 2026-12-19 delivery. It holds everything of the evaluation-only delivery
(`README_DELIVERY.md`, evaluation code, HotelBench-R1Pro benchmark) and, in addition, the source of the tools that
made the benchmark:

| file | what |
|---|---|
| `code/evaluate_sim_bmk_src_20261219_v2.tar.gz` | evaluation code, genie_sim source, runtime Dockerfile (same as the evaluation-only delivery) |
| `code/generative_sim_bmk_src_20261219.tar.gz` | **BMK generator** `generative-sim-bmk` (Python package `bmkgen`) |
| `code/bmk_robot_galaxea_r1pro_src_20261219.tar.gz` | **Galaxea R1 Pro robot plugin** `bmk-robot-galaxea-r1pro` (R1 Pro task builder, reference-solution server, export) |
| `assets/HotelBench-R1Pro-20261218_benchmark.tar` | HotelBench-R1Pro benchmark (5 tasks, 7 layouts) |
| `README_DELIVERY.md`, `FULL_PACKAGE.md`, `SHA256SUMS` | delivery instructions, this file, checksums |

What you can do with the two extra packages, as verified on a fresh machine with only these files:

1. replay the reference solution of all 7 HotelBench layouts in the evaluation container (all 7 succeed);
2. run `python3 -m bmkgen.cli` (`--help`, `export`); exporting T1 from the included generator output gives the
   delivered T1 task pack byte for byte.

Order: check, unpack and build the runtime image as in `README_DELIVERY.md` (sections 1–3); then section 1 here adds
the generator and the plugin, section 2 sets up, section 3 replays. The evaluation guide (`evaluate_sim_bmk/README.md`)
is the same as in the evaluation-only delivery; where it says the generator and the robot plugins are not included
("What this package does not contain"), that refers to the evaluation-only delivery: in this full version they are
the two extra packages in `code/`.

Each source package has a `RELEASE` file with its commit, a `README.md` and a `NOTICE.md` (licenses).

## 1. Check, unpack, build the image

In the delivery folder (the one with `code/`, `assets/` and `SHA256SUMS`):

```bash
sha256sum -c SHA256SUMS                                   # every line OK (macOS: shasum -a 256 -c)
tar -xzf code/evaluate_sim_bmk_src_20261219_v2.tar.gz              # -> evaluate_sim_bmk/
tar -xf assets/HotelBench-R1Pro-20261218_benchmark.tar            # -> HotelBench-R1Pro-20261218/benchmark/
tar -xzf code/generative_sim_bmk_src_20261219.tar.gz               # -> generative-sim-bmk/
mkdir -p generative-sim-bmk/robots/galaxea_r1pro
tar -xzf code/bmk_robot_galaxea_r1pro_src_20261219.tar.gz -C generative-sim-bmk/robots/galaxea_r1pro --strip-components=1
```

If you already unpacked `evaluate_sim_bmk/` and the benchmark while following `README_DELIVERY.md`, run only the last
three lines.

`generative-sim-bmk` must sit **next to** `evaluate_sim_bmk` (its default site expects `../evaluate_sim_bmk`), and the
R1 Pro plugin **inside** it at `robots/galaxea_r1pro/`.

Build the runtime image `bmk-eval-runtime:20261218` exactly as in `README_DELIVERY.md` ("Build the runtime image").
Nothing else is installed: the generator and the plugin run with the image's Python.

## 2. Set up: all five task packs

As in the evaluation guide (evaluate_sim_bmk `README.md`, "Set up", steps 1–3: all five task packs, T2 first), with
one difference: the generator is mounted into the container too:

```bash
cd evaluate_sim_bmk                         # in the delivery folder
export BMK_ASSETS=/path/to/assets BMK_DATA=/path/to/bmk_data GPUS=0
export HB=$PWD/../HotelBench-R1Pro-20261218/benchmark
export GEN=$PWD/../generative-sim-bmk
mkdir -p "$BMK_ASSETS" "$BMK_DATA"
cp -a "$HB/assets/." "$BMK_ASSETS/"
for t in T2_hot_drink_serving T1_room_putaway T5_coconut_pour T3_can_sweep T4_table_sweep; do   # T2 before T5
  python3 tools/bmk_package.py install "$HB/tasks/$t" --repo "$PWD" --genie-sim "$PWD/genie_sim_maxinsights" --assets "$BMK_ASSETS"
done
export BMK_EXTRA_MOUNTS="$HB $GEN"          # visible at the same paths inside the container
bash tools/docker/bmk_docker.sh up
bash tools/docker/bmk_docker.sh install     # no red ✗ (yellow hints about kosmo assets / Gemini do not matter here)
```

### Assets: only the delivered ones

The asset root now holds exactly `bmkgen_out/ objects/ robot/ simready/ SHA256SUMS`: the benchmark's `assets/` plus
what the five packs install. That is everything the 7 layouts read (each pack's `BMK_PACKAGE.json` lists its base
files under `requires`; all are present). The image contains no assets (`/geniesim_assets` is only the mount of
`BMK_ASSETS`), and no step of this delivery downloads any.

- Do not copy other asset libraries (for example the genie_sim / AgiBot asset release) into the asset root, and do
  not rebuild the robot model: `robot/galaxea_r1pro/` is the model the reference solutions were accepted with. The
  plugin's `tools/download_assets.sh` and `tools/build_r1pro_wuji.py` (for new robots) refuse to replace an existing
  model unless forced.
- The lobby scene (T2, T5) comes as two files that only work together: the collision mesh
  `scene_data/collision/collision_clear_tabletops.usdc` and T2's `bmk_serve/serve.usdc`, which holds the mesh's face
  indices. Do not replace one of them alone: with a mismatched pair the lobby collision is scrambled and the robot breaks
  apart within half a second. `bmk_docker.sh install` and the checksums below catch a changed file.
- `replay_hotelbench.sh` (below) first checks the base assets against the benchmark's `SHA256SUMS` and stops if one
  was changed; it also names any top-level folder that is not part of the delivery.
- The genie_sim source inside the evaluation package keeps upstream genie_sim's own asset downloader
  (`geniesim assets`, `geniesim bootstrap`: they fetch the AgiBot GenieSim asset release from ModelScope or
  HuggingFace). No step of this delivery calls it and these tasks do not need it; do not run it into this asset root.
  (When the container starts, the image fetches only the libuipc wheel, a simulator library, not assets.)
- Results are only comparable with ours when the asset root is the delivered one. `bmk_docker.sh install` checks it
  (green: only the delivered assets; yellow: extra files; red: changed or missing files). If a model or a reference
  solution behaves differently from ours, run it first. The reference-solution replay writes nothing into the asset
  root; the T1 export example in section 4 does, and says how to remove it again.

## 3. Replay the 7 reference solutions

One simulator at a time, about 30 minutes in all (Isaac start-up included):

```bash
bash tools/docker/bmk_docker.sh exec env CODE=$PWD \
  bash $GEN/robots/galaxea_r1pro/tools/replay_hotelbench.sh $BMK_DATA/ref_replay
```

Expected (simulated time; it is deterministic up to a few hundredths of a second):

| task | layout | manifest task | sim time (s) |
|---|---|---|---|
| T1 room put-away | L0 / L1 / L2 | `bmkgen_hotel_tidy_mid_r1pro_hotel_tidy_mid_l0` / `_l1` / `_l2` | 95.77 / 95.77 / 94.33 |
| T2 hot drink serving | L0 | `bmkgen_lobby_serve_round_r1pro_serve_hot_drink_l0` | 141.13 |
| T3 can sweep | L0 | `bmkgen_hotel_room_tidy_r1pro_room_tidy_l0` | 19.03 |
| T4 table sweep | L0 | `bmkgen_hotel_room_sweep_r1pro_room_sweep_l0` | 55.23 |
| T5 coconut milk pour | L0 | `bmkgen_hotel_lobby_serve_r1pro_pour__coconut_milk_bottle__cup__S05__tray_l0` | 53.93 |

The script ends with a table and `7/7 succeeded`. Per layout, `$BMK_DATA/ref_replay/<task>/` has `result.json`
(`success`, `sim_s`, `end_reason`), `sim.log` (runner and judge), `oracle.log` (reference-solution server) and
`video/`. One layout by hand:

```bash
bash tools/docker/bmk_docker.sh exec env CODE=$PWD bash $GEN/robots/galaxea_r1pro/tools/replay_reference.sh \
  $PWD/configs/bmkgen/hotel_room_tidy_r1pro__room_tidy/manifest.json bmkgen_hotel_room_tidy_r1pro_room_tidy_l0 \
  $BMK_DATA/ref_t3 29300 0
```

How it works: the plugin's `oracle_server.py` reads the layout's plan (the pack's `ref/plans/`, installed under
`configs/bmkgen/<project>/`) and serves joint targets over the runner's policy protocol; `evaluate_sim_bmk`
`tools/r1pro/run_episode.py` runs the scene and judges it online with the pack's judge card, contract and bindings,
exactly as for a model under test. Motion planning is IK + interpolation (`ORACLE_CUROBO=0`, the image has no cuRobo).

Physics: the replay uses the runner's physics, the same as an evaluation. The robot and every object run on CPU PhysX
(CCD on), the liquid of T5 alone on GPU PhysX in a physics scene of its own; the runner refuses other settings. What we
measured: on CPU, CCD on or off gives frame-identical results with at most about 0.2 mm of penetration; with the robot
and objects on GPU PhysX the fingers sink 1–4 cm into the microwave door. So do not move them to the GPU, in the runner
or in the plugin's test tools (`tools/gripper_subtests.py`: use `--canonical`). The generator's own genie path for
liquid tasks (other robots, `bmkgen/fluid.py`) still runs the whole scene on the GPU; R1 Pro tasks do not use it.

## 4. The generator: `bmkgen.cli`

Run it from the repo root (it is not pip-installed; started elsewhere it fails with `No module named bmkgen`), in the
container with the container site file:

```bash
bash tools/docker/bmk_docker.sh exec bash -c "cd $GEN && BMKGEN_SITE=sites/docker.yaml python3 -m bmkgen.cli --help"
```

**Export T1 from its generator output.** `generative-sim-bmk/examples/hotelbench_t1_workspace/` is the generator's
working directory of T1 (stage artifacts s0–s6, acceptance report, task USDs). Put it where the project file expects
it and export:

```bash
cp -a $GEN/examples/hotelbench_t1_workspace/hotel_tidy_mid_r1pro/. \
      $BMK_ASSETS/bmkgen_out/20261215_hotel_tidy/hotel_tidy_mid_r1pro/
bash tools/docker/bmk_docker.sh exec bash -c "cd $GEN && BMKGEN_SITE=sites/docker.yaml \
  python3 -m bmkgen.cli export projects/hotel_tidy/hotel_tidy_mid_r1pro.yaml --dest $BMK_DATA/export_t1"
# compare with the delivered T1 pack: no output = identical
P=$(ls -d $BMK_DATA/export_t1/eval_package_*/ | head -1)
for f in $(cd $HB/tasks/T1_room_putaway && find genie_sim_assets ref/plans repo -type f); do
  cmp -s "$P/$f" "$HB/tasks/T1_room_putaway/$f" || echo "DIFF $f"; done
```

The files the T1 pack already installed at that place are identical to the workspace's; the copy only adds the
generator's state (and the export writes a `pipeline.log` there). Remove those extra files afterwards, so that the
asset root again holds only the delivered assets (otherwise `bmk_docker.sh install` warns about them):

```bash
W=$BMK_ASSETS/bmkgen_out/20261215_hotel_tidy/hotel_tidy_mid_r1pro
K=$HB/tasks/T1_room_putaway/genie_sim_assets/bmkgen_out/20261215_hotel_tidy/hotel_tidy_mid_r1pro
(cd "$W" && find . -type f) | while IFS= read -r f; do [ -e "$K/$f" ] || rm -f "$W/$f"; done
find "$W" -mindepth 1 -type d -empty -delete
bash tools/docker/bmk_docker.sh install    # asset root: only the delivered assets again
```

Besides the compared files, the export also writes `repo/tools/r1pro/make_video.py`, which the delivered pack leaves
out, and its own `README.md` / `BMK_PACKAGE.json` (creation time, generator commit), so those differ from the pack.

Generating new BMKs (`bmkgen.cli run <project>`) needs, beyond this: Isaac Sim access from the generator (the
container), an LLM backend (`google-genai` is not in the image; or `llm.backend: off`) and assets for the new scene.
See `generative-sim-bmk/README.md` and the plugin's `README.md`.

## 5. What was added to make the replay work (reference-solution replay extension)

The T3, T4 and T5 reference solutions use plan kinds the generator's previous release did not have (`tool_sweep`,
`pour`, two-hand plans). They were developed in a separate working copy; for this delivery that work was merged into
both repositories (three-way merge, keeping every later fix of the main line) as one snapshot commit plus one merge
commit each (commit ids of our repositories; the source packages carry no git history, only `RELEASE`):

| repository | snapshot / merge | what it adds |
|---|---|---|
| generative-sim-bmk | `32084c9` / `38e1b3d` | `cap_tasks.py`: template `bin_hold_sweep`, sweep samplers with left-hand pan hold; `primitives.py`: pour geometry (lip, body-grasp pour step, clearance); `playbook.py`, `irm.py`, `nav.py`, `reach_check.py`: two-arm / cart routes, detours, body grasps; `genie_task.py`, `fluid.py`: liquid templates in task scenes, physics rate / iterations of the scene; `oracle_server.py`: tool and pour steps; stages s1, s3, s4, s5, s10, s11 follow; `tools/fluid_prep.py`, `fluid_settle.py`, `pour_sim_test.py`, `fluid_leak_test.py`: liquid templates and offline pour tests |
| bmk-robot-galaxea-r1pro | `a7f1fbf` / `19e961b` | `r1pro_sweep.py` (held broom / brush strokes into the pan), `r1pro_pour.py` (body grasp, pour about the lip, stand back), `r1pro_left.py` (left hand holds the pan while the torso moves), `oracle_server.py` (executes these plans), `r1pro_task.py` / `r1pro_export.py` (builds and exports them; two-gripper runner config), `tests/test_r1pro_pour.py`, `tools/oracle_dry.py` (offline dry run of a plan) |

Later commits make the default site a single machine and add `tools/replay_reference.sh`,
`tools/replay_hotelbench.sh`, the T1 example workspace and these documents.

## 6. Versions

| package | commit (`RELEASE`) |
|---|---|
| generative-sim-bmk | see `generative-sim-bmk/RELEASE` |
| bmk-robot-galaxea-r1pro | see `generative-sim-bmk/robots/galaxea_r1pro/RELEASE` |
| evaluate_sim_bmk | see `evaluate_sim_bmk/RELEASE` |
