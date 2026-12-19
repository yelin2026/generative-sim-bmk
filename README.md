# generative-sim-bmk (`bmkgen`): BMK generator

`bmkgen` builds robot manipulation benchmarks (BMKs) for simulation: from a scene, object assets and a robot it
generates tasks, layouts (object poses, robot start), judge cards, task USDs and reference-solution plans, verifies
them in Isaac Sim, and exports them as evaluation packages for `evaluate_sim_bmk`. The HotelBench-R1Pro task packs
were made with it.

This copy is the customer delivery (source package `generative_sim_bmk_src_<date>.tar.gz`, file `RELEASE` = commit).
It goes with:

| package | what | where it goes |
|---|---|---|
| `evaluate_sim_bmk_src_<date>.tar.gz` | evaluation code, genie_sim source, runtime Dockerfile | `<work>/evaluate_sim_bmk/` (next to this repo) |
| `bmk_robot_galaxea_r1pro_src_<date>.tar.gz` | Galaxea R1 Pro robot plugin (reference-solution server, R1 Pro task builder, export) | `<work>/generative-sim-bmk/robots/galaxea_r1pro/` |
| HotelBench-R1Pro benchmark | scenes, objects, robot model, 5 task packs | `<work>/HotelBench-R1Pro-20261218/benchmark/`; its `assets/` and task packs are installed into the asset root (`/geniesim_assets` in the container) |

Step-by-step instructions for the whole delivery (install, replay the 7 HotelBench reference solutions, export):
**`FULL_PACKAGE.md`**.

## Layout

```
bmkgen/            the generator (python -m bmkgen.cli); stages in bmkgen/stages/s0_ingest .. s11_freeze
  tests/           unit tests (pytest; no simulator needed)
  data/            OmniGibson MDL materials, measured field notes, asset envelope table
projects/          project files (YAML) of the HotelBench R1 Pro tasks T1 (hotel_tidy) and T2 (lobby_serve)
examples/          hotelbench_t1_workspace/: the generator output of T1, to try `export` without running the pipeline
robots/            robot plugins: robots/<dir>/bmk_robot_*/ (unpack the R1 Pro plugin into robots/galaxea_r1pro/)
sites/             site files: example.yaml (template), docker.yaml (inside the evaluation container)
tools/             helper scripts the stages call (Isaac launch, batch runner, fluid templates, ...)
docs/              design notes (partly in Chinese): OVERVIEW, ROBOT_PLUGINS, FLUID, posture
```

Many code comments and the project files' comments are in Chinese or carry dated notes (`12-16 ...`) from the
experiments that set a value; they explain why a threshold is what it is and can be ignored when using the tool.

## Requirements

The simplest place to run `bmkgen` is **inside the evaluation container** of `evaluate_sim_bmk` (image
`bmk-eval-runtime:20261218`, built from its Dockerfile): its `python3` (3.12) already has numpy, scipy, shapely,
trimesh, rtree, networkx, pycollada, pxr (USD), PyYAML, Pillow, matplotlib, msgpack, websockets, jsonschema and pytest.
Not in the image:

| missing | needed for | how |
|---|---|---|
| `google-genai`, `google-auth` | LLM backend `gemini` (asset annotation, task wording) of `bmkgen.cli run` | `pip install google-genai google-auth`, or use `llm.backend: off` / another backend (`bmkgen/llm.py`) |
| cuRobo | optional GPU motion planning (`ORACLE_CUROBO=1`, `layout.curobo_prefilter`) | own venv, `requirements-curobo.txt`; without it IK + interpolation is used (that is how HotelBench was verified) |

The image versions differ from the pins in `requirements.txt` (e.g. numpy 2.3 / trimesh 4.11 in the image); the unit
tests pass with both. On a plain host use Python 3.10 and `tools/setup_venv.sh` (= `pip install -r requirements.txt`).

## Install

```bash
cd <work>                                   # holds evaluate_sim_bmk/ already (in the delivery: the delivery folder)
tar -xzf generative_sim_bmk_src_<date>.tar.gz                    # -> generative-sim-bmk/
mkdir -p generative-sim-bmk/robots/galaxea_r1pro
tar -xzf bmk_robot_galaxea_r1pro_src_<date>.tar.gz -C generative-sim-bmk/robots/galaxea_r1pro --strip-components=1
```

To use it in the evaluation container, mount it before `bmk_docker.sh up`:

```bash
export BMK_EXTRA_MOUNTS="$HB $PWD/generative-sim-bmk"      # same path inside the container
```

Always run it **from the repo root** (or put the repo root on `PYTHONPATH`): `bmkgen` is not pip-installed, so
`python3 -m bmkgen.cli` started from another folder fails with `No module named bmkgen`.

```bash
cd <work>/generative-sim-bmk
BMKGEN_SITE=sites/docker.yaml python3 -m bmkgen.cli --help        # in the container
python3 -m pytest -q -p no:cacheprovider bmkgen/tests robots/galaxea_r1pro/tests
```

## Assets: only the delivered ones

The asset root is the HotelBench benchmark's `assets/` plus the task packs installed into it (evaluate_sim_bmk
`tools/bmk_package.py install`). Nothing else is needed and nothing in this delivery downloads assets:

- The R1 Pro robot model is in the benchmark (`robot/galaxea_r1pro/`); the reference solutions were accepted with it.
  The plugin's `tools/download_assets.sh` / `tools/build_r1pro_wuji.py` (which build the model from its public sources
  for new robots) refuse to overwrite an existing model unless forced.
- Do not add other asset libraries (for example the genie_sim / AgiBot asset release) to the asset root for these
  tasks. `robots/galaxea_r1pro/tools/replay_hotelbench.sh` checks the delivered base assets against the benchmark's
  `SHA256SUMS` before it runs and names any folder that is not part of the delivery.
- The genie_sim source in the evaluation package has upstream genie_sim's asset downloader (`geniesim assets`); it is
  not needed for anything here, do not run it into this asset root.
- The generator's built-in default robot (Agibot G2, used when a project has no `robot:` section) and the G2 project
  types read robot and scene files from a genie_sim asset release; they are not part of this delivery. Every project
  here sets `robot: {preset: r1pro}`.

## Site

Where genie_sim, the assets and evaluate_sim_bmk are is a "site" (`bmkgen/sitecfg.py`). Built-in default: one machine,
no remote hosts, `evaluate_sim_bmk` next to this repo, assets in `~/genie_sim_assets`. Override with a YAML file
(`BMKGEN_SITE=<file>` or `~/.config/bmkgen/site.yaml`): `sites/docker.yaml` for inside the evaluation container,
`sites/example.yaml` as a template (it also shows how to describe remote GPU hosts). `python3 -m bmkgen.sitecfg show`
prints the resolved values.

## Commands

```bash
python3 -m bmkgen.cli --help
python3 -m bmkgen.cli status  <project.yaml>         # which stages are done / cached
python3 -m bmkgen.cli run     <project.yaml> [--until s6_build]    # the pipeline (needs Isaac Sim + an LLM backend)
python3 -m bmkgen.cli export  <project.yaml> --dest <dir> [--no-tar]   # evaluation package of an accepted project
```

For an R1 Pro project `export` writes the package format `bmkgen-eval-r1pro/1` (one package per task, made by the
plugin's `r1pro_export.py`): `BMK_PACKAGE.json`, `genie_sim_assets/`, `repo/` (manifest, judge card, contract, runner
files), `ref/plans/`. That is the format of the HotelBench task packs; `FULL_PACKAGE.md` shows how to export T1 from
`examples/hotelbench_t1_workspace/` and compare it with the delivered T1 pack.

The R1 Pro acceptance (reference solution + null policies on the built layouts) is the plugin's `tools/r1_accept.py`;
replaying reference solutions of an installed package is `tools/replay_reference.sh` / `tools/replay_hotelbench.sh`
in the plugin (see its README).

## What is not in this delivery

- The Agibot G2 dexterous-hand plugin and the Unitree G1 plugin (`robots/agibot_g2`, `robots/unitree_g1`); G2 / G1
  projects. `bmkgen/robots/g1_layouts.py` stays: despite its name it holds the stance samplers every plugin robot
  without an IRM uses, the R1 Pro included.
- Our internal tools for remote GPU hosts, profiling and debugging; internal design notes.
- Project files of HotelBench T3, T4 and T5: they were built in a separate working copy and are not in this repository
  (their task packs, plans and judge cards are in the benchmark; the generator code they need is). T2's delivered pack was also finalised after the project file
  here (start pose and wording), so `export` of T2 differs from the pack; T1 exports byte-identical.
