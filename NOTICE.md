# Notices and licenses

| Part | License |
|---|---|
| The BMK generator in this repository (`bmkgen/`, `tools/`, `projects/`, `sites/`, `docs/`, `examples/`) | MaxInsights code. Use is governed by the agreement under which this package was delivered. |
| `bmkgen/data/omnigibson_mdl/*.mdl` | Copied unchanged from BEHAVIOR-1K OmniGibson, MIT License (`bmkgen/data/omnigibson_mdl/LICENSE`). |
| `examples/hotelbench_t1_workspace/` | Generator output for the HotelBench-R1Pro task T1, delivered with the benchmark under the same agreement. The scene and object USD files it refers to are in the benchmark's `assets/`, under the licenses stated there. |
| Python packages in `requirements.txt` / `requirements-curobo.txt` | Not bundled. Each is under its own license when you install it. |
| genie_sim (`evaluate_sim_bmk/genie_sim_maxinsights`, used through `paths.genie_sim`) | Not part of this repository; see the evaluation package's `NOTICE.md` (Mozilla Public License 2.0 for the AgiBot genie_sim sources). |
| NVIDIA Isaac Sim (the runtime image) | Not bundled. NVIDIA Omniverse License Agreement; see the evaluation package's `NOTICE.md`. |
| cuRobo (optional) | Not bundled. Installed only if you create the venv of `requirements-curobo.txt`; it is under NVIDIA's own cuRobo license. |
| Robot plugin `bmk-robot-galaxea-r1pro` | Separate source package with its own `NOTICE.md`. |
