# OmniGibson MDL modules

`omnigibson_vray_mtl.mdl`, `vray_maps.mdl`, `vray_materials.mdl`: copied unchanged from BEHAVIOR-1K OmniGibson
(`OmniGibson/omnigibson/materials`, commit bd049de), MIT License (see LICENSE).

BEHAVIOR-1K object materials reference `omnigibson_vray_mtl.mdl`, which Isaac Sim does not ship: without it the shader
fails and the object renders untextured grey. `bmkgen/omnigibson_mdl.py` puts these files next to a source asset that
uses them (s0 ingest, tools/fluid_prep.py); `tools/sim_host_run.sh` pushes them to the sim host's asset mirror and the
evaluation package export ships them.
