#!/usr/bin/env bash
# Genie Sim benchmark run with the bmk judge hook and bmkgen's speed-ups (bmkgen/sim_launch.py), inside the
# geniesim4 container as isaac-sim. Same as maxinsights tools/bmk_bench.sh except GENIESIM_PY_CMD.
#   BMKGEN_BMK_ROOT=<bmk mirror> tools/bmkgen_bench.sh <genie task> --infer-host localhost:19400 -- --app.headless=true ...
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd -P)"
export PATH="$HOME/.local/bin:$PATH"
export GENIESIM_PY_CMD="$HERE/bmkgen_python"
# BMKGEN_GENIE_ROOT: the batch's genie_sim version dir on a host without containers (4-GPU devbox, where /workspace is a
# symlink to the shared copy): its packages go first on PYTHONPATH (ahead of the editable /workspace/source/*/src
# entries of the image's site-packages) and genie runs from there. 8-GPU host mounts the version dir at /workspace instead.
G=${BMKGEN_GENIE_ROOT:-/workspace}
if [ "$G" != /workspace ]; then
  [ -e "$G/BMKGEN_SIM_VERSION.json" ] || { echo "[bmkgen_bench] BMKGEN_GENIE_ROOT=$G is not a genie_sim version dir" >&2; exit 2; }
  export PYTHONPATH="$G/source/geniesim/src:$G/source/geniesim_benchmark/src:$G/source/geniesim_cli/src:$G/source/geniesim_ros/src${PYTHONPATH:+:$PYTHONPATH}"
  export GENIESIM_REPO_ROOT="$G"
  # genie reads its configs (eval_tasks/<task>.json ...) from $SIM_REPO_ROOT / $GENIESIM_REPO_PATH, which the devbox host
  # env (geniesim-host-env.rc) pins to /workspace = the shared copy without this batch's task files (2026-11-29)
  export SIM_REPO_ROOT="$G" GENIESIM_REPO_PATH="$G"
  echo "[bmkgen_bench] genie_sim from $G"
fi
cd "$G"
exec geniesim benchmark run "$@"
