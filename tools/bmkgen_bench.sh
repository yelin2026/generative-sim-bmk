#!/usr/bin/env bash
# Genie Sim benchmark run with the bmk judge hook and bmkgen's speed-ups (bmkgen/sim_launch.py), inside the
# geniesim4 container as isaac-sim. Same as maxinsights tools/bmk_bench.sh except GENIESIM_PY_CMD.
#   BMKGEN_BMK_ROOT=<bmk mirror> tools/bmkgen_bench.sh <genie task> --infer-host localhost:19400 -- --app.headless=true ...
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd -P)"
export PATH="$HOME/.local/bin:$PATH"
export GENIESIM_PY_CMD="$HERE/bmkgen_python"
cd /workspace
exec geniesim benchmark run "$@"
