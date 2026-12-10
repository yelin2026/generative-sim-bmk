#!/usr/bin/env bash
# tools/bmkgen_bench.sh with the profiling GENIESIM_PY_CMD (tools/profile/prof_python); BMKGEN_GENIE_ROOT handled the
# same way (a batch's genie_sim version dir on a host without containers: its packages first, configs read from there)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd -P)"
export PATH="$HOME/.local/bin:$PATH"
export GENIESIM_PY_CMD="$HERE/prof_python"
G=${BMKGEN_GENIE_ROOT:-/workspace}
if [ "$G" != /workspace ]; then
  [ -e "$G/BMKGEN_SIM_VERSION.json" ] || { echo "[prof_bench] BMKGEN_GENIE_ROOT=$G is not a genie_sim version dir" >&2; exit 2; }
  export PYTHONPATH="$G/source/geniesim/src:$G/source/geniesim_benchmark/src:$G/source/geniesim_cli/src:$G/source/geniesim_ros/src${PYTHONPATH:+:$PYTHONPATH}"
  export GENIESIM_REPO_ROOT="$G" SIM_REPO_ROOT="$G" GENIESIM_REPO_PATH="$G"
  echo "[prof_bench] genie_sim from $G"
fi
cd "$G"
exec geniesim benchmark run "$@"
