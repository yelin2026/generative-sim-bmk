#!/usr/bin/env bash
# tools/bmkgen_bench.sh with the profiling GENIESIM_PY_CMD (tools/profile/prof_python)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd -P)"
export PATH="$HOME/.local/bin:$PATH"
export GENIESIM_PY_CMD="$HERE/prof_python"
cd /workspace
exec geniesim benchmark run "$@"
