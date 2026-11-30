#!/usr/bin/env bash
# second round: render off scaling + 2 processes on 2 different GPUs (GPU vs CPU contention)
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd -P)"
O=$1
"$HERE/tools/multienv_proto/run_compare.sh" 0 "$O/norender" "1 2 4" --steps 2400 --warmup 120 --render 0
mkdir -p "$O/twogpu"
for g in 1 2; do "$HERE/tools/devbox_isaac.sh" "$HERE/tools/multienv_proto/proto_step.py" --gpu $g --n 1 --steps 2400 --out "$O/twogpu/g$g.json" 2>&1 | grep RESULT & done
wait
