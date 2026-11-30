#!/usr/bin/env bash
# Devbox counterpart of tools/sim_host_run.sh, for tools/sim_batch.py --runner tools/devbox_run.sh (driver started on the
# 4-GPU devbox itself). Runs a python module of this repo locally in host mode (tools/devbox_isaac.sh) on a free
# (GPU, slot): one lock per (GPU, slot) under /tmp/bmkgen_devbox; GPUs tried by free memory, most first.
# Per slot s on GPU g (same plan as sim_host_run.sh): ROS_DOMAIN_ID 60+g+8s, oracle TCP ports 20000+100*(5g+s) ..+99,
# BMKGEN_GPU=g (sim_launch.patch_gpu -> SimulationApp active_gpu/physics_gpu=g, multi_gpu off; CUDA_VISIBLE_DEVICES
# must NOT be used: Isaac's RTX then finds no matching graphics device and renders nothing, 2026-11-28).
#   tools/devbox_run.sh -m bmkgen.cli run <project> --only s7_physics --force s7_physics
#   tools/devbox_run.sh --stop <id>...     stop our runs (process group)
#   tools/devbox_run.sh --list             our live runs: id gpu slot age_s
# Env: SIM_GPUS (default BMKGEN_DEVBOX_GPUS = site devbox gpus, else "0 1 2 3"), SIM_SLOTS_PER_GPU (1..5), BMKGEN_DEVBOX_MIN_FREE_MB (14000), BMKGEN_ORACLE.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
. "$HERE/tools/site_env.sh"   # site file values (bmkgen/sitecfg.py), when one is in use
GPUS=${SIM_GPUS:-${P110_GPUS:-${BMKGEN_DEVBOX_GPUS:-"0 1 2 3"}}}   # P110_*: old names; batch, else site hosts.<devbox>.gpus (site_env.sh)
SLOTS=${SIM_SLOTS_PER_GPU:-${P110_SLOTS_PER_GPU:-1}}
MIN_FREE=${BMKGEN_DEVBOX_MIN_FREE_MB:-14000}
ST=/tmp/bmkgen_devbox
mkdir -p "$ST/locks" "$ST/runs"
[ "$SLOTS" -ge 1 ] && [ "$SLOTS" -le 5 ] || { echo "[devbox] SIM_SLOTS_PER_GPU must be 1..5" >&2; exit 2; }
case ${1:-} in
  --stop)
    shift
    for id in "$@"; do
      p=$(cat "$ST/runs/$id/pgid" 2>/dev/null) && kill -TERM -- "-$p" 2>/dev/null && echo "[devbox] stopped $id"
    done
    exit 0 ;;
  --list)
    for d in "$ST"/runs/*/; do
      p=$(cat "$d/pgid" 2>/dev/null) || continue
      kill -0 "$p" 2>/dev/null && echo "$(basename "$d") $(cat "$d/slot" 2>/dev/null) $(( $(date +%s) - $(stat -c %Y "$d/pgid") ))"
    done
    exit 0 ;;
esac
ID=$(date +%Y%m%d_%H%M%S)_$$
D=$ST/runs/$ID; mkdir -p "$D"
echo "[devbox $ID] queued: $*"
while true; do
  for g in $(for x in $GPUS; do echo "$(nvidia-smi -i "$x" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ') $x"; done \
             | sort -rn | awk -v m="$MIN_FREE" '$1 >= m {print $2}'); do
    for s in $(seq 0 $((SLOTS - 1))); do
      exec 9>"$ST/locks/gpu${g}_s${s}.lock"
      flock -n 9 || { exec 9>&-; continue; }
      DOMAIN=$((60 + g + 8 * s)); PORT_BASE=$((20000 + 100 * (5 * g + s)))
      ORC=$(BMKGEN_ORACLE="${BMKGEN_ORACLE:-}" python3 -c "import json,os;d=json.loads(os.environ['BMKGEN_ORACLE'] or '{}');d['port_base']=$PORT_BASE;print(json.dumps(d))")
      echo "$g $s" > "$D/slot"
      echo "[devbox $ID] run on GPU $g slot $s (ports from $PORT_BASE, ROS domain $DOMAIN)"
      BMKGEN_GPU=$g ROS_DOMAIN_ID=$DOMAIN BMKGEN_ORACLE="$ORC" setsid "$HERE/tools/devbox_isaac.sh" "$@" 9>&- &
      pid=$!; echo "$pid" > "$D/pgid"
      wait "$pid"; rc=$?
      echo "[devbox $ID] exited $rc on GPU $g slot $s"
      exit $rc
    done
  done
  echo "[devbox $ID] no free slot ($SLOTS per GPU in [$GPUS], >= $MIN_FREE MB free), waiting"
  sleep 30
done
