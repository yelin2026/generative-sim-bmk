#!/usr/bin/env bash
# Run a python module of this repo inside the geniesim4 container (Isaac Sim 6.2), as isaac-sim.
# Every call copies the repo to its own dir so parallel runs never clash; GPU slots via the host lock.
#   tools/run_in_isaac.sh -m bmkgen.cli run projects/kosmo_teahouse.yaml --only s7_physics
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
. "$HERE/tools/site_env.sh"   # site file values (bmkgen/sitecfg.py), when one is in use
# MaxMerlin devbox (no docker; geniesim4 rootfs on CPFS run directly on the host): tools/devbox_isaac.sh
if ! command -v docker >/dev/null 2>&1 && [ -x "${BMKGEN_SIM:-/mnt/training/robot_learning/users/yelin/sim}/rootfs/usr/bin/python3" ]; then
  exec "$HERE/tools/devbox_isaac.sh" "$@"
fi
C=${BMKGEN_CONTAINER:-geniesim4}
U=${BMKGEN_CONTAINER_USER:-isaac-sim}
DST=/home/$U/bmkgen_runs/$(date +%Y%m%d%H%M%S)_$$
tar -C "$HERE" --exclude=.git --exclude=out --exclude=__pycache__ --exclude=.venv -cf - . \
  | docker exec -i -u "$U" "$C" bash -c "mkdir -p $DST && tar -C $DST -xf -"
trap 'docker exec -u "$U" "$C" rm -rf "$DST" >/dev/null 2>&1 || true' EXIT
docker exec -u "$U" "$C" bash -lc "cd $DST && python3 $*"
