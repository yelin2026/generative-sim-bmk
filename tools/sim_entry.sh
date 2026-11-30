#!/usr/bin/env bash
# Container entry for bmkgen runs on the 8-GPU host (tools/sim_host_run.sh, one-shot units and persistent workers), in place of the
# image's /usr/local/bin/geniesim-entrypoint. The 8-GPU host containers all share ONE writable rootfs directory
# (ctr run --rootfs), so the entrypoint's per-start bootstrap (pip install -e of the 5 geniesim peers into
# /isaac-sim/.local, the libuipc check) only rewrites what the previous container already installed - 20-40 s per start
# and an uninstall/reinstall race with the containers that are running. When that install is present this script does
# the rest of the entrypoint (the environment of its phase 2; /etc/profile.d/geniesim.sh and omni_python persist in the
# rootfs) and drops to isaac-sim; otherwise, or with BMKGEN_FULL_BOOTSTRAP=1, it runs the original entrypoint.
#   sim_entry.sh <command...>        (as root, like the entrypoint)
set -e
t0=$(date +%s.%N)
SP=/isaac-sim/.local/lib/python3.12/site-packages
ok=1
for p in geniesim geniesim_cli geniesim_benchmark geniesim_ros geniesim_assets; do
  compgen -G "$SP/${p}-*.dist-info" > /dev/null || { ok=0; break; }
done
[ -x /isaac-sim/.local/bin/geniesim ] && [ -f /etc/profile.d/geniesim.sh ] && [ -x /usr/local/bin/omni_python ] || ok=0
if [ "$ok" != 1 ] || [ "${BMKGEN_FULL_BOOTSTRAP:-0}" = 1 ]; then
  echo "[sim_entry] $( [ "$ok" = 1 ] && echo 'BMKGEN_FULL_BOOTSTRAP=1' || echo 'geniesim install missing in the rootfs'): running geniesim-entrypoint"
  exec /usr/local/bin/geniesim-entrypoint "$@"
fi
# phase 2 of geniesim-entrypoint (HOST_UID/GID stay 1234: no remap)
export ROS_DISTRO=${ROS_DISTRO:-jazzy} RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_VERSION=2 ROS_PYTHON_VERSION=3
export ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY:-1} ROS_AUTOMATIC_DISCOVERY_RANGE=${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}
export GENIESIM_IN_CONTAINER=1 WARP_CACHE_PATH=/tmp/geniesim-newton-warp-1234
mkdir -p "$WARP_CACHE_PATH" && chown 1234:1234 "$WARP_CACHE_PATH" 2>/dev/null || true
echo "[sim_entry] geniesim install present in the shared rootfs: bootstrap skipped ($(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.2f", b-a}') s)"
if [ "$(id -u)" = 0 ]; then exec gosu isaac-sim "$@"; fi
exec "$@"
