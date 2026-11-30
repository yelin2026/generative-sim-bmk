#!/usr/bin/env bash
# Devbox counterpart of tools/run_in_isaac.sh. The 4-GPU devbox has no docker and allows no mounts / user
# namespaces (proot crashes Isaac's renderer), so the geniesim4 image (usr-geniesim4@2) runs directly on the host:
# its rootfs is extracted on CPFS, the top-level paths it expects are symlinks (one-time, after a devbox restart:
#   sudo $SIM/bin/geniesim-host-links.sh   ->  /isaac-sim /opt/{ros,geniesim,nvidia} /geniesim_assets /workspace)
# and $SIM/bin/geniesim-host-env.sh sets the image's python site dirs, libraries and ROS/genie env (host and image
# are both Ubuntu 24.04, glibc 2.39, python 3.12). Verified 2026-11-28: Isaac Sim renders on the devbox GPUs.
# Every call copies this repo to its own /tmp dir (like run_in_isaac.sh), so parallel runs never clash.
#   tools/devbox_isaac.sh -m bmkgen.cli run <project> --only s7_physics
# Env: BMKGEN_SIM (default: the site's host-mode host sim_root, via tools/site_env.sh); BMKGEN_GPU / ROS_DOMAIN_ID / BMKGEN_ORACLE pass
# through (set per slot by tools/devbox_run.sh). Never CUDA_VISIBLE_DEVICES: Isaac then renders nothing.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
. "$HERE/tools/site_env.sh"   # site file values (bmkgen/sitecfg.py), when one is in use
SIM=${BMKGEN_SIM:-}
[ -n "$SIM" ] || { echo "[devbox_isaac] BMKGEN_SIM not set and no host-mode host in the site file" >&2; exit 2; }
ENVSH=$SIM/bin/geniesim-host-env.sh
[ -x "$ENVSH" ] || { echo "[devbox_isaac] missing $ENVSH" >&2; exit 2; }
[ -e /isaac-sim/python_packages ] || { echo "[devbox_isaac] /isaac-sim missing: sudo $SIM/bin/geniesim-host-links.sh" >&2; exit 2; }
DST=$(mktemp -d /tmp/bmkgen_run_XXXXXX)
trap 'rm -rf "$DST"' EXIT
tar -C "$HERE" --exclude=.git --exclude=out --exclude=__pycache__ --exclude=.venv -cf - . | tar -C "$DST" -xf -
"$ENVSH" bash -c "cd $DST && python3 $*"
