#!/usr/bin/env bash
# sr33: s0-s5 on the workstation (s1b physics on the project's devbox), then unattended accept on that devbox.
# usage: tools/sr33_launch.sh <project-name>...      logs: /tmp/sr33run/<name>.{s5,accept}.log
cd "$(dirname "$0")/.." || exit 1
mkdir -p /tmp/sr33run
for n in "$@"; do
  f=projects/sr33/$n.yaml
  h=$(grep -oE "host: (gpu4|gpu8b)" "$f" | head -1 | cut -d" " -f2)
  (
    .venv/bin/python -m bmkgen.cli run "$f" --until s5_layout ${SR33_FORCE:+--force $SR33_FORCE} --yes > /tmp/sr33run/$n.s5.log 2>&1
    echo "S5_EXIT $?" >> /tmp/sr33run/$n.s5.log
    grep -q "S5_EXIT 0" /tmp/sr33run/$n.s5.log && .venv/bin/python -m bmkgen.cli accept "$f" --detach --host "$h" --slots 2 --bmk-layouts 1 > /tmp/sr33run/$n.accept.log 2>&1
    echo "ACCEPT_LAUNCH_EXIT $?" >> /tmp/sr33run/$n.accept.log
  ) > /dev/null 2>&1 < /dev/null &
  echo "$n -> $h"
done
