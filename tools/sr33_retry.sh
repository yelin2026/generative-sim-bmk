#!/usr/bin/env bash
# sr33 retry: reject the failed layout of the named tasks, let s5 draw ONE replacement per task (other tasks of the
# project keep their layouts: same s5 input -> incremental), clear the rejection list (layout-name trap, see
# memory create-bmk-nine-fine), then accept again (--keep-passed skips layouts that already passed).
# usage: tools/sr33_retry.sh <project>:<task>[,<task>...] ...     logs: /tmp/sr33run/<project>.{s5,accept}.log
cd "$(dirname "$0")/.." || exit 1
mkdir -p /tmp/sr33run
R=$(date +%s)
for spec in "$@"; do
  n=${spec%%:*}; tasks=${spec#*:}
  f=projects/sr33/$n.yaml
  h=$(grep -oE "host: (gpu4|gpu8b)" "$f" | head -1 | cut -d" " -f2)
  art=$(.venv/bin/python -c "
from bmkgen import pipeline; print(pipeline.Ctx(pipeline.Project.load('$f'), llm_enabled=False).art)" 2>/dev/null | tail -1)
  [ -d "$art" ] || { echo "$n: no artifacts dir ($art)"; continue; }
  mkdir -p "$art/repair"
  python3 - "$art/repair/rejected_layouts.json" "$tasks" "$R" <<'EOF'
import json, sys
p, tasks, r = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
json.dump({t: {"L0": {"round": r, "stage": "s8_oracle", "kind": "sr33_retry"}} for t in tasks}, open(p, "w"), indent=1)
EOF
  (
    .venv/bin/python -m bmkgen.cli run "$f" --until s5_layout --force s5_layout --yes > /tmp/sr33run/$n.s5.log 2>&1
    echo "S5_EXIT $?" >> /tmp/sr33run/$n.s5.log
    echo "{}" > "$art/repair/rejected_layouts.json"
    grep -q "1/1 layouts in" /tmp/sr33run/$n.s5.log && .venv/bin/python -m bmkgen.cli accept "$f" --detach --host "$h" --slots 2 --bmk-layouts 1 > /tmp/sr33run/$n.accept.log 2>&1
    echo "ACCEPT_LAUNCH_EXIT $?" >> /tmp/sr33run/$n.accept.log
  ) > /dev/null 2>&1 < /dev/null &
  echo "$n [$tasks] -> $h"
done
