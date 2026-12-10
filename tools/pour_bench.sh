#!/usr/bin/env bash
# pour speed bench: s0-s5 on the workstation, then accept (no videos) on the project host; wall times per phase.
# usage: tools/pour_bench.sh <project.yaml>... (run one after another)   logs/times: /tmp/pourbench/<name>.*
cd "$(dirname "$0")/.." || exit 1
mkdir -p /tmp/pourbench
for f in "$@"; do
  n=$(basename "$f" .yaml); h=$(grep -oE "host: (gpu4|gpu8b)" "$f" | head -1 | cut -d" " -f2)
  T=/tmp/pourbench/$n.times; : > "$T"
  t0=$(date +%s); echo "start $t0" >> "$T"
  .venv/bin/python -m bmkgen.cli run "$f" --until s5_layout --yes > /tmp/pourbench/$n.s5.log 2>&1; rc=$?
  t1=$(date +%s); echo "s0_s5 $((t1-t0)) rc=$rc" >> "$T"
  if [ $rc -eq 0 ]; then
    .venv/bin/python -m bmkgen.cli accept "$f" --host "$h" --slots 2 --bmk-layouts ${BENCH_LAYOUTS:-1} --no-videos > /tmp/pourbench/$n.accept.log 2>&1; rc=$?
    t2=$(date +%s); echo "accept $((t2-t1)) rc=$rc" >> "$T"
  fi
  echo "total $(( $(date +%s)-t0 ))" >> "$T"
done
