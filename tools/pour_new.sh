#!/usr/bin/env bash
# LIQ-3 new method bench: s5 -> accept 1 layout (anchor) -> tools/pour_style.py (other styles, same positions) -> accept the variants
cd "$(dirname "$0")/.." || exit 1
# one queue over both devboxes: a host with no free slot no longer stalls the batch
f=${1:-projects/pour/liq3.yaml}; h=${2:-gpu8b,gpu4}; n=$(basename "$f" .yaml)
mkdir -p /tmp/pourbench; T=/tmp/pourbench/$n.times; : > "$T"
t0=$(date +%s); echo "start $t0" >> "$T"
step() { local s=$(date +%s); "$@"; local rc=$?; echo "$name $(( $(date +%s)-s )) rc=$rc" >> "$T"; return $rc; }
name=s0_s5;  step .venv/bin/python -m bmkgen.cli run "$f" --until s5_layout --yes > /tmp/pourbench/$n.s5.log 2>&1 || exit 1
name=accept_anchor; step .venv/bin/python -m bmkgen.cli accept "$f" --host "$h" --slots 2 --bmk-layouts 1 --no-videos > /tmp/pourbench/$n.accept1.log 2>&1 || exit 1
name=style;  step .venv/bin/python tools/pour_style.py "$f" > /tmp/pourbench/$n.style.log 2>&1 || exit 1
name=accept_styles; step .venv/bin/python -m bmkgen.cli accept "$f" --host "$h" --slots 2 --bmk-layouts 3 --keep-passed --no-videos > /tmp/pourbench/$n.accept2.log 2>&1
echo "total $(( $(date +%s)-t0 ))" >> "$T"
