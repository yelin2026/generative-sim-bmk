#!/bin/bash
# debug round: build what changed, then only s7+s8 on the devbox. No judge nulls, no export, no video.
set -u
P=$1; HOST=${2:-gpu4}
cd ~/codes/create_bmk_wt/fine_nest
Y=projects/fine/fine_st1_$P.yaml
T0=$(date +%s)
~/codes/create_bmk/.venv/bin/python -m bmkgen.cli run $Y --until s6_build 2>&1 | stdbuf -oL grep --line-buffered -v Warning | stdbuf -oL grep --line-buffered -E "s1b_physics\]|s4_tasks\]|s5\] st1|s5_layout\]|s6_build\]|nest gate|rror" | stdbuf -oL cut -c1-200
T1=$(date +%s)
~/codes/create_bmk/.venv/bin/python tools/sim_batch.py run $Y --stages s7 s8 --host $HOST --no-probe-first 2>&1 | stdbuf -oL grep --line-buffered -v Warning | stdbuf -oL grep --line-buffered -E "done  L__|summary:|rror" | stdbuf -oL cut -c1-170
T2=$(date +%s)
echo "== $P build $((T1-T0))s  sim $((T2-T1))s  total $(( (T2-T0)/60 ))m$(( (T2-T0)%60 ))s"
~/codes/create_bmk/.venv/bin/python -c "
import json,sys
f=\"/home/yelin/codes/genie_sim_assets/bmkgen_out/20261210_fine/fine_st1_$P/artifacts/s8_oracle/st1_nest_bowls/L0_summary.json\"
try:
    r=json.load(open(f))[\"runs\"][0]; print(\"  tags\", r[\"failure_tags\"][:5]); print(\"  checkpoints\", r[\"checkpoints\"])
except Exception as e: print(\"  no summary\", e)"
