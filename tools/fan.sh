#!/bin/bash
# candidates side by side: build + s7/s8 only, one per host slot
cd ~/codes/create_bmk_wt/fine_nest
for spec in "$@"; do
  Y=${spec%%:*}; HOST=${spec##*:}
  N=$(basename $Y .yaml)
  (
    T0=$(date +%s)
    ~/codes/create_bmk/.venv/bin/python -m bmkgen.cli run $Y --until s6_build > ~/fine_logs/fan_$N.log 2>&1
    T1=$(date +%s)
    ~/codes/create_bmk/.venv/bin/python tools/sim_batch.py run $Y --stages s7 s8 --host $HOST --no-probe-first >> ~/fine_logs/fan_$N.log 2>&1
    T2=$(date +%s)
    echo "== $N build $((T1-T0))s sim $((T2-T1))s" >> ~/fine_logs/fan_$N.log
  ) &
  sleep 5
done
wait
