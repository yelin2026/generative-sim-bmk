#!/usr/bin/env bash
# Persistent bmkgen worker (tools/sim_batch.py --mode worker): one per (GPU, slot), started once per batch by
# tools/sim_host_run.sh --worker inside a long-lived container (8-GPU host) or under the devbox host env (4-GPU devbox); runs the
# batch's units one after another, so container start, the geniesim bootstrap and the code / out-dir sync happen once.
#   sim_worker.sh <worker dir> <code dir>
# Queue (worker dir): inbox/<job>.job  line 1 = BMKGEN_ORACLE JSON (port_base is set here from PORT_BASE),
#                                       lines 2.. = the python arguments, one per line (-m bmkgen.cli run ...)
#   the oldest job moves to cur/, runs in <code dir> with its output in logs/<job>.log; done/<job>.rc = "rc t_start t_end"
#   (epoch s) is written atomically when it ends. ready = "t_ready" once the loop runs; heartbeat is touched while idle.
#   A file "stop" ends the loop after the current job (the driver normally stops workers by PID: sim_host_run.sh --stop).
#   A worker that sits idle for WORKER_IDLE_MAX seconds (default 3600) exits by itself: its driver is gone, and a worker
#   that never exits keeps its (GPU, slot) lock forever, so later batches wait for a slot while the GPUs are empty
#   (12-11: 8 of 8 slots on the 4-GPU devbox were held by workers of dead batches 1-6 days old).
# Env: PORT_BASE (oracle ports of this slot), ROS_DOMAIN_ID (set by the launcher), WORKER_IDLE_MAX (s, 0 = no cap).
set -u
W=$1; CODE=$2
mkdir -p "$W/inbox" "$W/cur" "$W/done" "$W/logs"
export PYTHONDONTWRITEBYTECODE=1
IDLE_MAX=${WORKER_IDLE_MAX:-3600}
idle0=$(date +%s)
date +%s > "$W/ready"
echo "[worker] ready on $(cat "$W/slot" 2>/dev/null) ports from ${PORT_BASE:-?} ROS domain ${ROS_DOMAIN_ID:-?} (code $CODE)"
while :; do
  [ -e "$W/stop" ] && { echo "[worker] stop file: exiting"; exit 0; }
  j=$(ls -1 "$W/inbox" 2>/dev/null | grep '\.job$' | sort | head -1)
  if [ -z "$j" ]; then
    touch "$W/heartbeat"
    if [ "$IDLE_MAX" -gt 0 ]; then
      if [ -e "$W/driver_hb" ]; then q=$(stat -c %Y "$W/driver_hb"); else q=$idle0; fi
      if [ $(( $(date +%s) - q )) -ge "$IDLE_MAX" ]; then
        echo "[worker] no driver for $(( $(date +%s) - q )) s (>= $IDLE_MAX): exiting and freeing the slot"
        date +%s > "$W/idle_exit"; exit 0
      fi
    fi
    sleep 2; continue
  fi
  n=${j%.job}
  mv "$W/inbox/$j" "$W/cur/$j" 2>/dev/null || { sleep 1; continue; }
  orc=$(sed -n 1p "$W/cur/$j")
  mapfile -t args < <(sed -n '2,$p' "$W/cur/$j")
  orc=$(ORC="$orc" PB="${PORT_BASE:-19400}" python3 -c 'import json,os;d=json.loads(os.environ["ORC"] or "{}");d["port_base"]=int(os.environ["PB"]);print(json.dumps(d))')
  t0=$(date +%s)
  echo "[worker] $(date '+%F %T') start $n"
  ( cd "$CODE" && BMKGEN_ORACLE="$orc" exec python3 "${args[@]}" ) > "$W/logs/$n.log" 2>&1 < /dev/null
  rc=$?
  echo "$rc $t0 $(date +%s)" > "$W/done/.$n.rc.tmp" && mv "$W/done/.$n.rc.tmp" "$W/done/$n.rc"
  rm -f "$W/cur/$j"
  echo "[worker] $(date '+%F %T') end $n rc $rc ($(( $(date +%s) - t0 )) s)"
  idle0=$(date +%s)
done
