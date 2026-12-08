#!/usr/bin/env bash
# One R1 Pro + Wuji episode of a generated task (generative-sim-bmk robot.preset r1pro) on a sim host, host mode:
#   r1pro_episode.sh <manifest_r1pro.json> <task> <out_dir> <port> [policy] [gpu]
# Starts bmkgen/oracle_server_r1pro.py (policy oracle | stand_still | declare_done | flail) on <port>, then
# evaluate_sim_bmk tools/r1pro/run_episode.py --scene <task USD> --truth --policy localhost:<port>, judged online with
# the manifest's card / bindings / contract. MAP_FROM / MAP_TO rewrite the manifest's host paths (tools/g1_episode.sh).
# env: SIM, EVAL_CODE, BMKGEN_CODE, MAP_FROM, MAP_TO, MAX_S (default: manifest t_max), VIDEO (default 1)
set -uo pipefail
MAN=$1; TASK=$2; W=$3; PORT=$4; POLICY=${5:-oracle}; GPU=${6:-0}
SIM=${SIM:-/mnt/training/robot_learning/users/yelin/sim}
EVAL_CODE=${EVAL_CODE:?}; BMKGEN_CODE=${BMKGEN_CODE:?}
MAP_FROM=${MAP_FROM:-/home/yelin/codes/genie_sim_assets}; MAP_TO=${MAP_TO:-$SIM/genie_sim_assets}
mkdir -p "$W"
read -r SCENE SPEC CONTRACT PLAN TMAX STANCE < <(/usr/bin/python3.12 "$BMKGEN_CODE/tools/g1_episode_args.py" "$MAN" "$TASK" "$W/bindings.json" "$MAP_FROM" "$MAP_TO")
[ -n "${STANCE:-}" ] || { echo "manifest lookup failed for $TASK" > "$W/preflight_failed"; exit 3; }
MAX_S=${MAX_S:-$TMAX}
printf '{"task": "%s", "policy": "%s", "scene": "%s", "max_s": %s, "gpu": "%s", "port": %s}\n' \
  "$TASK" "$POLICY" "$SCENE" "$MAX_S" "$GPU" "$PORT" > "$W/episode.json"
date +%s > "$W/start_epoch"
"$SIM/bin/geniesim-host-env.sh" env ASSETS_ROOT="$MAP_TO" CUROBO_GPU="$GPU" ORACLE_CUROBO="${ORACLE_CUROBO:-1}" bash -c "cd '$BMKGEN_CODE' && exec python3 bmkgen/oracle_server_r1pro.py --plan '$PLAN' --port $PORT --policy $POLICY --log '$W/oracle.jsonl'" > "$W/oracle.log" 2>&1 &
SRV=$!
for _ in $(seq 60); do grep -q "listening on" "$W/oracle.log" 2>/dev/null && break; kill -0 $SRV 2>/dev/null || break; sleep 1; done
if ! grep -q "listening on" "$W/oracle.log"; then
  echo "oracle server did not start" > "$W/preflight_failed"; tail -20 "$W/oracle.log" >> "$W/preflight_failed"; kill $SRV 2>/dev/null; exit 3
fi
VID=(); [ "${VIDEO:-1}" = 1 ] && VID=(--video "$W/video")
"$SIM/bin/geniesim-host-env.sh" env BMK_GPU="$GPU" BMK_OUT="$W/hook" BMK_SPEC="$SPEC" BMK_CONTRACT="$CONTRACT" \
  BMK_BINDINGS="$(cat "$W/bindings.json")" \
  bash -c 'cd "$0" && exec python3 tools/r1pro/run_episode.py "$@"' \
  "$EVAL_CODE" --task "$TASK" --scene "$SCENE" --truth --policy "127.0.0.1:$PORT" --max-s "$MAX_S" "${VID[@]}" > "$W/sim.log" 2>&1
echo $? > "$W/sim_rc"
date +%s > "$W/end_epoch"
kill $SRV 2>/dev/null
grep -E "RESULT_DIR|done:" "$W/sim.log" | tail -2
