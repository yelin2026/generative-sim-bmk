#!/usr/bin/env bash
# One G1 episode of a generated task (generative-sim-bmk robot.preset g1) on a sim host, in host mode:
#   g1_episode.sh <manifest_g1.json> <task> <out_dir> <port> [policy] [gpu]
# Starts bmkgen/oracle_server_g1.py (the task's G1 plan, policy oracle | stand_still | declare_done | flail) on <port>,
# then evaluate_sim_bmk tools/g1/run_episode.py --scene <task USD> --truth --policy localhost:<port>, judged online with
# the manifest's card / bindings / contract. Manifest paths are host paths of the machine that built the BMK;
# MAP_FROM / MAP_TO rewrite them (default /home/yelin/codes/genie_sim_assets -> $SIM/genie_sim_assets).
# env: SIM (sim root), EVAL_CODE (evaluate_sim_bmk checkout), BMKGEN_CODE (this repo's checkout), MAP_FROM, MAP_TO,
#      MAX_S (default: the manifest's t_max), VIDEO=1, FINGER_V (default 0.1),
#      MODE (oracle --mode: full | grasp | reach), BASE (floating | fixed); MODE grasp / reach start the robot at the
#      plan's grasp stance (run_episode --start-pose)
set -uo pipefail
MAN=$1; TASK=$2; W=$3; PORT=$4; POLICY=${5:-oracle}; GPU=${6:-0}
SIM=${SIM:-/mnt/training/robot_learning/users/yelin/sim}
EVAL_CODE=${EVAL_CODE:?}; BMKGEN_CODE=${BMKGEN_CODE:?}
MAP_FROM=${MAP_FROM:-/home/yelin/codes/genie_sim_assets}; MAP_TO=${MAP_TO:-$SIM/genie_sim_assets}
MODE=${MODE:-full}; BASE=${BASE:-floating}
mkdir -p "$W"
read -r SCENE SPEC CONTRACT PLAN TMAX STANCE < <(/usr/bin/python3.12 "$BMKGEN_CODE/tools/g1_episode_args.py" "$MAN" "$TASK" "$W/bindings.json" "$MAP_FROM" "$MAP_TO")
[ -n "${STANCE:-}" ] || { echo "manifest lookup failed for $TASK" > "$W/preflight_failed"; exit 3; }
MAX_S=${MAX_S:-$TMAX}
printf '{"task": "%s", "policy": "%s", "mode": "%s", "base": "%s", "scene": "%s", "max_s": %s, "gpu": "%s", "port": %s}\n' \
  "$TASK" "$POLICY" "$MODE" "$BASE" "$SCENE" "$MAX_S" "$GPU" "$PORT" > "$W/episode.json"
date +%s > "$W/start_epoch"
"$SIM/bin/geniesim-host-env.sh" bash -c "cd '$BMKGEN_CODE' && exec python3 bmkgen/oracle_server_g1.py --plan '$PLAN' --port $PORT --code '$EVAL_CODE' --policy $POLICY --mode $MODE --log '$W/oracle.jsonl' --idle-file '$W/idle'" > "$W/oracle.log" 2>&1 &
SRV=$!
for _ in $(seq 60); do grep -q "listening on" "$W/oracle.log" 2>/dev/null && break; kill -0 $SRV 2>/dev/null || break; sleep 1; done
if ! grep -q "listening on" "$W/oracle.log"; then
  echo "oracle server did not start" > "$W/preflight_failed"; tail -20 "$W/oracle.log" >> "$W/preflight_failed"; kill $SRV 2>/dev/null; exit 3
fi
VID=(); [ "${VIDEO:-1}" = 1 ] && VID=(--video "$W/video")
SP=(); [ "$MODE" != full ] && SP=("--start-pose=$STANCE")
"$SIM/bin/geniesim-host-env.sh" env BMK_GPU="$GPU" BMK_OUT="$W/hook" BMK_SPEC="$SPEC" BMK_CONTRACT="$CONTRACT" \
  BMK_BINDINGS="$(cat "$W/bindings.json")" FINGER_V="${FINGER_V:-0.1}" \
  bash -c 'export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}/workspace/output/pylibs_sonic"; cd "$0" && exec python3 tools/g1/run_episode.py "$@"' \
  "$EVAL_CODE" --task "$TASK" --level L0 --scene "$SCENE" --base "$BASE" --truth --policy "127.0.0.1:$PORT" \
  --max-s "$MAX_S" --manifest none "${SP[@]}" "${VID[@]}" > "$W/sim.log" 2>&1
echo $? > "$W/sim_rc"
date +%s > "$W/end_epoch"
kill $SRV 2>/dev/null
grep -E "RESULT_DIR|done:" "$W/sim.log" | tail -2
