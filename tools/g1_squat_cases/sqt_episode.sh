#!/usr/bin/env bash
# sqt_episode.sh <case dir> <tag> <port> <ORACLE_ARM_STOP 0|1> : MODE=grasp oracle episode on GPU 6 (g1-squat-oracle)
C=$1; TAG=$2; PORT=$3; AS=$4
S=/mnt/training/robot_learning/users/yelin/sim
EC=$S/codes/mss_squat; BC=$S/codes/create_bmk_g1squat; W=$S/g1squat/oracle/$TAG
source $C/case.env      # TASK PROJ STANCE
M=$S/genie_sim_assets/bmkgen_out/20261204_unitree
rm -rf $W; mkdir -p $W
read -r SCENE SPEC CONTRACT PLAN TMAX ST0 < <(/usr/bin/python3.12 $BC/tools/g1_episode_args.py $M/$PROJ/manifest_g1.json $TASK $W/bindings.json /home/yelin/codes/genie_sim_assets $S/genie_sim_assets)
$S/bin/geniesim-host-env.sh env ORACLE_ARM_STOP=$AS OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=2 bash -c "cd $BC && exec python3 bmkgen/oracle_server_g1.py --plan $C/plan.json --port $PORT --code $EC --policy oracle --mode grasp --log $W/oracle.jsonl --idle-file $W/idle" > $W/oracle.log 2>&1 &
SRV=$!
for _ in $(seq 60); do grep -q "listening on" $W/oracle.log 2>/dev/null && break; sleep 1; done
$S/bin/geniesim-host-env.sh env BMK_GPU=6 BMK_OUT=$W/hook BMK_SPEC=$SPEC BMK_CONTRACT=$CONTRACT BMK_BINDINGS="$(cat $W/bindings.json)" FINGER_V=0.1 \
  bash -c 'export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}/workspace/output/pylibs_sonic"; cd "$0" && exec python3 tools/g1/run_episode.py "$@"' \
  $EC --task $TASK --level L0 --scene $C/scene.usda --base floating --truth --policy 127.0.0.1:$PORT --max-s ${MAX_S:-120} --manifest none \
  "--start-pose=$STANCE" ${VIDEO:+--video $W/video} > $W/sim.log 2>&1
echo $? > $W/sim_rc
kill $SRV 2>/dev/null
echo "== $TAG"; grep -E "squat to|grasp plan|arm blocked|abort|lifted|-> (close|lift|done|failed|abort)|retry" $W/oracle.log | cut -c1-230 | head -25
grep -E "arm stop|done:" $W/sim.log | cut -c1-200
