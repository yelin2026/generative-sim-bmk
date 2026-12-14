#!/usr/bin/env bash
# Run a python module of this repo inside the Genie Sim (Isaac Sim 6.2) rootfs container on the cloud GPU host 8-GPU host,
# as a drop-in for tools/run_in_isaac.sh (project `isaac: {cmd: tools/sim_host_run.sh}` or env BMKGEN_ISAAC_CMD).
#   tools/sim_host_run.sh -m bmkgen.cli run /geniesim_assets/bmkgen_out/<name>/project.used.json --only s8_oracle --force s8_oracle
# Runs on the workstation with its own ssh key (~/.ssh/id_ed25519 is authorized on the 8-GPU host; no agent forwarding needed,
# works without SSH_AUTH_SOCK, so it can run under nohup / tmux after the login session ends).
#  1. sync workstation -> 8-GPU host (rsync, direct): this repo (per-run copy $RUN/code, hard-linked against the last one),
#     the project out dir (without runs/, caches),
#     the genie_sim files s6 wrote (<out>/genie_files.json; the `# >>> bmkgen <name>` block of robot_init_states.py is
#     spliced into the 8-GPU host's copy under a lock, never the whole file), the maxinsights bmk mirror (external.bmk_mirror, without out/)
#  2. run the module detached on the 8-GPU host (setsid; survives a dropped ssh) in the rootfs container through
#     /usr/local/bin/geniesim-entrypoint (user isaac-sim) on a free SLOT: SIM_SLOTS_PER_GPU slots per GPU of SIM_GPUS
#     (site forbidden_gpus: 8-GPU host 1/4/5 belong to other people), one lock per (GPU, slot); GPUs are tried by free memory, a slot is taken when
#     free memory >= MIN_FREE + EPISODE_MB x (our slots on that GPU started < 10 min ago, not yet allocated).
#     Per slot s on GPU g: ROS_DOMAIN_ID 60+g+8s, oracle TCP ports 20000+100*(5g+s) .. +99 (ref servers use
#     19100..19490, A2A 187xx, bridges 1990x, 8999 / 19800 / 244xx are taken; DDS is UDP); polls the log until it ends
#     Stop: tools/sim_host_run.sh --stop <RUN_ID>... | --stop-all : SIGTERM then SIGKILL to exactly the PIDs of the run's
#     container (ctr task ps) and of its job.sh process group; the container init ignores SIGTERM, hence the PID list.
#     Other modes: --list (our live runs), --probe (free slots per GPU, one line per GPU),
#     BMKGEN_SIM_ATTACH=<RUN_ID> tools/sim_host_run.sh <same args>: skip sync + launch, wait for that run and sync back.
#  3. sync back 8-GPU host -> workstation: <out>/runs/, artifacts/<stage>/ of the --only stages, state.json, review.json,
#     sim_logs/
# Paths: the container sees the same /geniesim_assets and /workspace as the workstation container, so the project's
# path_map is unchanged; host paths are translated as  workstation host --path_map--> container --CTR_TO_HOST--> 8-GPU host host.
# Env: BMKGEN_SIMHOST_SSH (ssh target, default site hosts.<host>.ssh), SIM_GPUS (default site hosts.<host>.gpus), SIM_SLOTS_PER_GPU (1 = measured safe default, max 5),
#      BMKGEN_SIM_MIN_FREE_MB (14000), BMKGEN_SIM_EPISODE_MB (7000), BMKGEN_SIM_MAX_UTIL (101 = off: skip a GPU
#      where we hold no slot and utilization >= this), BMKGEN_ORACLE (passed through, port_base added),
#      BMKGEN_SIM_NO_SYNC=1 (skip step 1 except the code), BMKGEN_FULL_BOOTSTRAP=1 (run the image's
#      geniesim-entrypoint instead of tools/sim_entry.sh, which skips its per-start pip bootstrap when the shared rootfs
#      has it), SIM_SLOT_IDS (slot numbers to use, default 0..SIM_SLOTS_PER_GPU-1). Batches: tools/sim_batch.py.
# Hosts: BMKGEN_SIMHOST=gpu8 (default) | 4-GPU devbox (4-GPU devbox, 4 GPUs, no containers: host-mode geniesim through
#      $SIM/bin/geniesim-host-env.sh, see tools/devbox_isaac.sh; persistent workers only).
# Persistent workers (tools/sim_batch.py --mode worker, the default):
#      tools/sim_host_run.sh --sync -m bmkgen.cli run <project copy> --only <stages>   step 1 only, the code into
#                           $SIM/bmkgen/batches/$BMKGEN_BATCH_ID/code (once per batch); prints "P_OUT=<host out dir>"
#      tools/sim_host_run.sh --worker <batch id> <k>   start worker w_<batch id>_<k> detached: it takes a free slot like a
#                           one-shot run (SIM_SLOT_IDS restricts the slot numbers, e.g. "3 4" next to a batch on 0..2),
#                           then one long-lived container (sim_entry.sh) runs tools/sim_worker.sh on its queue
#                           ($SIM/bmkgen/runs/w_<batch id>_<k>/inbox); stop with --stop like any run (PID namespace).
#      tools/sim_host_run.sh --info   host settings for the driver (P, SIM, KIND, GPUS, SLOT_IDS)
# genie_sim version (bmkgen/sim_version.py; tools/sim_batch.py sets it for every batch):
#      tools/sim_host_run.sh --genie-sync <export dir>   <genie_versions>/<id> (site, default $SIM/genie_sim_versions) on the host from a sim_version.export()
#                           dir: seeded locally from the host's shared genie_sim / robot dir, then only the differences
#                           cross the link (rsync -c --delete per exported tree; bmkgen_* task files are kept), digest
#                           verified, moved into place atomically; an existing verified dir is reused. Prints GENIE_VERIFY=<json>.
#      BMKGEN_GENIE_VERSION=<id>: /workspace of this call's syncs and sims is that version dir instead of the shared
#                           copy (genie task files, the robot_init_states block and the bmk mirror go there); every
#                           worker / run verifies its digest before it starts (rc 97 when it does not match). 8-GPU host
#                           bind-mounts the version dir at /workspace and its robot copy over /geniesim_assets/<robot>;
#                           4-GPU devbox (no mounts) gets BMKGEN_GENIE_ROOT=<version dir> (pipeline.genie_path,
#                           tools/bmkgen_bench.sh) and the shared robot dir must match the version's digest
#                           (BMKGEN_GENIE_ALLOW_ASSET_DRIFT=1 runs anyway, recorded in genie_version.json).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
SIMHOST=${BMKGEN_SIMHOST:-}
# environment names before 2026-11-30 (P110_* / BMKGEN_P110_*) are still read when the new name is unset
for _v in GPUS SLOTS_PER_GPU SLOT_IDS; do _o=P110_$_v; _n=SIM_$_v; [ -n "${!_n:-}" ] || [ -z "${!_o:-}" ] || export "$_n=${!_o}"; done
for _v in ATTACH MIN_FREE_MB EPISODE_MB MAX_UTIL RETRIES NO_SYNC FULL_SYNC FETCH_STATES; do _o=BMKGEN_P110_$_v; _n=BMKGEN_SIM_$_v
  [ -n "${!_n:-}" ] || [ -z "${!_o:-}" ] || export "$_n=${!_o}"; done; unset _v _o _n
BMK_MIRROR_NAME=${BMKGEN_BMK_MIRROR_NAME:-evaluate_sim_bmk}   # dir of the evaluate_sim_bmk mirror under genie_sim/output
# Host settings from the site (bmkgen/sitecfg.py hosts.<SIMHOST>, `python -m bmkgen.sitecfg sim-host <name>`; the built-in
# defaults are what this script had): P (ssh), SIM (sim_root), KIND (ctr = containerd on a shared geniesim4 rootfs,
# runs as uid 1234 in there | hostenv = the image's rootfs on the host, e.g. the 4-GPU devbox: no docker, symlinks
# /geniesim_assets, /workspace exist there, all GPUs visible, a slot pins Isaac with BMKGEN_GPU, not
# CUDA_VISIBLE_DEVICES), RPY (host python), CHOWN, DEF_GPUS, FORBIDDEN_GPUS (other people's), CTR_TO_HOST (container
# mount point -> host dir, the same mounts as the evaluation code's own sim-host runner), ROOTFS, IMAGE_CONFIG,
# GENIE_VERSIONS.
_SPY=${BMKGEN_PY:-}
[ -n "$_SPY" ] || { [ -x "$HERE/.venv/bin/python" ] && _SPY=$HERE/.venv/bin/python; } || _SPY=python3
_SITE=$(cd "$HERE" && "$_SPY" -m bmkgen.sitecfg sim-host "$SIMHOST") || { echo "[simhost] site settings for BMKGEN_SIMHOST=$SIMHOST failed" >&2; exit 2; }
eval "$_SITE"; unset _SITE _SPY
# BMKGEN_SIMHOST_SSH overrides the ssh target (old names, still read: BMKGEN_P110 for a ctr host, BMKGEN_MMDEV4 for a
# hostenv host)
if [ "$KIND" = ctr ]; then P=${BMKGEN_SIMHOST_SSH:-${BMKGEN_P110:-$P}}; else P=${BMKGEN_SIMHOST_SSH:-${BMKGEN_MMDEV4:-$P}}; fi
GENIE_SHARED=$(echo "$CTR_TO_HOST" | tr ' ' '\n' | sed -n 's#^/workspace=##p')    # the copy other windows use
ASSETS_SHARED=$(echo "$CTR_TO_HOST" | tr ' ' '\n' | sed -n 's#^/geniesim_assets=##p')
GV=${BMKGEN_GENIE_VERSION:-}; GV_DIR=""
if [ -n "$GV" ]; then
  case $GV in *[!0-9a-f]*) echo "[simhost] BMKGEN_GENIE_VERSION=$GV is not a version id" >&2; exit 2 ;; esac
  GV_DIR=$GENIE_VERSIONS/$GV
  CTR_TO_HOST="/geniesim_assets=$ASSETS_SHARED /workspace=$GV_DIR"
fi
# digest check of the version dir on the host (python 3.10 stdlib, shipped inside the dir); 4-GPU devbox also checks the
# shared robot dir the sims load there (no bind mounts)
GV_LIVE=""
if [ "$KIND" = hostenv ]; then GV_LIVE="--live-assets $ASSETS_SHARED"; [ "${BMKGEN_GENIE_ALLOW_ASSET_DRIFT:-0}" = 1 ] || GV_LIVE="$GV_LIVE --require-live"; fi
GPUS=$(echo "${SIM_GPUS:-$DEF_GPUS}" | tr ",;" "  ")   # a comma list (--gpus 1,2,3) would otherwise reach
                                                    # nvidia-smi -i as one word: multi-line output, no slot ever taken,
                                                    # and the forbidden-GPU check below would never match (12-11)
SLOTS=${SIM_SLOTS_PER_GPU:-1}
SLOT_IDS=${SIM_SLOT_IDS:-$(seq -s ' ' 0 $(( SLOTS - 1 )))}
WS_GENIE=$(echo "$CTR_TO_HOST" | tr ' ' '\n' | sed -n 's#^/workspace=##p')
MIN_FREE=${BMKGEN_SIM_MIN_FREE_MB:-14000}
EPISODE_MB=${BMKGEN_SIM_EPISODE_MB:-7000}
MAX_UTIL=${BMKGEN_SIM_MAX_UTIL:-101}
for g in $GPUS; do for f in $FORBIDDEN_GPUS; do
  [ "$g" != "$f" ] || { echo "[simhost] GPU $g belongs to other people (SIM_GPUS=$GPUS)" >&2; exit 2; }
done; done
[ "$SLOTS" -ge 1 ] && [ "$SLOTS" -le 5 ] || { echo "[simhost] SIM_SLOTS_PER_GPU must be 1..5 (port / ROS domain plan)" >&2; exit 2; }
for s in $SLOT_IDS; do [ "$s" -ge 0 ] && [ "$s" -le 4 ] || { echo "[simhost] SIM_SLOT_IDS must be within 0..4" >&2; exit 2; }; done
# container mount point -> workstation host dir (geniesim4 docker container), only to find the project copy
CTR_TO_WS=${BMKGEN_CTR_TO_WS:-$CTR_TO_WS_SITE}     # site container.path_map
# one shared ssh connection per host: a unit / a poll makes many short ssh calls over a slow link. The master is started
# here with its stdio on /dev/null (an implicit ControlMaster=auto master keeps the caller's stdout / stderr pipe open,
# and a captured $(ssh ...) then hangs until it exits); the calls only use it (ControlMaster=no: direct when it is gone)
CM_PATH=/tmp/bmkgen_cm_%u_%r@%h:%p
CM=(-o ControlMaster=no -o "ControlPath=$CM_PATH")
SSH=(retry ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=8 -o ConnectTimeout=20 "${CM[@]}")
RSH="ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=8 -o ConnectTimeout=20 ${CM[*]}"
ssh -o BatchMode=yes -o "ControlPath=$CM_PATH" -O check "$P" > /dev/null 2>&1 || \
  ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=8 -o ConnectTimeout=20 -o "ControlPath=$CM_PATH" \
    -o ControlMaster=yes -o ControlPersist=600 -fN "$P" < /dev/null > /dev/null 2>&1 || true
# the link to 8-GPU host is sometimes lossy (2026-11-26: 66 % packet loss for minutes): retry every transfer, and
# back off between tries so several windows retrying at once do not keep colliding.
retry() { local n=0; until "$@"; do n=$((n + 1)); [ $n -lt ${BMKGEN_SIM_RETRIES:-6} ] || return 1; echo "[simhost] retry $n: ${*:1:2}..." >&2; sleep $((20 * n)); done; }
# --timeout: rsync gives up when no data crosses for this long. It was 120 s, which the link exceeds when several
# windows sync at once: 12-12 the slowest up-syncs were 23-30 min of nothing but "timeout in data send/receive"
# (code 30) and restarts, and 393 syncs in 4 days cost 10.5 h in all (p50 33 s, p90 168 s). A stall is not a dead
# link - ssh's own keepalive (ServerAliveInterval 15 x 8) ends one of those in ~2 min either way - and --partial
# means a transfer that does time out resumes, so waiting longer costs nothing and saves the restart.
RSYNC=(retry rsync -z --timeout=${BMKGEN_RSYNC_TIMEOUT:-600} --partial)

# one transfer as several rsyncs over disjoint slices of a --files-from list. Off by default (one stream):
# see RSYNC_STREAMS in tools/sim_batch.py for what was measured and why it is not on.
rsync_par() {   # $1 = list file, rest = rsync arguments ending in source and destination
  local lst=$1; shift
  local n=${BMKGEN_RSYNC_STREAMS:-1} total rc=0 d f p
  total=$(wc -l < "$lst")
  if [ "$n" -le 1 ] || [ "$total" -lt 2 ]; then
    "${RSYNC[@]}" --files-from="$lst" "$@"
    return
  fi
  d=$(mktemp -d)
  awk -v n="$n" -v d="$d" 'NF {print > (d "/part" (NR % n))}' "$lst"
  local pids=()
  for f in "$d"/part*; do
    "${RSYNC[@]}" --files-from="$f" "$@" & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=$?; done
  rm -rf "$d"
  return $rc
}
ID=$(date +%Y%m%d_%H%M%S)_$$
T_START=$(date +%s)
log() { echo "[simhost $ID] $*" >&2; }

"${SSH[@]:1}" "$P" true || { log "cannot ssh $P (the workstation key ~/.ssh/id_ed25519 must be authorized there)"; exit 2; }

# ---- helpers that run on the 8-GPU host (sourced by the modes below and by job.sh)
SIM_LIB=$(cat <<'LIB'
lockf() { if [ "$2" = 0 ]; then echo "$SIM/locks/gpu$1_bmkgen.lock"; else echo "$SIM/locks/gpu$1_bmkgen_s$2.lock"; fi; }
# held <gpu> <slot>: 0 when some run holds that slot's lock
held() { local f; f=$(lockf "$1" "$2"); [ -e "$f" ] || return 1; ! flock -n "$f" true 2>/dev/null; }
# young <gpu> <except slot>: our held slots on that GPU started less than 10 min ago (GPU memory maybe not allocated yet)
young() { local n=0 t st now; now=$(date +%s); for ((t = 0; t < 5; t++)); do [ "$t" = "$2" ] && continue
  if held "$1" $t; then st=$(head -c 20 "$(lockf "$1" $t)" 2>/dev/null | tr -cd 0-9); [ $((now - ${st:-0})) -lt 600 ] && n=$((n + 1)); fi; done; echo $n; }
nheld() { local n=0 t; for ((t = 0; t < 5; t++)); do held "$1" $t && n=$((n + 1)); done; echo $n; }
gpu_q() { nvidia-smi -i "$1" --query-gpu="$2" --format=csv,noheader,nounits | tr -d ' '; }
# take_slot <run dir>: wait for a free (GPU, slot) of GPUS x SLOT_IDS, GPUs by free memory minus what our just-started
# slots will still allocate, most first; holds the slot's lock on fd 9 and sets G, S. Returns 1 once <run dir>/stop exists.
take_slot() { local g s
  while true; do
    [ -e "$1/stop" ] && return 1
    for g in $(for x in $GPUS; do echo "$(( $(gpu_q $x memory.free) - EPISODE_MB * $(young $x -1) )) $x"; done | sort -rn | awk '{print $2}'); do
      if [ "$(nheld $g)" = 0 ] && [ "$(gpu_q $g utilization.gpu)" -ge "$MAX_UTIL" ]; then continue; fi
      for s in $SLOT_IDS; do
        held $g $s && continue
        [ "$(gpu_q $g memory.free)" -ge $((MIN_FREE + EPISODE_MB * $(young $g $s))) ] || break
        exec 9>>"$(lockf $g $s)"
        flock -n 9 || { exec 9>&-; continue; }
        date +%s > "$(lockf $g $s)"            # slot start time (young())
        [ -e "$1/stop" ] && return 1
        G=$g; S=$s; return 0
      done
    done
    if [ -e "$1/driver_hb" ] && [ $(( $(date +%s) - $(stat -c %Y "$1/driver_hb") )) -ge "${WORKER_IDLE_MAX:-3600}" ]; then
      echo "[simhost] still no slot and no driver for >= ${WORKER_IDLE_MAX:-3600} s: giving up"; return 1
    fi
    echo "[simhost] no free slot ([$SLOT_IDS] per GPU in [$GPUS], >= $MIN_FREE MB free), waiting"
    sleep 30
  done; }
LIB
)
SYNC_ONLY=0
if [ "${1:-}" = --sync ]; then SYNC_ONLY=1; shift; fi
remote_mode() {   # remote_mode <bash body>: run with the helpers and the settings on the 8-GPU host
  "${SSH[@]}" "$P" "SIM=$SIM GPUS='$GPUS' SLOTS=$SLOTS SLOT_IDS='$SLOT_IDS' MIN_FREE=$MIN_FREE EPISODE_MB=$EPISODE_MB MAX_UTIL=$MAX_UTIL bash -s" <<EOF
mkdir -p \$SIM/locks
$SIM_LIB
$1
EOF
}
case "${1:-}" in
  --genie-sync)   # --genie-sync <export dir>: create / reuse $SIM/genie_sim_versions/<id>, digest-verified
    EXP=${2%/}
    [ -f "$EXP/BMKGEN_SIM_VERSION.json" ] || { log "no $EXP/BMKGEN_SIM_VERSION.json (sim_version.export)"; exit 2; }
    eval "$(python3 -c "import json, shlex, sys
m = json.load(open(sys.argv[1]))
print(f\"GVX={shlex.quote(m['id'])}; ROBOT={shlex.quote(m['assets'].get('robot') or '')}; TREES={shlex.quote(' '.join(m['trees']))}\")" "$EXP/BMKGEN_SIM_VERSION.json")"
    V=$GENIE_VERSIONS/$GVX
    VFY="$RPY $V/.bmkgen_tools/sim_version.py verify $V --expect $GVX $GV_LIVE"
    # no retry wrapper: "not there yet" is an answer, not a transfer failure
    if out=$("${SSH[@]:1}" "$P" "test -e $V/.bmkgen_ok && $VFY"); then
      echo "GENIE_VERIFY=$out"; log "genie version $GVX on $SIMHOST: $V exists, digest verified"; exit 0
    fi
    STG=$GENIE_VERSIONS/.staging_${GVX}_$ID
    t0=$(date +%s)
    # seed from the host's own copies (local copy, fast), so only the differences cross the link
    "${SSH[@]}" "$P" "set -e; mkdir -p $STG/source $STG/output
      for t in $TREES; do [ -e $GENIE_SHARED/\$t ] || continue
        if [ -d $GENIE_SHARED/\$t ]; then mkdir -p $STG/\$t; rsync -a --exclude='bmkgen_*' --exclude=__pycache__ $GENIE_SHARED/\$t/ $STG/\$t/; else cp -a $GENIE_SHARED/\$t $STG/\$t; fi; done
      M=$GENIE_SHARED/output/$BMK_MIRROR_NAME
      if [ -d \$M ]; then mkdir -p $STG/output/$BMK_MIRROR_NAME; rsync -a --exclude=/out --exclude=/.git --exclude=__pycache__ \$M/ $STG/output/$BMK_MIRROR_NAME/; fi
      if [ -n '$ROBOT' ] && [ -d $ASSETS_SHARED/$ROBOT ]; then mkdir -p $STG/.bmkgen_assets/$ROBOT; rsync -a $ASSETS_SHARED/$ROBOT/ $STG/.bmkgen_assets/$ROBOT/; fi" \
      || { log "seeding $STG failed"; exit 2; }
    for t in $TREES; do
      if [ -d "$EXP/$t" ]; then
        # --force: a directory that became a symlink in the export (evaluate_sim_bmk 12-09: navigation/ -> g2_agent/)
        # is replaced; without it rsync stops with "cannot delete non-empty directory" and every batch fails to sync
        "${RSYNC[@]}" -rlptc --delete --force --exclude='bmkgen_*' --exclude=__pycache__ -e "$RSH" "$EXP/$t/" "$P:$STG/$t/"
      else
        "${RSYNC[@]}" -lptc -e "$RSH" "$EXP/$t" "$P:$STG/$t"
      fi
    done
    if [ -d "$EXP/.bmkgen_assets" ]; then "${RSYNC[@]}" -rlptc --delete -e "$RSH" "$EXP/.bmkgen_assets/" "$P:$STG/.bmkgen_assets/"; fi
    "${RSYNC[@]}" -rlptc -e "$RSH" "$EXP/.bmkgen_tools" "$EXP/BMKGEN_SIM_VERSION.json" "$P:$STG/"
    # verify the staging copy, then move it into place (another batch may have finished the same version meanwhile)
    out=$("${SSH[@]}" "$P" "set -e; $RPY $STG/.bmkgen_tools/sim_version.py verify $STG --expect $GVX >&2
      ${CHOWN:+chown -R $CHOWN $STG;} date +%s > $STG/.bmkgen_ok
      if [ -e $V ]; then
        if $VFY > /dev/null 2>&1; then rm -rf $STG; else mv $V $V.bad_\$(date +%s); mv -T $STG $V; fi
      else mv -T $STG $V; fi
      $VFY") || { log "genie version $GVX: digest check on $SIMHOST failed (staging $STG kept): $out"; exit 3; }
    echo "GENIE_VERIFY=$out"
    log "genie version $GVX -> $SIMHOST:$V ($(( $(date +%s) - t0 )) s, digest verified)"
    exit 0 ;;
  --probe)   # one line per GPU: gpu free_mb util held avail; last line: total <avail>
    remote_mode '
tot=0
for g in $GPUS; do
  free=$(gpu_q $g memory.free); util=$(gpu_q $g utilization.gpu); h=$(nheld $g); y=$(young $g -1); a=0
  if [ "$h" -gt 0 ] || [ "$util" -lt "$MAX_UTIL" ]; then
    for s in $SLOT_IDS; do held $g $s && continue
      [ "$free" -ge $((MIN_FREE + EPISODE_MB * y)) ] || break
      a=$((a + 1)); y=$((y + 1)); done
  fi
  echo "gpu $g free $free util $util held $h avail $a"; tot=$((tot + a))
done
echo "total $tot"'
    exit $? ;;
  --info)    # for tools/sim_batch.py: where things are on this host
    echo "SIMHOST=$SIMHOST"; echo "P=$P"; echo "SIM=$SIM"; echo "KIND=$KIND"; echo "GPUS=$GPUS"; echo "SLOT_IDS=$SLOT_IDS"; echo "CHOWN=$CHOWN"
    exit 0 ;;
  --worker)  # --worker <batch id> <k>: start persistent worker w_<batch id>_<k> (code synced by --sync first)
    BID=$2; K=$3; ID=w_${BID}_$K; RUN=$SIM/bmkgen/runs/$ID; CODE=$SIM/bmkgen/batches/$BID/code
    "${SSH[@]}" "$P" "test -e $CODE/tools/sim_worker.sh && mkdir -p $RUN" || { log "no synced code $CODE (run --sync first)"; exit 2; }
    if [ "$KIND" = ctr ]; then
      RUNCMD=$(cat <<XEOF
mkdir -p \$SIM/cache/kit \$SIM/cache/ov \$SIM/cache/nv
chown 1234:1234 \$RUN \$RUN/inbox \$RUN/cur \$RUN/done \$RUN/logs
echo "bmkgen_\$ID" > \$RUN/ctr_name
C=(ctr -n default run --rm --net-host --rlimit-nofile 65535:65535 --runc-binary /usr/bin/nvidia-container-runtime --rootfs)
while IFS= read -r e; do C+=(--env "\$e"); done < <($RPY -c "import json;[print(e) for e in json.load(open('$IMAGE_CONFIG'))['config']['Env']]")
C+=(--env NVIDIA_VISIBLE_DEVICES=\$G --env NVIDIA_DRIVER_CAPABILITIES=all --env SIM_GPU=\$G --env ROS_DOMAIN_ID=\$DOMAIN --env PORT_BASE=\$PORT_BASE)
C+=(--mount "type=bind,src=\$SIM/genie_sim_assets,dst=/geniesim_assets,options=rbind:rw")
C+=(--mount "type=bind,src=$WS_GENIE,dst=/workspace,options=rbind:rw")
[ -n "\$ROBOT" ] && C+=(--mount "type=bind,src=$GV_DIR/.bmkgen_assets/\$ROBOT,dst=/geniesim_assets/\$ROBOT,options=rbind:ro")
C+=(--mount "type=bind,src=\$CODE,dst=/bmkgen,options=rbind:ro" --mount "type=bind,src=\$RUN,dst=/bmkrun,options=rbind:rw")
C+=(--mount "type=bind,src=\$SIM/cache/kit,dst=/isaac-sim/kit/cache,options=rbind:rw")
C+=(--mount "type=bind,src=\$SIM/cache/ov,dst=/home/isaac-sim/.cache/ov,options=rbind:rw")
C+=(--mount "type=bind,src=\$SIM/cache/nv,dst=/home/isaac-sim/.nv,options=rbind:rw")
[ "${BMKGEN_FULL_BOOTSTRAP:-0}" = 1 ] && C+=(--env BMKGEN_FULL_BOOTSTRAP=1)
"\${C[@]}" --cwd /tmp $ROOTFS "bmkgen_\$ID" bash /bmkgen/tools/sim_entry.sh bash -lc "exec bash /bmkgen/tools/sim_worker.sh /bmkrun /bmkgen" < /dev/null
XEOF
)
    else
      RUNCMD=$(cat <<XEOF
touch \$RUN/hostenv
${GV_DIR:+BMKGEN_GENIE_ROOT=$GV_DIR }BMKGEN_GPU=\$G ROS_DOMAIN_ID=\$DOMAIN PORT_BASE=\$PORT_BASE \$SIM/bin/geniesim-host-env.sh bash -c "exec bash \$CODE/tools/sim_worker.sh \$RUN \$CODE" < /dev/null
XEOF
)
    fi
    cat > "/tmp/bmkgen_worker_$ID.sh" <<XEOF
#!/usr/bin/env bash
# generated by generative-sim-bmk tools/sim_host_run.sh --worker (persistent worker $ID, host $SIMHOST)
set -uo pipefail
SIM=$SIM; RUN=$RUN; ID=$ID; CODE=$CODE
GPUS="$GPUS"; SLOT_IDS="$SLOT_IDS"; MIN_FREE=$MIN_FREE; EPISODE_MB=$EPISODE_MB; MAX_UTIL=$MAX_UTIL
mkdir -p \$SIM/locks \$RUN/inbox \$RUN/cur \$RUN/done \$RUN/logs
echo \$\$ > \$RUN/job.pid
$SIM_LIB
GV_DIR="$GV_DIR"; GVID="$GV"; ROBOT=""
if [ -n "\$GV_DIR" ]; then    # the genie_sim version of the batch: digest check before anything starts
  if ! $RPY \$GV_DIR/.bmkgen_tools/sim_version.py verify \$GV_DIR --expect \$GVID $GV_LIVE > \$RUN/genie_version.json; then
    echo "[simhost] genie version \$GVID: digest check failed: \$(cat \$RUN/genie_version.json)"; echo 97 > \$RUN/rc; exit 0; fi
  ROBOT=\$($RPY -c "import json;print(json.load(open('\$GV_DIR/BMKGEN_SIM_VERSION.json'))['assets'].get('robot') or '')")
  echo "[simhost] genie version \$GVID verified: \$(cat \$RUN/genie_version.json)"
fi
take_slot \$RUN || { echo "[simhost] stop requested before start"; echo 143 > \$RUN/rc; exit 0; }
PORT_BASE=\$((20000 + 100 * (5 * G + S))); DOMAIN=\$((60 + G + 8 * S))
echo "[simhost] worker \$ID on GPU \$G slot \$S (ports from \$PORT_BASE, ROS domain \$DOMAIN)"
echo \$G > \$RUN/gpu; echo "\$G \$S" > \$RUN/slot; date +%s > \$RUN/t_launch
$RUNCMD
echo \$? > \$RUN/rc
XEOF
    "${RSYNC[@]}" -a -e "$RSH" "/tmp/bmkgen_worker_$ID.sh" "$P:$RUN/job.sh"
    rm -f "/tmp/bmkgen_worker_$ID.sh"
    "${SSH[@]}" "$P" "cd $RUN && { [ -e job.log ] || { setsid nohup bash job.sh > job.log 2>&1 < /dev/null & }; }; echo started $ID"
    exit $? ;;
  --reap)    # orphaned workers: no job running, no driver heartbeat (or none at all) for >= REAP_AGE s (default 7200).
             # They keep their (GPU, slot) lock, so later batches wait for a slot while the GPUs sit empty.
             # --reap lists them, --reap kill ends them (SIGTERM, then SIGKILL) and frees the slots.
    DO=${2:-list}
    remote_mode "
RA=${REAP_AGE:-7200}; now=\$(date +%s)
cd \$SIM/bmkgen/runs 2>/dev/null || exit 0
for d in w_*; do
  [ -d \$d ] || continue
  jp=\$(cat \$d/job.pid 2>/dev/null); [ -n \"\$jp\" ] && [ -d /proc/\$jp ] || continue
  ls \$d/cur/*.job >/dev/null 2>&1 && continue
  if [ -e \$d/driver_hb ]; then q=\$(stat -c %Y \$d/driver_hb); else q=\$(stat -c %Y \$d/job.pid); fi
  age=\$(( now - q )); [ \$age -ge \$RA ] || continue
  echo \"orphan \$d pid \$jp slot \$(tr ' ' , < \$d/slot 2>/dev/null || echo waiting) no-driver \${age}s\"
  if [ '$DO' = kill ]; then
    pkill -TERM -P \$jp 2>/dev/null; kill -TERM \$jp 2>/dev/null; sleep 2
    [ -d /proc/\$jp ] && { pkill -KILL -P \$jp 2>/dev/null; kill -KILL \$jp 2>/dev/null; }
    echo \"  ended \$d\"
  fi
done"
    exit 0;;
  --list)    # our live runs: id gpu slot age_s
    remote_mode '
for d in $SIM/bmkgen/runs/*/; do id=$(basename $d); [ -e $d/job.pid ] && [ ! -e $d/rc ] || continue
  jp=$(cat $d/job.pid); [ -d /proc/$jp ] || continue
  echo "$id $(cat $d/slot 2>/dev/null || echo waiting) $(( $(date +%s) - $(stat -c %Y $d/job.pid) ))"
done'
    exit $? ;;
  --stop|--stop-all)
    if [ "$1" = --stop-all ]; then IDS=$("$0" --list | awk '{print $1}'); else shift; IDS="$*"; fi
    [ -n "$IDS" ] || { log "nothing to stop"; exit 0; }
    log "stopping: $IDS"
    remote_mode "
for id in $IDS; do
  d=\$SIM/bmkgen/runs/\$id; [ -d \$d ] || { echo \"\$id: no such run\"; continue; }
  touch \$d/stop                                    # job.sh will not start a container after this
  jp=\$(cat \$d/job.pid 2>/dev/null); jpg=''
  # only a process that is this run's job.sh (cmdline + cwd) counts; its process group = its own (setsid)
  if [ -n \"\$jp\" ] && tr '\\0' ' ' < /proc/\$jp/cmdline 2>/dev/null | grep -q 'bash job.sh' && [ \"\$(readlink /proc/\$jp/cwd)\" = \"\$d\" ]; then
    jpg=\$(ps -o pgid= -p \$jp | tr -d ' '); fi
  name=\$(cat \$d/ctr_name 2>/dev/null)
  # every host PID in the container's PID namespace (ctr task ps missed the pipeline's processes, 2026-11-27)
  cpids() { local ip ns q; [ -n \"\$name\" ] || return 0
    ip=\$(ctr -n default task ls 2>/dev/null | awk -v n=\"\$name\" '\$1 == n {print \$2}'); [ -n \"\$ip\" ] && [ \"\$ip\" != 0 ] || return 0
    ns=\$(readlink /proc/\$ip/ns/pid) || return 0
    for q in /proc/[0-9]*; do [ \"\$(readlink \$q/ns/pid 2>/dev/null)\" = \"\$ns\" ] && echo \${q#/proc/}; done; }
  # host-mode worker (4-GPU devbox, no container): every descendant of the launcher (sims run in their own sessions);
  # the PIDs seen so far are kept in .pids: a killed parent's children are re-parented and leave the tree
  if [ -e \$d/hostenv ] && [ -n \"\$jpg\" ]; then
    : > \$d/.pids
    cpids() { local all=\"\$jp \$(cat \$d/.pids)\" n=0 q; while [ \$n != \$(echo \$all | wc -w) ]; do n=\$(echo \$all | wc -w)
        all=\$(echo \$all \$(ps -eo pid=,ppid= | awk -v s=\" \$all \" 'index(s, \" \" \$2 \" \") {print \$1}') | tr ' ' '\\n' | sort -u | tr '\\n' ' '); done
      for q in \$all; do [ \"\$q\" != \"\$jp\" ] && [ -d /proc/\$q ] && echo \$q; done | tee \$d/.pids; }
  fi
  for sig in TERM KILL KILL; do
    p=\$(cpids); [ -n \"\$p\" ] || break
    echo \"\$id: SIG\$sig container \$name \$(echo \$p | wc -w) pids\"; kill -\$sig \$p 2>/dev/null
    for i in \$(seq 30); do [ -z \"\$(cpids)\" ] && break; sleep 1; done
  done
  [ -z \"\$(cpids)\" ] || echo \"\$id: WARNING container \$name still has pids: \$(cpids | tr '\\n' ' ')\"
  for sig in TERM KILL; do
    [ -n \"\$jpg\" ] && [ -d /proc/\$jp ] || break
    for i in \$(seq 15); do [ -d /proc/\$jp ] || break; sleep 1; done   # job.sh exits by itself once ctr returns
    [ -d /proc/\$jp ] || break
    echo \"\$id: SIG\$sig job.sh process group \$jpg\"; kill -\$sig -- -\$jpg 2>/dev/null
  done
  [ -e \$d/rc ] || echo 143 > \$d/rc
  echo \"\$id: stopped (rc \$(cat \$d/rc))\"
done"
    exit $? ;;
esac

# ---- the project copy (a container path in the args) and the stages
ARGS=("$@")
PCTR=""; ONLY=()
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  [ "${ARGS[$i]}" = run ] && PCTR=${ARGS[$((i + 1))]}
  if [ "${ARGS[$i]}" = --only ]; then
    for ((j = i + 1; j < ${#ARGS[@]}; j++)); do case ${ARGS[$j]} in --*) break ;; *) ONLY+=("${ARGS[$j]}") ;; esac; done
  fi
done
[ -n "$PCTR" ] || { log "no 'run <project>' in the args"; exit 2; }
# everything path-related is computed from the project copy: workstation out dir, 8-GPU host out dir, mirror, genie files
eval "$(python3 - "$PCTR" "$CTR_TO_WS" "$CTR_TO_HOST" <<'EOF'
import json, shlex, sys
pctr, c2w, c2p = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2].split()), dict(x.split("=", 1) for x in sys.argv[3].split())
def sub(path, table):
    for a, b in table.items():
        if path == a or path.startswith(a.rstrip("/") + "/"):
            return b + path[len(a):]
    return None
pws = sub(pctr, c2w) or pctr
p = json.load(open(pws))
pm = p.get("path_map") or []
def ctr(path):                       # workstation host -> container (project path_map)
    for h, c in pm:
        if path.startswith(h):
            return c + path[len(h):]
    return path
def host_path(path):                 # workstation host -> sim host
    return sub(ctr(path), c2p)
out = p["out"]
mirror = (p.get("external") or {}).get("bmk_mirror", "")
v = {"SEL_INFO": "", "NAME": p["name"], "WS_OUT": out, "P_OUT": host_path(out) or "", "WS_MIRROR": mirror, "P_MIRROR": host_path(mirror) if mirror else ""}
try:
    files = json.load(open(out + "/genie_files.json"))
except FileNotFoundError:
    files = []
pairs = [(f, host_path(f)) for f in files]
bad = [f for f, q in pairs if not q]
v["GENIE_PAIRS"] = "\n".join(f"{f}\t{q}" for f, q in pairs if q)
v["GENIE_UNMAPPED"] = " ".join(bad)
# selective sync (oracle.pick / oracle.layouts, merged with BMKGEN_ORACLE as in s8_oracle.ocfg): only the manifest
# entries the stages will run, the out-dir files they reference (for USDs their dirs) and their
# genie files; otherwise everything. The 8-GPU host link can be ~3.5 KB/s, a full out dir is 10+ MB.
import os, re
oc = dict(p.get("oracle") or {}); oc.update(json.loads(os.environ.get("BMKGEN_ORACLE") or "{}"))
sel_out = []
if (oc.get("pick") or oc.get("layouts")) and os.environ.get("BMKGEN_SIM_FULL_SYNC") != "1":
    try:
        man = json.load(open(out + "/manifest_g2m.json"))
    except FileNotFoundError:
        man = []
    pick = [list(x) for x in oc.get("pick") or []]
    ents = [e for e in man if [e["task_id"], e["layout"]] in pick] if pick else [e for e in man if e["layout"] in oc["layouts"]]
    octr = ctr(out)
    # genie's scene_usd is relative to the assets root (bmkgen_out/<project>/scenes/<task>.usda: the s6 scene wrapper of
    # moved scene objects / scene.freeze_props): match that spelling too (2026-11-29: the wrapper never reached 4-GPU devbox)
    orel = octr[len("/geniesim_assets/"):] if octr.startswith("/geniesim_assets/") else octr
    rel = set()
    def refs(o):
        if isinstance(o, dict):
            for x in o.values(): refs(x)
        elif isinstance(o, list):
            for x in o: refs(x)
        elif isinstance(o, str):
            for root in (out, octr, orel):
                if o.startswith(root + "/"):
                    r = o[len(root) + 1:]
                    usd = r.rsplit(".", 1)[-1].startswith("usd")      # a USD may reference siblings: take its dir
                    rel.add(r.rsplit("/", 1)[0] + "/" if usd and "/" in r else r)
                    if usd:
                        usd_deps(os.path.join(out, r))
    seen_usd = set()
    def usd_deps(f):
        # the out-dir layers a USD pulls in through relative / absolute asset paths (s1b physics.usda references
        # ../../s1_annotate/<id>/asset.usda): without them a fresh host loads an object with no geometry, which falls
        # through the table (4-GPU devbox, 11-28)
        f = os.path.normpath(f)
        if f in seen_usd or not os.path.isfile(f) or not f.rsplit(".", 1)[-1].startswith("usda"):
            return
        seen_usd.add(f)
        for x in re.findall(r"@([^@]+)@", open(f, errors="ignore").read()):
            q = x if x.startswith("/") else os.path.join(os.path.dirname(f), x)
            for root in (out, octr):
                if q.startswith(root + "/"):
                    q = out + q[len(root):]
            q = os.path.normpath(q)
            if q.startswith(out + "/") and os.path.exists(q):
                r2 = q[len(out) + 1:]
                rel.add(r2.rsplit("/", 1)[0] + "/" if "/" in r2 else r2)
                usd_deps(q)
    keep = set()
    for e in ents:
        refs(e)
        for g in e.get("files") or []:
            keep.add(g)
            if g.endswith((".usda", ".json", ".yaml")) and os.path.exists(g):
                refs(re.findall(r"[\w/.+-]+", open(g, errors="ignore").read()))
    for x in os.listdir(out):                      # top-level files (manifest, contract, state, review, ...)
        if os.path.isfile(os.path.join(out, x)) and x != "pipeline.log":
            rel.add(x)
    for st in ("s7_physics", "s8_oracle"):          # results of the verifying stages (s9 reads s8 summaries)
        if os.path.isdir(f"{out}/artifacts/{st}"):
            rel.add(f"artifacts/{st}/")
    sel_out = sorted(rel)
    files = [f for f in files if f in keep or f.endswith("/robot_init_states.py")]
    pairs = [(f, host_path(f)) for f in files]
    v["GENIE_PAIRS"] = "\n".join(f"{f}\t{q}" for f, q in pairs if q)
    v["SEL_INFO"] = f"{len(ents)} manifest entries"
v["SEL_OUT"] = "\n".join(sel_out)
# files the sims read by absolute out-dir path (manifest plan / spec / cards / task USDs and their out-dir layers, the
# top-level manifest / contract): the workstation is authoritative for them, but the out-dir copy on the host is shared
# and synced with -u, so a stale or concurrently touched copy there would win. Their sha256 is checked on the host
# after the sync and mismatches are re-sent (VERIFY_REL; results of the verifying stages are excluded).
try:
    man_all = json.load(open(out + "/manifest_g2m.json"))
except FileNotFoundError:
    man_all = []
if oc.get("pick") or oc.get("layouts"):
    pk = [list(x) for x in oc.get("pick") or []]
    vents = [e for e in man_all if [e["task_id"], e["layout"]] in pk] if pk else [e for e in man_all if e["layout"] in oc["layouts"]]
else:
    vents = man_all
octr2 = ctr(out)
orel2 = octr2[len("/geniesim_assets/"):] if octr2.startswith("/geniesim_assets/") else octr2
vset = set()
def vrefs(o, depth=0):
    if isinstance(o, dict):
        for x in o.values(): vrefs(x, depth)
    elif isinstance(o, list):
        for x in o: vrefs(x, depth)
    elif isinstance(o, str):
        for root in (out, octr2, orel2):
            if o.startswith(root + "/"):
                r = os.path.normpath(o[len(root) + 1:])
                fp = os.path.join(out, r)
                if os.path.isfile(fp) and not r.startswith(("artifacts/s7_physics/", "artifacts/s8_oracle/", "artifacts/s9_judge/", "runs/")):
                    if r not in vset:
                        vset.add(r)
                        if depth < 3 and r.endswith((".json", ".yaml", ".usda")):    # plan / spec / layers referencing more
                            txt = open(fp, errors="ignore").read()
                            vrefs(re.findall(r"[\w/.+-]+", txt), depth + 1)
                            if r.endswith(".usda"):
                                for x in re.findall(r"@([^@]+)@", txt):
                                    if not x.startswith("/"):
                                        vrefs(os.path.normpath(os.path.join(os.path.dirname(fp), x)), depth + 1)
for e in vents:
    vrefs(e)
for x in ("manifest_g2m.json", "contract.yaml", "genie_files.json", "manifest_variants.json"):
    if os.path.isfile(os.path.join(out, x)):
        vset.add(x)
v["VERIFY_REL"] = "\n".join(sorted(vset))
# grouped by mount for rsync --files-from: "<ws root>\t<8-GPU host root>\t<relative path>"
groups = []
for f, q in pairs:
    if not q or f.endswith("/robot_init_states.py"):
        continue
    for h, c in pm:
        if f.startswith(h) and sub(c, c2p):
            groups.append(f"{h.rstrip('/')}\t{sub(c, c2p).rstrip('/')}\t{f[len(h):].lstrip('/')}")
            break
v["GENIE_GROUPS"] = "\n".join(groups)
# OmniGibson MDL modules next to the base assets s0 wrapped (bmkgen/omnigibson_mdl.py, 12-05): the host's asset mirror needs
# them too or those objects render untextured grey there (replays, videos); same "<ws root>\t<host root>\t<rel>" groups
import glob
mdl = set()
for mf in glob.glob(os.path.join(out, "artifacts/s0_ingest/*/meta.json")):
    try:
        src = json.load(open(mf)).get("src") or ""
    except (OSError, ValueError):
        continue
    sd = os.path.dirname(src)
    # bmkgen-made source assets (objects/bmkgen_*: posed people, bmkgen/human_pose.py): the whole dir
    made = glob.glob(os.path.join(sd, "*")) if "/objects/bmkgen_" in sd else []
    for f in [g for g in made if os.path.isfile(g)] + glob.glob(os.path.join(sd, "*.mdl")) + glob.glob(os.path.join(sd, "OMNIGIBSON_MDL_LICENSE.txt")):
        for h, c in pm:
            if f.startswith(h.rstrip("/") + "/") and sub(c, c2p):
                mdl.add(f"{h.rstrip('/')}\t{sub(c, c2p).rstrip('/')}\t{f[len(h):].lstrip('/')}")
                break
# bmkgen-made FEM towel assets (bmkgen/cloth.py ensure_asset) the genie scenes reference: the whole asset dir
# (cloth.usda, texture, stamp), else the host renders / simulates whatever older copy its mirror has
import re
for f in files:
    if not f.endswith("scene.usda"):
        continue
    try:
        txt = open(f).read()
    except OSError:
        continue
    for cp in set(re.findall(r"@([^@]*/bmkgen_cloth/[^@]*?)@", txt)):
        ws = next((h.rstrip("/") + cp[len(c.rstrip("/")):] for h, c in pm if cp.startswith(c.rstrip("/") + "/")), cp)
        for g in glob.glob(os.path.join(os.path.dirname(ws), "*")):
            if not os.path.isfile(g):
                continue
            for h, c in pm:
                if g.startswith(h.rstrip("/") + "/") and sub(c, c2p):
                    mdl.add(f"{h.rstrip('/')}\t{sub(c, c2p).rstrip('/')}\t{g[len(h):].lstrip('/')}")
                    break
v["MDL_GROUPS"] = "\n".join(sorted(mdl))
for k, x in v.items():
    print(f"{k}={shlex.quote(x)}")
EOF
)"
[ -n "$P_OUT" ] || { log "out dir $WS_OUT is not under a container mount (path_map)"; exit 2; }
[ -z "$GENIE_UNMAPPED" ] || log "warning: genie files outside the mounts, not synced: $GENIE_UNMAPPED"
log "project $NAME  ws $WS_OUT  ->  8-GPU host $P_OUT  (stages: ${ONLY[*]:-all})"

[ "$KIND" = ctr ] || [ "$SYNC_ONLY" = 1 ] || { log "one-shot runs need containers (8-GPU host); on $SIMHOST use tools/sim_batch.py --mode worker"; exit 2; }
# ---- attach to a run started earlier (batch driver restarted): no sync, no launch
if [ -n "${BMKGEN_SIM_ATTACH:-}" ]; then
  ID=$BMKGEN_SIM_ATTACH
  RUN=$SIM/bmkgen/runs/$ID
  T_START=$("${SSH[@]}" "$P" "stat -c %Y $RUN/job.sh") || { log "no run $ID on the 8-GPU host"; exit 2; }
  log "attaching to $RUN"
else
# ---- 1. sync workstation -> 8-GPU host
RUN=$SIM/bmkgen/runs/$ID
CODE_DST=$RUN/code
if [ "$SYNC_ONLY" = 1 ]; then
  [ -n "${BMKGEN_BATCH_ID:-}" ] || { log "--sync needs BMKGEN_BATCH_ID"; exit 2; }
  CODE_DST=$SIM/bmkgen/batches/$BMKGEN_BATCH_ID/code
  # claim the batch id on the host (owner = workstation:batch dir, tools/sim_batch.py batch_owner): a second batch
  # that ended up with the same id stops here instead of sharing workers and the code dir
  OWN=${BMKGEN_BATCH_OWNER:-$(hostname):$BMKGEN_BATCH_ID}
  "${SSH[@]}" "$P" "mkdir -p $SIM/locks $SIM/bmkgen/batches/$BMKGEN_BATCH_ID && cd $SIM/bmkgen/batches/$BMKGEN_BATCH_ID && \
    flock $SIM/locks/bmkgen_batches.lock bash -c 'if [ -s owner ] && [ \"\$(cat owner)\" != \"\$1\" ]; then echo \"owned by \$(cat owner)\"; exit 3; fi; printf %s \"\$1\" > owner' _ $(printf '%q' "$OWN")" \
    || { log "batch id $BMKGEN_BATCH_ID on $SIMHOST belongs to another batch; not syncing"; exit 3; }
fi
"${SSH[@]}" "$P" "mkdir -p $SIM/bmkgen/code $(dirname $CODE_DST) $(printf '%q' "$P_OUT")"
# straight into this run's copy (concurrent runs never share a half-synced tree); unchanged files are hard links to the
# last synced copy, so only changes cross the link; that copy is then refreshed (locally on the 8-GPU host, under a lock)
"${RSYNC[@]}" -a --delete -e "$RSH" --link-dest="$SIM/bmkgen/code/" --exclude=/.git --exclude=/out --exclude=/.venv \
  --exclude=__pycache__ --exclude='._*' "$HERE/" "$P:$CODE_DST/"
"${SSH[@]}" "$P" "flock $SIM/locks/bmkgen_code.lock rsync -a --delete $CODE_DST/ $SIM/bmkgen/code/"
# shared trees on the devbox (other windows sync and run there too: genie_sim source, the maxinsights mirror): never
# replace a file that is newer there, never delete theirs; 8-GPU host keeps the exact mirror (--delete)
SHARED_U=""; SHARED_DEL=--delete
if [ "$KIND" = hostenv ]; then SHARED_U=-u; SHARED_DEL=-u; fi
if [ "${BMKGEN_SIM_NO_SYNC:-0}" != 1 ]; then
  # artifacts of stages after the last --only stage are not inputs: skip them (s10_variants alone is ~11 MB)
  LATER=()
  if [ ${#ONLY[@]} -gt 0 ]; then
    for s in $(cd "$HERE" && python3 -c "import re,sys;src=open('bmkgen/pipeline.py').read();st=re.findall(r'^    \"(s\d+_\w+)\",',src,re.M);o=sys.argv[1:];print(' '.join(st[max(st.index(x) for x in o if x in st)+1:]) if any(x in st for x in o) else '')" "${ONLY[@]}"); do
      LATER+=(--exclude="/artifacts/$s")
    done
  fi
  if [ -n "${SEL_OUT:-}" ]; then
    printf '%s\n' "$SEL_OUT" > "/tmp/bmkgen_sel_$ID.txt"
    log "selective sync (${SEL_INFO:-}): $(wc -l < "/tmp/bmkgen_sel_$ID.txt") out-dir entries"
    # -u: a newer file on the 8-GPU host (written there by a concurrent run, e.g. an s8 summary) is not replaced by an older
    # workstation copy (it would come back with the next sync-back)
    rsync_par "/tmp/bmkgen_sel_$ID.txt" -a -r -u ${CHOWN:+--chown=$CHOWN} -e "$RSH" "$WS_OUT/" "$P:$P_OUT/"
    rm -f "/tmp/bmkgen_sel_$ID.txt"
  else
    # .bmkgen_rsync_*: a sync's own --files-from list (sim_batch writes them outside the tree since 12-12; an older
    # run may still have left one here). Listing one and finding it gone mid-transfer ended this sync 23 on every retry
    "${RSYNC[@]}" -a -u ${CHOWN:+--chown=$CHOWN} -e "$RSH" "${LATER[@]}" --exclude=/runs --exclude=/llm_cache --exclude=/cache --exclude='/tmp_*' --exclude='.bmkgen_rsync_*' --exclude=/pipeline.log \
      --exclude=/sim_logs --exclude=/p110_logs "$WS_OUT/" "$P:$P_OUT/"
  fi
  # the files the sims read by absolute path (plan / spec / contract / cards / task USDs) must equal the workstation's:
  # sha256 on the host, mismatches re-sent with --checksum (not -u), checked again; still different -> stop
  if [ -n "${VERIFY_REL:-}" ]; then
    VF=/tmp/bmkgen_vfy_$ID.txt
    (cd "$WS_OUT" && printf '%s\n' "$VERIFY_REL" | while IFS= read -r f; do sha256sum -- "$f"; done) > "$VF"
    for attempt in 1 2; do
      BADV=$("${SSH[@]}" "$P" "cd $(printf '%q' "$P_OUT") && sha256sum -c --quiet - 2>/dev/null | sed -n 's/: FAILED.*$//p'" < "$VF" || true)
      [ -n "$BADV" ] || break
      if [ "$attempt" = 2 ]; then
        log "out-dir files on $SIMHOST still differ from the workstation after a re-send: $(echo "$BADV" | head -5 | tr '\n' ' ')"; rm -f "$VF"; exit 3
      fi
      log "re-sending $(echo "$BADV" | wc -l) out-dir files that differ on $SIMHOST (stale mirror): $(echo "$BADV" | head -3 | tr '\n' ' ')"
      printf '%s\n' "$BADV" > "$VF.bad"
      "${RSYNC[@]}" -a --checksum ${CHOWN:+--chown=$CHOWN} -e "$RSH" --files-from="$VF.bad" "$WS_OUT/" "$P:$P_OUT/"
      rm -f "$VF.bad"
    done
    log "out-dir files checked on $SIMHOST: $(wc -l < "$VF") (sha256 equal to the workstation)"
    rm -f "$VF"
  fi
  if [ -n "${MDL_GROUPS:-}" ]; then
    for root in $(printf '%s\n' "$MDL_GROUPS" | cut -f1 | sort -u); do
      proot=$(printf '%s\n' "$MDL_GROUPS" | awk -F'\t' -v r="$root" '$1 == r && !n++ {print $2}')
      printf '%s\n' "$MDL_GROUPS" | awk -F'\t' -v r="$root" '$1 == r {print $3}' > "/tmp/bmkgen_mdl_$ID.txt"
      rsync_par "/tmp/bmkgen_mdl_$ID.txt" -a -u -e "$RSH" "$root/" "$P:$proot/"
      log "synced $(wc -l < "/tmp/bmkgen_mdl_$ID.txt") OmniGibson MDL / towel asset files $root -> $proot"
      rm -f "/tmp/bmkgen_mdl_$ID.txt"
    done
  fi
  if [ -n "$GENIE_PAIRS" ]; then
    # same relative layout on both sides (both are below a mount): one rsync --files-from per mount
    for root in $(printf '%s\n' "$GENIE_GROUPS" | cut -f1 | sort -u); do
      # awk reads to the end (no exit): an early exit closes the pipe, printf gets SIGPIPE and under pipefail + set -e
      # the whole sync died with rc 141 once the list outgrew the pipe buffer (185 manifest entries, 11-28)
      proot=$(printf '%s\n' "$GENIE_GROUPS" | awk -F'\t' -v r="$root" '$1 == r && !n++ {print $2}')
      printf '%s\n' "$GENIE_GROUPS" | awk -F'\t' -v r="$root" '$1 == r {print $3}' > "/tmp/bmkgen_files_$ID.txt"
      rsync_par "/tmp/bmkgen_files_$ID.txt" -a $SHARED_U -e "$RSH" "$root/" "$P:$proot/"
      log "synced $(wc -l < "/tmp/bmkgen_files_$ID.txt") genie files $root -> $proot"
      rm -f "/tmp/bmkgen_files_$ID.txt"
    done
    RIS=$(printf '%s\n' "$GENIE_PAIRS" | awk -F'\t' '$1 ~ /robot_init_states\.py$/ && !n++ {print}')
    if [ -n "$RIS" ]; then
      WS_RIS=${RIS%%$'\t'*}; P_RIS=${RIS#*$'\t'}
      # splice only this project's marked block into the 8-GPU host's file (other sessions' content there stays as is)
      python3 - "$WS_RIS" "$NAME" > "/tmp/bmkgen_block_$ID.txt" <<'EOF'
import sys
txt = open(sys.argv[1]).read(); a = f"# >>> bmkgen {sys.argv[2]} "; b = f"# <<< bmkgen {sys.argv[2]}"
i = txt.find(a); j = txt.find(b, i)
if i < 0 or j < 0:
    sys.exit(f"no marked block for {sys.argv[2]} in {sys.argv[1]}")
sys.stdout.write(txt[i:j + len(b)])
EOF
      "${SSH[@]}" "$P" "mkdir -p $SIM/locks; flock $SIM/locks/bmkgen_ris.lock $RPY -c '
import sys
f, name = sys.argv[1], sys.argv[2]; blk = sys.stdin.read()
txt = open(f).read(); a = \"# >>> bmkgen \" + name + \" \"; b = \"# <<< bmkgen \" + name
i = txt.find(a); j = txt.find(b, i) if i >= 0 else -1
txt = txt[:i] + blk + txt[j + len(b):] if i >= 0 and j >= 0 else txt.rstrip(\"\\n\") + \"\\n\\n\" + blk + \"\\n\"
open(f, \"w\").write(txt)
' $(printf '%q' "$P_RIS") $NAME" < "/tmp/bmkgen_block_$ID.txt"
      rm -f "/tmp/bmkgen_block_$ID.txt"
    fi
  fi
  if [ -n "$P_MIRROR" ]; then
    # first time: seed the mirror from the newest maxinsights repo copy already on the 8-GPU host (the 8-GPU host link can be ~1 KB/s;
    # rsync then sends only the differences)
    "${SSH[@]}" "$P" "M=$(printf '%q' "$P_MIRROR"); mkdir -p \$M/out; [ -e \$M/tools/bmk_bench.sh ] && exit 0
      S=\$(ls -td $SIM/runs/*/code 2>/dev/null | while read -r d; do [ -e \$d/tools/bmk_bench.sh ] && [ -d \$d/bmk ] && { echo \$d; break; }; done)
      [ -n \"\$S\" ] && rsync -a --exclude=/out --exclude=/.git \$S/ \$M/ && echo seeded mirror from \$S >&2; true"
    # --force: as the export sync above (a mirror directory that is a symlink on the workstation now)
    # -i + a count in the log: an eval-code change that silently fails to reach the sim host (the hook the
    # episodes load lives in this mirror, inside the genie version dir) used to be invisible (12-11:
    # a judge fix stayed on the workstation and the batch ran the old hook)
    # rsync's own exit code must stop the run: `| grep -c ... || true` used to swallow a failed mirror sync too
    MLOG=$(mktemp "${TMPDIR:-/tmp}/bmk_mirror.XXXXXX")
    "${RSYNC[@]}" -a $SHARED_DEL --force -i -e "$RSH" --exclude=/out --exclude=/.git --exclude=__pycache__ --exclude='._*' "$WS_MIRROR/" "$P:$P_MIRROR/" > "$MLOG" \
      || { rc=$?; log "bmk mirror sync FAILED (rsync rc $rc)"; rm -f "$MLOG"; exit "$rc"; }
    MSENT=$(grep -c '^[<>ch]' "$MLOG" || true)
    rm -f "$MLOG"
    log "bmk mirror -> $P_MIRROR ($MSENT file(s) sent)"
  fi
  # rsync --chown above already writes the out dir as uid 1234: concurrent slots re-syncing the same task dir used to
  # reset it to the workstation uid (1002, mode 755) while another slot's container wrote into it (PermissionError, 11-27)
  # the container runs as isaac-sim (uid 1234); only touch what this sync wrote
  [ -z "$CHOWN" ] || "${SSH[@]}" "$P" "chown -R $CHOWN $(printf '%q' "$P_OUT") ${P_MIRROR:+$(printf '%q' "$P_MIRROR")}; find $WS_GENIE/source ! -user ${CHOWN%%:*} -exec chown $CHOWN {} +"
fi
if [ "$SYNC_ONLY" = 1 ]; then
  log "synced (code $CODE_DST, $(( $(date +%s) - T_START )) s)"
  echo "P_OUT=$P_OUT"
  exit 0
fi

# ---- 2. run detached on the 8-GPU host
REMOTE_CMD="cd /bmkgen && python3 $(printf '%q ' "$@") --llm off"
# skip the entrypoint's per-start pip bootstrap when the shared rootfs has it (tools/sim_entry.sh)
ENTRY="bash /bmkgen/tools/sim_entry.sh"
[ "${BMKGEN_FULL_BOOTSTRAP:-0}" = 1 ] && ENTRY=/usr/local/bin/geniesim-entrypoint
cat > "/tmp/bmkgen_job_$ID.sh" <<EOF
#!/usr/bin/env bash
# generated by generative-sim-bmk tools/sim_host_run.sh (run $ID)
set -uo pipefail
SIM=$SIM; RUN=$RUN; ID=$ID
GPUS="$GPUS"; SLOT_IDS="$SLOT_IDS"; MIN_FREE=$MIN_FREE; EPISODE_MB=$EPISODE_MB; MAX_UTIL=$MAX_UTIL
mkdir -p \$SIM/locks \$SIM/cache/kit \$SIM/cache/ov \$SIM/cache/nv
echo \$\$ > \$RUN/job.pid
$SIM_LIB
GV_DIR="$GV_DIR"; GVID="$GV"; ROBOT=""
if [ -n "\$GV_DIR" ]; then    # the genie_sim version of the batch: digest check before anything starts
  if ! $RPY \$GV_DIR/.bmkgen_tools/sim_version.py verify \$GV_DIR --expect \$GVID $GV_LIVE > \$RUN/genie_version.json; then
    echo "[simhost] genie version \$GVID: digest check failed: \$(cat \$RUN/genie_version.json)"; echo 97 > \$RUN/rc; exit 0; fi
  ROBOT=\$($RPY -c "import json;print(json.load(open('\$GV_DIR/BMKGEN_SIM_VERSION.json'))['assets'].get('robot') or '')")
  echo "[simhost] genie version \$GVID verified: \$(cat \$RUN/genie_version.json)"
fi
take_slot \$RUN || { echo "[simhost] stop requested before start"; echo 143 > \$RUN/rc; exit 0; }
g=\$G; s=\$S
GVM=(); [ -n "\$ROBOT" ] && GVM=(--mount "type=bind,src=\$GV_DIR/.bmkgen_assets/\$ROBOT,dst=/geniesim_assets/\$ROBOT,options=rbind:ro")
PORT_BASE=\$((20000 + 100 * (5 * g + s))); DOMAIN=\$((60 + g + 8 * s))
ORC=\$(BMKGEN_ORACLE=$(printf '%q' "${BMKGEN_ORACLE:-}") $RPY -c "import json,os;d=json.loads(os.environ['BMKGEN_ORACLE'] or '{}');d['port_base']=\$PORT_BASE;print(json.dumps(d))")
echo "[simhost] run \$ID on GPU \$g slot \$s (ports from \$PORT_BASE, ROS domain \$DOMAIN)"
echo \$g > \$RUN/gpu; echo "\$g \$s" > \$RUN/slot; echo "bmkgen_\$ID" > \$RUN/ctr_name
ENVS=()
while IFS= read -r e; do ENVS+=(--env "\$e"); done < <($RPY -c \\
  "import json;[print(e) for e in json.load(open('$IMAGE_CONFIG'))['config']['Env']]")
ctr -n default run --rm --net-host --rlimit-nofile 65535:65535 --runc-binary /usr/bin/nvidia-container-runtime --rootfs \\
  "\${ENVS[@]}" --env NVIDIA_VISIBLE_DEVICES=\$g --env NVIDIA_DRIVER_CAPABILITIES=all --env SIM_GPU=\$g \\
  --env ROS_DOMAIN_ID=\$DOMAIN --env BMKGEN_ORACLE="\$ORC" \\
  --mount "type=bind,src=\$SIM/genie_sim_assets,dst=/geniesim_assets,options=rbind:rw" \\
  --mount "type=bind,src=$WS_GENIE,dst=/workspace,options=rbind:rw" "\${GVM[@]}" \\
  --mount "type=bind,src=\$RUN/code,dst=/bmkgen,options=rbind:ro" \\
  --mount "type=bind,src=\$SIM/cache/kit,dst=/isaac-sim/kit/cache,options=rbind:rw" \\
  --mount "type=bind,src=\$SIM/cache/ov,dst=/home/isaac-sim/.cache/ov,options=rbind:rw" \\
  --mount "type=bind,src=\$SIM/cache/nv,dst=/home/isaac-sim/.nv,options=rbind:rw" \\
  --cwd /tmp $ROOTFS "bmkgen_\$ID" $ENTRY bash -lc $(printf '%q' "$REMOTE_CMD")
echo \$? > \$RUN/rc
exit 0
EOF
"${RSYNC[@]}" -a -e "$RSH" "/tmp/bmkgen_job_$ID.sh" "$P:$RUN/job.sh"
rm -f "/tmp/bmkgen_job_$ID.sh"
# idempotent under retry: never start the job twice
"${SSH[@]}" "$P" "cd $RUN && { [ -e job.log ] || { setsid nohup bash job.sh > job.log 2>&1 < /dev/null & }; }; echo started"
log "running detached on the 8-GPU host: $RUN/job.log (container bmkgen_$ID)"
fi
seen=0; fails=0
while true; do
  sleep 20
  if chunk=$("${SSH[@]:1}" "$P" "tail -n +$((seen + 1)) $RUN/job.log; echo; echo __RC__\$(cat $RUN/rc 2>/dev/null)"); then
    fails=0
    body=${chunk%__RC__*}; rc=${chunk##*__RC__}; rc=${rc//[$'\n ']/}
    body=${body%$'\n'}
    if [ -n "$body" ]; then printf '%s\n' "$body"; seen=$((seen + $(printf '%s\n' "$body" | wc -l))); fi
    [ -n "$rc" ] && break
  else
    fails=$((fails + 1))
    [ $fails -lt 30 ] || { log "lost 8-GPU host for 10 min; the job keeps running there: $RUN (rc file $RUN/rc)"; exit 3; }
  fi
done
log "8-GPU host job exited $rc"

# ---- 3. sync back
mkdir -p "$WS_OUT/runs" "$WS_OUT/sim_logs" "$WS_OUT/artifacts"
touch -d "@$T_START" "$WS_OUT/sim_logs"      # marks which run dirs are new (SIM_LOCATION notes)
# the hook's per-frame states.jsonl / snapshots.jsonl are ~50 MB per episode and the link can be slow: they stay on
# 8-GPU host (stages analyse them there) unless BMKGEN_SIM_FETCH_STATES=1; the run dirs get a SIM_LOCATION note
HEAVY=(--exclude=states.jsonl --exclude=snapshots.jsonl)
[ "${BMKGEN_SIM_FETCH_STATES:-0}" = 1 ] && HEAVY=()
"${RSYNC[@]}" -rlt -e "$RSH" "${HEAVY[@]}" "$P:$P_OUT/runs/" "$WS_OUT/runs/" || log "warning: runs/ sync back failed"
[ ${#HEAVY[@]} -gt 0 ] && find "$WS_OUT/runs" -mindepth 2 -maxdepth 2 -type d -newer "$WS_OUT/sim_logs" ! -name '*.*' \
  -exec sh -c 'for d; do echo "full run dir (states.jsonl, snapshots.jsonl): 8-GPU host:'"$P_OUT"'/${d#'"$WS_OUT"'/}" > "$d/SIM_LOCATION"; done' _ {} +
for s in "${ONLY[@]}"; do
  "${SSH[@]}" "$P" "test -d $(printf '%q' "$P_OUT/artifacts/$s")" && "${RSYNC[@]}" -rlt -e "$RSH" "$P:$P_OUT/artifacts/$s/" "$WS_OUT/artifacts/$s/"
done
# state.json / review.json: fetch to a temp name and replace only if it parses (a full 8-GPU host disk once wrote a truncated
# state.json that then overwrote the workstation copy and broke every later run, 11-27)
mkdir -p "$WS_OUT/sim_logs"
for f in state.json review.json; do
  if "${RSYNC[@]}" -lt -e "$RSH" "$P:$P_OUT/$f" "$WS_OUT/sim_logs/$ID.$f" 2>/dev/null; then
    if python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$WS_OUT/sim_logs/$ID.$f" 2>/dev/null; then
      cp "$WS_OUT/sim_logs/$ID.$f" "$WS_OUT/$f.tmp_$ID" && mv "$WS_OUT/$f.tmp_$ID" "$WS_OUT/$f"
    else
      log "warning: 8-GPU host $f does not parse, workstation copy kept ($WS_OUT/sim_logs/$ID.$f)"
    fi
  fi
done
"${RSYNC[@]}" -lt -e "$RSH" "$P:$RUN/job.log" "$WS_OUT/sim_logs/$ID.log" || true
log "results synced back to $WS_OUT"
exit "$rc"
