#!/usr/bin/env bash
# Run a python module of this repo inside the Genie Sim (Isaac Sim 6.2) rootfs container on the cloud GPU host P110,
# as a drop-in for tools/run_in_isaac.sh (project `isaac: {cmd: tools/p110_run.sh}` or env BMKGEN_ISAAC_CMD).
#   tools/p110_run.sh -m bmkgen.cli run /geniesim_assets/bmkgen_out/<name>/project.used.json --only s8_oracle --force s8_oracle
# Runs on the workstation; needs a forwarded ssh agent that reaches P110 (start the pipeline with `ssh -A gpu ...`).
#  1. sync workstation -> P110 (rsync, direct): this repo (per-run copy), the project out dir (without runs/, caches),
#     the genie_sim files s6 wrote (<out>/genie_files.json; the `# >>> bmkgen <name>` block of robot_init_states.py is
#     spliced into P110's copy, never the whole file), the maxinsights bmk mirror (external.bmk_mirror, without out/)
#  2. run the module detached on P110 (setsid; survives a dropped ssh) in the rootfs container through
#     /usr/local/bin/geniesim-entrypoint (user isaac-sim), on the free GPU with the most memory among P110_GPUS
#     (1/4/5 belong to other people), one bmkgen run per GPU (lock), ROS_DOMAIN_ID 60+GPU, oracle ports
#     19500+50*idx (ref servers use 19100..19490, A2A 187xx, bridges 1990x); polls the log until it ends
#  3. sync back P110 -> workstation: <out>/runs/, artifacts/<stage>/ of the --only stages, state.json, review.json,
#     p110_logs/
# Paths: the container sees the same /geniesim_assets and /workspace as the workstation container, so the project's
# path_map is unchanged; host paths are translated as  workstation host --path_map--> container --CTR_TO_P110--> P110 host.
# Env: BMKGEN_P110 (ssh target, default root@47.85.126.110), P110_GPUS, BMKGEN_P110_MIN_FREE_MB (14000),
#      BMKGEN_ORACLE (passed through, port_base added), BMKGEN_P110_NO_SYNC=1 (skip step 1 except the code).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
P=${BMKGEN_P110:-root@47.85.126.110}
SIM=/mnt/data/yelin/sim
ROOTFS=/mnt/data/yelin/geniesim4/rootfs
GPUS=${P110_GPUS:-"0 2 3 6 7"}
MIN_FREE=${BMKGEN_P110_MIN_FREE_MB:-14000}
# container mount point -> P110 host dir (same mounts as maxinsights tools/p110/p110_gpu_run.sh)
CTR_TO_P110="/geniesim_assets=$SIM/genie_sim_assets /workspace=$SIM/genie_sim"
# container mount point -> workstation host dir (geniesim4 docker container), only to find the project copy
CTR_TO_WS=${BMKGEN_CTR_TO_WS:-"/geniesim_assets=/home/yelin/codes/genie_sim_assets /workspace=/home/yelin/codes/genie_sim"}
SSH=(retry ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=8 -o ConnectTimeout=20)
RSH="ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=8 -o ConnectTimeout=20"
# the link to P110 is sometimes lossy (2026-11-26: 66 % packet loss for minutes): retry every transfer
retry() { local n=0; until "$@"; do n=$((n + 1)); [ $n -lt ${BMKGEN_P110_RETRIES:-6} ] || return 1; echo "[p110] retry $n: ${*:1:2}..." >&2; sleep 20; done; }
RSYNC=(retry rsync -z --timeout=120 --partial)
ID=$(date +%Y%m%d_%H%M%S)_$$
T_START=$(date +%s)
log() { echo "[p110 $ID] $*" >&2; }

"${SSH[@]:1}" "$P" true || { log "cannot ssh $P (forward the agent: ssh -A gpu ...)"; exit 2; }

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
# everything path-related is computed from the project copy: workstation out dir, P110 out dir, mirror, genie files
eval "$(python3 - "$PCTR" "$CTR_TO_WS" "$CTR_TO_P110" <<'EOF'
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
def p110(path):                      # workstation host -> P110 host
    return sub(ctr(path), c2p)
out = p["out"]
mirror = (p.get("external") or {}).get("bmk_mirror", "")
v = {"SEL_INFO": "", "NAME": p["name"], "WS_OUT": out, "P_OUT": p110(out) or "", "WS_MIRROR": mirror, "P_MIRROR": p110(mirror) if mirror else ""}
try:
    files = json.load(open(out + "/genie_files.json"))
except FileNotFoundError:
    files = []
pairs = [(f, p110(f)) for f in files]
bad = [f for f, q in pairs if not q]
v["GENIE_PAIRS"] = "\n".join(f"{f}\t{q}" for f, q in pairs if q)
v["GENIE_UNMAPPED"] = " ".join(bad)
# selective sync (oracle.pick / oracle.layouts, merged with BMKGEN_ORACLE as in s8_oracle.ocfg): only the manifest
# entries the stages will run, the out-dir files they reference (for USDs their dirs) and their
# genie files; otherwise everything. The P110 link can be ~3.5 KB/s, a full out dir is 10+ MB.
import os, re
oc = dict(p.get("oracle") or {}); oc.update(json.loads(os.environ.get("BMKGEN_ORACLE") or "{}"))
sel_out = []
if (oc.get("pick") or oc.get("layouts")) and os.environ.get("BMKGEN_P110_FULL_SYNC") != "1":
    try:
        man = json.load(open(out + "/manifest_g2m.json"))
    except FileNotFoundError:
        man = []
    pick = [list(x) for x in oc.get("pick") or []]
    ents = [e for e in man if [e["task_id"], e["layout"]] in pick] if pick else [e for e in man if e["layout"] in oc["layouts"]]
    octr = ctr(out)
    rel = set()
    def refs(o):
        if isinstance(o, dict):
            for x in o.values(): refs(x)
        elif isinstance(o, list):
            for x in o: refs(x)
        elif isinstance(o, str):
            for root in (out, octr):
                if o.startswith(root + "/"):
                    r = o[len(root) + 1:]
                    usd = r.rsplit(".", 1)[-1].startswith("usd")      # a USD may reference siblings: take its dir
                    rel.add(r.rsplit("/", 1)[0] + "/" if usd and "/" in r else r)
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
    pairs = [(f, p110(f)) for f in files]
    v["GENIE_PAIRS"] = "\n".join(f"{f}\t{q}" for f, q in pairs if q)
    v["SEL_INFO"] = f"{len(ents)} manifest entries"
v["SEL_OUT"] = "\n".join(sel_out)
# grouped by mount for rsync --files-from: "<ws root>\t<P110 root>\t<relative path>"
groups = []
for f, q in pairs:
    if not q or f.endswith("/robot_init_states.py"):
        continue
    for h, c in pm:
        if f.startswith(h) and sub(c, c2p):
            groups.append(f"{h.rstrip('/')}\t{sub(c, c2p).rstrip('/')}\t{f[len(h):].lstrip('/')}")
            break
v["GENIE_GROUPS"] = "\n".join(groups)
for k, x in v.items():
    print(f"{k}={shlex.quote(x)}")
EOF
)"
[ -n "$P_OUT" ] || { log "out dir $WS_OUT is not under a container mount (path_map)"; exit 2; }
[ -z "$GENIE_UNMAPPED" ] || log "warning: genie files outside the mounts, not synced: $GENIE_UNMAPPED"
log "project $NAME  ws $WS_OUT  ->  P110 $P_OUT  (stages: ${ONLY[*]:-all})"

# ---- 1. sync workstation -> P110
RUN=$SIM/bmkgen/runs/$ID
"${SSH[@]}" "$P" "mkdir -p $SIM/bmkgen/code $RUN $(printf '%q' "$P_OUT")"
"${RSYNC[@]}" -a --delete -e "$RSH" --exclude=/.git --exclude=/out --exclude=/.venv --exclude=__pycache__ --exclude='._*' \
  "$HERE/" "$P:$SIM/bmkgen/code/"
"${SSH[@]}" "$P" "rm -rf $RUN/code && cp -a $SIM/bmkgen/code $RUN/code"
if [ "${BMKGEN_P110_NO_SYNC:-0}" != 1 ]; then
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
    # -u: a newer file on P110 (written there by a concurrent run, e.g. an s8 summary) is not replaced by an older
    # workstation copy (it would come back with the next sync-back)
    "${RSYNC[@]}" -a -r -u -e "$RSH" --files-from="/tmp/bmkgen_sel_$ID.txt" "$WS_OUT/" "$P:$P_OUT/"
    rm -f "/tmp/bmkgen_sel_$ID.txt"
  else
    "${RSYNC[@]}" -a -u -e "$RSH" "${LATER[@]}" --exclude=/runs --exclude=/llm_cache --exclude=/cache --exclude='/tmp_*' --exclude=/pipeline.log \
      --exclude=/p110_logs "$WS_OUT/" "$P:$P_OUT/"
  fi
  if [ -n "$GENIE_PAIRS" ]; then
    # same relative layout on both sides (both are below a mount): one rsync --files-from per mount
    for root in $(printf '%s\n' "$GENIE_GROUPS" | cut -f1 | sort -u); do
      proot=$(printf '%s\n' "$GENIE_GROUPS" | awk -F'\t' -v r="$root" '$1 == r {print $2; exit}')
      printf '%s\n' "$GENIE_GROUPS" | awk -F'\t' -v r="$root" '$1 == r {print $3}' > "/tmp/bmkgen_files_$ID.txt"
      "${RSYNC[@]}" -a -e "$RSH" --files-from="/tmp/bmkgen_files_$ID.txt" "$root/" "$P:$proot/"
      log "synced $(wc -l < "/tmp/bmkgen_files_$ID.txt") genie files $root -> $proot"
      rm -f "/tmp/bmkgen_files_$ID.txt"
    done
    RIS=$(printf '%s\n' "$GENIE_PAIRS" | awk -F'\t' '$1 ~ /robot_init_states\.py$/ {print; exit}')
    if [ -n "$RIS" ]; then
      WS_RIS=${RIS%%$'\t'*}; P_RIS=${RIS#*$'\t'}
      # splice only this project's marked block into P110's file (other sessions' content there stays as is)
      python3 - "$WS_RIS" "$NAME" > "/tmp/bmkgen_block_$ID.txt" <<'EOF'
import sys
txt = open(sys.argv[1]).read(); a = f"# >>> bmkgen {sys.argv[2]} "; b = f"# <<< bmkgen {sys.argv[2]}"
i = txt.find(a); j = txt.find(b, i)
if i < 0 or j < 0:
    sys.exit(f"no marked block for {sys.argv[2]} in {sys.argv[1]}")
sys.stdout.write(txt[i:j + len(b)])
EOF
      "${SSH[@]}" "$P" "/mnt/data/conda/bin/python3.10 -c '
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
    # first time: seed the mirror from the newest maxinsights repo copy already on P110 (the P110 link can be ~1 KB/s;
    # rsync then sends only the differences)
    "${SSH[@]}" "$P" "M=$(printf '%q' "$P_MIRROR"); mkdir -p \$M/out; [ -e \$M/tools/bmk_bench.sh ] && exit 0
      S=\$(ls -td $SIM/runs/*/code 2>/dev/null | while read -r d; do [ -e \$d/tools/bmk_bench.sh ] && [ -d \$d/bmk ] && { echo \$d; break; }; done)
      [ -n \"\$S\" ] && rsync -a --exclude=/out --exclude=/.git \$S/ \$M/ && echo seeded mirror from \$S >&2; true"
    "${RSYNC[@]}" -a --delete -e "$RSH" --exclude=/out --exclude=/.git --exclude=__pycache__ --exclude='._*' "$WS_MIRROR/" "$P:$P_MIRROR/"
  fi
  # the container runs as isaac-sim (uid 1234); only touch what this sync wrote
  "${SSH[@]}" "$P" "chown -R 1234:1234 $(printf '%q' "$P_OUT") ${P_MIRROR:+$(printf '%q' "$P_MIRROR")}; find $SIM/genie_sim/source ! -user 1234 -exec chown 1234:1234 {} +"
fi

# ---- 2. run detached on P110
REMOTE_CMD="cd /bmkgen && python3 $(printf '%q ' "$@") --llm off"
cat > "/tmp/bmkgen_p110_$ID.sh" <<EOF
#!/usr/bin/env bash
# generated by create_bmk tools/p110_run.sh (run $ID)
set -uo pipefail
SIM=$SIM; RUN=$RUN; ID=$ID
mkdir -p \$SIM/locks \$SIM/cache/kit \$SIM/cache/ov \$SIM/cache/nv
while true; do
  # GPUs by free memory, most first
  for g in \$(for x in $GPUS; do echo "\$(nvidia-smi -i \$x --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ') \$x"; done | sort -rn | awk '\$1 >= $MIN_FREE {print \$2}'); do
    exec 9>"\$SIM/locks/gpu\${g}_bmkgen.lock"
    flock -n 9 || { exec 9>&-; continue; }
    idx=0; k=0; for x in $GPUS; do [ \$x = \$g ] && idx=\$k; k=\$((k + 1)); done
    PORT_BASE=\$((19500 + 50 * idx))
    ORC=\$(BMKGEN_ORACLE=$(printf '%q' "${BMKGEN_ORACLE:-}") /mnt/data/conda/bin/python3.10 -c "import json,os;d=json.loads(os.environ['BMKGEN_ORACLE'] or '{}');d['port_base']=\$PORT_BASE;print(json.dumps(d))")
    echo "[p110] run \$ID on GPU \$g (ports from \$PORT_BASE, ROS domain \$((60 + g)))"
    echo \$g > \$RUN/gpu
    ENVS=()
    while IFS= read -r e; do ENVS+=(--env "\$e"); done < <(/mnt/data/conda/bin/python3.10 -c \
      "import json;[print(e) for e in json.load(open('/mnt/data/yelin/geniesim4/config.json'))['config']['Env']]")
    ctr -n default run --rm --net-host --rlimit-nofile 65535:65535 --runc-binary /usr/bin/nvidia-container-runtime --rootfs \
      "\${ENVS[@]}" --env NVIDIA_VISIBLE_DEVICES=\$g --env NVIDIA_DRIVER_CAPABILITIES=all --env P110_GPU=\$g \
      --env ROS_DOMAIN_ID=\$((60 + g)) --env BMKGEN_ORACLE="\$ORC" \
      --mount "type=bind,src=\$SIM/genie_sim_assets,dst=/geniesim_assets,options=rbind:rw" \
      --mount "type=bind,src=\$SIM/genie_sim,dst=/workspace,options=rbind:rw" \
      --mount "type=bind,src=\$RUN/code,dst=/bmkgen,options=rbind:ro" \
      --mount "type=bind,src=\$SIM/cache/kit,dst=/isaac-sim/kit/cache,options=rbind:rw" \
      --mount "type=bind,src=\$SIM/cache/ov,dst=/home/isaac-sim/.cache/ov,options=rbind:rw" \
      --mount "type=bind,src=\$SIM/cache/nv,dst=/home/isaac-sim/.nv,options=rbind:rw" \
      --cwd /tmp $ROOTFS "bmkgen_\$ID" /usr/local/bin/geniesim-entrypoint bash -lc $(printf '%q' "$REMOTE_CMD")
    echo \$? > \$RUN/rc
    exit 0
  done
  echo "[p110] no GPU in [$GPUS] with >= $MIN_FREE MB free and no bmkgen run, waiting"
  sleep 30
done
EOF
"${RSYNC[@]}" -a -e "$RSH" "/tmp/bmkgen_p110_$ID.sh" "$P:$RUN/job.sh"
rm -f "/tmp/bmkgen_p110_$ID.sh"
# idempotent under retry: never start the job twice
"${SSH[@]}" "$P" "cd $RUN && { [ -e job.log ] || { setsid nohup bash job.sh > job.log 2>&1 < /dev/null & }; }; echo started"
log "running detached on P110: $RUN/job.log (container bmkgen_$ID)"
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
    [ $fails -lt 30 ] || { log "lost P110 for 10 min; the job keeps running there: $RUN (rc file $RUN/rc)"; exit 3; }
  fi
done
log "P110 job exited $rc"

# ---- 3. sync back
mkdir -p "$WS_OUT/runs" "$WS_OUT/p110_logs"
touch -d "@$T_START" "$WS_OUT/p110_logs"      # marks which run dirs are new (P110_LOCATION notes)
# the hook's per-frame states.jsonl / snapshots.jsonl are ~50 MB per episode and the link can be slow: they stay on
# P110 (stages analyse them there) unless BMKGEN_P110_FETCH_STATES=1; the run dirs get a P110_LOCATION note
HEAVY=(--exclude=states.jsonl --exclude=snapshots.jsonl)
[ "${BMKGEN_P110_FETCH_STATES:-0}" = 1 ] && HEAVY=()
"${RSYNC[@]}" -rlt -e "$RSH" "${HEAVY[@]}" "$P:$P_OUT/runs/" "$WS_OUT/runs/" || log "warning: runs/ sync back failed"
[ ${#HEAVY[@]} -gt 0 ] && find "$WS_OUT/runs" -mindepth 2 -maxdepth 2 -type d -newer "$WS_OUT/p110_logs" ! -name '*.*' \
  -exec sh -c 'for d; do echo "full run dir (states.jsonl, snapshots.jsonl): P110:'"$P_OUT"'/${d#'"$WS_OUT"'/}" > "$d/P110_LOCATION"; done' _ {} +
for s in "${ONLY[@]}"; do
  "${SSH[@]}" "$P" "test -d $(printf '%q' "$P_OUT/artifacts/$s")" && "${RSYNC[@]}" -rlt -e "$RSH" "$P:$P_OUT/artifacts/$s/" "$WS_OUT/artifacts/$s/"
done
"${RSYNC[@]}" -lt -e "$RSH" "$P:$P_OUT/state.json" "$P:$P_OUT/review.json" "$WS_OUT/" 2>/dev/null || true
"${RSYNC[@]}" -lt -e "$RSH" "$P:$RUN/job.log" "$WS_OUT/p110_logs/$ID.log" || true
log "results synced back to $WS_OUT"
exit "$rc"
