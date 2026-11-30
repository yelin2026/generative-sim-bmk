#!/usr/bin/env bash
# N envs in one Isaac process vs N processes of one env, same GPU (tools/multienv_proto/proto_step.py).
#   run_compare.sh <gpu> <out dir> [N list, default "1 2 4 8"] [extra proto_step args]
# Writes <out>/one_N<n>.json and <out>/proc_N<n>_<k>.json; summary table on stdout. Waits for its own children only.
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd -P)"
G=$1; O=$2; NS=${3:-"1 2 4 8"}; shift 3 2>/dev/null || shift $#
mkdir -p "$O"
run() { "$HERE/tools/devbox_isaac.sh" "$HERE/tools/multienv_proto/proto_step.py" --gpu "$G" "$@" 2>&1 | grep -E '^\[proto\]'; }
for n in $NS; do
  run --n "$n" --out "$O/one_N$n.json" "$@"
  if [ "$n" -gt 1 ]; then
    pids=()
    for k in $(seq 1 "$n"); do run --n 1 --out "$O/proc_N${n}_$k.json" "$@" & pids+=($!); done
    wait "${pids[@]}"
  fi
done
python3 - "$O" <<'PY'
import glob, json, os, sys
o = sys.argv[1]
print("N  one-process: ms/update  agg sim-s/wall-s | N processes: mean ms/update  agg sim-s/wall-s")
for f in sorted(glob.glob(os.path.join(o, "one_N*.json")), key=lambda f: int(f.split("_N")[1].split(".")[0])):
    r = json.load(open(f)); n = r["n"]
    ps = [json.load(open(p)) for p in glob.glob(os.path.join(o, f"proc_N{n}_*.json"))]
    agg = sum(p["agg_sim_per_wall"] for p in ps) if ps else r["agg_sim_per_wall"]
    ms = sum(p["step_ms_mean"] for p in ps) / len(ps) if ps else r["step_ms_mean"]
    print(f"{n:<3}{r['step_ms_mean']:>10.2f}{r['agg_sim_per_wall']:>14.2f}       |{ms:>12.2f}{agg:>16.2f}")
PY
