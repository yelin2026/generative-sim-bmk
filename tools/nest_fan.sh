#!/bin/bash
# nest_fan.sh PROJECT.yaml HOST_MAIN [HOST_ALT [N]]
#
# One nesting layout, screened and verified at the same time. 12-11 ST-1 cost three hours because every guess was
# tried on its own: swap the asset, run a round, read the failure, guess again. The geometry that decides the answer
# is readable in seconds, so this fires the project the user asked for AND the best alternatives the screener finds,
# side by side. An easy BMK pays nothing extra (its own run is the one that passes); a hard one is already half a
# dozen rounds ahead. Every run's clearance, grasp mode and verdict is appended to ~/fine_logs/nest_stats.tsv, which
# is what the "when is a fan-out worth it" threshold will be learned from.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=~/codes/create_bmk/.venv/bin/python
Y=$1; HM=${2:-gpu4}; HA=${3:-gpu8b}; N=${4:-2}
B=$(basename "$Y" .yaml)
L=~/fine_logs; mkdir -p "$L"
STATS=$L/nest_stats.tsv
[ -s "$STATS" ] || printf 'when\tproject\tgaps_cm\tgrasp\tverdict\tsecs\n' > "$STATS"

usd_dir=$($PY - "$Y" <<'EOF'
import sys, yaml, os
p = yaml.safe_load(open(sys.argv[1]))
a = (p.get("assets") or [{}])[0].get("path", "")
a = a.replace("{assets_root}", os.path.expanduser("~/codes/genie_sim_assets"))
print(os.path.dirname(os.path.dirname(os.path.dirname(a))))   # .../<category>
EOF
)

echo "[fan] $B on $HM; screening $usd_dir for $N alternatives on $HA"
( $PY -m bmkgen.cli accept "$Y" --host "$HM" --bmk-layouts 1 --no-doctor --videos-detach > "$L/$B.log" 2>&1 ) &
MAIN=$!

$PY -m bmkgen.candidates "$usd_dir" --want-gap 0.012 --items 3 --top "$N" \
    --from "$Y" --out projects/fine/cand > "$L/${B}_cand.log" 2>&1
PIDS=""
for c in $(seq 1 "$N"); do
  CY=projects/fine/cand/${B}_c${c}.yaml
  [ -f "$CY" ] || continue
  ( $PY -m bmkgen.cli accept "$CY" --host "$HA" --bmk-layouts 1 --no-doctor --videos-detach \
      > "$L/${B}_c${c}.log" 2>&1 ) &
  PIDS="$PIDS $!"
  echo "[fan] candidate $c -> $HA ($CY)"
  sleep 5
done

T0=$(date +%s)
wait $MAIN $PIDS
for n in "$B" $(for c in $(seq 1 "$N"); do echo "${B}_c${c}"; done); do
  [ -f "$L/$n.log" ] || continue
  v=$(grep -c "oracle: 1/1" "$L/$n.log")
  g=$(grep -ho "clears [a-z_]* by [0-9.]* cm" "$L/$n.log" | sed "s/.*by //;s/ cm//" | tr '\n' ',' )
  m=$(grep -ho "body grasp\|rim grasp" "$L/$n.log" | head -1)
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%F_%H:%M)" "$n" "${g:-?}" "${m:-rim}" \
         "$([ "$v" -gt 0 ] && echo pass || echo fail)" "$(( $(date +%s) - T0 ))" >> "$STATS"
  echo "[fan] $n: $([ "$v" -gt 0 ] && echo PASS || echo fail)"
done
echo "[fan] stats -> $STATS"
