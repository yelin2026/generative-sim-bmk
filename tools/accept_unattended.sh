#!/usr/bin/env bash
# Unattended acceptance run (no Claude, no Mac): workstation stages, then the simulator stages on P110, then
# variants + freeze. Start it detached on the workstation:
#   cd /home/yelin/codes/create_bmk && SSH_AUTH_SOCK= setsid nohup tools/accept_unattended.sh projects/kosmo_teahouse.yaml \
#       > /dev/null 2>&1 < /dev/null &
# Log + summary: <out>/accept_unattended/<ts>/{run.log,summary.txt}; P110 progress: <out>/p110_batch/<id>/progress.txt
#  1. adopt the outputs of upstream stages whose logic did not change (cache-key scheme change dfc5b10)
#  2. s0..s6 on the workstation (s4 tasks, s5 layouts, s6 genie tasks)
#  3. s7 physics, s8 oracle, s9 judge self-check on P110 (tools/p110_batch.py, GPUs 0 2 3 6 7, SLOTS per GPU)
#  4. s10 variants, s11 freeze + report on the workstation
# A failed step is logged and the next one still runs when it can; nothing here asks for input.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
PROJ=$(readlink -f "$1"); SLOTS=${SLOTS:-3}
PY=.venv/bin/python
OUT=$($PY -c "import sys,yaml; from bmkgen.pipeline import Project, to_local; p=Project.load(sys.argv[1]); print(to_local(p.out, p.path_map))" "$PROJ")
TS=$(date +%Y%m%d_%H%M%S); D="$OUT/accept_unattended/$TS"; mkdir -p "$D"
exec > >(tee -a "$D/run.log") 2>&1
step() { echo; echo "=== $(date '+%F %T') $*"; }
unset SSH_AUTH_SOCK

step "0. project $PROJ, out $OUT, slots/GPU $SLOTS, code $(git rev-parse --short HEAD) $(git status --short | wc -l) dirty files"

step "1. adopt unchanged upstream stage outputs"
$PY tools/rehash_stages.py "$PROJ" s0_ingest s3_robot s1_annotate s1b_physics s2_scene || echo "rehash failed (stages will rerun)"

step "2. s0..s6 on the workstation"
$PY -m bmkgen.cli run "$PROJ" --until s6_build --yes; R2=$?
echo "step 2 exit $R2"
$PY -m bmkgen.cli status "$PROJ" | head -14

step "3. s7/s8/s9 on P110"
P110Y="$OUT/p110_accept.yaml"
sed 's#^\(\s*cmd:\s*\)tools/run_in_isaac.sh#\1tools/p110_run.sh#' "$PROJ" > "$P110Y"
cat >> "$P110Y" <<'EOF'
oracle:
  runs: 1
  null_policies: [stand_still, declare_done, flail]
  gpu_free_mb: 9500
  port_base: 19440
confirm_runs: false
repair: {enabled: false}
EOF
if [ "$R2" = 0 ] && [ -f "$OUT/artifacts/s5_layout/kept_tasks.json" ]; then
  $PY tools/p110_batch.py run "$P110Y" --stages s7 s8 s9 --slots "$SLOTS"; R3=$?
else
  echo "skipped: step 2 failed or no kept_tasks.json (would run the whole manifest)"; R3=99
fi
echo "step 3 exit $R3"
$PY tools/p110_batch.py status "$P110Y" | tail -30

step "4. s10 variants, s11 freeze + report"
$PY -m bmkgen.cli run "$PROJ" --only s10_variants s11_freeze --yes; R4=$?
echo "step 4 exit $R4"

step "summary"
{
  echo "accept_unattended $TS  code $(git rev-parse --short HEAD)"
  echo "exit codes: workstation stages $R2, P110 batch $R3, variants/freeze $R4"
  $PY -m bmkgen.cli status "$PROJ"
  echo
  $PY - "$OUT" <<'EOF'
import json, sys, glob, statistics
from pathlib import Path
out = Path(sys.argv[1]); art = out / "artifacts"
kept = json.loads((art / "s5_layout/kept_tasks.json").read_text()).get("kept", []) if (art / "s5_layout/kept_tasks.json").exists() else []
rows, tot_ok, tot = [], 0, 0
for t in kept:
    sums = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(art / "s8_oracle" / t / "L*_summary.json")))]
    ok = sum(1 for s in sums if s.get("ok"))
    tot_ok += ok; tot += len(sums)
    rows.append((ok, len(sums), t))
rep = json.loads((art / "s9_judge/report.json").read_text()) if (art / "s9_judge/report.json").exists() else {}
print(f"oracle: {tot_ok}/{tot} layouts succeeded over {len(kept)} kept tasks")
print(f"tasks with >=1 success: {sum(1 for r in rows if r[0] > 0)}; 5/5: {sum(1 for r in rows if r[1] and r[0] == r[1])}")
for ok, n, t in sorted(rows, reverse=True):
    s9 = rep.get(t, {})
    nulls = {k: v.get("ok") for k, v in (s9.get("null_policies") or {}).items()} if isinstance(s9, dict) else {}
    print(f"  {ok}/{n}  {t}  s9 nulls {nulls}")
EOF
} > "$D/summary.txt" 2>&1
cat "$D/summary.txt"
step "done"
