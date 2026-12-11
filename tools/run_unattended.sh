#!/usr/bin/env bash
# Push / sweep BMKs: everything that can run without me (12-11 evening).
#   nohup bash tools/run_unattended.sh > /tmp/push_unattended.log 2>&1 &
# 1. asset library -> mm-dev4 mirror (s1b compares hashes against it)
# 2. PSH-1: full pipeline + acceptance (reference solution) on gpu4, detached
# 3. push reach map + contact probe for PSH-2 (CPU, written to files for later)
# 4. TSW-1: layout only (CPU) so the sweep template gets its first test
set -u
cd "$(dirname "$0")/.."
R=/mnt/training/robot_learning/users/yelin/sim/genie_sim_assets
A=$HOME/codes/genie_sim_assets
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "sync assets -> mm-dev4"
for d in objects/push_sweep objects/robodojo/rigid/broom objects/robodojo/rigid/broom_shovel \
         objects/robodojo/geometry/t_cushion objects/robodojo/rigid/t simready/robowild_poker_chip_025; do
  timeout 1800 rsync -a "$A/$d/" "mm-dev4:$R/$d/" && log "  synced $d" || log "  FAILED $d"
done

log "PSH-1 pipeline (s0-s5)"
timeout 3600 .venv/bin/python -m bmkgen.cli run projects/push/psh1_l1.yaml --until s5_layout \
  --force s0_ingest s1_annotate s1b_physics 2>&1 | tail -20

if grep -q "s5_layout.*ok" <(timeout 120 .venv/bin/python -m bmkgen.cli status projects/push/psh1_l1.yaml 2>&1); then
  log "PSH-1 accept (detached, gpu4)"
  timeout 300 .venv/bin/python -m bmkgen.cli accept projects/push/psh1_l1.yaml --detach --host gpu4 --slots 2 2>&1 | tail -5
else
  log "PSH-1 s5 did not pass; skipping accept"
fi

log "TSW-1 layout (CPU only)"
timeout 1800 .venv/bin/python -m bmkgen.cli run projects/push/tsw1_l1.yaml --until s5_layout 2>&1 | tail -12

log "PSH-2 layout (poses moved into the arm's push band)"
timeout 2400 .venv/bin/python -m bmkgen.cli run projects/push/psh2_l1.yaml --until s5_layout 2>&1 | tail -12

log "PSH-2 contact probe + reach map (CPU)"
PYTHONPATH=. timeout 1800 .venv/bin/python tools/probe_contact.py projects/push/psh2_l1.yaml \
  > /tmp/psh2_contact_probe.txt 2>&1
PYTHONPATH=. timeout 5400 .venv/bin/python tools/push_reachmap.py projects/push/psh2_l1.yaml 0.40 0.80 -0.35 0.35 0.05 \
  > /tmp/psh2_reachmap.txt 2>&1
log "done"
