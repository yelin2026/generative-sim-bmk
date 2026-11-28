#!/usr/bin/env bash
# Unattended acceptance run: now `python -m bmkgen.cli accept` (bmkgen/accept.py: workstation stages, the simulator
# stages through tools/p110_batch.py with persistent workers + probe first, s10/s11, summary; state.json recovery built in).
#   cd /home/yelin/codes/create_bmk && tools/accept_unattended.sh projects/kosmo_teahouse.yaml      (SLOTS env = --slots)
# Earlier behaviour (one container per unit, every layout): add --mode container --no-probe-first.
cd "$(dirname "$(readlink -f "$0")")/.."
PROJ=$1; shift
exec .venv/bin/python -m bmkgen.cli accept "$PROJ" --slots "${SLOTS:-3}" --detach "$@"
