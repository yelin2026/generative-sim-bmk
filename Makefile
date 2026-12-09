# Convenience targets (the scripts are the reference): make venv | make test | make site-check
PY ?= python3.10
VENV ?= .venv

venv:
	PYTHON=$(PY) tools/setup_venv.sh --venv $(VENV)

test:
	$(VENV)/bin/python -m pytest -q -p no:cacheprovider bmkgen/tests

site-check:
	$(VENV)/bin/python -m bmkgen.sitecfg check

.PHONY: venv test site-check latest eval-latest

# every submodule -> the newest commit of its own main branch (.gitmodules: branch = main), at every level:
# evaluate_sim_bmk and its genie_sim_maxinsights / g2_agent / unitree_g1_loco, and the robot plugins (private: skipped
# without access). Commit the new pointers (git add evaluate_sim_bmk robots && git commit) so others get them too.
latest:
	git submodule update --init --remote evaluate_sim_bmk
	git -C evaluate_sim_bmk submodule update --init --recursive --remote
	-git submodule update --init --remote robots/agibot_g2 robots/galaxea_r1pro robots/unitree_g1
	@git submodule status --recursive

eval-latest: latest
