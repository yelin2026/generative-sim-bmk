# Convenience targets (the scripts are the reference): make venv | make test | make site-check
PY ?= python3.10
VENV ?= .venv

venv:
	PYTHON=$(PY) tools/setup_venv.sh --venv $(VENV)

test:
	$(VENV)/bin/python -m pytest -q -p no:cacheprovider bmkgen/tests

site-check:
	$(VENV)/bin/python -m bmkgen.sitecfg check

.PHONY: venv test site-check eval-latest

# evaluate_sim_bmk -> the newest commit of its main branch (.gitmodules: branch = main), with the genie_sim it pins
eval-latest:
	git submodule update --init --remote evaluate_sim_bmk
	git -C evaluate_sim_bmk submodule update --init --recursive
	@git -C evaluate_sim_bmk log --oneline -1
