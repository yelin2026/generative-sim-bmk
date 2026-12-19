# Convenience targets (the scripts are the reference): make venv | make test | make site-check
PY ?= python3.10
VENV ?= .venv

venv:
	PYTHON=$(PY) tools/setup_venv.sh --venv $(VENV)

test:
	$(VENV)/bin/python -m pytest -q -p no:cacheprovider bmkgen/tests

site-check:
	$(VENV)/bin/python -m bmkgen.sitecfg check

.PHONY: venv test site-check
