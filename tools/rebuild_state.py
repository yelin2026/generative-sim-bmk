"""Rebuild <out>/state.json from the artifacts when it does not parse. Moved to bmkgen/state_tools.py; same as
    python -m bmkgen.cli state rebuild projects/kosmo_teahouse.yaml [stages...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bmkgen import state_tools   # noqa: E402

if __name__ == "__main__":
    state_tools.rebuild(sys.argv[1], sys.argv[2:] or None)
