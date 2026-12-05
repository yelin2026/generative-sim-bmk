"""stage cache keys: a stage depends only on the rules constants its own code (and the package modules it imports) uses"""
import importlib
from pathlib import Path

from bmkgen import pipeline as P
from bmkgen import rules


def _digest(stage):
    m = importlib.import_module(f"bmkgen.stages.{stage}")
    return P._rules_digest(P._code_closure(Path(m.__file__), getattr(m, "CODE_DEPS", [])))


def _files(stage):
    m = importlib.import_module(f"bmkgen.stages.{stage}")
    return {f.name for f in P._code_closure(Path(m.__file__), getattr(m, "CODE_DEPS", []))}


def test_oracle_rule_does_not_touch_physics_stage(monkeypatch):
    before_s1b, before_s8 = _digest("s1b_physics"), _digest("s8_oracle")
    # an edit of rules.py (the digest reads the file's own values, not the live module: stages set some at run time)
    r0 = dict(P._rules_defaults())
    r0["PRE_GRASP_TOP_CLEAR_M"] = r0["PRE_GRASP_TOP_CLEAR_M"] + 0.01
    monkeypatch.setattr(P, "_RULES0", r0)
    assert _digest("s1b_physics") == before_s1b          # the Isaac physics stage is not rerun for a grasp tweak
    assert _digest("s8_oracle") != before_s8             # the oracle stage is


def test_closure_follows_imports_but_not_orchestration():
    s8 = _files("s8_oracle")
    assert {"primitives.py", "oracle_server.py", "s8_oracle.py"} <= s8
    assert not s8 & {"pipeline.py", "cli.py", "llm.py", "review.py", "rules.py"}
    assert "primitives.py" not in _files("s1b_physics")
