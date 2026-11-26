"""s9_judge: 判定自检（maxinsights_sim_self bmk 规格 + 在线判定 hook）
Input : judge cards (specs format), oracle runs, null policies
Output: artifacts/s9_judge/report.json
  `python -m bmk.cli validate` + `compile --contract <out>/contract.yaml` on every card (external bmk repo)
  oracle runs: hook result.json must be success with all checkpoints; re-judge offline with
  `python -m bmk.kosmo_metrics <hook_dir> <bindings.json>` and compare
  NULL_POLICIES (stand still / flail / declare done) through the same runner -> expected failure tags
  t_max = oracle duration x T_MAX_FACTOR -> cards and problems.json regenerated (s4/s6 rerun automatically)
"""
from __future__ import annotations

from .. import rules  # noqa: F401
from ..schema import *  # noqa: F401,F403

needs_isaac = True
PROJECT_KEYS: list = []      # project sections whose change reruns this stage
CODE_DEPS: list = []         # helper modules (paths relative to bmkgen/) whose change reruns this stage


def provided(ctx) -> bool:
    """True when the project already delivers this stage's output (the stage is then skipped)"""
    return False


def run(ctx) -> dict:
    """compute the stage output under ctx.art / "s9_judge"; return {"ok": bool, ...summary}"""
    raise NotImplementedError("s9_judge")
