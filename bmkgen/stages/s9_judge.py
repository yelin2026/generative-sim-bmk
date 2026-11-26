"""s9_judge: 判定自检

Input : judge cards, oracle runs, null policies
Output: artifacts/s9_judge/report.json
  oracle runs judged by the card -> must be success with all checkpoints
  NULL_POLICIES (stand still / flail / declare done) -> must fail with the expected failure tags
  t_max = oracle duration x T_MAX_FACTOR; disagreement = a review item with the run evidence
  optional: validate the card with the external bmk repo (project.external.bmk_repo) `bmk.cli validate/compile`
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
