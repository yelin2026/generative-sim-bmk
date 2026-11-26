"""s11_freeze: 资产冻结与报告

Input : everything
Output: <out>/manifest.json (sha256 of every dependency, simulator version, code commit), <out>/report.html
  real robot: per layout a placement card (positions relative to scene landmarks, tolerances smaller than
              the variant ranges, robot start marked on the floor) for sim-to-real alignment runs
  report: per task the cards, layout thumbnails, check tables, oracle / null-policy results, open review items
"""
from __future__ import annotations

from .. import rules  # noqa: F401
from ..schema import *  # noqa: F401,F403

needs_isaac = False
PROJECT_KEYS: list = []      # project sections whose change reruns this stage
CODE_DEPS: list = []         # helper modules (paths relative to bmkgen/) whose change reruns this stage


def provided(ctx) -> bool:
    """True when the project already delivers this stage's output (the stage is then skipped)"""
    return False


def run(ctx) -> dict:
    """compute the stage output under ctx.art / "s11_freeze"; return {"ok": bool, ...summary}"""
    raise NotImplementedError("s11_freeze")
