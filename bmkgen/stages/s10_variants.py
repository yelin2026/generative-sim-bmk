"""s10_variants: 随机变体与训练/评测划分

Input : base layouts, checks
Output: <out>/tasks/<task_id>/variants/*.usda, artifacts/s10_variants/splits.json
  VARIANTS_PER_LAYOUT seeds: object xy/yaw, robot start, distractors within the robust ranges of s5; each variant
  re-runs the static checks + physics check; oracle on the eval split gives the reference ceiling; EVAL_LAYOUT held out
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
    """compute the stage output under ctx.art / "s10_variants"; return {"ok": bool, ...summary}"""
    raise NotImplementedError("s10_variants")
