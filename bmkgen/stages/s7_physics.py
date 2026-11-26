"""s7_physics: 物理检查

Input : task USDs
Output: artifacts/s7_physics/report.json per USD
  (generalized kosmo/validate_variants.py): settle PRESETTLE_S, then SETTLE_S: interpenetration < PEN_MM in the
  first 0.1 s (robot vs scene, objects vs anything), objects drift < DRIFT_MM, tilt < TILT_DEG, joints still.
  A failing layout goes back to s5 with the offending pair as an exclusion (automatic re-sample, max 3 rounds)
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
    """compute the stage output under ctx.art / "s7_physics"; return {"ok": bool, ...summary}"""
    raise NotImplementedError("s7_physics")
