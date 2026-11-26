"""s7_physics: 物理检查（genie_sim 中静置回合）
Input : genie tasks of s6
Output: artifacts/s7_physics/<task>/<layout>.json
  run each layout through tools/bmk_bench.sh with a hold policy (no motion, wheels zero) for SETTLE_S + PRESETTLE_S:
  objects drift < DRIFT_MM, tilt < TILT_DEG, articulated joints still, no robot-scene contact at t=0 (hook
  states.jsonl / contacts). A failing layout goes back to s5 with the offending pair excluded (max 3 rounds)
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
