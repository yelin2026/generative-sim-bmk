"""s8_oracle: 通用参考解

Input : task USDs, tasks (skills), robot card, assets (grasps)
Output: artifacts/s8_oracle/<task_id>/<layout>_plan.json, runs/<layout>_r{1..3}.json
  planner (code, offline): skill primitives = approach / grasp / lift / transit / place / release / open_joint /
           push_to; each primitive -> Cartesian keyframes -> IK (waist search) -> joint trajectory; transit height
           TRANSIT_CLEAR_M over remaining neighbours, LAST_ITEM_LOW_TRANSIT_M for the last one
  executor (isaac): base teleport + gait animation for mobile robots; grasp = kinematic attach (FollowGrasp) by
           default, friction grasp optional; open fingers before detach; ORACLE_RUNS runs, results must match
  report   : per layout success / duration / max disturbance of neighbours / grasp offset; t_max proposal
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
    """compute the stage output under ctx.art / "s8_oracle"; return {"ok": bool, ...summary}"""
    raise NotImplementedError("s8_oracle")
