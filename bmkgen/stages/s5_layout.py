"""s5_layout: layout 设计与检验

Input : tasks, scene_meta, robot card (+ reach maps), assets
Output: artifacts/s5_layout/<task_id>/L*.json (Layout with checks)
Sampler (code): per task LAYOUTS_PER_TASK layouts spread over different surfaces / positions / orders:
  place objects on free_polygon with PLACE_EDGE_MARGIN_M / OBJECT_GAP_M, choose a stance by searching the
  pelvis pose in walkable space STANCE_TO_EDGE_M from the edge, start pose = stance (fixed base) or an aisle
  point (mobile)
Static checks (all code, a layout is kept only if all pass):
  reach      : every grasp / place target reachable with REACH_MARGIN_M slack (reach map + exact IK)
  clearance  : robot in its start posture + objects vs furniture >= ROBOT_START_CLEARANCE_M (mesh distance)
  judge_t0   : no checkpoint of the task's card is satisfied at t=0 (each distance threshold missed by JUDGE_T0_MARGIN)
  robust     : still reachable when objects move ROBUST_PERTURB_M / ROBUST_PERTURB_DEG (variants will survive)
LLM (optional): proposes semantic placements ("kettle next to the microwave") as sampler seeds; never bypasses checks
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
    """compute the stage output under ctx.art / "s5_layout"; return {"ok": bool, ...summary}"""
    raise NotImplementedError("s5_layout")
