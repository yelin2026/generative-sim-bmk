"""s5_layout: layout 设计与检验（移动 + 操作）
Input : tasks, scene_meta (+ nav grid), robot card (+ reach maps), assets
Output: artifacts/s5_layout/<task_id>/L*.json (Layout with checks)
Sampler (code): per task LAYOUTS_PER_TASK layouts over different surfaces / positions / orders:
  place objects on free_polygon (PLACE_EDGE_MARGIN_M, OBJECT_GAP_M); for every manipulation site search an
  operating stance (base pose) in walkable space from which all its targets are reachable; robot start = an aisle
  point MIN_NAV_DISTANCE_M+ away for mobile tasks (so moving is really tested), = the stance for static ones
Static checks (all code; a layout is kept only if all pass):
  reach      : every grasp / place / handle target reachable from its stance with REACH_MARGIN_M slack
  nav        : A* path start -> stance_1 -> ... -> stance_n on the nav grid, clearance >= footprint (+ cart);
               path length >= MIN_NAV_DISTANCE_M for mobile tasks
  clearance  : robot at start + objects vs furniture >= ROBOT_START_CLEARANCE_M (mesh distance)
  judge_t0   : no checkpoint of the card is satisfied at t=0 (distance thresholds missed by JUDGE_T0_MARGIN)
  robust     : still reachable / navigable when objects move ROBUST_PERTURB_M / ROBUST_PERTURB_DEG
LLM (optional): semantic placement seeds ("orange on the fruit shelf"); never bypasses checks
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
