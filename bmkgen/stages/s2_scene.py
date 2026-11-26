"""s2_scene: 场景元数据（台面/货架层板/可行走区域/家具）
Input : project.scene {usd, collision_usd, scene_meta?}
Output: artifacts/s2_scene/scene_meta.json (SceneMeta), nav_grid.npz (occupancy at robot-body height), scene_top.png
provided(): project.scene.scene_meta exists and validates -> stage skipped
Code path (pure pxr + trimesh on the host, no simulator):
  heightmap   : vertical rays on SURFACE_RAY_GRID_M over the collision mesh (first hit and ALL hits, for shelves)
  surfaces    : horizontal support faces clustered by height: counters / tables (0.4-1.3 m) and every shelf layer
                (multiple hits stacked in one column = shelf; layer clearance = gap to the layer above)
                outline = concave hull, free_polygon = cells within SURFACE_FLAT_TOL_M (scan clutter removed)
  nav grid    : occupancy of everything between 0.05 m and the robot height; walkable = free cells eroded by the
                robot footprint radius (and by the cart for cart tasks); connected components
  furniture   : connected occupied regions above the floor, footprint + height (backrests etc.)
  objects     : prims already in the scene (appliances) with poses, support = surface below
  names       : LLM names surfaces from a top-down render with ids overlaid (llm) -> review; else S01..Sn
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
    """compute the stage output under ctx.art / "s2_scene"; return {"ok": bool, ...summary}"""
    raise NotImplementedError("s2_scene")
